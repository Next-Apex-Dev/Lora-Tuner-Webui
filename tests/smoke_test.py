"""端到端自检：启动服务 → 建任务 → 训练 → 检查点 → 终止 → 错误路径 → 服务存活。

用法: python3 tests/smoke_test.py
"""
import json
import os
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BASE = None
PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print("%s %s%s" % ("PASS" if cond else "FAIL", name, (" — " + str(detail)) if detail else ""))
    return cond


def http(path, method="GET", body=None, timeout=30):
    url = BASE + path
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
    try:
        return json.loads(raw)
    except Exception:
        return {"raw": raw, "ok": False}


def wait_status(job_id, targets=("completed", "failed", "stopped"), timeout=180):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        try:
            last = http("/api/jobs/" + job_id)["job"]
        except Exception as exc:
            last = {"error": str(exc)}
        if last.get("status") in targets:
            return last
        time.sleep(0.4)
    return last or {}


def main():
    global BASE
    work = tempfile.mkdtemp(prefix="train_platform_test_")
    model_dir = os.path.join(work, "model")
    data_dir = os.path.join(work, "data")
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)

    # 数据集：JSONL
    data_path = os.path.join(data_dir, "train.jsonl")
    with open(data_path, "w", encoding="utf-8") as fh:
        for i in range(200):
            fh.write(json.dumps({"text": "第 %d 条训练样本，训练平台端到端自检数据。" % i},
                                ensure_ascii=False) + "\n")

    from app.server import Handler, MANAGER
    from http.server import ThreadingHTTPServer

    import socketserver

    class Server(ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    httpd = Server(("127.0.0.1", 0), Handler)
    port = httpd.server_address[1]
    BASE = "http://127.0.0.1:%d" % port
    import threading

    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    time.sleep(0.4)

    print("== 服务已启动:", BASE)
    try:
        # 1) 系统信息
        sysinfo = http("/api/system")
        check("系统信息接口可用", sysinfo.get("ok") is True, sysinfo.get("error"))
        check("内存阈值默认为 95%", float(sysinfo.get("system", {}).get("mem_threshold", 0)) == 95.0,
              sysinfo.get("system", {}).get("mem_threshold"))

        # 2) 路径检测
        ins = http("/api/inspect", "POST", {"model_dir": model_dir, "dataset_path": data_path})
        check("路径检测：模型目录", ins.get("model", {}).get("kind") == "empty", ins.get("model"))
        check("路径检测：数据集识别为 JSONL 且样本数正确",
              ins.get("dataset", {}).get("kind") == "JSONL" and ins.get("dataset", {}).get("count") == 200,
              ins.get("dataset"))

        # 3) 正常训练
        job = http("/api/jobs", "POST", {
            "model_dir": model_dir, "dataset_path": data_path,
            "steps": 30, "save_every": 10, "batch_size": 4, "lr": 0.002,
            "device": "auto", "engine": "numpy",
        })
        check("任务创建成功", job.get("ok") is True, job.get("error"))
        jid = job["job"]["id"]
        final = wait_status(jid, timeout=240)
        check("训练完成", final.get("status") == "completed",
              "%s / %s" % (final.get("status"), final.get("error")))
        check("步数推进到目标步数", final.get("step") == 30, final.get("step"))
        check("loss 为有效数值", isinstance(final.get("loss"), (int, float)),
              final.get("loss"))
        ckpts = final.get("checkpoints") or []
        check("生成了检查点", len(ckpts) >= 3, "count=%d" % len(ckpts))
        ck_dir = os.path.join(final.get("output_dir", ""), "checkpoints")
        files = os.listdir(ck_dir) if os.path.isdir(ck_dir) else []
        check("检查点文件真实落盘", any(f.endswith(".npz") for f in files), files[:6])
        logs = http("/api/jobs/%s/logs" % jid).get("logs") or []
        check("日志记录了训练过程", len(logs) > 3, "lines=%d" % len(logs))
        check("日志包含检查点保存记录", any("检查点" in (l.get("message") or "") for l in logs))

        # 4) 训练中途终止
        job2 = http("/api/jobs", "POST", {
            "model_dir": model_dir, "dataset_path": data_path,
            "steps": 100000, "save_every": 5, "batch_size": 4, "engine": "numpy",
        })
        jid2 = job2["job"]["id"]
        time.sleep(2.0)
        stop_res = http("/api/jobs/%s/stop" % jid2, "POST")
        check("终止指令返回成功", stop_res.get("ok") is True, stop_res.get("error"))
        final2 = wait_status(jid2, timeout=120)
        check("任务已终止", final2.get("status") in ("stopped", "completed"), final2.get("status"))
        check("终止后仍保留检查点", len(final2.get("checkpoints") or []) >= 1,
              final2.get("checkpoints"))

        # 5) 错误路径：模型目录不存在
        bad = http("/api/jobs", "POST", {
            "model_dir": os.path.join(work, "does-not-exist"),
            "dataset_path": data_path, "steps": 5, "engine": "numpy",
        })
        check("错误路径任务仍被接受并给出可读错误", bad.get("ok") is True, bad.get("error"))
        bad_final = wait_status(bad["job"]["id"], timeout=90)
        check("错误任务以 failed 结束而非崩溃",
              bad_final.get("status") == "failed" and bool(bad_final.get("error")),
              bad_final.get("error"))
        check("失败后服务仍存活", http("/api/system").get("ok") is True)

        # 6) 错误路径：数据集不存在
        bad2 = http("/api/jobs", "POST", {
            "model_dir": model_dir, "dataset_path": os.path.join(work, "no-such-data"),
            "steps": 5, "engine": "numpy",
        })
        bad2_final = wait_status(bad2["job"]["id"], timeout=90)
        check("数据集缺失时任务失败且提示清晰",
              bad2_final.get("status") == "failed" and "不存在" in (bad2_final.get("error") or ""),
              bad2_final.get("error"))
        check("服务仍然存活", http("/api/system").get("ok") is True)

        # 7) 参数校验
        check("空模型路径被拒绝",
              http("/api/jobs", "POST", {"model_dir": "", "dataset_path": data_path}).get("ok") is False)
        check("非法步数被拒绝",
              http("/api/jobs", "POST", {"model_dir": model_dir, "dataset_path": data_path,
                                         "steps": 0}).get("ok") is False)
    finally:
        try:
            httpd.shutdown()
            httpd.server_close()
        except Exception:
            pass
        shutil.rmtree(work, ignore_errors=True)

    print("\n通过 %d 项，失败 %d 项" % (len(PASS), len(FAIL)))
    if FAIL:
        print("失败项: " + ", ".join(FAIL))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
