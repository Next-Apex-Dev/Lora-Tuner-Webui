"""内存保护专项测试：把阈值压到极低，验证「超阈值即降速 / 临界即暂停 / OOM 保护」三条路径。

做法：启动前把 TRAIN_PLATFORM_MEM_THRESHOLD / MEM_CRITICAL / MEM_RECOVER 调到
让当前机器必然处于「超阈值」状态，观察训练是否：
1. 自动降速（批大小收缩、进程优先级下调、日志出现「内存压力触发」）；
2. 临界态进入暂停并在内存回落后继续；
3. 全程不崩溃、能正常结束并落盘检查点。
"""
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

# 必须在导入 app 之前设置环境变量（config 在导入时读取）
os.environ["TRAIN_PLATFORM_MEM_THRESHOLD"] = "1"
os.environ["TRAIN_PLATFORM_MEM_CRITICAL"] = "2"
os.environ["TRAIN_PLATFORM_MEM_RECOVER"] = "99"
os.environ["TRAIN_PLATFORM_THROTTLE_SLEEP_L1"] = "0.05"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BASE = None
PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print("%s %s%s" % ("PASS" if cond else "FAIL", name, (" — " + str(detail)) if detail else ""))


def http(path, method="GET", body=None, timeout=30):
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
    try:
        return json.loads(raw)
    except Exception:
        return {"raw": raw, "ok": False}


def main():
    global BASE
    from http.server import ThreadingHTTPServer

    from app.server import Handler

    work = tempfile.mkdtemp(prefix="guard_test_")
    model_dir = os.path.join(work, "model")
    data_path = os.path.join(work, "data.jsonl")
    os.makedirs(model_dir, exist_ok=True)
    with open(data_path, "w", encoding="utf-8") as fh:
        for i in range(120):
            fh.write(json.dumps({"text": "内存保护测试样本 %d" % i}, ensure_ascii=False) + "\n")

    class Server(ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    httpd = Server(("127.0.0.1", 0), Handler)
    BASE = "http://127.0.0.1:%d" % httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    time.sleep(0.4)

    try:
        job = http("/api/jobs", "POST", {
            "model_dir": model_dir, "dataset_path": data_path,
            "steps": 12, "save_every": 4, "batch_size": 4, "engine": "numpy",
        })
        check("任务创建成功", job.get("ok") is True, job.get("error"))
        jid = job["job"]["id"]

        deadline = time.time() + 180
        final = {}
        while time.time() < deadline:
            final = http("/api/jobs/" + jid)["job"]
            if final.get("status") in ("completed", "failed", "stopped"):
                break
            time.sleep(0.4)

        check("训练在内存压力下仍能正常结束", final.get("status") == "completed",
              "%s / %s" % (final.get("status"), final.get("error")))
        check("步数推进完成", final.get("step") == 12, final.get("step"))

        logs = http("/api/jobs/%s/logs" % jid).get("logs") or []
        texts = [l.get("message") or "" for l in logs]
        check("触发了内存保护降速", any("内存压力触发" in t for t in texts),
              [t for t in texts if "内存" in t][:3])
        check("记录了批大小收缩", any("批大小" in t for t in texts))
        check("记录了临界暂停等待", any("临界" in t or "暂停训练" in t for t in texts))
        check("降速状态被实时上报", bool((final.get("throttle") or {}).get("active")),
              final.get("throttle"))
        check("检查点仍然正常落盘", len(final.get("checkpoints") or []) >= 3,
              final.get("checkpoints"))

        # 服务存活 + 可以继续创建新任务
        check("压力测试后服务仍存活", http("/api/system").get("ok") is True)
        job2 = http("/api/jobs", "POST", {
            "model_dir": model_dir, "dataset_path": data_path,
            "steps": 3, "save_every": 2, "engine": "numpy",
        })
        check("压力后可继续创建任务", job2.get("ok") is True, job2.get("error"))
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
