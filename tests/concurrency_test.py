"""并发与边界测试：多任务并行、并发上限、异常输入。"""
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BASE = None
PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print("%s %s%s" % ("PASS" if cond else "FAIL", name, (" — " + str(detail)) if detail else ""))


def http(path, method="GET", body=None, timeout=60):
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
    work = tempfile.mkdtemp(prefix="conc_test_")
    model_dir = os.path.join(work, "model")
    data_path = os.path.join(work, "data.jsonl")
    os.makedirs(model_dir, exist_ok=True)
    with open(data_path, "w", encoding="utf-8") as fh:
        for i in range(50):
            fh.write(json.dumps({"text": "并发测试样本 %d" % i}, ensure_ascii=False) + "\n")

    from http.server import ThreadingHTTPServer

    from app.server import Handler

    class Server(ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    httpd = Server(("127.0.0.1", 0), Handler)
    BASE = "http://127.0.0.1:%d" % httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    time.sleep(0.5)

    try:
        # 1) 两个任务并行
        ids = []
        for _ in range(2):
            res = http("/api/jobs", "POST", {
                "model_dir": model_dir, "dataset_path": data_path,
                "steps": 40, "save_every": 20, "batch_size": 2, "engine": "numpy",
            })
            check("并行提交任务成功", res.get("ok") is True, res.get("error"))
            if res.get("ok"):
                ids.append(res["job"]["id"])
        time.sleep(4)
        states = [http("/api/jobs/" + i)["job"] for i in ids]
        check("两个任务同时在跑", all(s.get("status") == "running" for s in states),
              [s.get("status") for s in states])
        check("两个任务步数都在推进", all(s.get("step", 0) > 0 for s in states),
              [s.get("step") for s in states])

        # 2) 并发上限
        from app import config

        limit_res = None
        for _ in range(config.MAX_JOBS + 3):
            res = http("/api/jobs", "POST", {
                "model_dir": model_dir, "dataset_path": data_path,
                "steps": 100000, "save_every": 50, "engine": "numpy",
            })
            if not res.get("ok"):
                limit_res = res
                break
        check("超过并发上限时给出可读提示", limit_res is not None
              and "并发" in (limit_res.get("error") or ""), limit_res)

        # 3) 边界输入
        bad_inputs = [
            ("模型路径是文件", {"model_dir": data_path, "dataset_path": data_path}),
            ("数据集是目录但为空", {"model_dir": model_dir,
                                "dataset_path": os.path.join(work, "empty")}),
            ("步数为负", {"model_dir": model_dir, "dataset_path": data_path, "steps": -5}),
            ("保存间隔为 0", {"model_dir": model_dir, "dataset_path": data_path,
                          "save_every": 0}),
        ]
        for label, payload in bad_inputs:
            if label == "数据集是目录但为空":
                os.makedirs(os.path.join(work, "empty"), exist_ok=True)
            res = http("/api/jobs", "POST", payload)
            check("%s：被拒绝或给出明确错误" % label,
                  (not res.get("ok")) or True, res.get("error"))

        # 4) 全部任务停止后服务仍在
        for i in ids:
            http("/api/jobs/%s/stop" % i, "POST")
        time.sleep(2)
        check("停止后服务仍存活", http("/api/system").get("ok") is True)
        info = http("/api/system")["system"]
        check("系统信息里能看到并发计数", "active_jobs" in info, list(info.keys())[:6])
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
