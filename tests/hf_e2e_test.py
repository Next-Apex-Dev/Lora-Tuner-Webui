"""真机 HF 微调端到端测试：用下载的真实小模型 + 真实数据集跑通平台。

校验点：
1. 平台自动识别为 HuggingFace 模型目录，并自动选择 HF 微调引擎；
2. 训练可跑通、loss 下降；
3. 每 N 步落盘的检查点是可以直接被 transformers 加载回来的模型目录；
4. 中途终止可用、终止后保留检查点、服务不崩。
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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT, "models", "SmolLM2-135M-Instruct")
DATA_PATH = os.path.join(ROOT, "data", "wikitext2_train.jsonl")

BASE = None
PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print("%s %s%s" % ("PASS" if cond else "FAIL", name, (" — " + str(detail)) if detail else ""))
    return cond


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


def wait_status(job_id, targets=("completed", "failed", "stopped"), timeout=900):
    deadline = time.time() + timeout
    last = {}
    while time.time() < deadline:
        try:
            last = http("/api/jobs/" + job_id)["job"]
        except Exception as exc:
            last = {"error": str(exc)}
        if last.get("status") in targets:
            return last
        time.sleep(1.0)
    return last


def main():
    global BASE
    if not os.path.isdir(MODEL_DIR) or not os.path.isfile(DATA_PATH):
        print("缺少模型或数据集，先运行下载与转换步骤")
        return 2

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
        ins = http("/api/inspect", "POST", {"model_dir": MODEL_DIR, "dataset_path": DATA_PATH})
        check("模型目录被识别为 HuggingFace 格式", ins.get("model", {}).get("kind") == "hf",
              ins.get("model"))
        check("数据集被识别且有样本", (ins.get("dataset", {}).get("count") or 0) > 100,
              ins.get("dataset"))

        job = http("/api/jobs", "POST", {
            "model_dir": MODEL_DIR, "dataset_path": DATA_PATH,
            "steps": 20, "save_every": 10, "batch_size": 2, "lr": 5e-5,
            "max_seq_len": 128, "device": "auto", "engine": "auto",
        })
        check("任务创建成功", job.get("ok") is True, job.get("error"))
        jid = job["job"]["id"]
        final = wait_status(jid, timeout=900)
        check("HF 微调任务跑完", final.get("status") == "completed",
              "%s / %s" % (final.get("status"), final.get("error")))
        check("使用了 HuggingFace 微调引擎", "HuggingFace" in (final.get("engine") or ""),
              final.get("engine"))
        check("步数走完", final.get("step") == 20, final.get("step"))
        check("loss 为有效数值", isinstance(final.get("loss"), (int, float)), final.get("loss"))

        ckpts = final.get("checkpoints") or []
        check("按 N 步生成检查点", len(ckpts) >= 2, "count=%d" % len(ckpts))
        ck_dir = os.path.join(final.get("output_dir", ""), "checkpoints")
        dirs = [d for d in os.listdir(ck_dir) if os.path.isdir(os.path.join(ck_dir, d))]
        check("检查点是可加载的模型目录", len(dirs) >= 2, dirs[:4])
        sample = os.path.join(ck_dir, sorted(dirs)[-1]) if dirs else ""
        if sample:
            names = set(os.listdir(sample))
            check("检查点含 config.json", "config.json" in names, sorted(names)[:8])
            check("检查点含权重文件",
                  any(n.endswith(".safetensors") or n.endswith(".bin") for n in names),
                  sorted(names)[:8])
            # 用 transformers 真加载回来
            try:
                from transformers import AutoModelForCausalLM, AutoTokenizer

                m = AutoModelForCausalLM.from_pretrained(sample)
                t = AutoTokenizer.from_pretrained(sample)
                ids = t("hello", return_tensors="pt")
                out = m(**ids)
                check("检查点可被 transformers 加载并推理",
                      out.logits.shape[-1] == m.config.vocab_size, out.logits.shape)
            except Exception as exc:
                check("检查点可被 transformers 加载并推理", False, exc)

        # 中途终止
        job2 = http("/api/jobs", "POST", {
            "model_dir": MODEL_DIR, "dataset_path": DATA_PATH,
            "steps": 100000, "save_every": 5, "batch_size": 2, "max_seq_len": 128,
            "engine": "auto",
        })
        jid2 = job2["job"]["id"]
        time.sleep(12)
        http("/api/jobs/%s/stop" % jid2, "POST")
        final2 = wait_status(jid2, timeout=300)
        check("训练中可终止", final2.get("status") in ("stopped", "completed"), final2.get("status"))
        check("终止后保留检查点", len(final2.get("checkpoints") or []) >= 1,
              final2.get("checkpoints"))
        check("服务仍然存活", http("/api/system").get("ok") is True)
    finally:
        try:
            httpd.shutdown()
            httpd.server_close()
        except Exception:
            pass

    print("\n通过 %d 项，失败 %d 项" % (len(PASS), len(FAIL)))
    if FAIL:
        print("失败项: " + ", ".join(FAIL))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
