"""标准库 HTTP 服务：静态页面 + JSON API + SSE 实时推送。

刻意不依赖任何 Web 框架（仅用 Python 标准库），保证在裸环境也能启动、不报缺依赖的错。
"""
import json
import mimetypes
import os
import posixpath
import queue
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

from . import config
from .datasets import detect_dataset
from .engines import detect_model_dir, resolve_device
from .resources import MONITOR
from .trainer import JobManager

STATIC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "static")
MANAGER = JobManager()


def _module_available(name):
    try:
        __import__(name)
        return True
    except Exception:
        return False


def system_info():
    gpu = MONITOR.gpu()
    torch_version = "-"
    torch_cuda_name = ""
    cuda = False
    torch_ready = False
    try:
        import torch

        torch_ready = True
        torch_version = torch.__version__
        cuda = bool(torch.cuda.is_available())
        if cuda:
            torch_cuda_name = torch.cuda.get_device_name(0)
    except Exception:
        torch_ready = False
    transformers_ready = _module_available("transformers")
    device, reason = resolve_device("auto")
    return {
        "memory": MONITOR.memory(),
        "cpu_percent": MONITOR.cpu_percent(interval=0.05),
        "gpus": gpu,
        "gpu_available": bool(gpu) or cuda,
        "gpu_name": (gpu[0]["name"] if gpu else torch_cuda_name) or "无",
        "device_decision": device,
        "device_reason": reason,
        "torch": {"installed": torch_ready, "version": torch_version, "cuda": cuda,
                  "gpu_name": torch_cuda_name},
        "transformers": transformers_ready,
        "runs_dir": config.RUNS_DIR,
        "mem_threshold": config.MEM_THRESHOLD,
        "mem_critical": config.MEM_CRITICAL,
        "max_jobs": config.MAX_JOBS,
        "active_jobs": MANAGER.active_count(),
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "TrainPlatform/1.0"
    protocol_version = "HTTP/1.1"

    # ------------------------------------------------------------ 工具
    def log_message(self, fmt, *args):  # 静默访问日志
        return

    def _json(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _error(self, message, status=400):
        self._json({"ok": False, "error": message}, status)

    def _body(self):
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except (TypeError, ValueError):
            length = 0
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception:
            return {}

    def _send_file(self, path, download_name=None):
        if not os.path.isfile(path):
            self._error("文件不存在", 404)
            return
        ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"
        try:
            size = os.path.getsize(path)
        except OSError:
            size = 0
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(size))
        if download_name:
            self.send_header("Content-Disposition",
                             'attachment; filename="%s"' % download_name)
        self.end_headers()
        try:
            with open(path, "rb") as fh:
                while True:
                    chunk = fh.read(65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass

    # ------------------------------------------------------------ GET
    def do_GET(self):
        try:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            query = parse_qs(parsed.query)
            if path == "/" or path == "/index.html":
                return self._send_file(os.path.join(STATIC_DIR, "index.html"))
            if path.startswith("/static/"):
                rel = posixpath.normpath(path[len("/static/"):]).lstrip("./")
                target = os.path.join(STATIC_DIR, rel)
                if not os.path.abspath(target).startswith(os.path.abspath(STATIC_DIR)):
                    return self._error("非法路径", 403)
                return self._send_file(target)
            if path == "/api/system":
                return self._json({"ok": True, "system": system_info()})
            if path == "/api/jobs":
                return self._json({"ok": True, "jobs": MANAGER.list_jobs()})
            if path.startswith("/api/jobs/"):
                rest = path[len("/api/jobs/"):]
                parts = [p for p in rest.split("/") if p]
                if not parts:
                    return self._error("缺少任务 ID", 400)
                job_id = parts[0]
                job = MANAGER.get(job_id)
                if job is None:
                    return self._error("任务不存在: %s" % job_id, 404)
                if len(parts) == 1:
                    return self._json({"ok": True, "job": job.snapshot(),
                                       "logs": MANAGER.logs(job_id)[-200:]})
                if len(parts) == 2 and parts[1] == "events":
                    return self._events(job_id)
                if len(parts) == 2 and parts[1] == "logs":
                    return self._json({"ok": True, "logs": MANAGER.logs(job_id)})
                if len(parts) == 2 and parts[1] == "checkpoints":
                    return self._json({"ok": True, "checkpoints": job.snapshot().get("checkpoints", [])})
                if len(parts) == 3 and parts[1] == "download":
                    return self._download(job, parts[2])
            if path == "/api/logs":
                job_id = (query.get("job_id") or [None])[0]
                return self._json({"ok": True, "logs": MANAGER.logs(job_id)})
            return self._error("未知接口: %s" % path, 404)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:  # noqa: BLE001 - 服务端不允许因单个请求失败而崩溃
            try:
                self._error("服务器内部错误：%s" % exc, 500)
            except Exception:
                pass

    def _download(self, job, name):
        base = os.path.abspath(job.ckpt_dir)
        target = os.path.abspath(os.path.join(base, name))
        if not target.startswith(base):
            return self._error("非法路径", 403)
        if not os.path.exists(target):
            return self._error("检查点不存在: %s" % name, 404)
        return self._send_file(target, download_name=name)

    def _events(self, job_id):
        job = MANAGER.get(job_id)
        if job is None:
            return self._error("任务不存在: %s" % job_id, 404)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        q = MANAGER.subscribe(job_id)
        try:
            self._sse_write(job.snapshot())
            last = time.time()
            while True:
                try:
                    state = q.get(timeout=1.0)
                    self._sse_write(state)
                except queue.Empty:
                    if time.time() - last > 15:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                        last = time.time()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        except Exception:
            pass
        finally:
            MANAGER.unsubscribe(job_id, q)

    def _sse_write(self, state):
        data = json.dumps(state, ensure_ascii=False)
        self.wfile.write(("data: %s\n\n" % data).encode("utf-8"))
        self.wfile.flush()

    # ------------------------------------------------------------ POST
    def do_POST(self):
        try:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            if path == "/api/jobs":
                return self._create_job()
            if path == "/api/inspect":
                return self._inspect()
            if path.startswith("/api/jobs/"):
                parts = [p for p in path[len("/api/jobs/"):].split("/") if p]
                if len(parts) == 2 and parts[1] == "stop":
                    job = MANAGER.get(parts[0])
                    if job is None:
                        return self._error("任务不存在", 404)
                    stopped = MANAGER.stop(parts[0])
                    return self._json({"ok": True, "stopped": stopped,
                                       "job": job.snapshot()})
            return self._error("未知接口: %s" % path, 404)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:  # noqa: BLE001
            try:
                self._error("服务器内部错误：%s" % exc, 500)
            except Exception:
                pass

    def _create_job(self):
        body = self._body()
        model_dir = str(body.get("model_dir") or "").strip()
        dataset_path = str(body.get("dataset_path") or "").strip()
        if not model_dir:
            return self._error("请填写模型权重文件夹路径", 400)
        if not dataset_path:
            return self._error("请填写数据集路径", 400)
        def _num(key, default, caster=int):
            raw = body.get(key, None)
            if raw is None or raw == "":
                return default
            return caster(raw)

        try:
            steps = _num("steps", config.DEFAULT_STEPS, int)
            save_every = _num("save_every", config.DEFAULT_SAVE_EVERY, int)
            batch_size = _num("batch_size", config.DEFAULT_BATCH_SIZE, int)
            lr = _num("lr", config.DEFAULT_LR, float)
        except (TypeError, ValueError):
            return self._error("参数格式不正确", 400)
        if steps <= 0:
            return self._error("训练步数必须大于 0", 400)
        if save_every <= 0:
            return self._error("保存间隔必须大于 0", 400)
        params = {
            "model_dir": model_dir,
            "dataset_path": dataset_path,
            "steps": steps,
            "save_every": save_every,
            "batch_size": max(1, batch_size),
            "lr": lr,
            "device": body.get("device") or "auto",
            "engine": body.get("engine") or "auto",
            "block_size": int(body.get("block_size") or config.DEFAULT_BLOCK_SIZE),
            "max_seq_len": int(body.get("max_seq_len") or config.DEFAULT_MAX_SEQ_LEN),
            "seed": int(body.get("seed") or 42),
        }
        try:
            job = MANAGER.create(params)
        except RuntimeError as exc:
            return self._error(str(exc), 429)
        return self._json({"ok": True, "job": job.snapshot()})

    def _inspect(self):
        body = self._body()
        out = {"ok": True}
        try:
            kind, desc = detect_model_dir(body.get("model_dir") or "")
            out["model"] = {"kind": kind, "desc": desc}
        except Exception as exc:
            out["model"] = {"kind": "error", "desc": str(exc)}
        try:
            info = detect_dataset(body.get("dataset_path") or "")
            out["dataset"] = {"kind": info["kind"], "count": info["meta"].get("count"),
                              "field": info["meta"].get("field")}
        except Exception as exc:
            out["dataset"] = {"kind": "error", "desc": str(exc)}
        device, reason = resolve_device(body.get("device") or "auto")
        out["device"] = {"device": device, "reason": reason}
        out["system"] = system_info()
        return self._json(out)


def serve(host=None, port=None):
    host = host or config.HOST
    port = int(port or config.PORT)
    httpd = ThreadingHTTPServer((host, port), Handler)
    httpd.daemon_threads = True
    info = system_info()
    print("=" * 64)
    print("训练平台已启动")
    print("  地址: http://%s:%d" % ("localhost" if host in ("0.0.0.0", "") else host, port))
    print("  设备: %s（%s）" % (info["device_decision"].upper(), info["device_reason"]))
    print("  PyTorch: %s / CUDA: %s" % (
        info["torch"]["version"] if info["torch"]["installed"] else "未安装",
        info["torch"]["cuda"]))
    print("  内存保护阈值: %.0f%%（临界 %.0f%%）" % (config.MEM_THRESHOLD, config.MEM_CRITICAL))
    print("  运行目录: %s" % config.RUNS_DIR)
    print("=" * 64)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n正在退出…")
    finally:
        try:
            httpd.shutdown()
        except Exception:
            pass
        httpd.server_close()
