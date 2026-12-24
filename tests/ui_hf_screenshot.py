"""用真实下载的小模型跑一次训练并截取界面图。"""
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from playwright.sync_api import sync_playwright  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT, "models", "SmolLM2-135M-Instruct")
DATA_PATH = os.path.join(ROOT, "data", "wikitext2_train.jsonl")
SHOTS = os.path.join(ROOT, "docs")


def main():
    from http.server import ThreadingHTTPServer

    from app.server import Handler

    class Server(ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    httpd = Server(("127.0.0.1", 0), Handler)
    base = "http://127.0.0.1:%d" % httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    time.sleep(0.5)
    os.makedirs(SHOTS, exist_ok=True)
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(args=["--no-sandbox"])
            page = browser.new_page(viewport={"width": 1500, "height": 1000},
                                    device_scale_factor=2)
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(base, wait_until="networkidle")
            page.fill("#modelDir", MODEL_DIR)
            page.fill("#datasetPath", DATA_PATH)
            page.fill("#steps", "60")
            page.fill("#saveEvery", "20")
            page.fill("#batchSize", "2")
            page.click("#startBtn")
            time.sleep(75)
            page.screenshot(path=os.path.join(SHOTS, "05_hf_real_model.png"), full_page=True)
            print("status:", page.inner_text("#statusBadge"), "|",
                  page.inner_text("#stage"), "|", page.inner_text("#stepText"))
            print("loss:", page.inner_text("#lossVal"), "| engine:", page.inner_text("#engineVal"))
            print("js errors:", errors[:3])
            page.click("#stopBtn")
            time.sleep(6)
            page.screenshot(path=os.path.join(SHOTS, "06_hf_stopped.png"), full_page=True)
            print("after stop:", page.inner_text("#statusBadge"))
            browser.close()
    finally:
        try:
            httpd.shutdown()
            httpd.server_close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
