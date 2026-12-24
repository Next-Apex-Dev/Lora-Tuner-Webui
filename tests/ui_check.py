"""前端可视化验收：无头 Chromium 打开页面 → 填参数 → 开训 → 截图。"""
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

SHOTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs")
RESULTS = []


def main():
    from http.server import ThreadingHTTPServer

    from app.server import Handler

    work = tempfile.mkdtemp(prefix="ui_test_")
    model_dir = os.path.join(work, "model")
    data_path = os.path.join(work, "data.jsonl")
    os.makedirs(model_dir, exist_ok=True)
    with open(data_path, "w", encoding="utf-8") as fh:
        for i in range(300):
            fh.write(json.dumps({"text": "前端验收样本 %d，训练平台可视化检查。" % i},
                                ensure_ascii=False) + "\n")

    class Server(ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    httpd = Server(("127.0.0.1", 0), Handler)
    port = httpd.server_address[1]
    base = "http://127.0.0.1:%d" % port
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    time.sleep(0.4)
    os.makedirs(SHOTS, exist_ok=True)

    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(args=["--no-sandbox"])
            page = browser.new_page(viewport={"width": 1500, "height": 1000},
                                    device_scale_factor=2)
            errors = []
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(base, wait_until="networkidle")
            time.sleep(1.2)
            page.screenshot(path=os.path.join(SHOTS, "01_idle.png"), full_page=True)
            RESULTS.append(("页面加载", page.title() != ""))

            page.fill("#modelDir", model_dir)
            page.fill("#datasetPath", data_path)
            page.fill("#steps", "100000")
            page.fill("#saveEvery", "20")
            page.click("#inspectBtn")
            time.sleep(1.0)
            page.screenshot(path=os.path.join(SHOTS, "02_inspect.png"), full_page=True)
            RESULTS.append(("路径检测有反馈", len(page.inner_text("#datasetHint")) > 5))

            page.click("#startBtn")
            time.sleep(6)
            page.screenshot(path=os.path.join(SHOTS, "03_training.png"), full_page=True)
            status = page.inner_text("#statusBadge")
            RESULTS.append(("训练状态显示运行中", status in ("运行中", "已完成"), status))
            RESULTS.append(("进度条有推进", "步" in page.inner_text("#stepText")))
            RESULTS.append(("内存仪表有数值", "%" in page.inner_text("#memPct")))

            page.click("#stopBtn")
            time.sleep(2.5)
            page.screenshot(path=os.path.join(SHOTS, "04_stopped.png"), full_page=True)
            RESULTS.append(("终止后状态变化", page.inner_text("#statusBadge") in ("已终止", "终止中", "已完成")))
            RESULTS.append(("日志非空", len(page.inner_text("#logBox").strip()) > 20))
            RESULTS.append(("无前端 JS 报错", not errors, errors[:3]))
            browser.close()
    finally:
        try:
            httpd.shutdown()
            httpd.server_close()
        except Exception:
            pass
        shutil.rmtree(work, ignore_errors=True)

    ok = 0
    for item in RESULTS:
        name = item[0]
        cond = item[1]
        detail = item[2] if len(item) > 2 else ""
        ok += 1 if cond else 0
        print("%s %s%s" % ("PASS" if cond else "FAIL", name, (" — %s" % detail) if detail else ""))
    print("\n截图输出目录:", SHOTS)
    return 0 if ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
