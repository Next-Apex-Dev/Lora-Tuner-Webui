#!/usr/bin/env bash
# 训练平台启动脚本
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
HOST="${TRAIN_PLATFORM_HOST:-0.0.0.0}"
PORT="${TRAIN_PLATFORM_PORT:-7860}"

if ! command -v "$PY" >/dev/null 2>&1; then
  echo "未找到 $PY，请先安装 Python 3.8+" >&2
  exit 1
fi

"$PY" - <<'PYCHK'
import importlib, sys
missing = []
for mod, pkg in (("numpy", "numpy"), ("psutil", "psutil")):
    try:
        importlib.import_module(mod)
    except ImportError:
        missing.append(pkg)
if missing:
    print("缺少依赖: %s  ->  请执行: pip install %s" % (" ".join(missing), " ".join(missing)))
    sys.exit(1)
PYCHK

exec "$PY" -m app.main --host "$HOST" --port "$PORT"
