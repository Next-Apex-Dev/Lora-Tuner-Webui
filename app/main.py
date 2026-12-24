"""平台入口：python3 -m app.main [--host 0.0.0.0] [--port 7860]"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import config  # noqa: E402
from app.server import serve  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="模型训练平台")
    parser.add_argument("--host", default=config.HOST, help="监听地址，默认 0.0.0.0")
    parser.add_argument("--port", type=int, default=config.PORT, help="监听端口，默认 7860")
    args = parser.parse_args()
    serve(args.host, args.port)


if __name__ == "__main__":
    main()
