"""把 HF 数据集的 parquet 转成平台可直接消费的 JSONL。

用法: python3 scripts/parquet_to_jsonl.py <parquet路径> <输出jsonl> [条数]
"""
import json
import os
import sys


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 1
    src = sys.argv[1]
    dst = sys.argv[2]
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
    import pandas as pd

    df = pd.read_parquet(src)
    col = "text" if "text" in df.columns else df.columns[0]
    texts = [str(t).strip() for t in df[col].tolist()]
    texts = [t for t in texts if len(t) > 1]
    texts = texts[:limit]
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    with open(dst, "w", encoding="utf-8") as fh:
        for t in texts:
            fh.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
    print("已写出 %s，共 %d 条样本（原始列 %s）" % (dst, len(texts), col))
    return 0


if __name__ == "__main__":
    sys.exit(main())
