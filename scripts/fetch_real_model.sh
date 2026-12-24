#!/usr/bin/env bash
# 下载一个真实小模型 + 小数据集，用于真机验证平台（国内网络走 hf-mirror）
set -euo pipefail
cd "$(dirname "$0")/.."

MIRROR="${HF_MIRROR:-https://hf-mirror.com}"
REPO="${MODEL_REPO:-HuggingFaceTB/SmolLM2-135M-Instruct}"   # 约 260MB
OUT="${MODEL_DIR:-models/SmolLM2-135M-Instruct}"

mkdir -p "$OUT" data
echo "==> 下载模型 $REPO（约 260MB）"
for f in config.json generation_config.json merges.txt vocab.json \
         tokenizer.json tokenizer_config.json special_tokens_map.json model.safetensors; do
  printf '  %-26s ' "$f"
  curl -sSL -m 900 --retry 5 --retry-delay 3 \
    -o "$OUT/$f" -w '%{http_code} %{size_download}B %{time_total}s\n' \
    "$MIRROR/$REPO/resolve/main/$f"
done

echo "==> 下载数据集 wikitext-2-raw-v1"
curl -sSL -m 900 --retry 5 -o data/wikitext-2-raw-v1-train.parquet -w '  parquet %{http_code} %{size_download}B\n' \
  "$MIRROR/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/train-00000-of-00001.parquet"

echo "==> 转换为平台可用的 JSONL"
python3 scripts/parquet_to_jsonl.py data/wikitext-2-raw-v1-train.parquet data/wikitext2_train.jsonl 2000

echo
echo "完成。平台页面填入："
echo "  模型权重文件夹路径: $(pwd)/$OUT"
echo "  数据集路径:         $(pwd)/data/wikitext2_train.jsonl"
