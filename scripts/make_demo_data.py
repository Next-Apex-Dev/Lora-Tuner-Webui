"""生成一份可直接试跑的演示数据集（无需自备数据）。

用法: python3 scripts/make_demo_data.py [输出目录]
"""
import json
import os
import random
import sys

TEMPLATES = [
    "训练平台支持{model}的微调，{steps} 步即可完成一次验证。",
    "在 {device} 上以 {lr} 的学习率训练 {model}，显存占用可控。",
    "数据管线支持 JSONL 输入，每条样本一个 text 字段即可。",
    "内存占用超过 95% 时平台会自动降速并释放缓存，避免 OOM。",
    "检查点按固定步数原子写入，进程被杀也不会留下损坏文件。",
]


def main():
    out_dir = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "demo")
    data_dir = os.path.join(out_dir, "dataset")
    model_dir = os.path.join(out_dir, "model")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    path = os.path.join(data_dir, "train.jsonl")
    rng = random.Random(7)
    with open(path, "w", encoding="utf-8") as fh:
        for i in range(2000):
            t = rng.choice(TEMPLATES)
            fh.write(json.dumps({
                "text": t.format(model=rng.choice(["Qwen2-0.5B", "LLaMA-3-8B", "Tiny-Llama"]),
                                 steps=rng.choice([50, 200, 1000]),
                                 device=rng.choice(["GPU", "CPU"]),
                                 lr=rng.choice(["2e-5", "5e-5", "1e-4"]))},
                ensure_ascii=False) + "\n")
    print("演示数据集: %s (2000 条)" % path)
    print("演示模型目录（空目录，平台会从零初始化）: %s" % model_dir)
    print("\n在平台页面填入：")
    print("  模型权重文件夹路径: %s" % model_dir)
    print("  数据集路径: %s" % path)


if __name__ == "__main__":
    main()
