"""内置 Torch 小模型引擎：可用 GPU，依赖 autograd 自动求导，代码量小、风险低。"""
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import Engine


class NanoLM(nn.Module):
    """与内置 NumPy 引擎同构的 byte 级因果语言模型（多头注意力 + 前置 LayerNorm）。"""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        v, d, h, layers, max_len = (
            cfg["vocab"], cfg["d_model"], cfg["n_head"], cfg["n_layer"], cfg["max_len"])
        self.dh = d // h
        self.h = h
        self.wte = nn.Embedding(v, d)
        self.wpe = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList()
        for _ in range(layers):
            self.blocks.append(nn.ModuleDict({
                "ln1": nn.LayerNorm(d),
                "q": nn.Linear(d, d, bias=False),
                "k": nn.Linear(d, d, bias=False),
                "v": nn.Linear(d, d, bias=False),
                "o": nn.Linear(d, d, bias=False),
                "ln2": nn.LayerNorm(d),
                "f1": nn.Linear(d, 4 * d),
                "f2": nn.Linear(4 * d, d),
            }))
        self.lnf = nn.LayerNorm(d)
        self._init_weights()

    def _init_weights(self):
        """小方差初始化：避免 logits 过大导致初始 loss 高得离谱（应接近 ln(vocab)）。"""
        nn.init.normal_(self.wte.weight, std=0.02)
        nn.init.normal_(self.wpe.weight, std=0.02)
        for blk in self.blocks:
            for name in ("q", "k", "v", "o"):
                nn.init.normal_(blk[name].weight, std=0.02)
                if blk[name].bias is not None:
                    nn.init.zeros_(blk[name].bias)
            nn.init.normal_(blk["f1"].weight, std=0.02)
            nn.init.zeros_(blk["f1"].bias)
            nn.init.normal_(blk["f2"].weight, std=0.02)
            nn.init.zeros_(blk["f2"].bias)

    def forward(self, idx):
        b, t = idx.shape
        pos = torch.arange(t, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)[None, :, :]
        for blk in self.blocks:
            h = blk["ln1"](x)
            q = blk["q"](h).view(b, t, self.h, self.dh).transpose(1, 2)
            k = blk["k"](h).view(b, t, self.h, self.dh).transpose(1, 2)
            v = blk["v"](h).view(b, t, self.h, self.dh).transpose(1, 2)
            att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            att = att.transpose(1, 2).reshape(b, t, -1)
            x = x + blk["o"](att)
            h2 = blk["ln2"](x)
            x = x + blk["f2"](F.gelu(blk["f1"](h2)))
        return self.lnf(x) @ self.wte.weight.T


class TorchNanoEngine(Engine):
    name = "内置小模型引擎（PyTorch / GPU 可用）"
    device_kind = "cuda"
    supports_gpu = True

    def __init__(self, job_cfg, model_dir, samples, device, log):
        self.cfg = job_cfg
        self.model_dir = os.path.expanduser(str(model_dir or "").strip())
        self.samples = samples
        self.log = log
        self.device = device if device == "cuda" and torch.cuda.is_available() else "cpu"
        self.batch_size = max(1, int(job_cfg.get("batch_size", 4)))
        self.lr = float(job_cfg.get("lr", 3e-3))
        self.block = int(job_cfg.get("block_size", 128))
        self.total_steps = int(job_cfg.get("steps", 1000))
        self.accum = max(1, int(job_cfg.get("grad_accum", 1)))
        self.model = None
        self.model_cfg = None
        self.data = None
        self.opt = None
        self.sched = None
        self.tokens_seen = 0

    def prepare(self):
        if not os.path.isdir(self.model_dir):
            raise ValueError("模型权重路径不存在或不是文件夹: %s" % self.model_dir)
        cfg = {"vocab": 256, "d_model": 128, "n_head": 4, "n_layer": 2, "block": self.block,
               "max_len": max(self.block + 8, 512)}
        cfg_path = os.path.join(self.model_dir, "nano_config.json")
        if os.path.isfile(cfg_path):
            try:
                with open(cfg_path, "r", encoding="utf-8") as fh:
                    user_cfg = json.load(fh)
                for key in ("d_model", "n_head", "n_layer", "block", "max_len", "vocab"):
                    if key in user_cfg:
                        cfg[key] = user_cfg[key]
            except Exception as exc:
                self.log("nano_config.json 解析失败：%s" % exc)
        cfg["block"] = self.block
        self.model_cfg = cfg

        self.model = NanoLM(cfg)
        weights = os.path.join(self.model_dir, "nano_model.pt")
        if os.path.isfile(weights):
            try:
                blob = torch.load(weights, map_location="cpu", weights_only=False)
                self.model.load_state_dict(blob["state_dict"])
                self.log("已加载内置小模型权重：%s" % weights)
            except Exception as exc:
                self.log("内置权重加载失败，改为随机初始化：%s" % exc)
        else:
            self.log("未找到 nano_model.pt，按配置随机初始化模型")

        self.model.to(self.device)
        self.model.train()
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, betas=(0.9, 0.95),
                                      weight_decay=0.01)
        warmup = max(1, int(self.total_steps * 0.05))

        def lr_lambda(step):
            s = step + 1
            if s <= warmup:
                return float(s) / float(max(1, warmup))
            prog = (s - warmup) / float(max(1, self.total_steps - warmup))
            prog = min(1.0, max(0.0, prog))
            return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog))

        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lr_lambda)
        raw = ("\n".join(s for s in self.samples if s)).encode("utf-8", errors="replace")
        arr = np.frombuffer(raw, dtype=np.uint8).astype(np.int64)
        self.data = torch.from_numpy(arr)
        if self.data.numel() < 8:
            self.data = torch.cat([self.data, torch.zeros(8, dtype=torch.long)])
        self.log("数据集已编码：%d 字节" % self.data.numel())
        return self.info()

    def _batch(self):
        hi = max(1, self.data.numel() - self.block)
        starts = torch.randint(0, hi, (self.batch_size,))
        x = torch.zeros((self.batch_size, self.block), dtype=torch.long)
        y = torch.zeros((self.batch_size, self.block), dtype=torch.long)
        for i in range(self.batch_size):
            s = int(starts[i])
            chunk = self.data[s:s + self.block + 1]
            n = min(self.block + 1, chunk.numel())
            x[i, :n - 1] = chunk[:n - 1]
            y[i, :n - 1] = chunk[1:n]
        return x.to(self.device), y.to(self.device)

    def step(self, step_idx):
        total_loss = 0.0
        micro = 0
        self.opt.zero_grad(set_to_none=True)
        for _ in range(self.accum):
            x, y = self._batch()
            logits = self.model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1),
                                   ignore_index=-100)
            (loss / self.accum).backward()
            total_loss += float(loss.detach().item())
            micro += 1
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.opt.step()
        self.sched.step()
        tokens = self.batch_size * self.block * self.accum
        self.tokens_seen += tokens
        return {"loss": total_loss / max(1, micro), "tokens": tokens,
                "lr": float(self.opt.param_groups[0]["lr"]), "grad_norm": 0.0}

    def set_batch_size(self, n):
        self.batch_size = max(1, int(n))

    def save(self, path, step):
        final = path + ".pt"
        tmp = final + ".tmp"
        torch.save({"state_dict": self.model.state_dict(), "cfg": self.model_cfg,
                    "step": step}, tmp)
        os.replace(tmp, final)
        return [os.path.basename(final)]

    def free_memory(self):
        try:
            if self.device == "cuda":
                torch.cuda.empty_cache()
        except Exception:
            pass

    def close(self):
        self.model = None
        self.opt = None
        self.sched = None
        self.data = None
        self.free_memory()
        try:
            import gc

            gc.collect()
        except Exception:
            pass

    def info(self):
        params = sum(p.numel() for p in self.model.parameters()) if self.model else 0
        return {
            "engine": self.name,
            "device": self.device,
            "params": params,
            "batch_size": self.batch_size,
            "block_size": self.block,
            "grad_accum": self.accum,
            "dataset_bytes": int(self.data.numel()) if self.data is not None else 0,
            "tokens_seen": self.tokens_seen,
        }
