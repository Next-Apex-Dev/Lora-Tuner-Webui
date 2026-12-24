"""内置 NumPy 引擎：纯 CPU，零外部依赖，永不报错。"""
import json
import os

import numpy as np

from .. import nanolm as N
from .base import Engine


class NumpyEngine(Engine):
    name = "内置小模型引擎（NumPy / CPU）"
    device_kind = "cpu"
    supports_gpu = False

    def __init__(self, job_cfg, model_dir, samples, device, log):
        self.cfg = job_cfg
        self.model_dir = os.path.expanduser(str(model_dir or "").strip())
        self.samples = samples
        self.log = log
        self.device = "cpu"
        self.batch_size = max(1, int(job_cfg.get("batch_size", config_default_batch())))
        self.lr = float(job_cfg.get("lr", 2e-3))
        self.block = int(job_cfg.get("block_size", 128))
        self.total_steps = int(job_cfg.get("steps", 1000))
        self.params = None
        self.model_cfg = None
        self.corpus = None
        self.opt = None
        self.rng = np.random.default_rng(int(job_cfg.get("seed", 42)))
        self.tokens_seen = 0

    # ------------------------------------------------------------------ 准备
    def prepare(self):
        if not os.path.isdir(self.model_dir):
            raise ValueError("模型权重路径不存在或不是文件夹: %s" % self.model_dir)
        cfg = dict(N.DEFAULT_CONFIG)
        cfg["block"] = self.block
        cfg["max_len"] = max(cfg["max_len"], self.block + 8)
        cfg_path = os.path.join(self.model_dir, "nano_config.json")
        if os.path.isfile(cfg_path):
            try:
                with open(cfg_path, "r", encoding="utf-8") as fh:
                    user_cfg = json.load(fh)
                for key in ("d_model", "n_head", "n_layer", "block", "max_len", "vocab"):
                    if key in user_cfg:
                        cfg[key] = user_cfg[key]
            except Exception as exc:
                self.log("nano_config.json 解析失败，忽略自定义配置：%s" % exc)
        self.model_cfg = cfg

        weights = os.path.join(self.model_dir, "nano_model.npz")
        loaded = False
        if os.path.isfile(weights):
            try:
                params, mcfg = N.load_params(weights)
                self.params = {k: np.asarray(v, dtype=np.float32) for k, v in params.items()}
                self.model_cfg = mcfg
                loaded = True
                self.log("已加载内置小模型权重：%s" % weights)
            except Exception as exc:
                self.log("内置权重加载失败，改为随机初始化：%s" % exc)
        if not loaded:
            self.params = N.init_params(self.model_cfg, seed=int(self.cfg.get("seed", 42)))
            self.log("未找到可用的内置权重，已按配置随机初始化模型（d_model=%s, n_layer=%s, n_head=%s）"
                     % (self.model_cfg["d_model"], self.model_cfg["n_layer"], self.model_cfg["n_head"]))

        self.corpus = N.ByteCorpus(self.samples, block=self.model_cfg["block"])
        self.opt = N.AdamW(self.params, lr=self.lr)
        self.log("数据集已编码为字节流：%d 字节，窗口数 %d" % (len(self.corpus.data), self.corpus.n_windows))
        return self.info()

    # ------------------------------------------------------------------ 单步
    def _lr_at(self, step):
        warmup = max(1, int(self.total_steps * 0.05))
        if step <= warmup:
            return self.lr * step / warmup
        prog = (step - warmup) / max(1, self.total_steps - warmup)
        prog = min(1.0, max(0.0, prog))
        return self.lr * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * prog)))

    def step(self, step_idx):
        x, y = self.corpus.batch(self.rng, self.batch_size)
        logits, caches = N.forward(self.params, self.model_cfg, x)
        loss, dlogits = N.loss_and_grad(logits, y)
        grads = N.backward(self.params, self.model_cfg, caches, x, dlogits)
        N.clip_grads(grads, 1.0)
        lr = self._lr_at(step_idx)
        self.opt.step(self.params, grads, lr)
        tokens = int(x.size)
        self.tokens_seen += tokens
        return {"loss": float(loss), "tokens": tokens, "lr": float(lr), "grad_norm": 0.0}

    def set_batch_size(self, n):
        self.batch_size = max(1, int(n))

    # ------------------------------------------------------------------ 保存
    def save(self, path, step):
        final = path + ".npz"
        tmp = final + ".tmp.npz"
        arrays = {k: np.asarray(v) for k, v in self.params.items()}
        arrays["__cfg__"] = np.array(json.dumps(self.model_cfg))
        arrays["__step__"] = np.array([step])
        arrays["__opt_m__"] = np.asarray(self.opt.m) if hasattr(self.opt, "m") else np.array([])
        np.savez(tmp, **arrays)
        os.replace(tmp, final)
        return [os.path.basename(final)]

    def free_memory(self):
        try:
            import gc

            gc.collect()
        except Exception:
            pass

    def close(self):
        self.params = None
        self.opt = None
        self.corpus = None
        self.free_memory()

    def info(self):
        params = sum(int(v.size) for v in self.params.values()) if self.params else 0
        return {
            "engine": self.name,
            "device": "cpu",
            "params": params,
            "batch_size": self.batch_size,
            "block_size": self.model_cfg["block"] if self.model_cfg else self.block,
            "dataset_bytes": len(self.corpus.data) if self.corpus else 0,
            "windows": self.corpus.n_windows if self.corpus else 0,
            "tokens_seen": self.tokens_seen,
        }


def config_default_batch():
    from .. import config

    return config.DEFAULT_BATCH_SIZE
