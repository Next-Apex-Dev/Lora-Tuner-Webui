"""内置 NumPy 引擎的梯度正确性校验：逐参数方向导数 vs 解析梯度。"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import nanolm as N


def check(cfg, seed=7):
    params = {k: v.astype(np.float64) for k, v in N.init_params(cfg, seed=seed).items()}
    rng = np.random.default_rng(0)
    tokens = rng.integers(0, cfg["vocab"], size=(2, cfg["block"]))
    targets = rng.integers(0, cfg["vocab"], size=(2, cfg["block"]))
    targets[0, 0] = -100

    def L(p):
        lg, _ = N.forward(p, cfg, tokens)
        l, _ = N.loss_and_grad(lg, targets)
        return l

    lg, ca = N.forward(params, cfg, tokens)
    loss, dl = N.loss_and_grad(lg, targets)
    G = N.backward(params, cfg, ca, tokens, dl)
    eps = 1e-6
    worst = 0.0
    info = ""
    for name, val in params.items():
        R = {k: np.zeros_like(v) for k, v in params.items()}
        R[name] = rng.normal(size=val.shape)
        P = {k: params[k] + eps * R[k] for k in params}
        M = {k: params[k] - eps * R[k] for k in params}
        num = (L(P) - L(M)) / (2 * eps)
        ana = float((G[name] * R[name]).sum())
        rel = abs(num - ana) / max(abs(num) + abs(ana), 1e-9)
        if rel > worst:
            worst = rel
            info = "%s num=%+.3e ana=%+.3e" % (name, num, ana)
    return worst, info


for name, cfg in [
    ("tiny-1layer", {"vocab": 256, "d_model": 4, "n_head": 1, "n_layer": 1, "block": 3, "max_len": 8}),
    ("small-2head", {"vocab": 256, "d_model": 8, "n_head": 2, "n_layer": 1, "block": 5, "max_len": 16}),
    ("2layer", {"vocab": 256, "d_model": 8, "n_head": 2, "n_layer": 2, "block": 4, "max_len": 16}),
    ("3layer-4head", {"vocab": 256, "d_model": 16, "n_head": 4, "n_layer": 3, "block": 6, "max_len": 24}),
    ("0layer", {"vocab": 256, "d_model": 8, "n_head": 2, "n_layer": 0, "block": 5, "max_len": 16}),
]:
    w, info = check(cfg)
    print("%-12s worst rel err = %.3e   [%s]" % (name, w, info))
