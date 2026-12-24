"""内置 NumPy 因果语言模型：byte 级词表，含完整前向/反向传播与 AdamW。

作用：
1. 在没有 PyTorch / transformers 的环境里，平台依然可以真正跑起训练（不报错）；
2. 作为训练循环的可复现参考实现，用于端到端自检。
"""
import json
import math
import os

import numpy as np

VOCAB_SIZE = 256

DEFAULT_CONFIG = {
    "vocab": VOCAB_SIZE,
    "d_model": 64,
    "n_head": 2,
    "n_layer": 1,
    "block": 128,
    "max_len": 512,
    "dropout": 0.0,
}


# ---------------------------------------------------------------- 基础算子
def log_softmax(z, axis=-1):
    m = np.max(z, axis=axis, keepdims=True)
    zz = z - m
    return zz - np.log(np.sum(np.exp(zz), axis=axis, keepdims=True))


def softmax(z, axis=-1):
    e = np.exp(z - np.max(z, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)


def layer_norm(x, g, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    xhat = (x - mu) / np.sqrt(var + eps)
    return xhat * g + b


def layer_norm_backward(dy, x, g, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + eps)
    xhat = (x - mu) * inv
    flat = dy.reshape(-1, x.shape[-1])
    dg = (flat * xhat.reshape(-1, x.shape[-1])).sum(0)
    db = flat.sum(0)
    dxhat = dy * g
    dmean = dxhat.mean(-1, keepdims=True)
    dvar = (dxhat * xhat).mean(-1, keepdims=True)
    dx = inv * (dxhat - dmean - xhat * dvar)
    return dx, dg, db


def gelu(x):
    return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * x ** 3)))


def gelu_backward(dy, x):
    c = 0.7978845608028654
    t = np.tanh(c * (x + 0.044715 * x ** 3))
    d = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t ** 2) * c * (1.0 + 3 * 0.044715 * x ** 2)
    return dy * d


# ---------------------------------------------------------------- 参数
def init_params(cfg, seed=1234):
    rng = np.random.default_rng(seed)
    v, d = cfg["vocab"], cfg["d_model"]
    h, max_len = cfg["n_head"], cfg["max_len"]
    if d % h != 0:
        raise ValueError("d_model 必须能被 n_head 整除")
    p = {}
    p["wte"] = (rng.normal(0, 0.02, (v, d))).astype(np.float32)
    p["wpe"] = (rng.normal(0, 0.02, (max_len, d))).astype(np.float32)
    for li in range(cfg["n_layer"]):
        p["l%d.ln1_g" % li] = np.ones(d, dtype=np.float32)
        p["l%d.ln1_b" % li] = np.zeros(d, dtype=np.float32)
        for name in ("wq", "wk", "wv", "wo"):
            p["l%d.%s" % (li, name)] = (rng.normal(0, 0.02, (d, d))).astype(np.float32)
        p["l%d.ln2_g" % li] = np.ones(d, dtype=np.float32)
        p["l%d.ln2_b" % li] = np.zeros(d, dtype=np.float32)
        p["l%d.w1" % li] = (rng.normal(0, 0.02, (d, 4 * d))).astype(np.float32)
        p["l%d.b1" % li] = np.zeros(4 * d, dtype=np.float32)
        p["l%d.w2" % li] = (rng.normal(0, 0.02, (4 * d, d))).astype(np.float32)
        p["l%d.b2" % li] = np.zeros(d, dtype=np.float32)
    p["lnf_g"] = np.ones(d, dtype=np.float32)
    p["lnf_b"] = np.zeros(d, dtype=np.float32)
    return p


# ---------------------------------------------------------------- 前向
def forward(params, cfg, tokens):
    b, t = tokens.shape
    h, d = cfg["n_head"], cfg["d_model"]
    dh = d // h
    x = params["wte"][tokens] + params["wpe"][None, :t, :]
    caches = {"layers": []}
    for li in range(cfg["n_layer"]):
        xin = x
        ln1 = layer_norm(xin, params["l%d.ln1_g" % li], params["l%d.ln1_b" % li])
        q = ln1 @ params["l%d.wq" % li]
        k = ln1 @ params["l%d.wk" % li]
        v = ln1 @ params["l%d.wv" % li]
        qh = q.reshape(b, t, h, dh).transpose(0, 2, 1, 3)
        kh = k.reshape(b, t, h, dh).transpose(0, 2, 1, 3)
        vh = v.reshape(b, t, h, dh).transpose(0, 2, 1, 3)
        scores = np.einsum("bhtd,bhsd->bhts", qh, kh) / np.sqrt(dh)
        mask = np.triu(np.ones((t, t), dtype=bool), 1)
        scores = np.where(mask[None, None, :, :], -1e9, scores)
        p_att = softmax(scores, axis=-1)
        ctx = np.einsum("bhts,bhsd->bhtd", p_att, vh)
        ctx = ctx.transpose(0, 2, 1, 3).reshape(b, t, d)
        attn_out = ctx @ params["l%d.wo" % li]
        h1 = xin + attn_out
        ln2 = layer_norm(h1, params["l%d.ln2_g" % li], params["l%d.ln2_b" % li])
        pre1 = ln2 @ params["l%d.w1" % li] + params["l%d.b1" % li]
        act = gelu(pre1)
        ff = act @ params["l%d.w2" % li] + params["l%d.b2" % li]
        x = h1 + ff
        caches["layers"].append({
            "xin": xin, "ln1": ln1, "q": q, "k": k, "v": v,
            "qh": qh, "kh": kh, "vh": vh, "p_att": p_att, "ctx": ctx,
            "h1": h1, "ln2": ln2, "pre1": pre1, "act": act,
        })
    xf = layer_norm(x, params["lnf_g"], params["lnf_b"])
    logits = xf @ params["wte"].T
    caches["x_final"] = x
    caches["xf"] = xf
    return logits, caches


# ---------------------------------------------------------------- 损失与反向
def loss_and_grad(logits, targets):
    """targets: (B,T)，-100 视为忽略。返回 (loss, dlogits)。"""
    b, t, v = logits.shape
    lsm = log_softmax(logits.reshape(-1, v), axis=-1).reshape(b, t, v)
    mask = targets != -100
    n = int(mask.sum())
    if n == 0:
        return 0.0, np.zeros_like(logits)
    rows, cols = np.where(mask)
    tgt = targets[rows, cols]
    loss = float(-lsm[rows, cols, tgt].mean())
    d = np.exp(lsm)
    d[rows, cols, tgt] -= 1.0
    d = d / float(n)
    # 被忽略的位置（label=-100）不参与损失，梯度必须为 0
    d[~mask] = 0.0
    return loss, d.astype(logits.dtype)


def backward(params, cfg, caches, tokens, dlogits):
    b, t = tokens.shape
    h, d = cfg["n_head"], cfg["d_model"]
    dh = d // h
    grads = {k: np.zeros_like(v) for k, v in params.items()}

    xf = caches["xf"]
    grads["wte"] += np.einsum("btv,btd->vd", dlogits, xf)
    dx = np.einsum("btv,vd->btd", dlogits, params["wte"])
    dxg, dgg, dgb = layer_norm_backward(dx, caches["x_final"], params["lnf_g"])
    grads["lnf_g"] += dgg
    grads["lnf_b"] += dgb
    dh_in = dxg

    for li in reversed(range(cfg["n_layer"])):
        c = caches["layers"][li]
        dff = dh_in
        grads["l%d.w2" % li] += np.einsum("btf,btd->fd", c["act"], dff)
        grads["l%d.b2" % li] += dff.reshape(-1, d).sum(0)
        dact = dff @ params["l%d.w2" % li].T
        dpre = gelu_backward(dact, c["pre1"])
        grads["l%d.w1" % li] += np.einsum("btd,btf->df", c["ln2"], dpre)
        grads["l%d.b1" % li] += dpre.reshape(-1, 4 * d).sum(0)
        dln2 = dpre @ params["l%d.w1" % li].T
        dh1_ffn, dln2g, dln2b = layer_norm_backward(dln2, c["h1"], params["l%d.ln2_g" % li])
        grads["l%d.ln2_g" % li] += dln2g
        grads["l%d.ln2_b" % li] += dln2b
        # 残差直连：x = h1 + ff，dL/dh1 还包含来自 x 的直连梯度 dh_in
        dh1 = dh1_ffn + dh_in

        dxin = dh1.copy()
        dout = dh1
        grads["l%d.wo" % li] += np.einsum("btd,bte->de", c["ctx"], dout)
        dctx = dout @ params["l%d.wo" % li].T
        dctx_h = dctx.reshape(b, t, h, dh).transpose(0, 2, 1, 3)
        dp = np.einsum("bhtd,bhsd->bhts", dctx_h, c["vh"])
        p_att = c["p_att"]
        ds = p_att * (dp - np.sum(dp * p_att, axis=-1, keepdims=True))
        scale = 1.0 / np.sqrt(dh)
        dqh = np.einsum("bhts,bhsd->bhtd", ds, c["kh"]) * scale
        dkh = np.einsum("bhts,bhtd->bhsd", ds, c["qh"]) * scale
        dvh = np.einsum("bhts,bhtd->bhsd", p_att, dctx_h)
        dq_flat = dqh.transpose(0, 2, 1, 3).reshape(b, t, d)
        dk_flat = dkh.transpose(0, 2, 1, 3).reshape(b, t, d)
        dv_flat = dvh.transpose(0, 2, 1, 3).reshape(b, t, d)
        grads["l%d.wq" % li] += np.einsum("btd,bte->de", c["ln1"], dq_flat)
        grads["l%d.wk" % li] += np.einsum("btd,bte->de", c["ln1"], dk_flat)
        grads["l%d.wv" % li] += np.einsum("btd,bte->de", c["ln1"], dv_flat)
        dln1 = dq_flat @ params["l%d.wq" % li].T
        dln1 += dk_flat @ params["l%d.wk" % li].T
        dln1 += dv_flat @ params["l%d.wv" % li].T
        dxin_l, dln1g, dln1b = layer_norm_backward(dln1, c["xin"], params["l%d.ln1_g" % li])
        grads["l%d.ln1_g" % li] += dln1g
        grads["l%d.ln1_b" % li] += dln1b
        dxin += dxin_l
        dh_in = dxin

    # dh_in 在循环结束后即为「回传到 embedding 输出」的梯度
    dx_emb = dh_in
    np.add.at(grads["wte"], tokens.reshape(-1), dx_emb.reshape(-1, d))
    grads["wpe"][:t] += dx_emb.sum(axis=0)
    return grads


# ---------------------------------------------------------------- 优化器
class AdamW:
    def __init__(self, params, lr=1e-3, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.01):
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0

    def step(self, params, grads, lr=None):
        lr = self.lr if lr is None else lr
        self.t += 1
        bc1 = 1.0 - self.beta1 ** self.t
        bc2 = 1.0 - self.beta2 ** self.t
        for k, p in params.items():
            g = grads[k]
            if self.weight_decay and k not in ("lnf_g", "lnf_b") and not k.endswith("ln1_g") \
                    and not k.endswith("ln2_g"):
                g = g + self.weight_decay * p
            self.m[k] = self.beta1 * self.m[k] + (1 - self.beta1) * g
            self.v[k] = self.beta2 * self.v[k] + (1 - self.beta2) * (g * g)
            mhat = self.m[k] / bc1
            vhat = self.v[k] / bc2
            p -= lr * mhat / (np.sqrt(vhat) + self.eps)


def clip_grads(grads, max_norm=1.0):
    total = 0.0
    for g in grads.values():
        total += float(np.sum(g * g))
    norm = math.sqrt(total)
    if norm > max_norm and norm > 0:
        scale = max_norm / norm
        for k in grads:
            grads[k] = grads[k] * scale
    return norm


# ---------------------------------------------------------------- 数据
class ByteCorpus:
    """把样本拼成字节流，按 block 切窗。"""

    def __init__(self, samples, block=128):
        text = "\n".join(s for s in samples if s)
        data = text.encode("utf-8", errors="replace")
        if len(data) < 4:
            data = data + b"\x00" * (4 - len(data))
        self.data = np.frombuffer(data, dtype=np.uint8).astype(np.int64)
        self.block = int(block)
        self.n_windows = max(1, (len(self.data) - 1) // self.block)

    def batch(self, rng, batch_size):
        starts = rng.integers(0, max(1, len(self.data) - self.block), size=batch_size)
        x = np.zeros((batch_size, self.block), dtype=np.int64)
        y = np.zeros((batch_size, self.block), dtype=np.int64)
        for i, s in enumerate(starts):
            chunk = self.data[s:s + self.block + 1]
            n = min(self.block + 1, len(chunk))
            x[i, :n - 1] = chunk[:n - 1]
            y[i, :n - 1] = chunk[1:n]
        return x, y


# ---------------------------------------------------------------- 存取
def save_params(path, params, cfg):
    tmp = path + ".tmp.npz"
    arrays = {k: np.asarray(v) for k, v in params.items()}
    arrays["__cfg__"] = np.array(json.dumps(cfg))
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def load_params(path):
    with np.load(path, allow_pickle=False) as z:
        cfg = json.loads(str(z["__cfg__"]))
        params = {k: z[k] for k in z.files if k != "__cfg__"}
    return params, cfg
