"""引擎抽象、模型目录识别与设备决策。"""
import os


class Engine:
    """训练引擎统一接口。"""

    name = "base"
    device_kind = "cpu"
    supports_gpu = False

    def prepare(self):
        raise NotImplementedError

    def step(self, step_idx):
        raise NotImplementedError

    def set_batch_size(self, n):
        raise NotImplementedError

    def save(self, path, step):
        raise NotImplementedError

    def free_memory(self):
        return None

    def close(self):
        return None

    def info(self):
        return {"engine": self.name, "device": self.device_kind}


def detect_model_dir(model_dir):
    """识别模型权重目录类型。

    返回 ('hf'|'nano'|'empty'|'missing', 说明文字)
    """
    model_dir = os.path.expanduser(str(model_dir or "").strip())
    if not model_dir:
        return "missing", "未提供模型权重路径"
    if not os.path.exists(model_dir):
        return "missing", "模型权重路径不存在: %s" % model_dir
    if not os.path.isdir(model_dir):
        return "missing", "模型权重路径不是文件夹: %s" % model_dir
    names = set(os.listdir(model_dir))
    if "config.json" in names:
        return "hf", "检测到 HuggingFace 模型目录（config.json）"
    if "nano_model.npz" in names or "nano_model.pt" in names:
        return "nano", "检测到平台内置小模型权重（nano_model.*）"
    if any(n.endswith(".safetensors") or n.endswith(".bin") or n.endswith(".pt") for n in names):
        return "hf", "检测到权重文件（*.safetensors / *.bin / *.pt）"
    if not names:
        return "empty", "目录为空，将从零初始化模型"
    return "empty", "目录中未识别到标准权重，将从零初始化模型"


def resolve_device(pref):
    """按偏好解析实际设备：auto -> 有GPU用GPU，否则CPU。"""
    pref = (pref or "auto").lower()
    if pref not in ("auto", "gpu", "cpu"):
        pref = "auto"
    cuda_ok = False
    reason = ""
    try:
        import torch  # noqa: WPS433

        cuda_ok = bool(torch.cuda.is_available())
        if cuda_ok:
            reason = torch.cuda.get_device_name(0)
    except Exception as exc:
        reason = "PyTorch 未安装或不可用(%s)" % type(exc).__name__
    if pref == "cpu":
        return "cpu", "用户指定 CPU" + ("；已检测到 GPU: %s" % reason if cuda_ok else "")
    if cuda_ok:
        return "cuda", "GPU: %s" % reason
    return "cpu", "未检测到可用 GPU，已自动回退 CPU（%s）" % reason


def _has_module(name):
    try:
        __import__(name)
        return True
    except Exception:
        return False


def create_engine(job_cfg, model_dir, samples, log):
    """按优先级选择引擎：HF 微调 -> Torch 内置小模型(GPU) -> NumPy 内置小模型(CPU)。"""
    kind, desc = detect_model_dir(model_dir)
    log("模型权重目录识别：%s" % desc)
    device, device_reason = resolve_device(job_cfg.get("device", "auto"))
    log("设备决策：%s（%s）" % (device.upper(), device_reason))

    if kind == "missing":
        raise ValueError(desc)
    want = str(job_cfg.get("engine") or "auto").lower()
    torch_ok = _has_module("torch")
    hf_ok = torch_ok and _has_module("transformers")

    if want == "hf":
        if kind != "hf":
            raise RuntimeError("该模型目录不是 HuggingFace 格式，无法使用 HuggingFace 微调引擎")
        if not hf_ok:
            raise RuntimeError(
                "该模型目录为 HuggingFace 格式，但当前环境未安装 torch / transformers；"
                "请先执行 pip install torch transformers，或改用内置小模型引擎。"
            )
        from .hf_engine import HFEngine

        return HFEngine(job_cfg, model_dir, samples, device, log)

    if want == "torch":
        if not torch_ok:
            raise RuntimeError("当前环境未安装 PyTorch，无法使用 Torch 内置引擎")
        from .torch_nano import TorchNanoEngine

        return TorchNanoEngine(job_cfg, model_dir, samples, device, log)

    if want == "numpy":
        from .numpy_engine import NumpyEngine

        return NumpyEngine(job_cfg, model_dir, samples, device, log)

    # auto
    if kind == "hf" and hf_ok:
        from .hf_engine import HFEngine

        return HFEngine(job_cfg, model_dir, samples, device, log)
    if kind == "hf":
        log("模型为 HuggingFace 格式，但当前环境缺少 torch/transformers，"
            "已回退到内置小模型引擎（该权重不会被加载）")
    if torch_ok and device == "cuda":
        from .torch_nano import TorchNanoEngine

        return TorchNanoEngine(job_cfg, model_dir, samples, device, log)
    if torch_ok:
        log("当前无 GPU，CPU 上使用更轻量的 NumPy 内置引擎（速度更快、零框架开销）")
    from .numpy_engine import NumpyEngine

    return NumpyEngine(job_cfg, model_dir, samples, device, log)
