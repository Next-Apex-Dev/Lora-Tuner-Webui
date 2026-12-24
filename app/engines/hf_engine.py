"""HuggingFace 微调引擎：真实大模型 LoRA/全参微调（需 torch + transformers）。"""
import os
import shutil

from .base import Engine


class HFEngine(Engine):
    name = "HuggingFace 微调引擎"
    device_kind = "cuda"
    supports_gpu = True

    def __init__(self, job_cfg, model_dir, samples, device, log):
        self.cfg = job_cfg
        self.model_dir = os.path.expanduser(str(model_dir or "").strip())
        self.samples = samples
        self.log = log
        self.device = device
        self.batch_size = max(1, int(job_cfg.get("batch_size", 4)))
        self.lr = float(job_cfg.get("lr", 2e-5))
        self.max_len = int(job_cfg.get("max_seq_len", 512))
        self.total_steps = int(job_cfg.get("steps", 1000))
        self.accum = max(1, int(job_cfg.get("grad_accum", 1)))
        self.num_workers = int(job_cfg.get("num_workers", 0))
        self.torch = None
        self.model = None
        self.tokenizer = None
        self.loader = None
        self.iterator = None
        self.opt = None
        self.sched = None
        self.scaler = None
        self.amp_dtype = None
        self.tokens_seen = 0
        self._step_counter = 0

    # -------------------------------------------------------------- 准备
    def prepare(self):
        import torch
        from torch.utils.data import DataLoader
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        use_cuda = self.device == "cuda" and torch.cuda.is_available()
        self.device = "cuda" if use_cuda else "cpu"

        dtype = torch.float32
        if use_cuda:
            if getattr(torch, "is_bf16_supported", lambda: False)():
                dtype = torch.bfloat16
            else:
                dtype = torch.float16
        self.amp_dtype = dtype
        self.log("模型加载中（dtype=%s, device=%s）…" % (dtype, self.device))

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir, use_fast=True)
        except Exception as exc:
            self.log("fast 分词器不可用（%s），改用慢速分词器" % exc)
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir, use_fast=False)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token or self.tokenizer.unk_token
        # transformers 5.x 用 dtype=，4.x 用 torch_dtype=，两者都兼容
        try:
            self.model = AutoModelForCausalLM.from_pretrained(self.model_dir, dtype=dtype)
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(self.model_dir, torch_dtype=dtype)
        except Exception as exc:
            raise RuntimeError("模型加载失败，请确认该目录是因果语言模型且权重完整：%s" % exc)
        self.model.to(self.device)
        self.model.train()
        try:
            self.model.gradient_checkpointing_enable()
        except Exception as exc:
            self.log("该模型不支持梯度检查点，已关闭该特性（%s）" % exc)
        if getattr(self.model, "config", None) is not None:
            self.model.config.use_cache = False

        params = [p for p in self.model.parameters() if p.requires_grad]
        self._fit_memory(params)
        # foreach=False：避免 foreach 实现额外申请约 1.5 倍参数量的临时张量，低内存机器更稳
        self.opt = torch.optim.AdamW(params, lr=self.lr, betas=(0.9, 0.999),
                                     weight_decay=0.01, foreach=False)
        warmup = max(1, int(self.total_steps * 0.05))
        try:
            from transformers import get_cosine_schedule_with_warmup

            self.sched = get_cosine_schedule_with_warmup(self.opt, warmup, self.total_steps)
        except Exception:
            self.sched = torch.optim.lr_scheduler.LambdaLR(
                self.opt, lambda s: min(1.0, (s + 1) / float(max(1, warmup))))

        dataset = _TextDataset(self.samples, self.tokenizer, self.max_len)
        self.loader = DataLoader(
            dataset, batch_size=self.batch_size, shuffle=True,
            num_workers=self.num_workers, drop_last=True,
            collate_fn=lambda batch: self._collate(batch),
        )
        self.iterator = iter(self.loader)
        if use_cuda and dtype == torch.float16:
            try:
                self.scaler = torch.amp.GradScaler("cuda")
            except (AttributeError, TypeError):
                self.scaler = torch.cuda.amp.GradScaler()
        self.log("模型就绪：%s，可训练参数 %d" % (type(self.model).__name__,
                                          sum(p.numel() for p in params)))
        return self.info()

    def _fit_memory(self, params):
        """训练前预估内存占用并自动收缩批大小：把 OOM 从「事后补救」变成「事前避免」。"""
        try:
            import psutil

            avail = psutil.virtual_memory().available
        except Exception:
            avail = None
        n_params = sum(p.numel() for p in params)
        # fp32 参数 + 梯度 + AdamW 双状态 ≈ 16 字节/参数
        fixed = n_params * 16
        hidden = int(getattr(self.model.config, "hidden_size", 768) or 768)
        layers = int(getattr(self.model.config, "num_hidden_layers", 12) or 12)

        def estimate(bs):
            act = bs * self.max_len * hidden * layers * 12
            return fixed + act

        total = estimate(self.batch_size)
        self.log("训练内存预估：参数+梯度+优化器状态 %.2f GB，激活值约 %.2f GB，合计约 %.2f GB"
                 % (fixed / 2 ** 30, (total - fixed) / 2 ** 30, total / 2 ** 30))
        if not avail:
            return
        budget = avail * 0.55
        if total <= budget:
            return
        original = self.batch_size
        while self.batch_size > 1 and estimate(self.batch_size) > budget:
            self.batch_size = max(1, self.batch_size // 2)
        self.log("当前可用内存仅 %.2f GB，已把批大小从 %d 自动缩到 %d 以避免 OOM"
                 % (avail / 2 ** 30, original, self.batch_size), "warn")
        try:
            self._rebuild_loader()
        except Exception:
            pass

    def _collate(self, batch):
        texts = [item["text"] for item in batch]
        enc = self.tokenizer(texts, truncation=True, max_length=self.max_len,
                             padding="max_length", return_tensors="pt")
        input_ids = enc["input_ids"]
        attention_mask = enc["attention_mask"]
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100
        return {
            "input_ids": input_ids.to(self.device),
            "attention_mask": attention_mask.to(self.device),
            "labels": labels.to(self.device),
        }

    # -------------------------------------------------------------- 单步
    def step(self, step_idx):
        torch = self.torch
        self.opt.zero_grad(set_to_none=True)
        total = 0.0
        micro = 0
        for _ in range(self.accum):
            try:
                batch = next(self.iterator)
            except StopIteration:
                self.iterator = iter(self.loader)
                batch = next(self.iterator)
            with torch.autocast(device_type="cuda", dtype=self.amp_dtype,
                                enabled=(self.device == "cuda")):
                out = self.model(input_ids=batch["input_ids"],
                                 attention_mask=batch["attention_mask"],
                                 labels=batch["labels"])
                loss = out.loss / self.accum
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            total += float(loss.detach().item())
            micro += 1
        if self.scaler is not None:
            self.scaler.unscale_(self.opt)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        if self.scaler is not None:
            self.scaler.step(self.opt)
            self.scaler.update()
        else:
            self.opt.step()
        if self.sched is not None:
            self.sched.step()
        tokens = int(batch["input_ids"].numel())
        self.tokens_seen += tokens
        return {"loss": total / max(1, micro), "tokens": tokens,
                "lr": float(self.opt.param_groups[0]["lr"]), "grad_norm": 0.0}

    def set_batch_size(self, n):
        self.batch_size = max(1, int(n))
        self._rebuild_loader()

    def _rebuild_loader(self):
        try:
            from torch.utils.data import DataLoader

            if self.loader is not None:
                self.loader = DataLoader(
                    self.loader.dataset, batch_size=self.batch_size, shuffle=True,
                    num_workers=self.num_workers, drop_last=True,
                    collate_fn=lambda batch: self._collate(batch),
                )
                self.iterator = iter(self.loader)
        except Exception:
            pass

    # -------------------------------------------------------------- 保存
    def save(self, path, step):
        torch = self.torch
        target = path[:-4] if path.endswith(".pt") else path
        tmp = target + ".tmp"
        if os.path.isdir(tmp):
            shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp, exist_ok=True)
        try:
            self.model.save_pretrained(tmp, safe_serialization=True)
            try:
                self.tokenizer.save_pretrained(tmp)
            except Exception:
                pass
            state = self.opt.state_dict()
            # 优化器状态用 fp16 存储：体积减半，恢复时再转回 fp32（Adam 动量对精度不敏感）
            opt_state = {}
            for k, v in state.items():
                if isinstance(v, dict):
                    opt_state[k] = {sk: (sv.half() if hasattr(sv, "half") else sv)
                                    for sk, sv in v.items()}
                elif hasattr(v, "half"):
                    opt_state[k] = v.half()
                else:
                    opt_state[k] = v
            torch.save({"step": step, "opt": opt_state,
                        "cfg": {"lr": self.lr, "batch_size": self.batch_size}},
                       os.path.join(tmp, "training_state.pt"))
            if os.path.isdir(target):
                shutil.rmtree(target, ignore_errors=True)
            os.replace(tmp, target)
        except Exception as exc:
            self.log("检查点写入失败：%s" % exc)
            shutil.rmtree(tmp, ignore_errors=True)
            return []
        return sorted(os.listdir(target))

    def free_memory(self):
        try:
            if self.device == "cuda":
                self.torch.cuda.empty_cache()
        except Exception:
            pass

    def close(self):
        """任务结束或终止时释放模型与优化器，避免长驻服务内存持续增长。"""
        self.model = None
        self.opt = None
        self.sched = None
        self.scaler = None
        self.loader = None
        self.iterator = None
        self.free_memory()
        try:
            import gc

            gc.collect()
        except Exception:
            pass

    def info(self):
        params = sum(p.numel() for p in self.model.parameters()) if self.model is not None else 0
        return {
            "engine": self.name,
            "device": self.device,
            "params": params,
            "batch_size": self.batch_size,
            "max_seq_len": self.max_len,
            "grad_accum": self.accum,
            "tokens_seen": self.tokens_seen,
        }


class _TextDataset:
    """把文本样本包装成 HF 风格的 Dataset。"""

    def __init__(self, samples, tokenizer, max_len):
        self.samples = list(samples)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return {"text": self.samples[idx]}
