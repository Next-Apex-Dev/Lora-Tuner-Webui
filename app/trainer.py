"""训练任务编排器：内存保护、限速降级、断点保存、随时终止。

核心策略
--------
* 内存占用 >= 阈值（默认 95%）：立即进入限速状态——降低进程优先级、下调 GPU 功耗墙、
  缩小批大小、休眠拉长步间隔，并主动释放缓存；同时把状态推送给前端。
* 内存占用 >= 临界阈值（默认 97%）：暂停训练（不再分配新内存），等待内存回落到恢复线
  以下再继续，期间用户随时可以终止。
* 任何步骤出现 OOM / MemoryError：自动释放显存与缓存、批大小减半重试，最多 4 次；
  仍然失败则以「OOM 保护」结束任务，服务不崩溃、任务不静默丢失。
"""
import gc
import json
import os
import threading
import time
import traceback

from . import config
from .datasets import detect_dataset
from .engines import create_engine, detect_model_dir
from .resources import MONITOR


def _is_oom(exc):
    text = str(exc).lower()
    return isinstance(exc, MemoryError) or "out of memory" in text or "cuda oom" in text \
        or "cannot allocate" in text


class TrainJob:
    def __init__(self, job_id, params, log_bus, on_update):
        self.id = job_id
        self.params = dict(params or {})
        self.log_bus = log_bus
        self.on_update = on_update
        self.stop_event = threading.Event()
        self._lock = threading.RLock()
        self._last_publish = 0.0
        self.engine = None
        self._orig_nice = None
        self._throttle_waited = False
        self.run_dir = os.path.join(config.RUNS_DIR, job_id)
        self.ckpt_dir = os.path.join(self.run_dir, "checkpoints")
        self.state = {
            "id": job_id,
            "status": "pending",
            "stage": "排队中",
            "model_dir": self.params.get("model_dir", ""),
            "dataset_path": self.params.get("dataset_path", ""),
            "steps": int(self.params.get("steps", config.DEFAULT_STEPS)),
            "save_every": int(self.params.get("save_every", config.DEFAULT_SAVE_EVERY)),
            "batch_size": int(self.params.get("batch_size", config.DEFAULT_BATCH_SIZE)),
            "lr": float(self.params.get("lr", config.DEFAULT_LR)),
            "device": "检测中",
            "engine": "-",
            "model_kind": "-",
            "dataset_kind": "-",
            "dataset_count": 0,
            "step": 0,
            "loss": None,
            "best_loss": None,
            "lr_now": None,
            "tokens_per_sec": 0.0,
            "step_time": 0.0,
            "eta": None,
            "memory": MONITOR.memory(),
            "throttle": {"active": False, "level": 0, "since": None, "reason": ""},
            "oom_events": 0,
            "checkpoints": [],
            "output_dir": self.run_dir,
            "error": None,
            "created_at": time.time(),
            "started_at": None,
            "ended_at": None,
        }

    # ------------------------------------------------------------------ 基础
    def log(self, message, level="info"):
        self.log_bus.log(self.id, message, level)

    def update(self, **kwargs):
        critical = any(k in ("status", "stage", "error") for k in kwargs)
        with self._lock:
            self.state.update(kwargs)
        self._publish(force=critical)

    def snapshot(self):
        with self._lock:
            return dict(self.state)

    def _publish(self, force=False):
        now = time.time()
        if not force and now - self._last_publish < 0.2:
            return
        self._last_publish = now
        try:
            self.on_update(self.snapshot())
        except Exception:
            pass

    def request_stop(self):
        if self.stop_event.is_set():
            return False
        self.stop_event.set()
        self.update(status="stopping", stage="正在终止（会保存当前检查点）")
        self.log("收到终止指令，正在安全停止并保存检查点…", "warn")
        return True

    # ------------------------------------------------------------------ 主流程
    def run(self):
        try:
            self._prepare()
            if not self.stop_event.is_set():
                self._loop()
        except Exception as exc:  # noqa: BLE001 - 任务失败不允许影响服务
            self.log("任务失败：%s" % exc, "error")
            self.log(traceback.format_exc(), "error")
            self.update(status="failed", error=str(exc), stage="已失败", ended_at=time.time())
        finally:
            self._cleanup()

    def _prepare(self):
        self.update(status="running", stage="检查输入路径", started_at=time.time())
        os.makedirs(self.ckpt_dir, exist_ok=True)

        kind, desc = detect_model_dir(self.params.get("model_dir", ""))
        self.update(model_kind="%s（%s）" % (kind, desc))
        self.log(desc)
        if kind == "missing":
            raise ValueError(desc)

        samples = []
        dataset_info = detect_dataset(self.params.get("dataset_path", ""))
        samples = dataset_info["samples"]
        self.update(dataset_kind=dataset_info["kind"],
                    dataset_count=dataset_info["meta"].get("count", len(samples)))
        self.log("数据集识别：%s，样本数 %d" % (dataset_info["kind"], len(samples)))

        self.update(stage="构建模型与优化器")
        engine = create_engine(self.params, self.params.get("model_dir", ""), samples, self.log)
        info = engine.prepare()
        self.engine = engine
        self.update(device=info.get("device", "cpu"), engine=info.get("engine", "-"))
        self.update(stage="训练中")
        self.log("训练开始：共 %d 步，每 %d 步保存一次，设备 %s"
                 % (self.state["steps"], self.state["save_every"], info.get("device", "cpu")))

    def _loop(self):
        total = max(1, int(self.state["steps"]))
        save_every = max(1, int(self.state["save_every"]))
        window = []
        for step in range(1, total + 1):
            if self.stop_event.is_set():
                break
            if not self._memory_gate():
                break
            metrics = self._safe_step(step)
            if metrics is None:
                break
            took = float(metrics.get("step_time") or 0.0)
            window.append(took)
            if len(window) > 20:
                window.pop(0)
            avg = sum(window) / max(1, len(window))
            loss = metrics.get("loss")
            state_patch = {
                "step": step,
                "loss": loss,
                "lr_now": metrics.get("lr"),
                "step_time": took,
                "tokens_per_sec": (metrics.get("tokens", 0) / took) if took > 0 else 0.0,
                "eta": (total - step) * avg,
                "memory": MONITOR.memory(),
            }
            if loss is not None:
                best = self.state.get("best_loss")
                if best is None or loss < best:
                    state_patch["best_loss"] = loss
            self.update(**state_patch)
            if step % save_every == 0:
                self._checkpoint(step)

        if self.stop_event.is_set():
            self._checkpoint(self.state["step"], final=True)
            self.update(status="stopped", stage="已终止", ended_at=time.time())
            self.log("训练已终止，已保存终止前检查点。", "warn")
        else:
            self._checkpoint(self.state["step"], final=True)
            self.update(status="completed", stage="已完成", ended_at=time.time())
            self.log("训练完成，共 %d 步。" % self.state["step"])

    # ------------------------------------------------------------------ 内存保护
    def _memory_gate(self):
        """内存门禁。返回 False 表示任务应结束。"""
        while True:
            if self.stop_event.is_set():
                return False
            mem = MONITOR.memory()
            pct = mem.get("used_pct", 0.0)
            if pct < config.MEM_THRESHOLD:
                if self.state.get("throttle", {}).get("active"):
                    self._exit_throttle()
                self.update(memory=mem)
                return True

            level = 2 if pct >= config.MEM_CRITICAL else 1
            if level == 2 and self._throttle_waited:
                # 已经等待过回落但内存仍高于临界线：降级为一级限速，慢速推进，避免死循环
                level = 1
            self._enter_throttle(level, mem)
            if level == 2:
                self._throttle_waited = True
                self.log("内存占用 %.1f%% 超过临界线 %.0f%%：已暂停训练并释放缓存，"
                         "等待回落至 %.0f%% 以下再继续（可随时点击终止）"
                         % (pct, config.MEM_CRITICAL, config.MEM_RECOVER), "warn")
                if not self._wait_recover():
                    return False
                continue
            # 一级压力：降到最低速度继续
            time.sleep(config.THROTTLE_SLEEP_L1)
            return True

    def _enter_throttle(self, level, mem):
        throttle = dict(self.state.get("throttle") or {})
        first = not throttle.get("active")
        throttle.update({"active": True, "level": level,
                         "since": throttle.get("since") or time.time(),
                         "reason": "内存占用 %.1f%% ≥ 阈值 %.0f%%" % (mem.get("used_pct", 0),
                                                            config.MEM_THRESHOLD)})
        self.update(throttle=throttle)
        if first:
            try:
                self._orig_nice = os.getpriority(os.PRIO_PROCESS, os.getpid())
            except Exception:
                self._orig_nice = None
            MONITOR.lower_priority()
            MONITOR.cap_gpu_power(config.GPU_POWER_CAP)
            self._shrink_batch()
            self.log("内存压力触发：训练已降速至最低（降低进程优先级 + 下调 GPU 功耗 + 缩小批大小）",
                     "warn")
        elif level == 2:
            self._shrink_batch()

    def _exit_throttle(self):
        throttle = dict(self.state.get("throttle") or {})
        throttle.update({"active": False, "level": 0, "since": None, "reason": ""})
        self._throttle_waited = False
        self.update(throttle=throttle)
        MONITOR.restore_gpu_power()
        if self._orig_nice is not None:
            try:
                os.setpriority(os.PRIO_PROCESS, os.getpid(), self._orig_nice)
            except Exception:
                pass
        self.log("内存压力解除，训练恢复全速。")

    def _shrink_batch(self):
        try:
            cur = int(getattr(self.engine, "batch_size", 0) or 0)
            if cur > 1:
                new_bs = max(1, cur // 2)
                self.engine.set_batch_size(new_bs)
                self.log("为避免 OOM，批大小由 %d 降为 %d" % (cur, new_bs), "warn")
        except Exception:
            pass

    def _wait_recover(self):
        while not self.stop_event.is_set():
            mem = MONITOR.memory()
            self.update(memory=mem)
            if mem.get("used_pct", 0.0) < config.MEM_RECOVER:
                self._free()
                return True
            self._free()
            self.stop_event.wait(0.5)
        return False

    def _free(self):
        try:
            if self.engine is not None:
                self.engine.free_memory()
        except Exception:
            pass
        try:
            gc.collect()
        except Exception:
            pass

    # ------------------------------------------------------------------ 单步与 OOM
    def _safe_step(self, step):
        attempts = 0
        while True:
            started = time.time()
            try:
                metrics = self.engine.step(step)
                metrics["step_time"] = time.time() - started
                return metrics
            except Exception as exc:  # noqa: BLE001
                if not _is_oom(exc):
                    raise
                attempts += 1
                self.update(oom_events=self.state.get("oom_events", 0) + 1)
                self.log("检测到内存不足（OOM）：%s" % exc, "error")
                self._free()
                cur = int(getattr(self.engine, "batch_size", 0) or 1)
                new_bs = max(1, cur // 2)
                if new_bs >= cur or attempts >= 4:
                    self.update(status="failed", stage="因内存不足终止",
                                error="OOM 保护触发：已自动缩小批大小并释放缓存仍无法继续，"
                                      "请降低批大小或训练步数后重试",
                                ended_at=time.time())
                    self.log("OOM 保护：重试 %d 次仍失败，任务已安全结束（服务继续可用）" % attempts,
                             "error")
                    return None
                try:
                    self.engine.set_batch_size(new_bs)
                except Exception:
                    pass
                self.log("已释放缓存并把批大小降到 %d，正在重试当前步骤（第 %d 次）"
                         % (new_bs, attempts), "warn")

    # ------------------------------------------------------------------ 检查点
    def _checkpoint(self, step, final=False):
        if self.engine is None or step is None or step <= 0:
            return
        try:
            os.makedirs(self.ckpt_dir, exist_ok=True)
            prefix = os.path.join(self.ckpt_dir, "step_%06d" % step)
            files = self.engine.save(prefix, step)
            if not files:
                return
            size = 0
            for name in files:
                path = os.path.join(self.ckpt_dir, name)
                if os.path.isfile(path):
                    size += os.path.getsize(path)
            entry = {"step": step, "files": files, "size": size,
                     "time": time.time(), "final": bool(final)}
            ckpts = list(self.state.get("checkpoints") or [])
            ckpts = [c for c in ckpts if c.get("step") != step]
            ckpts.append(entry)
            ckpts.sort(key=lambda c: c.get("step", 0))
            self.update(checkpoints=ckpts)
            latest = os.path.join(self.ckpt_dir, "latest.json")
            tmp = latest + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump({"step": step, "files": files, "time": time.time()}, fh)
            os.replace(tmp, latest)
            self.log("检查点已保存：%s（%d 个文件，%.2f MB）"
                     % (", ".join(files), len(files), size / 1048576.0))
        except Exception as exc:  # noqa: BLE001
            self.log("检查点保存失败（不影响训练继续）：%s" % exc, "warn")

    def _cleanup(self):
        try:
            if self.engine is not None:
                self.engine.close()
        except Exception:
            pass
        self.engine = None
        try:
            MONITOR.restore_gpu_power()
        except Exception:
            pass
        self._free()
        if self.state.get("status") in ("pending", "running", "stopping"):
            self.update(status="stopped", stage="已结束", ended_at=time.time())


class JobManager:
    """作业容器：创建、查询、终止训练任务。"""

    def __init__(self):
        self._jobs = {}
        self._lock = threading.RLock()
        self._subscribers = {}

    def active_count(self):
        with self._lock:
            return sum(1 for job in self._jobs.values()
                       if job.state.get("status") in ("pending", "running", "stopping"))

    def create(self, params):
        # 并发上限：任务共享同一进程与内存，放任并发会互相抢内存把机器拖垮
        if self.active_count() >= config.MAX_JOBS:
            raise RuntimeError("并发任务数已达上限（%d），请等待现有任务完成后再提交"
                               % config.MAX_JOBS)
        job_id = "job_%s" % time.strftime("%Y%m%d_%H%M%S")
        with self._lock:
            counter = 1
            base = job_id
            while job_id in self._jobs:
                counter += 1
                job_id = "%s_%d" % (base, counter)
        job = TrainJob(job_id, params, self._log_bus, self._publish)
        with self._lock:
            self._jobs[job_id] = job
        self._log_bus.log(job_id, "任务已创建：模型=%s 数据集=%s 步数=%s"
                          % (params.get("model_dir"), params.get("dataset_path"),
                             params.get("steps")), "info")
        thread = threading.Thread(target=job.run, name="train-%s" % job_id, daemon=True)
        thread.start()
        return job

    @property
    def _log_bus(self):
        from .logbuf import LogBus

        if not hasattr(self, "_bus"):
            self._bus = LogBus(config.LOG_BUFFER_LINES)
        return self._bus

    def _publish(self, state):
        job_id = state.get("id")
        for q in list(self._subscribers.get(job_id, ())):
            try:
                q.put_nowait(state)
            except Exception:
                pass

    def get(self, job_id):
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self):
        with self._lock:
            return [job.snapshot() for job in self._jobs.values()]

    def stop(self, job_id):
        job = self.get(job_id)
        if job is None:
            return False
        return job.request_stop()

    def subscribe(self, job_id):
        import queue

        q = queue.Queue(maxsize=1000)
        with self._lock:
            self._subscribers.setdefault(job_id, set()).add(q)
        return q

    def unsubscribe(self, job_id, q):
        with self._lock:
            subs = self._subscribers.get(job_id)
            if subs:
                subs.discard(q)
                if not subs:
                    self._subscribers.pop(job_id, None)

    def logs(self, job_id=None):
        return self._log_bus.history(job_id)
