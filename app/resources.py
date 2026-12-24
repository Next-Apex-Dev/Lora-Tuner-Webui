"""系统资源探测：内存 / CPU / GPU，以及内存压力下的降速控制。"""
import os
import shutil
import subprocess
import threading
import time

try:
    import psutil
except Exception:  # pragma: no cover
    psutil = None


def _read_file(path):
    try:
        with open(path, "r") as fh:
            return fh.read().strip()
    except Exception:
        return None


def _cgroup_memory():
    """返回 (当前用量字节, 上限字节或 None)。识别 cgroup v1/v2 与容器限额。"""
    cur = _read_file("/sys/fs/cgroup/memory.current")
    lim = _read_file("/sys/fs/cgroup/memory.max")
    if cur is not None:
        try:
            cur_b = int(cur)
        except ValueError:
            cur_b = None
        try:
            lim_b = None if (lim is None or lim == "max") else int(lim)
        except ValueError:
            lim_b = None
        if cur_b is not None:
            return cur_b, lim_b
    cur = _read_file("/sys/fs/cgroup/memory/memory.usage_in_bytes")
    lim = _read_file("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    if cur is not None and lim is not None:
        try:
            cur_b = int(cur)
            lim_b = int(lim)
            if lim_b > (1 << 60):
                lim_b = None
            return cur_b, lim_b
        except ValueError:
            pass
    return None, None


class ResourceMonitor:
    """周期性地采集内存/CPU/GPU 使用情况，并提供降速控制。"""

    def __init__(self, gpu_cache_seconds=1.5):
        self._gpu_cache = None
        self._gpu_cache_ts = 0.0
        self._gpu_cache_seconds = gpu_cache_seconds
        self._proc = psutil.Process(os.getpid()) if psutil else None
        self._gpu_power_capped = False
        self._orig_power_limits = {}
        self._lock = threading.Lock()

    # ---------------- 内存 ----------------
    def memory(self):
        cg_cur, cg_lim = _cgroup_memory()
        if psutil is not None:
            vm = psutil.virtual_memory()
            total = vm.total
            available = vm.available
            system_pct = vm.percent
        else:
            info = {}
            raw = _read_file("/proc/meminfo") or ""
            for line in raw.splitlines():
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        info[parts[0].rstrip(":")] = int(parts[1]) * 1024
                    except ValueError:
                        pass
            total = info.get("MemTotal", 0)
            available = info.get("MemAvailable", 0)
            used = total - available
            system_pct = (used / total * 100.0) if total else 0.0
        limit = cg_lim or total
        used_bytes = cg_cur if cg_cur is not None else (total - available)
        # 以容器限额为分母，避免宿主机内存充足但容器已爆掉时被漏判
        used_pct = (used_bytes / limit * 100.0) if limit else system_pct
        if cg_lim is not None:
            avail_bytes = max(0, limit - used_bytes)
        else:
            avail_bytes = available
        proc_rss = 0
        try:
            if self._proc is not None:
                proc_rss = self._proc.memory_info().rss
            else:
                statm = _read_file("/proc/self/statm") or "0 0"
                proc_rss = int(statm.split()[1]) * os.sysconf("SC_PAGE_SIZE")
        except Exception:
            proc_rss = 0
        return {
            "used_pct": round(used_pct, 2),
            "system_pct": round(system_pct, 2),
            "total_gb": round(limit / float(1024 ** 3), 3),
            "used_gb": round(used_bytes / float(1024 ** 3), 3),
            "avail_gb": round(avail_bytes / float(1024 ** 3), 3),
            "proc_rss_gb": round(proc_rss / float(1024 ** 3), 3),
            "limit_source": "cgroup" if cg_lim is not None else "system",
        }

    # ---------------- CPU ----------------
    def cpu_percent(self, interval=None):
        if psutil is not None:
            try:
                return float(psutil.cpu_percent(interval=interval))
            except Exception:
                return 0.0
        return 0.0

    # ---------------- GPU ----------------
    def _query_gpu(self):
        exe = shutil.which("nvidia-smi")
        if not exe:
            return []
        cmd = [
            exe,
            "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,power.limit,power.draw",
            "--format=csv,noheader,nounits",
        ]
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=4)
        except Exception:
            return []
        if out.returncode != 0:
            return []
        gpus = []
        for line in (out.stdout or "").strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 6:
                continue

            def _num(v, default=0.0):
                try:
                    return float(v)
                except (TypeError, ValueError):
                    return default

            gpus.append({
                "index": parts[0],
                "name": parts[1],
                "util": _num(parts[2]),
                "mem_used_mb": _num(parts[3]),
                "mem_total_mb": _num(parts[4]),
                "power_limit_w": _num(parts[5]),
                "power_draw_w": _num(parts[6]) if len(parts) > 6 else 0.0,
            })
        return gpus

    def gpu(self, force=False):
        now = time.time()
        with self._lock:
            if (not force and self._gpu_cache is not None
                    and now - self._gpu_cache_ts < self._gpu_cache_seconds):
                return self._gpu_cache
        gpus = self._query_gpu()
        with self._lock:
            self._gpu_cache = gpus
            self._gpu_cache_ts = time.time()
        return gpus

    def gpu_available(self):
        """GPU 是否真正可用：需要 torch.cuda 可用或 nvidia-smi 能看到卡。"""
        try:
            import torch  # noqa: WPS433

            if torch.cuda.is_available() and torch.cuda.device_count() > 0:
                return True
        except Exception:
            pass
        return len(self.gpu()) > 0

    # ---------------- 降速控制 ----------------
    def lower_priority(self):
        """把本进程优先级降到最低（best-effort，失败不报错）。"""
        try:
            os.setpriority(os.PRIO_PROCESS, os.getpid(), 19)
        except Exception:
            pass

    def cap_gpu_power(self, ratio):
        """下调 GPU 功耗墙以降低速度与显存压力（best-effort）。"""
        if ratio <= 0:
            return
        exe = shutil.which("nvidia-smi")
        if not exe:
            return
        with self._lock:
            if self._gpu_power_capped:
                return
            for g in self.gpu():
                try:
                    cur = float(g.get("power_limit_w") or 0)
                    if cur <= 0:
                        continue
                    new_limit = max(50.0, cur * ratio)
                    self._orig_power_limits[g["index"]] = cur
                    subprocess.run(
                        [exe, "-i", str(g["index"]), "-pl", str(int(new_limit))],
                        capture_output=True, text=True, timeout=4,
                    )
                except Exception:
                    continue
            self._gpu_power_capped = True

    def restore_gpu_power(self):
        exe = shutil.which("nvidia-smi")
        if not exe:
            return
        with self._lock:
            limits = dict(self._orig_power_limits)
            self._orig_power_limits = {}
            self._gpu_power_capped = False
        for idx, val in limits.items():
            try:
                subprocess.run([exe, "-i", str(idx), "-pl", str(int(val))],
                               capture_output=True, text=True, timeout=4)
            except Exception:
                continue

    def snapshot(self):
        mem = self.memory()
        gpus = self.gpu()
        return {
            "memory": mem,
            "cpu_percent": self.cpu_percent(interval=0.05),
            "gpus": gpus,
            "gpu_available": len(gpus) > 0,
            "ts": time.time(),
        }


MONITOR = ResourceMonitor()
