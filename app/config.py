"""全局配置：所有可调项集中在此，可用环境变量覆盖。"""
import os


def _env_str(name, default):
    v = os.environ.get(name)
    return v if v is not None and v != "" else default


def _env_int(name, default):
    try:
        return int(float(os.environ.get(name, default)))
    except (TypeError, ValueError):
        return default


def _env_float(name, default):
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


# ---- 服务 ----
HOST = _env_str("TRAIN_PLATFORM_HOST", "0.0.0.0")
PORT = _env_int("TRAIN_PLATFORM_PORT", 7860)
MAX_JOBS = _env_int("TRAIN_PLATFORM_MAX_JOBS", 4)
LOG_BUFFER_LINES = _env_int("TRAIN_PLATFORM_LOG_LINES", 800)

# ---- 内存保护 ----
# 触发降速的内存占用阈值（百分比），需求：>95% 立即降到最低速度
MEM_THRESHOLD = _env_float("TRAIN_PLATFORM_MEM_THRESHOLD", 95.0)
# 严重压力阈值：>= 该值时暂停新的内存分配，直到内存回落到 RECOVER 以下
MEM_CRITICAL = _env_float("TRAIN_PLATFORM_MEM_CRITICAL", 97.0)
# 内存回落到该值以下才恢复满速
MEM_RECOVER = _env_float("TRAIN_PLATFORM_MEM_RECOVER", 92.0)
# 降速级别对应的步间额外休眠（秒）
THROTTLE_SLEEP_L1 = _env_float("TRAIN_PLATFORM_THROTTLE_SLEEP_L1", 0.15)
THROTTLE_SLEEP_L2 = _env_float("TRAIN_PLATFORM_THROTTLE_SLEEP_L2", 0.6)
# 降速时 GPU 功耗墙下调到的比例（0 表示不调整）
GPU_POWER_CAP = _env_float("TRAIN_PLATFORM_GPU_POWER_CAP", 0.5)

# ---- 训练默认值 ----
DEFAULT_STEPS = 1000
DEFAULT_SAVE_EVERY = 50
DEFAULT_BATCH_SIZE = 8
DEFAULT_LR = 2e-5
DEFAULT_MAX_SEQ_LEN = 512
DEFAULT_BLOCK_SIZE = 128
DEFAULT_NUM_WORKERS = 2

# ---- 运行时产物 ----
# 默认落在平台自身目录下（可用 TRAIN_PLATFORM_RUNS_DIR 覆盖）
_DEFAULT_RUNS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs")
RUNS_DIR = _env_str("TRAIN_PLATFORM_RUNS_DIR", _DEFAULT_RUNS)
