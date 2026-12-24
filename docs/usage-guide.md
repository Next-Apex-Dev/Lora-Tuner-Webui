# 模型训练平台 · 部署与使用文档

覆盖 **Windows / macOS / Linux / 服务器（Linux + systemd + Nginx）** 四种场景。

> 平台只用 Python 标准库起 HTTP 服务，装好依赖后就能跑；不需要 Docker、不需要数据库、不需要 Web 框架。

---

## 0. 三分钟确认能不能跑

在任意已装 Python 3.8+ 的机器上：

```bash
cd <平台目录>
pip install -r requirements.txt      # numpy + psutil
python3 -m app.main --port 7860      # 看到「训练平台已启动」即成功
```

浏览器打开 `http://<本机IP>:7860`，右上角应出现「设备 / GPU / 内存 / PyTorch / transformers / 保护阈值」六个状态标签。

---

## 1. 环境准备

### 1.1 Python

| 系统 | 安装方式 | 验证 |
| --- | --- | --- |
| Ubuntu/Debian | `sudo apt install -y python3 python3-pip python3-venv` | `python3 -V` |
| CentOS/RHEL | `sudo yum install -y python3 python3-pip` | `python3 -V` |
| macOS | `brew install python@3.11`（自带 3.9 也可） | `python3 -V` |
| Windows | 官网安装 Python 3.11，**务必勾选 Add python.exe to PATH** | `python -V` |

### 1.2 依赖

```bash
pip install -r requirements.txt
```

| 包 | 用途 | 必需？ |
| --- | --- | --- |
| numpy | 内置小模型引擎（CPU 兜底）、数值计算 | 必需 |
| psutil | 内存/CPU/GPU 探测与降速控制 | 必需 |
| torch | GPU 训练、Torch 内置小模型引擎 | 用 GPU 必需 |
| transformers | HuggingFace 大模型微调 | 微调大模型必需 |

**装 GPU 版 PyTorch（Linux 服务器）**

```bash
# 1) 先装驱动（按你的 CUDA 版本选）
#    https://www.nvidia.com/Download/index.aspx  下载 .run 安装包
sudo sh NVIDIA-Linux-x86_64-XXX.run --silent --dkms
nvidia-smi          # 能看到显卡即驱动正常

# 2) 再装 PyTorch（把 cu121 换成你的 CUDA 版本）
pip install torch --index-url https://download.pytorch.org/whl/cu121

# 3) 装 transformers
pip install transformers
```

**CPU 版 PyTorch**：`pip install torch --index-url https://download.pytorch.org/whl/cpu`（体积小很多，~180MB）

**国内网络**：PyPI 慢时换镜像

```bash
pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/
```

### 1.3 强烈建议：虚拟环境

```bash
# Linux / macOS
python3 -m venv .venv && source .venv/bin/activate

# Windows PowerShell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
```

### 1.4 目录结构

```
train-platform/
├── app/            后端（服务端、训练编排、三个引擎）
├── static/         前端页面
├── tests/          自检脚本
├── scripts/        演示数据 / 真机模型下载脚本
├── docs/           文档与截图
├── demo/           演示数据（运行 make_demo_data.py 生成）
├── models/         放模型权重目录（平台只读）
├── data/           放数据集
├── runs/           自动生成：训练产物与检查点
└── README.md
```

---

## 2. 启动方式（四种系统）

### 2.1 Linux

```bash
cd /opt/train-platform
source .venv/bin/activate
./run.sh                      # 等价于 python3 -m app.main --host 0.0.0.0 --port 7860
```

后台常驻（推荐 screen/tmux）：

```bash
screen -S train
./run.sh
# Ctrl+A 然后 D 退出但保持运行；screen -r train 回来
```

### 2.2 macOS

```bash
cd ~/train-platform
python3 -m venv .venv && source .venv/bin/activate
./run.sh
```

> **macOS 说明**：Apple Silicon 用的是 MPS 加速，平台目前只识别 CUDA，所以 macOS 上走 CPU 引擎（速度较慢但功能完整）。
> macOS 自带 Python 需单独装依赖：系统 Python 受 SIP 保护，`pip install` 可能报 `externally-managed-environment`，
> 此时请务必用上面的 `python3 -m venv .venv` 虚拟环境。

### 2.3 Windows

```powershell
cd C:\train-platform
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
.\run.sh          # 若 PowerShell 不允许执行 .sh，用： python -m app.main --port 7860
```

Windows 注意事项：

| 问题 | 说明与解法 |
| --- | --- |
| 路径用反斜杠 | 直接填 `C:\models\Qwen2-0.5B`，界面输入框用 `\` 即可；不要加引号 |
| 执行策略禁止运行 .ps1 | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`（仅当前窗口） |
| 端口被占用 | `python -m app.main --port 8000` 换端口 |
| 防火墙拦截 | 首次访问弹窗请点「允许访问」；管理员 PowerShell 放行：`New-NetFirewallRule -DisplayName "TrainPlatform" -Direction Inbound -LocalPort 7860 -Protocol TCP -Action Allow` |
| 长路径报错 | 路径超过 260 字符时启用长路径支持：`reg add HKLM\SYSTEM\CurrentControlSet\Control\FileSystem /v LongPathsEnabled /t REG_DWORD /d 1 /f` |
| 中文乱码 | 平台输出为 UTF-8；Windows 终端若乱码，先执行 `chcp 65001` |

### 2.4 服务器（Linux + systemd + Nginx）

**（1）放代码、装依赖**

```bash
sudo useradd -m -s /bin/bash trainer
sudo -u trainer mkdir -p /opt/train-platform
sudo -u trainer git clone <你的仓库> /opt/train-platform   # 或直接上传压缩包解压
cd /opt/train-platform && sudo -u trainer python3 -m venv .venv
sudo -u trainer .venv/bin/pip install -r requirements.txt
sudo -u trainer .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu121
```

**（2）systemd 托管**

```bash
sudo tee /etc/systemd/system/train-platform.service >/dev/null <<'EOF'
[Unit]
Description=Model Training Platform
After=network.target

[Service]
User=trainer
WorkingDirectory=/opt/train-platform
Environment=TRAIN_PLATFORM_HOST=127.0.0.1
Environment=TRAIN_PLATFORM_PORT=7860
Environment=TRAIN_PLATFORM_RUNS_DIR=/data/train-platform/runs
ExecStart=/opt/train-platform/.venv/bin/python3 -m app.main
Restart=always
RestartSec=5
# 训练吃内存，别被 OOM Killer 提前杀掉：给一点交换空间兜底
MemoryMax=0

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable --now train-platform
sudo systemctl status train-platform
journalctl -u train-platform -f      # 看实时日志
```

**（3）Nginx 反向代理（推荐，带 HTTPS 与鉴权）**

```nginx
server {
    listen 443 ssl;
    server_name train.example.com;

    ssl_certificate     /etc/letsencrypt/live/train.example.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/train.example.com/privkey.pem;

    # SSE 实时推送必须关闭缓冲，否则界面收不到进度
    location / {
        proxy_pass http://127.0.0.1:7860;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "";
        proxy_buffering off;
        proxy_cache off;
        proxy_read_timeout 3600s;
        client_max_body_size 0;
    }
}
```

```bash
sudo nginx -t && sudo systemctl reload nginx
```

**（4）不想暴露公网？用 SSH 隧道（最安全）**

```bash
# 在你自己的电脑上执行
ssh -N -L 7860:127.0.0.1:7860 trainer@服务器IP
# 然后本地浏览器打开 http://127.0.0.1:7860
```

**（5）多人共用同一台服务器**

平台是**单进程多任务**模型：所有任务共享同一个 Python 进程，内存互相影响。
多人同时用时建议：

- 给每个人单独起一份实例（不同端口 + 不同 `TRAIN_PLATFORM_RUNS_DIR`）
- 或用 systemd 的 `MemoryMax=` 给实例设上限，让它被 OOM Kill 而不是拖垮整机

---

## 3. 界面怎么用

### 3.1 三个必填项

| 输入框 | 填什么 | 支持的形态 |
| --- | --- | --- |
| 模型权重文件夹路径 | 模型的**文件夹**，不是单个文件 | HF 模型目录（含 `config.json`）/ 平台内置小模型目录（含 `nano_model.npz`）/ 空目录（从零初始化） |
| 数据集路径 | 数据文件或目录 | `.jsonl` `.json` `.csv` `.txt` 或含这些文件的目录；字段自动识别 `text`/`content`/`input`/`prompt`/`question`… |
| 训练步数 (STP) | 总步数 | 正整数 |

点「开始训练」→ **立即开训**，不用二次确认。

### 3.2 可选项

| 项 | 建议 |
| --- | --- |
| 每 N 步保存一次 | 大模型建议 200~1000（每个检查点约等于一份模型大小） |
| 批大小 | GPU 上 1~8 起步，显存不够平台会自动缩批 |
| 学习率 | 全参微调 1e-5 ~ 5e-5；从零训练 1e-3 ~ 3e-3 |
| 训练设备 | 自动（有 GPU 用 GPU） |
| 训练引擎 | 自动 / HuggingFace 微调 / 内置小模型(PyTorch) / 内置小模型(NumPy) |

### 3.3 运行中看什么

- **进度条 + ETA**：预计剩余时间
- **Loss / 最佳 Loss / 学习率 / tok/s / 步耗时 / 设备+引擎**
- **内存仪表**：红竖线 = 95% 保护线。条变黄=已自动降速；变红=已暂停分配内存等回落
- **限速 / OOM 保护 / 检查点** 标签：保护机制介入情况
- **Loss 曲线**：实时绘制
- **训练日志**：降速、缩批、OOM、存检查点、失败原因都在这里

### 3.4 随时终止

点红色「终止训练」→ 立即生效，终止前自动保存当前检查点。

---

## 4. 产物与磁盘

```
runs/<job_id>/checkpoints/
├── step_000050/        # HF 引擎：完整模型目录
│   ├── config.json  model.safetensors  tokenizer.json  training_state.pt …
├── step_000050.npz     # NumPy/Torch 内置引擎：权重文件
└── latest.json
```

**磁盘提醒**：HF 检查点 ≈ 模型体积 + 优化器状态（已按 fp16 存）。
134M 模型每个检查点约 1GB，7B 模型每个约 15GB。步数多 + 模型大时请：

```bash
# 只保留最近 3 个检查点
ls -dt runs/*/checkpoints/step_* | tail -n +4 | xargs rm -rf
```

---

## 5. 内存保护

| 状态 | 触发 | 平台动作 |
| --- | --- | --- |
| 正常 | < 95% | 全速 |
| 一级压力 | ≥ 95% | 进程优先级降到最低、GPU 功耗墙下调、批大小减半、步间休眠拉长、主动释放缓存 |
| 临界 | ≥ 97% | 暂停分配新内存，释放缓存并等待回落到 92% 以下 |
| OOM 兜底 | 抛 OOM/MemoryError | 释放缓存 + 批大小减半重试（最多 4 次），仍失败则「OOM 保护」结束任务，服务不受影响 |

阈值可用环境变量改：

```bash
TRAIN_PLATFORM_MEM_THRESHOLD=90   # 降速阈值（默认 95）
TRAIN_PLATFORM_MEM_CRITICAL=93    # 临界阈值（默认 97）
TRAIN_PLATFORM_MEM_RECOVER=88     # 恢复阈值（默认 92）
```

HF 引擎还会在训练前预估内存（参数+梯度+AdamW 状态+激活值），
不够就**自动缩小批大小**并在日志里说明。

---

## 6. 安全注意事项（务必读）

**平台没有任何鉴权**：能访问该端口的人，可以提交训练任务、读取服务器上任意路径的模型/数据、并消耗你的 GPU 与磁盘。

因此：

- 服务默认监听 `127.0.0.1`（systemd 配置即如此），**只允许 SSH 隧道或 Nginx + 鉴权访问**
- 若必须监听 `0.0.0.0`（如内网共享），请至少加 Nginx Basic Auth 或 IP 白名单
- 平台没有「删除任务/清理产物」的 API，检查点只能靠 `rm` 清理 —— 多人共用时注意磁盘
- 不要把平台指向 `/etc`、`~/.ssh` 等敏感目录做「模型/数据集路径」

---

## 7. 常见故障速查

| 现象 | 原因 / 处理 |
| --- | --- |
| 页面打不开 | 服务没起或端口被占：`ss -lntp \| grep 7860`；换 `--port` |
| 界面右上角「PyTorch 未安装」 | 没装 torch，平台走 CPU 内置引擎；要 GPU 就 `pip install torch ...` |
| 提示「未检测到可用 GPU」 | 驱动未装或 `nvidia-smi` 报错；容器里还要加 `--gpus all` |
| 提示「不是 HuggingFace 格式」 | 模型目录没有 `config.json`；换内置引擎或换正确目录 |
| 训练秒退 | 看「训练日志」最后几行：多为路径不存在 / 缺 torch / OOM |
| 训练很慢 | CPU 引擎在低配机上就是慢；HF 微调看 `步耗时` 与 `tok/s` |
| 检查点占满磁盘 | 134M 模型每个检查点约 1GB，按第 4 节清理 |
| 训练到一半被杀 | 内存不够被 OOM Killer 杀；调小批大小，或加 Swap |
| SSE 断流（界面不更新） | 反代没关缓冲：Nginx 加 `proxy_buffering off; proxy_read_timeout 3600s;` |

---

## 8. 自检（部署后建议跑一遍）

```bash
python3 tests/smoke_test.py      # 端到端 22 项
python3 tests/guard_test.py      # 内存保护 10 项
python3 tests/grad_check.py      # 梯度正确性
python3 tests/ui_check.py        # 前端 8 项
python3 tests/hf_e2e_test.py     # 真机 HF 微调 15 项（需先下载模型与数据）
python3 tests/concurrency_test.py  # 并发与边界输入 11 项
```

真机复现：

```bash
bash scripts/fetch_real_model.sh   # 走 hf-mirror 下载 SmolLM2-135M(260MB) + wikitext-2
python3 tests/hf_e2e_test.py
```

---

## 9. 常用环境变量

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `TRAIN_PLATFORM_HOST` | `0.0.0.0` | 监听地址；服务器建议 `127.0.0.1` |
| `TRAIN_PLATFORM_PORT` | `7860` | 端口 |
| `TRAIN_PLATFORM_RUNS_DIR` | `<平台目录>/runs` | 产物目录（建议放大盘） |
| `TRAIN_PLATFORM_MEM_THRESHOLD` | `95` | 降速阈值 |
| `TRAIN_PLATFORM_MEM_CRITICAL` | `97` | 临界阈值 |
| `TRAIN_PLATFORM_MEM_RECOVER` | `92` | 恢复阈值 |
| `TRAIN_PLATFORM_GPU_POWER_CAP` | `0.5` | 降速时 GPU 功耗墙比例 |
| `TRAIN_PLATFORM_MAX_JOBS` | `4` | 并发任务上限（超出时返回「并发任务数已达上限」并拒绝提交） |
| `TRAIN_PLATFORM_LOG_LINES` | `800` | 日志缓冲行数 |

---

## 10. 已知限制（如实说明）

1. **没有鉴权与用户体系**：见第 6 节。
2. **单进程多任务**：任务共享一个 Python 进程，内存互相影响；默认最多 4 个任务并发
   （`TRAIN_PLATFORM_MAX_JOBS` 可调），超出时新任务会被拒绝并提示。强隔离需要拆成多进程部署。
3. **GPU 路径未经真机验证**：CUDA 训练、AMP、功耗墙降速均按标准写法实现，但本项目的验证环境没有 GPU。
4. **Apple Silicon（MPS）不支持**：macOS 走 CPU。
5. **图片数据集暂不支持**：仅文本语料；视觉模型微调需自建分支。
