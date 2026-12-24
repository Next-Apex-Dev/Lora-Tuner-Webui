# 模型训练平台

一个开箱即用的模型微调 / 训练控制台：**填入模型权重文件夹路径、训练步数、数据集路径 → 立刻开始训练**。

> 📘 **部署与使用文档（Windows / macOS / Linux / 服务器）**：[`docs/usage-guide.md`](docs/usage-guide.md)（文件名为 ASCII，规避跨平台解压乱码；内容为中文）
> 包含各系统安装启动步骤、systemd + Nginx 部署、内存保护调参、安全注意事项与故障速查表。

- 默认走 GPU；检测不到 GPU 自动切 CPU（无需用户干预，也不报错）
- 内存占用超过阈值（默认 95%）自动降到最低速度，并主动阻止继续冲高、杜绝 OOM
- 随时一键终止，终止前自动落盘检查点
- 可设置「每 N 步保存一次」检查点，原子写入，不会写出损坏文件
- 全链路异常都被捕获并转成可读提示，**服务永不因任务失败而崩溃**

---

## 1. 快速开始

```bash
# 1) 安装依赖（GPU / HF 微调需额外安装 torch、transformers）
pip install -r requirements.txt
pip install torch transformers      # 需要 GPU 或微调大模型时再装

# 2) 启动
./run.sh                # 默认 0.0.0.0:7860
# 或
python3 -m app.main --host 0.0.0.0 --port 7860
```

浏览器打开 <http://localhost:7860> 即可。

---

## 2. 使用流程（三步开训）

| 步骤 | 操作 | 说明 |
| --- | --- | --- |
| ① | 填 **模型权重文件夹路径** | HuggingFace 模型目录（带 `config.json`）、平台内置小模型权重目录（`nano_model.*`），或任意目录（留空/空目录则从零初始化） |
| ② | 填 **训练步数 (STP)** | 训练总步数 |
| ③ | 填 **数据集路径** | `.jsonl` / `.json` / `.csv` / `.txt` 或包含这些文件的目录，字段自动识别（`text`/`content`/`input`/`prompt`…） |
| ④ | 点 **开始训练** | 立即开训，无需确认 |

可选参数：每 N 步保存一次、批大小、学习率、训练设备（自动/GPU/CPU）、训练引擎。

---

## 3. 训练引擎选择

| 引擎 | 触发条件 | 设备 | 说明 |
| --- | --- | --- | --- |
| `HuggingFace 微调` | 模型目录是 HF 格式且已装 torch+transformers | GPU 优先，失败回落 CPU | 真实大模型全参微调，带 AMP、梯度累积、梯度检查点 |
| `内置小模型 (PyTorch)` | 已装 torch | GPU 优先 | 平台自带的 byte 级小 Transformer，autograd 求导，可跑 GPU |
| `内置小模型 (NumPy)` | 兜底 | CPU | 纯 NumPy 手写前向/反向 + AdamW，**任何环境都能跑通，零第三方依赖** |

引擎优先级：HF → Torch 内置 → NumPy 内置。用户也可在界面上手动指定。

---

## 4. 内存保护机制（核心）

以 **cgroup 限额 / 宿主机内存** 为分母计算占用率（容器场景不会漏判）：

| 状态 | 触发条件 | 平台动作 |
| --- | --- | --- |
| 正常 | 占用 < 95% | 全速训练 |
| 一级压力 | 占用 ≥ 95% | **立即降速到最低**：进程优先级降到最低、GPU 功耗墙下调、批大小减半、步间休眠拉长、主动释放缓存（`gc` + `empty_cache`） |
| 临界 | 占用 ≥ 97% | **暂停分配新内存**，释放缓存并等待回落至 92% 以下再继续；期间随时可终止 |
| OOM 兜底 | 步骤抛 OOM / MemoryError | 自动释放缓存 + 批大小减半重试（最多 4 次）；仍失败则以「OOM 保护」结束任务，**服务继续可用** |

> 阈值可用环境变量覆盖：`TRAIN_PLATFORM_MEM_THRESHOLD`（默认 95）、`TRAIN_PLATFORM_MEM_CRITICAL`（默认 97）、`TRAIN_PLATFORM_MEM_RECOVER`（默认 92）。

---

## 5. 检查点与产物

运行目录：`runs/<job_id>/`

```
runs/job_20251224_120000/
├── checkpoints/
│   ├── step_000050.npz      # 每 N 步一个（原子写入：临时文件 + rename）
│   ├── step_000100.npz
│   ├── step_000150.npz      # 最后一轮也会保存
│   └── latest.json          # 指向最新检查点
└── ...（HF 引擎为 save_pretrained 目录，含模型权重 + 分词器 + training_state.pt）
```

界面「检查点」区可直接点击下载。

---

## 6. HTTP API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/system` | 设备/GPU/内存/PyTorch 状态 |
| POST | `/api/inspect` | 快速检测模型目录与数据集（不启动训练） |
| POST | `/api/jobs` | 创建训练任务，立即开始 |
| GET | `/api/jobs` | 任务列表 |
| GET | `/api/jobs/<id>` | 任务状态（含指标、检查点） |
| GET | `/api/jobs/<id>/events` | SSE 实时推送（进度 / loss / 内存 / 限速状态） |
| GET | `/api/jobs/<id>/logs` | 日志 |
| GET | `/api/jobs/<id>/checkpoints` | 检查点列表 |
| GET | `/api/jobs/<id>/download/<file>` | 下载检查点 |
| POST | `/api/jobs/<id>/stop` | 终止训练（立即生效，安全收尾并保存检查点） |

---

## 7. 目录结构

```
app/
├── main.py          # 入口（--host/--port）
├── server.py        # 标准库 HTTP + SSE 服务
├── trainer.py       # 训练编排：内存保护 / 限速 / 断点 / 终止
├── jobs -> trainer.py 中的 JobManager
├── engines/
│   ├── base.py      # 引擎接口、设备决策、模型目录识别
│   ├── hf_engine.py # HuggingFace 微调
│   ├── torch_nano.py# 内置 PyTorch 小模型（GPU）
│   └── numpy_engine.py # 内置 NumPy 小模型（CPU）
├── nanolm.py        # 内置模型前向/反向/AdamW（梯度已用有限差分逐参数校验）
├── datasets.py     # 数据集自动识别
├── resources.py    # 内存/CPU/GPU 探测与降速控制
├── logbuf.py       # 日志总线
└── config.py       # 全部可调项
static/             # 前端控制台
tests/              # 自检脚本
```

---

## 8. 自检

```bash
python3 tests/smoke_test.py      # 端到端：建任务 → 训练 → 检查点 → 终止 → 错误路径 → 服务存活
python3 tests/guard_test.py      # 内存保护专项：超阈值降速 / 临界暂停 / OOM 兜底
python3 tests/grad_check.py      # 内置 NumPy 引擎逐参数梯度校验（有限差分）
python3 tests/ui_check.py        # 前端无头浏览器验收
python3 tests/hf_e2e_test.py     # 真机：真实小模型 + 真实数据集的 HF 微调全链路
python3 tests/concurrency_test.py  # 并发、并发上限与边界输入 11 项
```

当前状态：**smoke 22/22 · guard 10/10 · ui 8/8 · concurrency 11/11 · 真机 HF 15/15 · 梯度相对误差 ≤2e-5**，全部通过。

---

## 9. 真机验证记录

用真实下载的小模型与小数据集跑通的全链路（可复现）：

```bash
bash scripts/fetch_real_model.sh     # 走 hf-mirror 下载 SmolLM2-135M-Instruct(260MB) + wikitext-2
python3 tests/hf_e2e_test.py         # 15 项校验
```

| 项 | 结果 |
| --- | --- |
| 模型 | SmolLM2-135M-Instruct（LlamaForCausalLM，134,515,008 参数） |
| 数据 | wikitext-2-raw-v1 训练集 → 2000 条 JSONL |
| 设备 | 无 GPU 环境自动回落 CPU，transformers 5.27.1 |
| Loss | 初始 9.77 → 训练后 **3.41 / 3.97**（不同轮次），持续下降 |
| 检查点 | 每 N 步落盘为**完整模型目录**（config.json + model.safetensors + tokenizer + training_state.pt），可直接被 `transformers` 加载回来做推理 |
| 终止 | 训练中一键终止，终止前检查点保留，服务不崩 |
| 用例 | **15 / 15 通过** |

---

## 10. 内存与磁盘（低配机器必读）

真实跑 134M 全参微调时暴露并已修复的问题，平台现在的做法：

1. **训练前预估内存**：加载完模型即按「参数 + 梯度 + AdamW 双状态 + 激活值」估算（fp32 约 16 字节/参数），
   与系统可用内存比对；超了就**自动把批大小减半**并写进日志，避免训练跑一半 OOM。
   实测日志：`当前可用内存仅 3.82 GB，已把批大小从 2 自动缩到 1 以避免 OOM`
2. **任务结束即释放**：任务完成/终止/失败后立刻释放模型、优化器与数据管线（`close()`），
   长驻服务不会因为跑过任务而持续涨内存。
3. **优化器状态 fp16 存储**：HF 检查点里的 `training_state.pt` 比模型本身还大，现在按 fp16 存，体积减半。
4. **AdamW 关闭 foreach、DataLoader 默认 0 worker**：省掉 foreach 的临时张量与 fork 出的内存副本。
5. **检查点体积提醒**：134M 模型每个 HF 检查点约 1.0GB（模型 538MB + 优化器状态 ~540MB），
   步数多、模型大时请注意磁盘，必要时手工删除旧检查点。

---

## 11. 常见问题

**Q：填了模型路径但提示「不是 HuggingFace 格式」？**
A：HF 引擎需要模型目录里有 `config.json`。若只是想要平台内置小模型，把引擎切到「内置小模型」，或在该目录放一个 `nano_model.npz` / `nano_model.pt`。

**Q：训练很慢？**
A：先看界面「限速」标记。若显示「已降速至最低」，说明内存占用已超阈值，平台正在保命；降低批大小或等内存回落即可恢复全速。

**Q：任务失败了怎么办？**
A：任务失败不会影响服务，界面「日志」区会给出具体原因（如路径不存在、OOM 保护、缺少 torch/transformers），按提示调整后重新开训即可。
