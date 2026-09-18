# Pi0.5 微调：冻结 VLM、只训练动作专家

> 本文档基于 **lerobot v0.4.4**（`third_party/lerobot`，tag `v0.4.4`）源码与官方
> [pi05.mdx](third_party/lerobot/docs/source/pi05.mdx) 文档整理。
> 只针对"冻结 VLM、只训动作专家"这一条路径，说明可行性、显存约束与确切命令。

## 0. 角色划分

本仓库的思路是**数据采集与训练分离**：

| 环节 | 机器 | 作用 |
| --- | --- | --- |
| 数据采集 | Jetson Orin（aarch64, CUDA 12.6） | 仅做 find-port / calibrate / teleop / **record** |
| 训练 + 量化 + 推理 | 独立 GPU PC（**RTX 5070 Ti, 16GB**） | 微调 pi0.5 / 量化 / 部署 |

采集环境的 conda 只装 CPU torch；训练环境必须装匹配 **CUDA 12.8+** 的 GPU 版 torch。

---

## 1. Pi0.5 模型结构（v0.4.4 源码实锤）

`src/lerobot/policies/pi05/modeling_pi05.py:383-384`：

```python
self.paligemma  = PaliGemmaForConditionalGeneration(...)  # VLM（冻结）
self.gemma_expert = GemmaForCausalLM(...)                  # 动作专家（训练）
```

| 部分 | 变体（默认） | 定义处 | 规模 |
| --- | --- | --- | --- |
| VLM · 视觉塔 (SigLIP) | `gemma_2b` | `configuration_pi05.py:33` | ~0.4B 参数 |
| VLM · 语言模型 (Gemma) | `gemma_2b`（width=2048, depth=18, mlp=16384） | `get_gemma_config()` | ~2.4B 参数 |
| **动作专家** (Gemma) | `gemma_300m`（width=1024, depth=18, mlp=4096） | 同上 | **~0.3B 参数** |

- VLM 整体（`paligemma`）≈ **2.8B** 参数。
- 动作专家（`gemma_expert`）≈ **0.3B** 参数。
- 二者是两个独立模块，冻结的可以只有前者。

---

## 2. "冻结 VLM、只训动作专家" 是官方开关

`configuration_pi05.py:81-84`：

```python
freeze_vision_encoder: bool = False  # Freeze only the vision encoder
train_expert_only: bool = False      # Freeze entire VLM, train only action expert and projections
```

`modeling_pi05.py:412-420` 生效逻辑：

```python
def _set_requires_grad(self):
    if self.freeze_vision_encoder:
        self.paligemma.vision_tower.eval()
        for param in self.paligemma.vision_tower.parameters():
            param.requires_grad = False
    if self.train_expert_only:
        self.paligemma.eval()                       # 整个 VLM eval
        for param in self.paligemma.parameters():
            param.requires_grad = False             # 全部冻结，只留 gemma_expert + projections
```

结论：**`train_expert_only=true` 就是你要的路径**，也是官方文档明示的省显存微调方式
（见 `pi05.mdx` 的 Tip）：*Setting `train_expert_only=true` freezes the VLM and trains only
the action expert and projections, allowing finetuning with reduced memory usage.*

---

## 3. 显存可行性

RTX 5070 Ti 16GB 独立显存，`train_expert_only=true` 前提下：

| 项目 | 估算 |
| --- | --- |
| 冻结参数（VLM 2.8B，bf16） | ~5.6 GB（常驻） |
| 可训练参数（expert 0.3B，bf16） | ~0.6 GB |
| AdamW 优化器状态（梯度 + 一阶 + 二阶，共 3 份） | ~1.8 GB |
| 激活（含梯度检查点） | ~2–4 GB |
| **合计峰值** | **~10–12 GB** |

**16GB 够，但必须**：

- `--policy.train_expert_only=true`
- `--policy.gradient_checkpointing=true`  （关键：`modeling_pi05.py:590` 把 gradient
  checkpoint 打在 VLM 的 `vision_tower` 上，recompute 激活省显存；默认是 `False`，**必须显式开**）
- `--policy.dtype=bfloat16`（避开默认 `float32`，省一半显存）
- `--batch_size` 从 1 起步（**v0.4.4 无梯度累积**，batch 只能直接调小）

> ⚠️ 若你的显卡是 Jetson Orin 那种 **统一内存（UMA，CPU/GPU 共享 16GB）**，上面 10–12 GB
> 会与系统 + 采集进程挤同一块内存，会很紧张。本篇默认 **独立 16GB 显存** 场景。

---

## 4. 微调命令（RTX 5070 Ti / 16GB）

基于官方文档 `pi05.mdx` 的标准命令，调整为 16GB + expert-only 配置：

```bash
lerobot-train \
    --dataset.repo_id=<你的数据集路径或 hub id> \
    --policy.type=pi05 \
    --policy.pretrained_path=lerobot/pi05_base \
    --output_dir=./outputs/pi05_expert_only \
    --job_name=pi05_expert_only \
    --policy.train_expert_only=true \
    --policy.gradient_checkpointing=true \
    --policy.dtype=bfloat16 \
    --policy.compile_model=true \
    --steps=3000 \
    --batch_size=2 \
    --save_freq=500 \
    --log_freq=100 \
    --policy.device=cuda \
    --wandb.enable=false
```

> **关于 batch size**：v0.4.4 `TrainPipelineConfig` 里**没有梯度累积**参数
> （`lerobot_train.py` 的 `update_policy` 每个 batch 直接一步 optimizer，循环里无
> accumulation）。所以要控制显存，只能**直接调小 `--batch_size`**。
> 16GB + expert-only 从 `batch_size=1` 起步，先试 1，能跑再加到 2，别贪大。
> 小 batch 想稳的话把 `--policy.optimizer_lr` 相应调低（如 `2.5e-5` 已经偏小，可维持）。

### 关键参数说明

| 参数 | 说明 |
| --- | --- |
| `--policy.pretrained_path` | 微调底模，可选 `lerobot/pi05_base` 或 `lerobot/pi05_libero`。pi0 惯例都是用预训练权重 warm start |
| `--policy.train_expert_only=true` | 冻结整个 VLM，只训练动作专家 + projections |
| `--policy.gradient_checkpointing=true` | 省显存关键开关 |
| `--policy.dtype=bfloat16` | 混合精度，省显存 |
| `--policy.compile_model=true` | torch.compile 加速（可关，`max-autotune` 首次编译较慢） |
| `--steps` | 步数，按数据量调整 |
| `--batch_size` | **唯一控制显存的手段**：v0.4.4 无梯度累积，小 batch + 少量 steps 即可稳定跑 |
| `--dataset.repo_id` | 本机数据集目录路径（或已 push 的 HF id）。本地目录配合 `--dataset.root` |

### 数据集位置

若数据在本机目录，用：

```bash
--dataset.repo_id=<repo 名> \
--dataset.root=/path/to/dataset/parent \
```

`root` 默认取 `$HF_LEROBOT_HOME/<repo_id>`。采集端生成的 dataset 目录名要与这里一致。

### 归一化（normalization）

pi0.5 默认用 **quantiles** 归一化。如果数据集没转成 quantiles，官方给两条路之一：

```bash
# 路径 A：先把数据集补上 quantile 统计
python src/lerobot/datasets/v30/augment_dataset_quantile_stats.py \
    --repo-id=<your_dataset>

# 路径 B：训练时改用 MEAN_STD（不推荐，性能略差，仅作保底）
--policy.normalization_mapping='{"ACTION": "MEAN_STD", "STATE": "MEAN_STD", "VISUAL": "IDENTITY"}'
```

---

## 5. 相机输入（与采集端对齐）

pi0/pi0.5-base 原生 3 路相机 slot（openpi 惯例，来自 bimanual Aloha/DROID 分布）：

| 数据 key | 相机 | 采集端玩法 |
| --- | --- | --- |
| `observation.images.base_0_rgb` | 世界相机（臂正后方偏上，前视 45°） | 训练主视角 |
| `observation.images.left_wrist_0_rgb` | 手臂手腕相机 | 训练近景 |
| `observation.images.right_wrist_0_rgb` | （不采） | 自动缺失 → 填 -1 + mask=0，pi0 见过该模式 |

- **分辨率**：`policy.image_resolution` 默认 `224×224`；采集端建议 `640×480`，loader 会 resize。
- **不要**把静态旁视相机当 `right_wrist_0_rgb` 喂进去——pi0 预训练时该 slot 是 wrist 视角，
  静态第三人称视角是分布外输入，冻结 VLM 下会误导动作专家。
- 多余的旁视相机可作为**自定义 key** 采集（如 `observation.images.side_view`），
  训练时通过 `--policy.input_features` 剔除或保留，留作以后实验。

---

## 6. 常见坑

1. **`gradient_checkpointing` 默认 `False`**：不打在 VLM 上，激活会吃掉显存。必须显式开。
2. **`dtype` 默认 `float32`**：改成 `bfloat16` 省一半显存。
3. **aarch64 / CUDA 版本**：训练在 x86 + CUDA 12.8+ 的 5070 Ti 上跑。若在 Orin 上跑训练，
   torch 需匹配 CUDA 12.6，且部分算子可能退化为 float32 导致显存陡增。
4. **compile_model 首次编译慢**：`max-autotune` 首次训练前会长时间编译，属正常；嫌慢可先关掉。
5. **`train_expert_only` 与 `freeze_vision_encoder` 互不冲突**：前者已冻结全部 VLM，
   一般不需要再开后者。
