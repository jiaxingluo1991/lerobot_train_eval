# lerobot_train_eval

基于 [lerobot](https://github.com/huggingface/lerobot) v0.4.4 做 **pi0.5 微调（冻结 VLM、只训动作专家）+ 真机推理**。

lerobot 以 submodule 形式钉在 tag `v0.4.4`（commit `8fff0fd`），本仓库只放环境脚本、配置与文档，不改 lerobot 源码。

微调思路与显存分析见 [train_pi05_expert_only.md](train_pi05_expert_only.md)。

机械臂标定、相机探测/取流不是本仓库的事，用 `lerobot_data_collect`
（`/home/jiaxingluo/workspace/03_pi05/lerobot_data_collect`）里现成的脚本：

| 需求 | 用哪个脚本 |
| --- | --- |
| 标定 follower/leader 臂 | `lerobot_data_collect/scripts/calibrate.sh` |
| 探测相机、确认 `index_or_path` | `lerobot_data_collect/scripts/check_cameras.py` |
| 相机配置参考格式 | `lerobot_data_collect/config/cameras.json` |

注意这是两个独立环境（不同机器/不同 conda 环境），配置**不能**跨项目直接引用，
只是格式和探测方法可以照搬。推理一节的"相机配置"有具体说明。

---

## 约定：本地优先

模型和数据集**默认全部用本地的，本地不存在才去下载**。

| 类型 | 本地根目录 |
| --- | --- |
| 模型 | `~/workspace/models/` |
| 数据集 | `~/workspace/datasets/` |

lerobot 的 `--policy.pretrained_path` 传**本地目录**时会走 `os.path.isdir()` 分支
（`third_party/lerobot/src/lerobot/policies/pretrained.py:110`）直接读盘，完全不联网；
传 hub id（如 `lerobot/pi05_base`）才会下载。所以本地优先只需要传路径，不需要额外开关。

想彻底禁止联网兜底，可加：

```bash
export HF_HUB_OFFLINE=1
```

### 当前本地资产

| 资产 | 路径 | 状态 |
| --- | --- | --- |
| `pi05_base` 底模 | `~/workspace/models/pi05_base` | ✅ 就绪（14 GB，float32 权重，已验证可离线加载） |
| `pick_cube` 调试数据集 | `~/workspace/datasets/lerobot/pick_cube` | ✅ 就绪（42 episodes/15620 帧，v3.0，已验证可加载，见下方训练一节） |

正式训练数据集采集中，就绪后放到 `~/workspace/datasets/<数据集名>`。

---

## 环境

一条命令搞定，脚本幂等，可重复跑：

```bash
bash scripts/setup_conda_env.sh
```

- conda 默认用 `~/workspace/miniconda3`，不存在则自动装一个到 `~/workspace` 下
- 环境名 `lerobot_pi05`（`ENV_NAME=xxx` 可改，`FORCE_RECREATE=1` 强制重建）
- 结尾会自检并打印 `SELFTEST_RESULT: PASS/FAIL`

激活：

```bash
source ~/workspace/miniconda3/etc/profile.d/conda.sh
conda activate lerobot_pi05
```

### 已实测通过的版本组合

RTX 5070 Ti（Blackwell, sm_120) / 15.5 GB VRAM 上的自检结果：

| 组件 | 版本 | 备注 |
| --- | --- | --- |
| Python | 3.11.16 | |
| torch | 2.8.0+cu128 | arch list 含 `sm_120`，bf16 matmul 实跑通过 |
| torchvision | 0.23.0+cu128 | |
| torchcodec | 0.6.0 | 配 conda-forge ffmpeg 7（系统无 ffmpeg） |
| **transformers** | **4.53.3（fork）** | **必须是 fork，见下** |
| lerobot | 0.4.4 | editable 安装 |

### ⚠️ transformers 必须用 HF fork 分支

`pi05` 在构造函数里有硬校验（`modeling_pi05.py:578-584`）：

```python
from transformers.models.siglip import check
if not check.check_whether_transformers_replace_is_installed_correctly():
    raise ValueError(msg)
```

该函数要求 `transformers.__version__` **严格等于 `4.53.2` 或 `4.53.3`**，
只有 `git+https://github.com/huggingface/transformers.git@fix/lerobot_openpi` 满足。
PyPI 版 transformers 一律直接抛异常。

由此带来两个约束：

1. **不要在本环境装 `libero` / `smolvla` / `xvla` / `hilserl` 等 `transformers-dep` 系 extra**，
   它们要求 `transformers>=4.57`，与 4.53.3 冲突（`pyproject.toml` 的 `[tool.uv] conflicts` 已声明）。
2. **`lerobot-eval` 对 pi05 基本不可用**：它需要仿真环境（`lerobot_eval.py:519` 调 `make_env`），
   而仿真 extra 都踩上面那条冲突。推理走真机 `lerobot-record` 或 `async_inference` 策略服务。

---

## 训练

### 最快开始：零参数脚本

```bash
bash scripts/train.sh
```

自动激活 `lerobot_pi05` 环境，跑 `configs/pick_cube_debug.yaml`。这是当前唯一验证过端到端可跑的配置（42 episodes 数据集，见上方"当前本地资产"）。

- 换配置不改脚本：`CONFIG=configs/xxx.yaml bash scripts/train.sh`
- 参数原样转发给 `scripts/train.py`：`bash scripts/train.sh --dry-run`、`bash scripts/train.sh --resume`
- conda 路径/环境名默认按 `setup_conda_env.sh` 装的那套，一般不用改（`CONDA_ROOT=`/`ENV_NAME=` 可覆盖）

### 配置写在 YAML，用 launcher 翻译成命令

`scripts/train.sh` 内部就是这两步：

```bash
python scripts/train.py configs/pi05_expert_only.yaml            # 开训
python scripts/train.py configs/pi05_expert_only.yaml --dry-run  # 只看命令，不执行
python scripts/train.py configs/pi05_expert_only.yaml --resume   # 从最近 checkpoint 续训
```

改配置就复制一份 yaml 改，不用记 flag。`--dry-run` 不需要激活环境也能用。

### 现有配置

| 文件 | 用途 |
| --- | --- |
| `configs/pick_cube_debug.yaml` | **已验证跑通**。42 episodes 数据，300 步，目的是验证训练流程，不是出可用模型 |
| `configs/pi05_expert_only.yaml` | 正式训练模板，`repo_id`/`root` 留了 `CHANGE_ME`，数据集就绪后复制一份改路径 |

`pick_cube_debug.yaml` 相比模板改的地方，供写新配置时参考：

| 项 | 值 | 为什么 |
| --- | --- | --- |
| `output.dir` | `~/workspace/outputs/...` | 大分区，不是仓库内 `./outputs`（见磁盘一节） |
| `steps` | 300（模板 3000） | 调试量，够看到 loss 趋势即可 |
| `save_freq` | 100（模板 500） | 步数少，按比例缩短，确认能存上 checkpoint |

### 为什么要这层 launcher

lerobot v0.4.4 **全新训练吃不了配置文件**。`@parser.wrap()` 没传 `config_path`，
而 `TrainPipelineConfig` 继承了 `HubMixin`（有 `from_pretrained`），
所以 `parser.py:228` 那个分支把 `--config_path` 专门留给了 resume。
配置只能落到命令行 flag，launcher 负责 YAML → CLI 的翻译。

顺带做四项 preflight，都是会让训练白跑或中途炸的坑：

| 检查 | 拦什么 |
| --- | --- |
| 显存开关完整性 | 三个开关漏一个，16 GB 下 OOM |
| 数据集 v3.0 版本 | v2.x 会抛 `BackwardCompatibilityError`（`utils.py:480`），不是 warning |
| quantile 统计 | pi05 的 STATE/ACTION 归一化默认 QUANTILES，缺了没法正确归一化 |
| `output_dir` 冲突 | lerobot 直接抛 `FileExistsError`（`train.py:119`），不覆盖也不警告 |

要绕过校验用 `--skip-preflight`。

### 三个必需开关

lerobot 这三项默认都不省显存，YAML 模板里已经开好，preflight 也会强制校验：

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `train_expert_only` | `false` | 冻结整个 VLM(2.8B)，只训动作专家(0.3B) + projections |
| `gradient_checkpointing` | `false` | 实际打在 `language_model`、`vision_tower`、`gemma_expert` **三处**（`modeling_pi05.py:586-593`） |
| `dtype` | `float32` | 省一半显存 |

v0.4.4 **没有梯度累积**（`Accelerator()` 没传 `gradient_accumulation_steps`，
全仓也没有 `accelerator.accumulate()`），控制显存只能调小 `batch_size`，从 1 起步。

学习率调度**不用手调**：`CosineDecayWithWarmupSchedulerConfig` 会自动缩放
（`schedulers.py:99-111`），`steps=3000` 时 warmup 1000→100、decay 30000→3000。

state/action 会 `pad_vector` 补到 32 维（`max_state_dim`/`max_action_dim`），
数据集维度只要 ≤32 就行，不需要和底模对齐。

### checkpoint 数量控制

`save_freq` 是 lerobot 原生参数，只控制存盘间隔（步数），不控制保留数量——
lerobot 本身**不会清理旧 checkpoint**，存了就一直留着。每个 checkpoint 完整自包含
（见上方"权重精度"一节），`steps=3000` + `save_freq=500` 会一直堆到 6 个，很快能把盘撑满。

数量上限是 launcher 自己加的字段，YAML 里配：

```yaml
train:
  save_freq: 500              # lerobot 原生：多少步存一次
  keep_last_checkpoints: 3    # launcher 自定义：只留最近 N 个，旧的边训边删
```

清理是**训练进行中**做的（每 15 秒扫一次），不是等训练结束才清，避免中途把盘撑满。
清理逻辑只处理 `checkpoints/last` 符号链接指向的那个及更早的目录：
`save_checkpoint` 是先把权重写完整个目录，写完才把 `last` 指过去
（`train_utils.py:57-62`），所以任何比 `last` 更新的目录一定还在写，永远不会被碰，
不存在删到训练中间产物的风险。`last` 指向的 checkpoint 本身也永远保留。

不写这个字段（或设 0）= 保持 lerobot 原生行为，一个都不删。

### 权重精度

lerobot **不支持 fp16**，只有 `float32` 和 `bfloat16`（`configuration_pi05.py:115` 写死了这两个，
传 `float16` 直接报 `Invalid dtype`）。

| | dtype | 大小 |
| --- | --- | --- |
| 底模 `pi05_base` | 纯 fp32（812 个张量全是 F32，读 safetensors 头部实测） | 13.47 GB |
| 我们训出的 checkpoint | bf16 为主的混合精度 | ~7 GB（预测） |

**混合精度与冻结无关**，别把两件事连起来。dtype 转换发生在冻结之前：

```python
self.to_bfloat16_for_selected_params(precision)  # modeling_pi05.py:387 先转 dtype
self._set_requires_grad()                         # :388 再冻结
```

`_set_requires_grad()` 只改 `requires_grad` 和 `.eval()`，全程不碰 dtype，
所以**被冻结的 VLM 一样是 bf16**。留 fp32 的是 `params_to_keep_float32`
那个名字列表（`:399-406`）——各层 LayerNorm/RMSNorm 加 SigLIP 的 patch/position embedding，
用 bf16 会掉精度。这些在冻结侧和可训侧都有：

| 模块 | BF16 | F32 |
| --- | --- | --- |
| 冻结（paligemma/VLM） | 563 个，5.44 GB | 40 个，~4 MB |
| 可训（gemma_expert） | 127 个，1.07 GB | 74 个，0.43 GB |
| 可训（投影层等） | 8 个 | 0 |

可训侧 fp32 占比高得多，因为 expert 只有 0.3B 参数，每层两个 norm 的相对权重就大了。

**冻结不影响存盘内容**：`save_model_as_safetensor`（`pretrained.py:73`）存全部 812 个张量，
冻结的 VLM 权重照存。所以每个 checkpoint 都是完整自包含的 ~7 GB，不是 0.3 GB 的增量。

### 关于 `--policy.path`

launcher 用的是 `--policy.path` 而不是 `--policy.pretrained_path`。两者都能加载权重，
但前者拿 checkpoint 的 `config.json` 当基准再叠 CLI 覆盖（`train.py:84-88`），
从我们自己训出的 checkpoint 二次微调时能正确继承其中的结构参数；
后者是拿库默认值当基准，结构不一致会静默错配。

代价是会把 `pi05_base/config.json` 里残留的 `device: mps` 读进来，
所以 launcher 总是显式带上 `--policy.device`。

---

## 推理（真机）

两个脚本，都是读同一份 YAML、同一套 preflight，区别只在于**要不要落盘**：

| 脚本 | 底层 | 录制 | 用途 |
| --- | --- | --- | --- |
| `scripts/infer.py` | 直接在 lerobot 的机械臂层写薄循环 | **不录**，全程不建数据集 | 只跑推理、看策略表现 |
| `scripts/eval.py` | 转发给 `lerobot-record` | 录，每个 rollout 存成一个 `LeRobotDataset` | 想复盘、想攒数据 |

```bash
# 不录制的纯推理
python scripts/infer.py configs/pick_cube_eval.yaml              # 真机跑
python scripts/infer.py configs/pick_cube_eval.yaml --dry-run    # 只看配置，不执行
python scripts/infer.py configs/pick_cube_eval.yaml --check-only # 连机器人+载模型校验，不动机器人

# 带录制
python scripts/eval.py configs/pick_cube_eval.yaml
python scripts/eval.py configs/pick_cube_eval.yaml --dry-run
python scripts/eval.py configs/pick_cube_eval.yaml --resume      # 续录上次没录完的
```

### 录制不是推理的必要条件

`lerobot-record` 之所以会录，只是因为 `record()` 无条件调了
`LeRobotDataset.create()`（`lerobot_record.py:485`），跟推理本身无关。推理真正需要的只有：

1. `robot.get_observation()` 拿当前观测
2. `build_dataset_frame(features, obs, "observation")` 按 features 表摊成张量
3. `predict_action(...)` 出动作
4. `robot.send_action(make_robot_action(action, features))` 发给机械臂

归一化统计来自 checkpoint 里的 normalizer safetensors——`make_pre_post_processors`
只要拿到 `pretrained_path` 就走 `from_pretrained` 分支（`factory.py:244-285`），
`dataset_stats` 仅在没有 checkpoint、从零初始化时才会用到。`lerobot-eval` 的
`eval_main` 也是一个数据集都不建。

`scripts/infer.py` 就是把上面四步写成一个循环。它踩过的一个坑记在这里：`make_policy`
的守卫是 `if bool(ds_meta) == bool(env_cfg): raise`（`factory.py:438`），
**两个都不给和两个都给一样会抛错**，必须恰好给一个。给真实数据集元数据是错的——
`dataset_to_policy_features` 会拿它覆盖 `cfg.input_features`，本地数据集的 state 是 6 维、
checkpoint 声明的是 32 维，覆盖完就偏了。所以 `infer.py` 传一个从 checkpoint 声明反推的
stub（`_PolicyFeatureStub`）。

### 为什么不用 `lerobot-eval`

`eval_main` → `make_env`（`envs/factory.py:102`）只处理 hub env、`libero`、`metaworld`
和通用 `gym.make(cfg.gym_id)` 兜底，**没有 `gym_manipulator` 分支**，够不到 SO101。
`rl/eval_policy.py` 虽然调 `make_robot_env`，但那条路 `assert cfg.teleop is not None`
（`gym_manipulator.py:327`），而且是为 RL 的 delta action + `RewardClassifierProcessorStep` 写的，
也没有 console entry point。

**键盘控制（仅 `scripts/eval.py`，由 `lerobot-record` 提供）：**

| 键 | 作用 |
| --- | --- |
| → 右箭头 | 提前结束当前 episode |
| ← 左箭头 | 重录当前 episode |
| Esc | 停止整个会话 |

### preflight 拦的四类坑

| 检查 | 拦什么 |
| --- | --- |
| checkpoint 完整性 | 缺 `model.safetensors`/`config.json`，跑到一半才报错 |
| `dataset.repo_id` 命名 | lerobot 硬性约定：带 policy 跑时 name 必须以 `eval_` 开头（`control_utils.py:171-195`），否则 `ValueError` |
| `robot.max_relative_target` | 缺失只警告不拦截，见下方安全一节 |
| 数据集目录冲突 | `LeRobotDatasetMetadata.create()` 用 `mkdir(exist_ok=False)`（`lerobot_dataset.py:516`），已存在直接 `FileExistsError`，不会覆盖也不会自动续录 |

`scripts/infer.py` 另外多两类校验：相机键名要和 checkpoint 声明的一致，相机分辨率要和
训练数据集的 `meta/info.json` 一致（preprocessor 只缩到 224×224，原图分布错了冻结 VLM 会退化）。

### ⚠️ 新 checkpoint 上真机的安全护栏

`robot.max_relative_target` 限制单步动作的最大幅度（`config_so_follower.py:34`），
是策略瞎输出时唯一的软件层保护。刚训完的模型没在真机验证过，不设这个等于让策略
直接摆动全量程。**第一次跑新 checkpoint 建议设一个较小值，确认动作合理后再放大或去掉。**
`configs/pick_cube_eval.yaml` 里已经给了示例值。

### 相机配置：不能跨项目直接引用

`configs/pick_cube_eval.yaml` 的 `robot.cameras` 需要手填，**不能**直接引用
`lerobot_data_collect/config/cameras.json`——那是数据采集用的另一台机器/环境，
USB 端口路径、相机型号都对不上。正确流程：

1. 先用 `lerobot_data_collect/scripts/check_cameras.py` 在**当前这台机器**上探测相机，
   拿到实际的 `index_or_path`
2. 照着 `lerobot_data_collect/config/cameras.json` 的**格式**填（字段名和 lerobot 的
   `OpenCVCameraConfig` 一致，是可以照抄的模板，只是里面的路径/型号要换成这台机器实测的）
3. camera key 要和训练数据集的 `observation.images.*` 对齐（比如 `base_0_rgb`），
   顺序或命名对不上会导致策略吃到错的视角

也可以用 `async_inference` 起策略服务（`third_party/lerobot/src/lerobot/async_inference/policy_server.py`），
把推理放在这台 GPU 机器上，机器人端跑 `robot_client.py`——这条路径本仓库还没做 launcher 封装。

---

## 数据集要求

采集端产出的数据集要满足两点才能直接喂给 v0.4.4 训练。

**1. codebase 版本必须是 v3.0**

v0.4.4 的 `CODEBASE_VERSION = "v3.0"`（`lerobot_dataset.py:83`）。加载时
`check_version_compatibility` 判断 `v_check.major < v_current.major` 就抛
`BackwardCompatibilityError`（`utils.py:480`），所以 v2.x 的数据集会**直接报错**，
不是 warning。仓库里只有 `convert_dataset_v21_to_v30.py`（v2.1 → v3.0），
没有更低版本的升级脚本，采集端最好直接输出 v3.0 布局。

**2. feature key 用 openpi 那套命名**

| key | 说明 |
| --- | --- |
| `observation.images.base_0_rgb` | 世界相机（训练主视角） |
| `observation.images.left_wrist_0_rgb` | 手腕相机 |
| `observation.images.right_wrist_0_rgb` | 缺失会自动填 -1 + mask=0 |
| `observation.state` | 状态 |
| `action` | 动作 |

相机语义要对齐，尤其 `right_wrist_0_rgb` 不要塞静态旁视相机（冻结 VLM 下是分布外输入），
详见 [train_pi05_expert_only.md](train_pi05_expert_only.md) 第 5 节。

**归一化：需要 quantile 统计**

`pi05_base` 的 `normalization_mapping` 是 `{STATE: QUANTILES, ACTION: QUANTILES, VISUAL: IDENTITY}`，
数据集就绪后补一次统计：

```bash
python third_party/lerobot/src/lerobot/datasets/v30/augment_dataset_quantile_stats.py \
    --repo-id=<your_dataset>
```

---

## 磁盘

这块要算一下，很容易撑满：

| 项目 | 大小 |
| --- | --- |
| `pi05_base` 底模 | 13.5 GB |
| 单个 checkpoint | ~7 GB（完整自包含，不是增量） |
| `steps=3000` + `save_freq=500` → 6 个 checkpoint | **~42 GB** |

checkpoint 还带 `training_state/`（优化器状态等），实际会再多一些。
控制手段：放大 `save_freq`，或训练中途手动清理旧的 checkpoint 目录。

**建议把 `output_dir` 放到大分区**，别用仓库内的 `./outputs`（如果仓库在小盘上）。
改 YAML 的 `output.dir` 即可。

HF 缓存默认在 `~/.cache/huggingface`，落在容量紧张的分区时迁走：

```bash
export HF_HOME=~/workspace/hf_cache
export HF_LEROBOT_HOME=$HF_HOME/lerobot
```

（`HF_LEROBOT_HOME` 默认取 `$HF_HOME/lerobot`，见 `utils/constants.py:66-67`）

---

## 目录结构

```
.
├── README.md
├── train_pi05_expert_only.md      # pi0.5 微调方案与显存分析
├── configs/
│   ├── pi05_expert_only.yaml      # 正式训练配置模板
│   ├── pick_cube_debug.yaml       # 调试训练配置（已验证跑通）
│   └── pick_cube_eval.yaml        # 真机推理配置模板
├── scripts/
│   ├── setup_conda_env.sh         # conda 环境创建 + 自检
│   ├── train.py                   # 训练 launcher（YAML → lerobot-train）
│   ├── train.sh                   # 零参数训练入口（激活环境 + 跑调试配置）
│   └── eval.py                    # 推理 launcher（YAML → lerobot-record）
└── third_party/
    └── lerobot/                   # submodule @ v0.4.4
```

首次 clone 本仓库：

```bash
git clone <this repo>
cd lerobot_train_eval
git submodule update --init --recursive
bash scripts/setup_conda_env.sh
```

