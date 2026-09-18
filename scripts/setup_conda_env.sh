#!/usr/bin/env bash
# =============================================================================
# lerobot pi0.5 训练 + 推理 conda 环境创建脚本
#
# 目标机器：x86_64 + RTX 5070 Ti (Blackwell, sm_120) + CUDA driver 13.0
# 依赖锁定依据（third_party/lerobot @ v0.4.4）：
#   1. pi05 有硬校验 modeling_pi05.py:578-584 ->
#      transformers.models.siglip.check.check_whether_transformers_replace_is_installed_correctly()
#      该函数要求 transformers.__version__ 必须严格为 4.53.2 / 4.53.3，
#      只有 HF fork 分支 fix/lerobot_openpi (=4.53.3) 满足。PyPI 版 transformers 一律报错。
#   2. sm_120 (Blackwell) 需要 torch >= 2.7 且 cu128 wheel，故用 cu128 索引。
#   3. lerobot 约束 torch<2.11 / torchvision<0.26 / torchcodec<0.11。
#   4. torchcodec 需要 ffmpeg 动态库（系统无 ffmpeg），由 conda-forge 提供。
#
# 用法：
#   bash scripts/setup_conda_env.sh              # 创建/更新环境
#   ENV_NAME=my_env bash scripts/setup_conda_env.sh
#   FORCE_RECREATE=1 bash scripts/setup_conda_env.sh   # 删除重建
# =============================================================================
set -Eeuo pipefail

# ---------------------------- 可调参数 ----------------------------
ENV_NAME="${ENV_NAME:-lerobot_pi05}"
PYTHON_VERSION="${PYTHON_VERSION:-3.11}"
CONDA_ROOT="${CONDA_ROOT:-$HOME/workspace/miniconda3}"

# torch 组合：2.8.0+cu128 支持 sm_120，且落在 lerobot 允许区间内
TORCH_VERSION="${TORCH_VERSION:-2.8.0}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.23.0}"
TORCHCODEC_VERSION="${TORCHCODEC_VERSION:-0.6.0}"
CUDA_WHEEL_TAG="${CUDA_WHEEL_TAG:-cu128}"
FFMPEG_VERSION="${FFMPEG_VERSION:-7}"          # torchcodec 支持 ffmpeg 4~7，不要用 8
TRANSFORMERS_FORK="git+https://github.com/huggingface/transformers.git@fix/lerobot_openpi"
EXPECTED_TRANSFORMERS="4.53.3"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LEROBOT_DIR="$REPO_ROOT/third_party/lerobot"
MINICONDA_INSTALLER="Miniconda3-latest-Linux-x86_64.sh"
MINICONDA_URL="https://repo.anaconda.com/miniconda/$MINICONDA_INSTALLER"

log()  { printf '\033[1;32m[setup]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[warn ]\033[0m %s\n' "$*"; }
die()  { printf '\033[1;31m[error]\033[0m %s\n' "$*" >&2; exit 1; }

trap 'die "脚本在第 $LINENO 行失败（命令: $BASH_COMMAND）"' ERR

# ---------------------------- 0. 前置检查 ----------------------------
log "仓库根目录: $REPO_ROOT"

[[ "$(uname -m)" == "x86_64" ]] || warn "当前架构 $(uname -m) 非 x86_64，cu128 wheel 可能不适用"

if [[ ! -f "$LEROBOT_DIR/pyproject.toml" ]]; then
  die "未找到 $LEROBOT_DIR/pyproject.toml
请先初始化 submodule:  git submodule update --init --recursive"
fi

LEROBOT_TAG="$(git -C "$LEROBOT_DIR" describe --tags --always 2>/dev/null || echo unknown)"
log "lerobot submodule 版本: $LEROBOT_TAG"
[[ "$LEROBOT_TAG" == "v0.4.4" ]] || warn "submodule 不在 v0.4.4（当前 $LEROBOT_TAG），依赖锁定可能不再匹配"

if command -v nvidia-smi >/dev/null 2>&1; then
  log "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
else
  warn "未检测到 nvidia-smi，训练/推理需要 NVIDIA GPU"
fi

# ---------------------------- 1. miniconda3 ----------------------------
# 默认 source ~/workspace/miniconda3；不存在则装一个到 ~/workspace 下
if [[ ! -x "$CONDA_ROOT/bin/conda" ]]; then
  warn "$CONDA_ROOT 下没有 conda，开始安装 miniconda3"
  mkdir -p "$(dirname "$CONDA_ROOT")"
  TMP_INSTALLER="$(mktemp -d)/$MINICONDA_INSTALLER"
  log "下载 $MINICONDA_URL"
  if command -v curl >/dev/null 2>&1; then
    curl -fL --retry 3 -o "$TMP_INSTALLER" "$MINICONDA_URL"
  else
    wget -O "$TMP_INSTALLER" "$MINICONDA_URL"
  fi
  log "安装到 $CONDA_ROOT（batch 模式，不改动已有 shell 配置）"
  bash "$TMP_INSTALLER" -b -p "$CONDA_ROOT"
  rm -f "$TMP_INSTALLER"
  log "miniconda3 安装完成"
else
  log "复用已有 conda: $CONDA_ROOT"
fi

# shellcheck disable=SC1091
source "$CONDA_ROOT/etc/profile.d/conda.sh"
log "conda 版本: $(conda --version)"

# ---------------------------- 2. 创建 conda 环境 ----------------------------
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  if [[ "${FORCE_RECREATE:-0}" == "1" ]]; then
    warn "FORCE_RECREATE=1，删除已有环境 $ENV_NAME"
    conda env remove -n "$ENV_NAME" -y
    conda create -n "$ENV_NAME" "python=$PYTHON_VERSION" -y
  else
    log "环境 $ENV_NAME 已存在，将在其上更新（FORCE_RECREATE=1 可强制重建）"
  fi
else
  log "创建环境 $ENV_NAME (python $PYTHON_VERSION)"
  conda create -n "$ENV_NAME" "python=$PYTHON_VERSION" -y
fi

conda activate "$ENV_NAME"
log "已激活: $CONDA_PREFIX"
PY="$CONDA_PREFIX/bin/python"

# ---------------------------- 3. 系统级依赖（conda-forge）----------------------------
# ffmpeg: torchcodec 解码 lerobot dataset 视频必需，系统没装，这里由 conda 提供
log "安装 ffmpeg $FFMPEG_VERSION 等系统库 (conda-forge)"
conda install -n "$ENV_NAME" -c conda-forge -y \
  "ffmpeg=$FFMPEG_VERSION" \
  cmake \
  pkg-config

# ---------------------------- 4. torch (cu128, sm_120) ----------------------------
log "安装 torch $TORCH_VERSION+$CUDA_WHEEL_TAG / torchvision $TORCHVISION_VERSION"
"$PY" -m pip install --upgrade pip
"$PY" -m pip install \
  --index-url "https://download.pytorch.org/whl/$CUDA_WHEEL_TAG" \
  "torch==$TORCH_VERSION" \
  "torchvision==$TORCHVISION_VERSION"

log "安装 torchcodec $TORCHCODEC_VERSION"
"$PY" -m pip install "torchcodec==$TORCHCODEC_VERSION"

# ---------------------------- 5. lerobot[pi] ----------------------------
# 用 constraints 钉住 torch 三件套，防止 lerobot 的依赖解析把 cu128 版本换成 PyPI 的 cpu/cu126 版
CONSTRAINTS="$(mktemp)"
cat > "$CONSTRAINTS" <<EOF
torch==$TORCH_VERSION
torchvision==$TORCHVISION_VERSION
torchcodec==$TORCHCODEC_VERSION
EOF

# [pi] extra 会带上 fork 版 transformers (fix/lerobot_openpi) 和 scipy<1.15
log "以 editable 模式安装 lerobot[pi]（含 transformers fork，需要编译，耗时较长）"
"$PY" -m pip install -c "$CONSTRAINTS" -e "$LEROBOT_DIR[pi]"
rm -f "$CONSTRAINTS"

# ---------------------------- 6. 校验 transformers fork ----------------------------
# 若有其它包把 transformers 顶成 PyPI 版本，pi05 的硬校验会直接抛 ValueError，这里兜底修复
ACTUAL_TF="$("$PY" -c 'import transformers; print(transformers.__version__)' 2>/dev/null || echo none)"
log "当前 transformers 版本: $ACTUAL_TF (期望 $EXPECTED_TRANSFORMERS)"

TF_CHECK_OK="$("$PY" - <<'EOF' 2>/dev/null || echo fail
try:
    from transformers.models.siglip import check
    print("ok" if check.check_whether_transformers_replace_is_installed_correctly() else "fail")
except Exception:
    print("fail")
EOF
)"

if [[ "$TF_CHECK_OK" != "ok" ]]; then
  warn "transformers 未通过 pi05 的 siglip 校验，强制重装 fork 分支"
  "$PY" -m pip install --force-reinstall --no-deps "$TRANSFORMERS_FORK"
  TF_CHECK_OK="$("$PY" - <<'EOF' 2>/dev/null || echo fail
try:
    from transformers.models.siglip import check
    print("ok" if check.check_whether_transformers_replace_is_installed_correctly() else "fail")
except Exception:
    print("fail")
EOF
)"
  [[ "$TF_CHECK_OK" == "ok" ]] || die "transformers fork 安装失败，pi05 无法运行。
需要 fix/lerobot_openpi 分支（version $EXPECTED_TRANSFORMERS）。"
fi
log "transformers siglip 校验通过"

# ---------------------------- 6.5 磁盘空间提示 ----------------------------
# pi05_base 权重 13.5GB(float32)，数据集 + checkpoint 还要更多。
# HF 默认缓存在 $HOME/.cache/huggingface（可能落在容量紧张的根分区）
HF_CACHE_DIR="${HF_HOME:-$HOME/.cache/huggingface}"
HF_CACHE_FS_AVAIL="$(df -BG --output=avail "$(dirname "$HF_CACHE_DIR")" 2>/dev/null | tail -1 | tr -dc '0-9' || echo 0)"
log "HF 缓存目录: $HF_CACHE_DIR (所在分区剩余 ${HF_CACHE_FS_AVAIL}G)"
if [[ "${HF_CACHE_FS_AVAIL:-0}" -lt 60 ]]; then
  warn "剩余空间不足 60G。pi05_base 权重 13.5G + 数据集 + checkpoint 很容易撑满。"
  warn "建议把缓存迁到大分区，例如："
  warn "  export HF_HOME=$HOME/workspace/hf_cache"
  warn "  export HF_LEROBOT_HOME=\$HF_HOME/lerobot"
  warn "（HF_LEROBOT_HOME 默认取 \$HF_HOME/lerobot，见 utils/constants.py:66-67）"
fi

# ---------------------------- 7. 自检 ----------------------------
log "================= 环境自检 ================="

SELFTEST_RC=0
"$PY" - <<'EOF' || SELFTEST_RC=$?
import sys
ok = True

def line(k, v):
    print(f"  {k:<26} {v}")

print("[python]")
line("version", sys.version.split()[0])
line("executable", sys.executable)

print("[torch]")
import torch
line("torch", torch.__version__)
line("cuda available", torch.cuda.is_available())
if torch.cuda.is_available():
    line("cuda (torch built)", torch.version.cuda)
    line("device", torch.cuda.get_device_name(0))
    cap = torch.cuda.get_device_capability(0)
    line("capability", f"sm_{cap[0]}{cap[1]}")
    line("arch list", torch.cuda.get_arch_list())
    total = torch.cuda.get_device_properties(0).total_memory / 1024**3
    line("vram", f"{total:.1f} GB")
    # 实际跑一次 bf16 matmul，确认 sm_120 kernel 真的可用（不是只报 available）
    try:
        a = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
        (a @ a).sum().item()
        line("bf16 matmul", "OK")
    except Exception as e:
        line("bf16 matmul", f"FAILED: {e}")
        ok = False
    if f"sm_{cap[0]}{cap[1]}" not in "".join(torch.cuda.get_arch_list()):
        print("  !! 当前 torch 不含本卡架构 kernel，需换 cu128+ wheel")
        ok = False
else:
    print("  !! CUDA 不可用，只能 CPU 推理，无法训练")
    ok = False

print("[transformers]")
import transformers
line("transformers", transformers.__version__)
from transformers.models.siglip import check
line("pi05 siglip check", check.check_whether_transformers_replace_is_installed_correctly())

print("[torchcodec / video decode]")
try:
    import torchcodec
    line("torchcodec", torchcodec.__version__)
    from torchcodec.decoders import VideoDecoder  # noqa: F401
    line("VideoDecoder import", "OK (ffmpeg libs found)")
except Exception as e:
    line("torchcodec", f"FAILED: {e}")
    ok = False

print("[lerobot]")
import lerobot
line("lerobot", lerobot.__version__)
# pi05 policy 类 + config 能否实例化（不下权重）
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.modeling_pi05 import PI05Policy  # noqa: F401
c = PI05Config(dtype="bfloat16", train_expert_only=True, gradient_checkpointing=True)
line("PI05Config", f"dtype={c.dtype} train_expert_only={c.train_expert_only} gc={c.gradient_checkpointing}")
from lerobot.policies.factory import make_policy  # noqa: F401
line("make_policy import", "OK")
# 训练 / 推理 入口
from lerobot.scripts.lerobot_train import train  # noqa: F401
line("lerobot_train import", "OK")
from lerobot.scripts.lerobot_record import record  # noqa: F401
line("lerobot_record import", "OK (真机推理入口)")

print()
print("SELFTEST_RESULT:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
EOF

echo
log "CLI 入口:"
for c in lerobot-train lerobot-eval lerobot-record lerobot-info; do
  if command -v "$c" >/dev/null 2>&1; then
    printf '  %-16s %s\n' "$c" "$(command -v "$c")"
  else
    warn "  $c 未找到"
  fi
done

echo
if [[ $SELFTEST_RC -eq 0 ]]; then
  log "环境就绪: $ENV_NAME"
else
  warn "自检未全部通过，见上面 !! 标记项"
fi

cat <<EOF

--------------------------------------------------------------------
激活方式：
  source $CONDA_ROOT/etc/profile.d/conda.sh
  conda activate $ENV_NAME

训练（pi0.5 冻结 VLM 只训动作专家，16GB 可行配置）：
  lerobot-train \\
      --dataset.repo_id=<your_dataset> \\
      --policy.type=pi05 \\
      --policy.pretrained_path=lerobot/pi05_base \\
      --policy.train_expert_only=true \\
      --policy.gradient_checkpointing=true \\
      --policy.dtype=bfloat16 \\
      --batch_size=1 \\
      --steps=3000 \\
      --policy.device=cuda \\
      --output_dir=./outputs/pi05_expert_only \\
      --wandb.enable=false

推理（真机，走 record）：
  lerobot-record --robot.type=<your_robot> \\
      --policy.path=./outputs/pi05_expert_only/checkpoints/last/pretrained_model

注意：lerobot-eval 需要仿真环境 extra（libero 等），而 libero 依赖
transformers>=4.57，与 pi05 要求的 4.53.3 冲突（pyproject.toml conflicts 已声明），
不要在本环境安装 libero/smolvla/xvla 等 transformers-dep 系 extra。
--------------------------------------------------------------------
EOF
