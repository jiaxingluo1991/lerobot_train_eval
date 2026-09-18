#!/usr/bin/env bash
# 零参数训练入口：激活 lerobot_pi05 环境，跑 pick_cube 调试配置。
#
# 用法：
#   bash scripts/train.sh
#
# 换数据集/配置就改下面 CONFIG，或者直接用 scripts/train.py 传别的 yaml。
set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_ROOT="${CONDA_ROOT:-$HOME/workspace/miniconda3}"
ENV_NAME="${ENV_NAME:-lerobot_pi05}"
CONFIG="${CONFIG:-$REPO_ROOT/configs/pick_cube_debug.yaml}"

if [[ ! -f "$CONDA_ROOT/etc/profile.d/conda.sh" ]]; then
  echo "[error] 找不到 conda: $CONDA_ROOT（先跑 scripts/setup_conda_env.sh）" >&2
  exit 1
fi

# shellcheck disable=SC1091
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

exec python "$REPO_ROOT/scripts/train.py" "$CONFIG" "$@"
