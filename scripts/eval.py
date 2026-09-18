#!/usr/bin/env python
"""pi0.5 真机**带录制**的 rollout launcher：读 YAML 配置，preflight 校验，翻译成 lerobot-record 的 CLI 参数。

录制不是跑推理的必要条件。lerobot 里推理本身只依赖三件事：robot.get_observation() →
build_dataset_frame(用 features 表把观测摊成张量) → predict_action() → robot.send_action()，
归一化统计来自 checkpoint 里的 normalizer safetensors（make_pre_post_processors 传了
pretrained_path 时就走 from_pretrained，根本不碰 dataset_stats）。lerobot-eval 的
eval_main 就不建任何数据集。

本脚本之所以录，是因为它转发给 lerobot-record，而 record() 无条件调
LeRobotDataset.create()（lerobot_record.py:485）。录制在这里是**目的**而不是代价：
想复盘、想事后用 `lerobot-dataset-viz` 回放、想攒新数据，就用这个脚本。

只想跑推理、不想要任何落盘，用 scripts/infer.py——它直接在 lerobot 的机械臂层上写了个
薄循环，不经过 lerobot-record，全程不写数据集。

lerobot-record 自带键盘控制，不需要额外实现：
    → 右箭头   提前结束当前 episode（标记成功/够了）
    ← 左箭头   重录当前 episode（标记失败，覆盖重来）
    Esc        停止整个 eval 会话

用法：
    python scripts/eval.py configs/pick_cube_eval.yaml
    python scripts/eval.py configs/pick_cube_eval.yaml --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

try:
    import yaml
except ImportError:
    sys.exit("缺少 pyyaml：pip install pyyaml")

REPO_ROOT = Path(__file__).resolve().parent.parent


def c(code: str, s: str) -> str:
    return s if os.environ.get("NO_COLOR") else f"\033[{code}m{s}\033[0m"


def info(msg: str) -> None:
    print(f"{c('1;32', '[eval]')} {msg}")


def warn(msg: str) -> None:
    print(f"{c('1;33', '[warn ]')} {msg}")


def fail(msg: str) -> None:
    print(f"{c('1;31', '[error]')} {msg}", file=sys.stderr)


class PreflightError(Exception):
    """preflight 校验失败，附带可操作的修复建议。"""


def expand(p: str | os.PathLike) -> Path:
    """展开 ~ 和环境变量；相对路径按仓库根解析，避免受 cwd 影响。"""
    s = os.path.expandvars(os.path.expanduser(str(p)))
    path = Path(s)
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


# --------------------------------------------------------------------------
# preflight 校验
# --------------------------------------------------------------------------


def check_policy(policy: dict) -> str:
    """本地优先：checkpoint 目录必须包含权重和 config，本地没有才回落 hub_id。

    和 train.py 的 check_model 同一套逻辑，但语义不同：这里的"本地目录"
    是训练产出的 checkpoint（如 checkpoints/last/pretrained_model），不是
    HF hub 下载来的 pi05_base 底模。
    """
    local_dir = policy.get("local_dir")
    hub_id = policy.get("hub_id")

    if local_dir:
        path = expand(local_dir)
        if path.is_dir():
            weights = path / "model.safetensors"
            cfg_file = path / "config.json"
            if not weights.exists():
                raise PreflightError(
                    f"{path} 缺 model.safetensors，不是完整的 checkpoint 目录。\n"
                    "是不是该指向 checkpoints/<step>/pretrained_model 或 checkpoints/last/pretrained_model？"
                )
            if not cfg_file.exists():
                raise PreflightError(f"{path} 缺 config.json")
            size_gb = weights.stat().st_size / 1024**3
            info(f"策略权重（本地）: {path}  [{size_gb:.1f} GB]")
            return str(path)
        if not hub_id:
            raise PreflightError(f"策略目录不存在: {path}\n在 YAML 的 policy 下补 hub_id 作为下载回落。")
        warn(f"本地目录不存在（{path}），回落到 hub 下载: {hub_id}")
        return hub_id

    if not hub_id:
        raise PreflightError("YAML 的 policy 下必须有 local_dir 或 hub_id")
    info(f"策略权重（hub，将下载）: {hub_id}")
    return hub_id


def check_dataset_name(repo_id: str) -> None:
    """lerobot 硬性约定（control_utils.py:171-195）：
    - repo_id 必须是 'namespace/name' 形式
    - 带 policy 跑（eval 场景）时 name 必须以 'eval_' 开头
    这条校验在 record() 里跑到中途才触发，preflight 提前拦掉能省一次真机空跑。
    """
    if "/" not in repo_id:
        raise PreflightError(
            f"dataset.repo_id={repo_id!r} 缺命名空间，lerobot 要求 'namespace/name' 形式，"
            "例如 'local/eval_pick_cube'。"
        )
    name = repo_id.split("/", 1)[1]
    if not name.startswith("eval_"):
        raise PreflightError(
            f"dataset.repo_id={repo_id!r} 的 name 部分（{name!r}）没有 'eval_' 前缀。\n"
            "sanity_check_dataset_name（control_utils.py:171）规定：带 policy 跑就必须以 'eval_' 开头，"
            "否则 lerobot-record 会直接报 ValueError。改成类似 'local/eval_pick_cube'。"
        )


def check_safety_guard(robot: dict) -> None:
    """max_relative_target 限制单步动作的最大幅度（config_so_follower.py:34），
    是策略瞎输出时唯一的软件层保护。刚训完的 checkpoint 没在真机验证过，
    不设这个等于让策略直接摆动全量程，先给个强提醒，不拦断（真开着大关节的
    机器人可能确实不需要，或者已经在别处限幅）。
    """
    if robot.get("max_relative_target") is None:
        warn(
            "robot.max_relative_target 未设置。这是策略瞎输出时唯一的软件层限幅——\n"
            "      新 checkpoint 第一次上真机建议设一个较小值（比如 5~10，单位和你的电机角度单位一致），\n"
            "      确认动作合理后再放大或去掉。"
        )


def check_output_dir(root: Path | None, repo_id: str, resume: bool) -> None:
    """LeRobotDatasetMetadata.create() 用 mkdir(exist_ok=False)（lerobot_dataset.py:516），
    目录已存在且不是 --resume 会直接抛 FileExistsError，不会覆盖也不会自动续录。
    root 不传时落在 $HF_LEROBOT_HOME/<repo_id>，同样受这条约束。
    """
    if resume:
        return
    LR_HOME = expand(os.environ.get("HF_LEROBOT_HOME", "~/.cache/huggingface/lerobot"))
    path = (root / repo_id) if root else (LR_HOME / repo_id)
    if path.is_dir():
        raise PreflightError(
            f"数据集目录已存在: {path}\n"
            "lerobot-record 建这个目录时用的是 exist_ok=False，已存在会直接抛 FileExistsError。三个选择：\n"
            "  1. 接着上次没录完的：这份 launcher 加 --resume\n"
            "  2. 换个 repo_id\n"
            f"  3. 确认不要了再删：rm -rf {path}"
        )


# --------------------------------------------------------------------------
# 命令构造
# --------------------------------------------------------------------------


def build_command(cfg: dict, policy_ref: str, resume: bool) -> list[str]:
    """把 YAML 翻译成 lerobot-record 的 CLI 参数。"""
    robot = cfg.get("robot") or {}
    dataset = cfg.get("dataset") or {}
    rollout = cfg.get("rollout") or {}

    cmd = ["lerobot-record"]

    cmd.append(f"--robot.type={robot.get('type', 'so101_follower')}")
    if robot.get("port"):
        cmd.append(f"--robot.port={robot['port']}")
    if robot.get("id"):
        cmd.append(f"--robot.id={robot['id']}")
    # calibration_dir 必须显式转发。不传就退回 HF_LEROBOT_HOME/calibration/robots/...（robot.py:53），
    # 那底下可能是给别的夹具标的另一份标定——比如 9-6 那份夹爪行程只有 3 tick
    # （2045→2048，标定时夹爪夹着冰球拍没动过）。_normalize()（motors_bus.py:846-858）
    # 会把读数 clamp 进这个区间，夹爪观测/动作被量化成 0/33/100 三档，
    # 策略输出直接是垃圾，而且**不报错**。
    if robot.get("calibration_dir"):
        cmd.append(f"--robot.calibration_dir={expand(robot['calibration_dir'])}")
    if robot.get("cameras"):
        cmd.append(f"--robot.cameras={json.dumps(robot['cameras'])}")
    if robot.get("max_relative_target") is not None:
        cmd.append(f"--robot.max_relative_target={robot['max_relative_target']}")

    policy = cfg.get("policy") or {}
    cmd.append(f"--policy.path={policy_ref}")
    cmd.append(f"--policy.device={policy.get('device', 'cuda')}")

    if not dataset.get("repo_id"):
        raise PreflightError("YAML 缺 dataset.repo_id")
    cmd.append(f"--dataset.repo_id={dataset['repo_id']}")
    if dataset.get("root"):
        cmd.append(f"--dataset.root={expand(dataset['root'])}")
    if not dataset.get("single_task"):
        raise PreflightError("YAML 缺 dataset.single_task（给策略的任务指令/prompt）")
    cmd.append(f"--dataset.single_task={dataset['single_task']}")

    for key in ("fps", "episode_time_s", "reset_time_s", "num_episodes"):
        if rollout.get(key) is not None:
            cmd.append(f"--dataset.{key}={rollout[key]}")

    # 默认不推送、默认不编视频成本更低的格式变体交给用户自己在 extra_args 里调，
    # 这里只管一件事：eval 产出的 rollout 数据集默认别自动传到 hub。
    cmd.append(f"--dataset.push_to_hub={json.dumps(bool(dataset.get('push_to_hub', False)))}")

    if resume:
        cmd.append("--resume=true")

    display = cfg.get("display") or {}
    if display.get("enable"):
        cmd.append("--display_data=true")

    extra = cfg.get("extra_args") or []
    if isinstance(extra, str):
        extra = [extra]
    cmd += [str(a) for a in extra]

    return cmd


def main() -> int:
    ap = argparse.ArgumentParser(
        description="pi0.5 真机推理 launcher（YAML → lerobot-record）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("config", type=Path, help="YAML 配置路径")
    ap.add_argument("--resume", action="store_true", help="续录上次没录完的数据集")
    ap.add_argument("--dry-run", action="store_true", help="只打印命令，不执行")
    ap.add_argument("--skip-preflight", action="store_true", help="跳过所有 preflight 校验")
    args = ap.parse_args()

    if not args.config.exists():
        fail(f"配置文件不存在: {args.config}")
        return 1

    cfg = yaml.safe_load(args.config.read_text()) or {}
    info(f"配置: {args.config}")

    dataset = cfg.get("dataset") or {}
    repo_id = dataset.get("repo_id", "")
    root = expand(dataset["root"]) if dataset.get("root") else None

    try:
        policy_ref = check_policy(cfg.get("policy") or {})
        if not args.skip_preflight:
            if repo_id:
                check_dataset_name(repo_id)
            check_safety_guard(cfg.get("robot") or {})
            if repo_id:
                check_output_dir(root, repo_id, args.resume)
        else:
            warn("已跳过 preflight 校验（--skip-preflight）")
        cmd = build_command(cfg, policy_ref, args.resume)
    except PreflightError as e:
        fail(str(e))
        return 1

    print()
    info("即将执行:")
    print("  " + " \\\n      ".join(cmd))
    print()
    info("控制键：右箭头=结束当前 episode｜左箭头=重录｜Esc=停止整个会话")

    if args.dry_run:
        info("--dry-run，未执行")
        return 0

    if shutil.which("lerobot-record") is None:
        fail(
            "PATH 上找不到 lerobot-record。先激活环境：\n"
            "  source ~/workspace/miniconda3/etc/profile.d/conda.sh\n"
            "  conda activate lerobot_pi05"
        )
        return 1

    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
