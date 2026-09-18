#!/usr/bin/env python
"""pi0.5 训练 launcher：读 YAML 配置，preflight 校验，翻译成 lerobot-train 的 CLI 参数。

为什么需要这一层：lerobot v0.4.4 的 `@parser.wrap()` 没有传 config_path，而
TrainPipelineConfig 继承了 HubMixin（有 from_pretrained），所以 parser.py:228 把
`--config_path` 专门留给了 resume。全新一次训练只能靠命令行 flag 堆，配置无处可放。

用法：
    python scripts/train.py configs/pi05_expert_only.yaml
    python scripts/train.py configs/pi05_expert_only.yaml --dry-run
    python scripts/train.py configs/pi05_expert_only.yaml --resume
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

try:
    import yaml
except ImportError:
    sys.exit("缺少 pyyaml：pip install pyyaml")

REPO_ROOT = Path(__file__).resolve().parent.parent

# v0.4.4 要求的数据集版本（lerobot_dataset.py:83）
REQUIRED_DATASET_MAJOR = 3
# augment_dataset_quantile_stats.py:63 的判据
QUANTILE_KEYS = ("q01", "q10", "q50", "q90", "q99")
# 16GB 下的必需开关，lerobot 默认全是关的
REQUIRED_MEMORY_FLAGS = {
    "train_expert_only": True,
    "gradient_checkpointing": True,
    "dtype": "bfloat16",
}


def c(code: str, s: str) -> str:
    return s if os.environ.get("NO_COLOR") else f"\033[{code}m{s}\033[0m"


def info(msg: str) -> None:
    print(f"{c('1;32', '[train]')} {msg}")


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


def check_memory_flags(policy: dict) -> None:
    """三个省显存开关缺一个，16GB 就不够。lerobot 默认全是关的，必须显式开。"""
    missing = []
    for key, want in REQUIRED_MEMORY_FLAGS.items():
        got = policy.get(key)
        if got != want:
            missing.append(f"policy.{key}: 期望 {want}，实际 {got!r}")
    if missing:
        raise PreflightError(
            "省显存开关不完整，16GB 显存下大概率 OOM：\n  "
            + "\n  ".join(missing)
            + "\n\nlerobot 这三项默认是 float32/false/false，都不省显存，必须在 YAML 里显式打开。"
            "\n确定要这样跑（比如你换了大显存卡），用 --skip-preflight 跳过。"
        )


def check_model(model: dict) -> str:
    """本地优先：local_dir 存在就用它，否则回落 hub_id。"""
    local_dir = model.get("local_dir")
    hub_id = model.get("hub_id")

    if local_dir:
        path = expand(local_dir)
        if path.is_dir():
            weights = path / "model.safetensors"
            cfg = path / "config.json"
            if not weights.exists():
                raise PreflightError(f"{path} 缺 model.safetensors，不是完整的 checkpoint 目录")
            if not cfg.exists():
                raise PreflightError(f"{path} 缺 config.json，--policy.path 需要它来解析策略配置")
            size_gb = weights.stat().st_size / 1024**3
            info(f"模型（本地）: {path}  [{size_gb:.1f} GB]")
            return str(path)
        if not hub_id:
            raise PreflightError(
                f"本地模型目录不存在: {path}\n"
                "要么把权重放到该路径，要么在 YAML 的 model 下补一个 hub_id 作为下载回落。"
            )
        warn(f"本地目录不存在（{path}），回落到 hub 下载: {hub_id}")
        return hub_id

    if not hub_id:
        raise PreflightError("YAML 的 model 下必须有 local_dir 或 hub_id")
    info(f"模型（hub，将下载）: {hub_id}")
    return hub_id


def check_dataset(dataset: dict) -> None:
    """校验数据集版本和 quantile 统计。root 不存在时只警告，方便数据还没采完就先 dry-run。"""
    root = dataset.get("root")
    if not root:
        warn("YAML 未设 dataset.root，lerobot 会按 $HF_LEROBOT_HOME/<repo_id> 找")
        return

    path = expand(root)
    if not path.is_dir():
        warn(f"数据集目录还不存在: {path}（数据采集中的话正常，跳过版本与 quantile 校验）")
        return

    info(f"数据集: {path}")

    # 1. codebase 版本：v0.4.4 要求 v3.0，major 不符会抛 BackwardCompatibilityError
    info_json = path / "meta" / "info.json"
    if not info_json.exists():
        raise PreflightError(
            f"缺 {info_json}\n不是 lerobot 数据集布局（应有 meta/info.json）。"
        )

    meta = json.loads(info_json.read_text())
    version = str(meta.get("codebase_version", "")).lstrip("v")
    try:
        major = int(version.split(".")[0])
    except (ValueError, IndexError):
        raise PreflightError(f"无法解析 codebase_version: {meta.get('codebase_version')!r}") from None

    if major < REQUIRED_DATASET_MAJOR:
        raise PreflightError(
            f"数据集版本 v{version} 低于 lerobot v0.4.4 要求的 v3.0。\n"
            "加载时 check_version_compatibility 会因 major 版本不符直接抛 "
            "BackwardCompatibilityError（utils.py:480），不是 warning。\n\n"
            "v2.1 → v3.0 可以用：\n"
            "  python third_party/lerobot/src/lerobot/datasets/v30/convert_dataset_v21_to_v30.py \\\n"
            f"      --repo-id={meta.get('repo_id') or '<repo_id>'}\n"
            "更低的版本仓库里没有升级脚本，需要采集端直接输出 v3.0 布局。"
        )
    info(f"  codebase_version: v{version} ✓")

    fps = meta.get("fps")
    n_ep = meta.get("total_episodes")
    n_frames = meta.get("total_frames")
    if fps:
        info(f"  fps={fps}  episodes={n_ep}  frames={n_frames}")

    # 2. quantile 统计：pi05 的 STATE/ACTION 归一化默认是 QUANTILES
    stats_json = path / "meta" / "stats.json"
    if not stats_json.exists():
        warn(f"  缺 {stats_json.name}，无法确认 quantile 统计")
        return

    stats = json.loads(stats_json.read_text())
    has_q = any(
        any(q in feat_stats for q in QUANTILE_KEYS)
        for feat_stats in stats.values()
        if isinstance(feat_stats, dict)
    )
    if has_q:
        info("  quantile 统计: ✓")
    else:
        raise PreflightError(
            "数据集缺 quantile 统计（q01/q10/q50/q90/q99），"
            "而 pi05 的 STATE/ACTION 归一化默认是 QUANTILES。\n\n"
            "补统计：\n"
            "  python third_party/lerobot/src/lerobot/datasets/v30/"
            "augment_dataset_quantile_stats.py \\\n"
            f"      --repo-id={dataset.get('repo_id') or '<repo_id>'}\n\n"
            "或者在 YAML 的 extra_args 里改用 MEAN_STD 保底（性能略差）：\n"
            '  - --policy.normalization_mapping={"ACTION":"MEAN_STD",'
            '"STATE":"MEAN_STD","VISUAL":"IDENTITY"}'
        )


def prune_checkpoints(out_dir: Path, keep: int) -> list[str]:
    """只保留最近 keep 个 checkpoint，删掉更早的。lerobot 自己不做这件事
    （save_freq 只控制间隔，存了就一直留着），所以在 launcher 这层补。

    只处理 checkpoints/last 符号链接指向的那个及更早的目录：save_checkpoint
    先把权重写完整个目录，写完才把 last 指过去（train_utils.py:57-62），
    所以任何比 last 更新（数字更大）的目录一定还在写，永远不碰它，避免删到半成品。
    """
    ckpt_root = out_dir / "checkpoints"
    if keep <= 0 or not ckpt_root.is_dir():
        return []

    last_link = ckpt_root / "last"
    if not last_link.is_symlink():
        return []
    try:
        last_step = int(last_link.resolve().name)
    except (OSError, ValueError):
        return []

    numeric_dirs = sorted(
        (d for d in ckpt_root.iterdir() if d.is_dir() and d.name.isdigit() and int(d.name) <= last_step),
        key=lambda d: int(d.name),
    )
    if len(numeric_dirs) <= keep:
        return []

    removed = []
    for d in numeric_dirs[:-keep]:
        shutil.rmtree(d, ignore_errors=True)
        removed.append(d.name)
    return removed


def check_output_dir(out_dir: Path, resume: bool) -> None:
    """output_dir 撞了 lerobot 直接抛 FileExistsError（train.py:119），提前给可操作提示。"""
    if resume:
        if not out_dir.is_dir():
            raise PreflightError(f"--resume 但输出目录不存在: {out_dir}")
        return

    if out_dir.is_dir():
        ckpt = out_dir / "checkpoints"
        hint = ""
        if ckpt.is_dir():
            steps = sorted(d.name for d in ckpt.iterdir() if d.is_dir() and d.name != "last")
            if steps:
                hint = f"\n里面已有 checkpoint: {', '.join(steps[:5])}"
        raise PreflightError(
            f"输出目录已存在: {out_dir}{hint}\n\n"
            "lerobot 不会覆盖，会直接抛 FileExistsError。三个选择：\n"
            "  1. 接着上次训：加 --resume\n"
            "  2. 换个目录：改 YAML 的 output.dir\n"
            f"  3. 确认不要了再删：rm -rf {out_dir}"
        )


# --------------------------------------------------------------------------
# 命令构造
# --------------------------------------------------------------------------


def build_command(cfg: dict, model_ref: str, out_dir: Path, resume: bool) -> list[str]:
    """把 YAML 翻译成 lerobot-train 的 CLI 参数。"""
    dataset = cfg.get("dataset") or {}
    train = cfg.get("train") or {}
    policy = cfg.get("policy") or {}
    output = cfg.get("output") or {}
    wandb = cfg.get("wandb") or {}

    cmd = ["lerobot-train"]

    if resume:
        # resume 要两个参数配套：--resume=true 和指向 train_config.json 的 --config_path
        # （train.py:89-104），少一个就报错。整份 train config 从文件恢复，
        # 所以这里不再重复传 policy/dataset 等参数。
        cfg_path = out_dir / "checkpoints" / "last" / "pretrained_model" / "train_config.json"
        if not cfg_path.exists():
            raise PreflightError(
                f"找不到 resume 需要的配置: {cfg_path}\n"
                "checkpoints/last 是指向最近一次 checkpoint 的符号链接，"
                "确认训练至少存过一次盘（save_freq）。"
            )
        cmd += ["--resume=true", f"--config_path={cfg_path}"]
        return cmd

    # 用 --policy.path 而不是 --policy.pretrained_path：前者拿 checkpoint 的
    # config.json 当基准再叠 CLI 覆盖（train.py:84-88），二次微调时能正确继承
    # checkpoint 里的结构参数；后者是拿库默认值当基准，结构不一致会静默错配。
    cmd.append(f"--policy.path={model_ref}")

    if dataset.get("repo_id"):
        cmd.append(f"--dataset.repo_id={dataset['repo_id']}")
    if dataset.get("root"):
        cmd.append(f"--dataset.root={expand(dataset['root'])}")

    cmd.append(f"--output_dir={out_dir}")
    if output.get("job_name"):
        cmd.append(f"--job_name={output['job_name']}")

    for key in ("batch_size", "steps", "save_freq", "log_freq", "num_workers", "seed"):
        if train.get(key) is not None:
            cmd.append(f"--{key}={train[key]}")

    # policy.* —— device 必须显式传：pi05_base 的 config.json 里 device 是 mps（残留），
    # 走 --policy.path 会把它读进来。
    for key, value in policy.items():
        cmd.append(f"--policy.{key}={json.dumps(value) if isinstance(value, bool) else value}")

    # push_to_hub 默认是 True（policies.py:70），不关掉且没设 repo_id 会在
    # validate() 直接报 ValueError（train.py:138-139）。本地训练默认关闭，
    # YAML 里显式写 policy.push_to_hub: true 才会推送。
    if "push_to_hub" not in policy:
        cmd.append("--policy.push_to_hub=false")

    cmd.append(f"--wandb.enable={json.dumps(bool(wandb.get('enable', False)))}")
    if wandb.get("enable") and wandb.get("project"):
        cmd.append(f"--wandb.project={wandb['project']}")
        # entity 留空则 wandb 用登录账号的 default_entity（wandb_utils.py:98 直传 None）
        if wandb.get("entity"):
            cmd.append(f"--wandb.entity={wandb['entity']}")
        if wandb.get("notes"):
            cmd.append(f"--wandb.notes={wandb['notes']}")
        # disable_artifact 只关权重上传（log_policy），loss/lr 等标量指标不受影响
        # （wandb_utils.py:121-124 只在这个方法里判断，log_dict 不看这个字段）
        if wandb.get("disable_artifact"):
            cmd.append("--wandb.disable_artifact=true")

    extra = cfg.get("extra_args") or []
    if isinstance(extra, str):
        extra = [extra]
    cmd += [str(a) for a in extra]

    return cmd


def main() -> int:
    ap = argparse.ArgumentParser(
        description="pi0.5 训练 launcher（YAML → lerobot-train）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("config", type=Path, help="YAML 配置路径")
    ap.add_argument("--resume", action="store_true", help="从 output.dir 的最近 checkpoint 续训")
    ap.add_argument("--dry-run", action="store_true", help="只打印命令，不执行")
    ap.add_argument("--skip-preflight", action="store_true", help="跳过所有 preflight 校验")
    args = ap.parse_args()

    if not args.config.exists():
        fail(f"配置文件不存在: {args.config}")
        return 1

    cfg = yaml.safe_load(args.config.read_text()) or {}
    info(f"配置: {args.config}")

    output = cfg.get("output") or {}
    if not output.get("dir"):
        fail("YAML 缺 output.dir")
        return 1
    out_dir = expand(output["dir"])

    # preflight
    try:
        model_ref = check_model(cfg.get("model") or {})
        if not args.skip_preflight:
            check_memory_flags(cfg.get("policy") or {})
            check_dataset(cfg.get("dataset") or {})
            check_output_dir(out_dir, args.resume)
        else:
            warn("已跳过 preflight 校验（--skip-preflight）")
        cmd = build_command(cfg, model_ref, out_dir, args.resume)
    except PreflightError as e:
        fail(str(e))
        return 1

    print()
    info("即将执行:")
    print("  " + " \\\n      ".join(cmd))
    print()

    if args.dry_run:
        info("--dry-run，未执行")
        return 0

    # 只在真要执行时才要求环境就位，dry-run 不激活环境也能看命令
    if shutil.which("lerobot-train") is None:
        fail(
            "PATH 上找不到 lerobot-train。先激活环境：\n"
            "  source ~/workspace/miniconda3/etc/profile.d/conda.sh\n"
            "  conda activate lerobot_pi05"
        )
        return 1

    keep_last = (cfg.get("train") or {}).get("keep_last_checkpoints") or 0
    if keep_last > 0:
        info(f"checkpoint 数量上限: 最近 {keep_last} 个（旧的边训边删）")
        stop_pruning = threading.Event()

        def prune_loop() -> None:
            while not stop_pruning.wait(15):
                removed = prune_checkpoints(out_dir, keep_last)
                for name in removed:
                    info(f"已清理旧 checkpoint: {name}")

        pruner = threading.Thread(target=prune_loop, daemon=True)
        pruner.start()

        try:
            rc = subprocess.call(cmd)
        finally:
            stop_pruning.set()
            pruner.join(timeout=5)
            # 训练结束后再做最后一次兜底清理
            removed = prune_checkpoints(out_dir, keep_last)
            for name in removed:
                info(f"已清理旧 checkpoint: {name}")
        return rc

    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())

