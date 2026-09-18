#!/usr/bin/env python
"""pi0.5 真机推理：不录制、不建数据集，直接用 lerobot 的机器人层 + policy 跑 rollout。

为什么不用 lerobot-record（也就是 scripts/eval.py）：
    lerobot-record 是"录制"工具，它的 dataset 是主产物、policy 是附属——record() 里
    LeRobotDataset.create() 是无条件执行的（lerobot_record.py:485-500），哪怕你只想
    看策略表现，也会往磁盘上写一整套 parquet + 视频。推理本身不需要这一层：

    - 归一化统计不在数据集里，在 checkpoint 里。make_pre_post_processors 传了
      pretrained_path 就走 PolicyProcessorPipeline.from_pretrained（factory.py:244），
      从 policy_preprocessor_step_2_normalizer_processor.safetensors 读 stats；
      只有从零建 pipeline 时才用得到 dataset_stats。
    - lerobot-eval（lerobot_eval.py:505）压根不建数据集，本来就没这层。
    - rl/gym_manipulator.py 的 RobotEnv.step() 也只是 send_action + get_observation，
      不落盘（那里录像是 RL 采数据的分支，cfg.mode == "record"）。

    推理真正需要的就三样：机器人接口、policy、两个 processor。这个脚本把它们接起来。

    为什么不直接用 lerobot-eval：它走 make_env（envs/factory.py:102），只认 hub env /
    libero / metaworld / 裸 gym.make，没有 gym_manipulator 分支，够不到 SO101。
    rl/eval_policy.py 倒是调 make_robot_env，但那是给 RL 的 delta 动作 + reward
    classifier 流程写的，且强制要求 teleop，和 pi0.5 的 6 维绝对关节角对不上。

用法：
    python scripts/infer.py configs/pick_cube_eval.yaml                  # 连续跑，Ctrl-C 停
    python scripts/infer.py configs/pick_cube_eval.yaml --check-only     # 只验相机和机器人
    python scripts/infer.py configs/pick_cube_eval.yaml --episodes 3     # 按 YAML 时长切分，跑 3 轮
    python scripts/infer.py configs/pick_cube_eval.yaml --calibrate-only # 只重新标定
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

try:
    import yaml
except ImportError:
    sys.exit("缺少 pyyaml：pip install pyyaml")

REPO_ROOT = Path(__file__).resolve().parent.parent

# lerobot 是 vendored submodule，不在 site-packages 里
LEROBOT_SRC = REPO_ROOT / "third_party" / "lerobot" / "src"
if LEROBOT_SRC.is_dir():
    sys.path.insert(0, str(LEROBOT_SRC))


def c(code: str, s: str) -> str:
    return s if os.environ.get("NO_COLOR") else f"\033[{code}m{s}\033[0m"


def info(msg: str) -> None:
    print(f"{c('1;32', '[infer]')} {msg}")


def warn(msg: str) -> None:
    print(f"{c('1;33', '[warn ]')} {msg}")


def fail(msg: str) -> None:
    print(f"{c('1;31', '[error]')} {msg}", file=sys.stderr)


def parse_relative_target(v) -> float | dict[str, float]:
    """把 YAML 里的 max_relative_target 规范化成 ensure_safe_goal_position 认的两种类型。

    那个函数（robots/utils.py:86-99）只接受 float（所有关节同一个上限）或
    dict（逐关节上限），收到 int 会 `raise TypeError(max_relative_target)`——
    抛出来就是一句 `TypeError: 10`，完全看不出是 YAML 写了个整数。
    float 显式声明成 float 更别扭，所以这里统一转。
    """
    if isinstance(v, dict):
        return {str(k): float(x) for k, x in v.items()}
    return float(v)


def expand(p: str | os.PathLike) -> Path:
    """展开 ~ 和环境变量；相对路径按仓库根解析，避免受 cwd 影响。"""
    s = os.path.expandvars(os.path.expanduser(str(p)))
    path = Path(s)
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


# --------------------------------------------------------------------------
# 特征表：手写 observation/action features，替代 LeRobotDataset.create()
# --------------------------------------------------------------------------
#
# build_dataset_frame 和 make_robot_action 都要一份 features 字典，平时它由数据集
# 提供。手写的好处是顺便把键名和 shape 对着 checkpoint 校验一遍——冻结 VLM 对输入
# 分布敏感，形状错了模型不报错、只会输出垃圾。
#
# 键名顺序也不能错：action 的 names 决定 select_action 输出的 6 维怎么写回关节，
# 而 build_dataset_frame 是按 names 逐个查 values 的。这里是 bus.motors 的固有
# 顺序（shoulder_pan ... gripper），和训练数据集 meta/info.json 的 names 一致。

JOINT_ORDER = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]


def build_features(robot_cfg: dict, joints: list[str]) -> tuple[dict, list[str]]:
    """从 YAML 的 robot.cameras 和机器人实际关节名生成 features 字典。"""
    cam_cfg = robot_cfg.get("cameras") or {}
    if not cam_cfg:
        raise ValueError("YAML 的 robot.cameras 为空，推理必须有相机输入")

    joint_names = [f"{j}.pos" for j in joints]

    features: dict[str, dict] = {
        "observation.state": {"dtype": "float32", "shape": (len(joints),), "names": joint_names},
        "action": {"dtype": "float32", "shape": (len(joints),), "names": joint_names},
    }
    for cam_name, spec in cam_cfg.items():
        h, w = spec.get("height"), spec.get("width")
        if h is None or w is None:
            raise ValueError(f"相机 {cam_name} 缺 width/height")
        features[f"observation.images.{cam_name}"] = {
            "dtype": "video",
            "shape": (h, w, 3),
            "names": ["height", "width", "channels"],
        }
    return features, joint_names


def check_features_against_policy(features: dict, policy_cfg) -> None:
    """把相机键名对着 checkpoint 核一遍，不一致就早点停。

    policy 的 input_features 里存的是模型输入尺寸（224x224，preprocessor 会缩放），
    和相机原始分辨率不是一回事，所以这里只比键名；原图分辨率另外和训练数据集的
    meta/info.json 比（那才是必须一致的，缩放只能从同一分布上做）。
    """
    from lerobot.configs.types import FeatureType

    expected_visuals = {k for k, v in (policy_cfg.input_features or {}).items()
                        if v.type is FeatureType.VISUAL}
    given_visuals = {k for k in features if k.startswith("observation.images.")}

    missing = expected_visuals - given_visuals
    extra = given_visuals - expected_visuals
    if missing or extra:
        raise ValueError(
            "相机键名和 checkpoint 对不上：\n"
            f"  checkpoint 需要: {sorted(expected_visuals)}\n"
            f"  YAML 提供:      {sorted(given_visuals)}\n"
            f"  缺: {sorted(missing) or '无'}   多: {sorted(extra) or '无'}\n"
            "这类不匹配 lerobot 本身不会拦（validate_visual_features_consistency 接受任一侧是子集），\n"
            "但视角分布错了策略输出就是垃圾。改 YAML 里 robot.cameras 的 key。"
        )

    if not policy_cfg.output_features or "action" not in policy_cfg.output_features:
        raise ValueError("checkpoint 的 output_features 里没有 action")

    state_dim = policy_cfg.input_features["observation.state"].shape[0]
    n_joints = features["observation.state"]["shape"][0]
    if state_dim != n_joints:
        # pi05 把 state pad 到 32 维，这里只提醒不拦断
        info(f"state 维度：机器人 {n_joints} 维 → checkpoint 声明的 {state_dim} 维（pi05 会自行 pad）")


def check_camera_resolution(features: dict, dataset_root: Path | None) -> None:
    """和训练数据集的 meta/info.json 比相机原始分辨率。

    这是硬约束：preprocessor 只是把原图缩到 224x224，如果采集时是 640x480、
    推理时喂 1280x720，缩放后的视角/畸变分布就不一样，冻结 VLM 会退化。
    """
    if dataset_root is None:
        return
    info_json = dataset_root / "meta" / "info.json"
    if not info_json.is_file():
        warn(f"找不到 {info_json}，跳过训练分辨率比对")
        return

    import json

    ref = json.loads(info_json.read_text())["features"]
    for key, ft in features.items():
        if not key.startswith("observation.images."):
            continue
        ref_shape = tuple(ref.get(key, {}).get("shape") or ())
        if not ref_shape:
            warn(f"训练数据集里没有 {key}，无法比对")
            continue
        if tuple(ft["shape"]) != ref_shape:
            raise ValueError(
                f"{key} 分辨率不一致：\n"
                f"  训练数据集: {ref_shape}\n"
                f"  本次推理:   {tuple(ft['shape'])}\n"
                "改 YAML 里这台相机的 width/height，或加 rotation 让它对上。"
            )
    info(f"相机分辨率与训练数据集一致（{dataset_root.name}/meta/info.json）")


def _check_calibration(robot) -> None:
    """核对「电机 EEPROM 里的标定」和「本次实际用的标定文件」是否一致。

    为什么不只是看 robot.is_calibrated 就完事：它只回一个 bool，对不上时不告诉你差在
    哪个电机、差多少。这里把两边摊开对比，并且额外查一件事——**行程为 0 的关节**。

    行程（range_max - range_min）塌缩到几个 tick 是很隐蔽的坏标定：_normalize()
    （motors_bus.py:846-858）会先把读数 clamp 进 [min, max]，行程只有 3 tick 时，
    整个关节的读数只剩 0 / 33 / 100 三种取值，策略看到的观测和它训练时的分布完全脱节，
    但它不会报错，只会输出垃圾动作。
    """
    if robot.is_calibrated:
        info(f"标定已核对（{robot.calibration_fpath.name} 与电机 EEPROM 一致）")
        return

    calib = robot.calibration or {}
    motors_calib = robot.bus.read_calibration()
    bad = []
    for motor, want in calib.items():
        got = motors_calib.get(motor)
        if got is None:
            bad.append(f"{motor}: 电机里没有这个电机")
            continue
        diffs = []
        if want.range_min != got.range_min:
            diffs.append(f"range_min {want.range_min}→{got.range_min}")
        if want.range_max != got.range_max:
            diffs.append(f"range_max {want.range_max}→{got.range_max}")
        if want.homing_offset != got.homing_offset:
            diffs.append(f"homing_offset {want.homing_offset}→{got.homing_offset}")
        if diffs:
            bad.append(f"{motor}: " + ", ".join(diffs))

    lines = [
        f"标定文件 {robot.calibration_fpath}",
        "和电机 EEPROM 里的标定不一致（左边是文件、右边是电机）：",
        *[f"    {b}" for b in bad],
        "",
        "本脚本用 connect(calibrate=False) 起，所以真正生效的是**电机里**那份。",
        "要统一，二选一：",
        "  1) 认同文件那份 → 把文件写进电机：先跑一次 lerobot-calibrate 并直接回车",
        "     （calibrate() 会走 write_calibration()，注意这会改 EEPROM）；",
        "  2) 认同电机那份 → 让文件跟着电机走，或直接把 HF_LEROBOT_HOME 指回",
        "     存着正确标定的那份目录。",
        "  3) 两边都不认/就是换了臂 → 重新标一次：",
        f"     {Path(__file__).name} <config> --calibrate [--port /dev/ttyACMx] [--id <新id>]",
        "     （会覆盖标定文件和电机 EEPROM，脚本会先备份旧文件）",
        "别在没确认哪份是正确的情况下随便选一个——标定错了策略输出直接是垃圾。",
    ]
    raise RuntimeError("\n".join(lines))


def _backup_calibration(robot) -> Path | None:
    """把即将被覆盖的标定文件另存一份带时间戳的副本。

    calibrate() → _save_calibration() 会直接覆盖 calibration_dir/{id}.json。
    上一次那份坏标定（夹爪行程 3 tick）就是这么进到文件里的，没有备份就找不回来了。
    """
    src = robot.calibration_fpath
    if not src.is_file():
        return None
    stamp = time.strftime("%Y%m%d_%H%M%S")
    dst = src.with_name(f"{src.stem}.bak_{stamp}{src.suffix}")
    shutil.copy2(src, dst)
    return dst


def _run_calibration(robot, backup: Path | None) -> None:
    """跑一遍交互式标定，并把结果写进电机 EEPROM + 标定文件。

    走的是 lerobot 自己的 robot.calibrate()（so_follower.py:112），所以和
    `lerobot-calibrate` 是同一条代码路径，行为一致。它会问两次：

      1. 文件已存在时：直接回车 = **把文件里的标定烧进电机**（不改文件）；
         输入 'c' 回车 = 重新标（改文件 + 改 EEPROM）。
         —— 你要重新选臂/重新标，这里敲 'c'。
      2. 然后把臂摆到各关节行程中点回车，再依次把每个关节（除 wrist_roll）
         推满整个行程，最后回车停止。

    注意第 1 步的默认分支是个陷阱：夹爪夹着东西时敲回车，会把「夹爪不动」
    的标定写进电机。重新标时务必让夹爪空着、能自由开合。
    """
    print()
    info("进入标定流程（lerobot 原生 calibrate）")
    if backup:
        warn(f"旧标定文件已备份到 {backup}")
    print(
        "  提示：\n"
        "    * 提示「Press ENTER to use provided calibration file」时，\n"
        "      **输入 c 再回车** 才是重新标定；直接回车是把旧文件烧进电机。\n"
        "    * 标定前把机械臂摆到各关节行程中点。\n"
        "    * 夹爪要空着、能全开全闭——夹着东西标出的行程会塌缩，\n"
        "      策略看到的夹爪观测就只剩几档（踩过这个坑）。\n"
        "    * wrist_roll 是 360° 关节，会被固定成 0~4095，不用推。"
    )
    print()
    robot.calibrate()
    print()
    info(f"标定完成，写入 {robot.calibration_fpath}")


class _PolicyFeatureStub:
    """喂给 make_policy 的假数据集元数据，只为跳过它的 `bool(ds_meta) == bool(env_cfg)` 守卫。

    features 由 checkpoint 自己声明的 input/output_features 反推，所以
    dataset_to_policy_features 推导出来的东西和 config.json 一致（state 保持 32 维）。
    stats 保持 None：SARM 之类的策略要它，pi05 不要——归一化统计由
    make_pre_post_processors 从 checkpoint 的 normalizer safetensors 里读。
    """

    stats = None

    @classmethod
    def from_policy_cfg(cls, policy_cfg):
        from lerobot.configs.types import FeatureType

        self = cls()
        self.features = {}
        for key, ft in (policy_cfg.input_features or {}).items():
            if ft.type is FeatureType.VISUAL:
                # checkpoint 里存的是 channel-first (c, h, w)；数据集元数据这一层要给
                # channel-last (h, w, c) 加上 names，dataset_to_policy_features 靠
                # names[2] 判断再转回 channel-first（datasets/utils.py:724）。
                c, h, w = ft.shape
                dtype, shape, names = "video", (h, w, c), ["height", "width", "channels"]
            else:
                shape = tuple(ft.shape)
                dtype, names = "float32", [f"dim_{i}" for i in range(shape[0])]
            self.features[key] = {"dtype": dtype, "shape": shape, "names": names}

        act = policy_cfg.output_features["action"]
        act_shape = tuple(act.shape)
        self.features["action"] = {
            "dtype": "float32",
            "shape": act_shape,
            "names": [f"dim_{i}" for i in range(act_shape[0])],
        }
        return self


# --------------------------------------------------------------------------
# rollout
# --------------------------------------------------------------------------


def run_rollout(robot, policy, preprocessor, postprocessor, features: dict, task: str,
                joint_names: list[str], episode_idx: int, duration_s: float, fps: float,
                device, use_amp: bool) -> int:
    """跑一个 episode：读观测 → 出动作 → 写回关节，直到时间到或按 Esc。

    返回实际执行的步数。动作生成这一步完全复用 lerobot 的 predict_action，
    不自己实现预处理/归一化。
    """
    import torch

    from lerobot.datasets.utils import build_dataset_frame
    from lerobot.policies.utils import make_robot_action
    from lerobot.utils.control_utils import predict_action

    robot_type = getattr(robot, "robot_type", None)
    policy.reset()
    preprocessor.reset()
    postprocessor.reset()

    # 关节在离开上一个 episode 时可能停在任何位置，这里重新对齐一次：
    # 连续两个 episode 之间不重置到固定位，让用户手动摆位（和 lerobot-record 的
    # reset_time_s 同一套流程）。开始前先读一次，确认总线还活着。
    start = time.perf_counter()
    n_steps = 0
    period = 1.0 / fps

    while time.perf_counter() - start < duration_s:
        loop_t = time.perf_counter()

        obs = robot.get_observation()
        frame = build_dataset_frame(features, obs, prefix="observation")

        action = predict_action(
            observation=frame,
            policy=policy,
            device=device,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            use_amp=use_amp,
            task=task,
            robot_type=robot_type,
        )

        robot.send_action(make_robot_action(action, features))
        n_steps += 1

        # 按 fps 节流；predict_action 花掉的时间已经算在内
        sleep_s = period - (time.perf_counter() - loop_t)
        if sleep_s > 0:
            time.sleep(sleep_s)

    return n_steps


def main() -> int:
    ap = argparse.ArgumentParser(
        description="pi0.5 真机推理（不录制）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("config", type=Path, help="YAML 配置路径")
    ap.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="按 YAML 的 rollout.episode_time_s 切分、跑 N 次后停（默认不切，一直跑到 Ctrl-C）",
    )
    ap.add_argument("--duration", type=float, default=None, help="配合 --episodes，覆盖单次 rollout 的秒数")
    ap.add_argument(
        "--continuous",
        action="store_true",
        help="显式要求连续跑（本来就是默认行为，仅为兼容旧命令保留）",
    )
    ap.add_argument("--check-only", action="store_true", help="只连机器人、验相机和特征，不跑策略")
    ap.add_argument("--dry-run", action="store_true", help="只打印将要做什么")
    # ---- 换臂 / 重新标定 ----
    ap.add_argument("--port", default=None, help="覆盖 YAML 里的 robot.port（比如换一条臂）")
    ap.add_argument("--id", dest="robot_id", default=None, help="覆盖 YAML 里的 robot.id（必须和标定文件名一致）")
    ap.add_argument(
        "--calibration-dir",
        default=None,
        help="覆盖 YAML 里的 robot.calibration_dir（存/读标定的目录）",
    )
    ap.add_argument(
        "--calibrate",
        action="store_true",
        help="先跑一遍交互式标定（重新选臂/重新标），写 EEPROM + 标定文件，然后照常继续",
    )
    ap.add_argument(
        "--calibrate-only",
        action="store_true",
        help="只标定，标完就退出（不连相机、不加载策略）",
    )
    args = ap.parse_args()

    if not args.config.exists():
        fail(f"配置文件不存在: {args.config}")
        return 1

    cfg = yaml.safe_load(args.config.read_text()) or {}
    info(f"配置: {args.config}")

    # ---- 读 YAML ----
    policy_yaml = cfg.get("policy") or {}
    robot_yaml = cfg.get("robot") or {}
    rollout = cfg.get("rollout") or {}
    dataset_yaml = cfg.get("dataset") or {}

    local_dir = policy_yaml.get("local_dir")
    hub_id = policy_yaml.get("hub_id")
    policy_ref = None
    if local_dir and expand(local_dir).is_dir():
        policy_ref = str(expand(local_dir))
        weights = Path(policy_ref) / "model.safetensors"
        if not weights.is_file():
            fail(f"{policy_ref} 缺 model.safetensors，不是完整 checkpoint")
            return 1
        info(f"策略权重（本地）: {policy_ref}  [{weights.stat().st_size / 1024**3:.1f} GB]")
    elif hub_id:
        policy_ref = hub_id
        info(f"策略权重（hub）: {hub_id}")
    else:
        fail("YAML 的 policy 下必须有可用的 local_dir 或 hub_id")
        return 1

    task = dataset_yaml.get("single_task")
    if not task:
        fail("YAML 缺 dataset.single_task（给策略的任务指令，必须和训练时一致）")
        return 1

    fps = float(rollout.get("fps", 25))
    # 默认连续跑：不限时、不切 episode，直到 Ctrl-C。
    #
    # rollout.episode_time_s / num_episodes 是 lerobot-record 的参数（切数据文件 +
    # 每个 episode 之间插 reset_time_s 摆位），推理用不上：策略本身是连续跑的，
    # select_action（modeling_pi05.py:1212）在动作队列抽空时会自动补下一个 chunk，
    # 中间没有任何「到边界就停」的逻辑。按 episode 切反而每次强制 policy.reset()
    # 清空队列 + 空等 reset_time_s，模型每轮都要从头重新决策。
    # 所以限时模式改成显式 opt-in：给 --episodes，才按 YAML 的时长切分。
    continuous = args.episodes is None
    if continuous:
        duration_s = float("inf")
        n_episodes = 1
        if args.duration is not None:
            warn("--duration 只在配合 --episodes 时生效，已忽略（默认是连续跑）")
    else:
        n_episodes = int(args.episodes)
        if n_episodes <= 0:
            fail(f"--episodes 必须 ≥ 1，收到 {n_episodes}")
            return 1
        duration_s = float(args.duration if args.duration is not None else rollout.get("episode_time_s", 30))

    # --continuous：把 episode 循环压成一次不限时的 rollout。
    # 现在它已经是默认行为，这个 flag 留着只为兼容旧命令/旧笔记，给不报错。
    if args.continuous and not continuous:
        warn("--continuous 是默认行为，和 --episodes 一起给时以 --episodes 为准")

    dataset_root = expand(dataset_yaml["root"]) if dataset_yaml.get("root") else None

    # ---- 导入 lerobot（放到参数校验之后，import 本身要几秒） ----
    try:
        # noqa: F401 —— 这几行是注册副作用，缺了 draccus 找不到对应的 choice class
        from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig  # noqa: F401
        from lerobot.policies.pi05.configuration_pi05 import PI05Config  # noqa: F401
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    except ImportError as e:
        fail(f"import lerobot 失败: {e}\n先激活环境：conda activate lerobot_pi05")
        return 1

    # ---- 连机器人 ----
    # YAML 里的相机是裸 dict，SO101FollowerConfig 要求真正的 CameraConfig 对象
    # （它的 __post_init__ 会 getattr(cam, "width")，dict 会直接 AttributeError）。
    # 走 draccus.decode，和 lerobot-record 的 CLI 解析同一个入口。
    import draccus

    from lerobot.cameras.configs import CameraConfig

    cam_cfg = robot_yaml.get("cameras") or {}
    cameras = {}
    for cam_name, spec in cam_cfg.items():
        spec = dict(spec)
        spec.pop("type", None)  # type 是 draccus 的路由键，不是 dataclass 字段
        try:
            cameras[cam_name] = draccus.decode(OpenCVCameraConfig, spec)
        except Exception as e:
            fail(f"相机 {cam_name} 配置解析失败: {e}")
            return 1

    robot_kwargs = {
        "port": args.port or robot_yaml.get("port"),
        "id": args.robot_id or robot_yaml.get("id"),
        "cameras": cameras,
    }
    # calibration_dir 要显式传下去：不传就退回 HF_LEROBOT_HOME/calibration/...（robot.py:53），
    # 那可能指向另一份标定（比如给别的夹具标的）。draccus.decode 不展开 ~，这里自己来。
    calib_dir = args.calibration_dir or robot_yaml.get("calibration_dir")
    if calib_dir:
        robot_kwargs["calibration_dir"] = expand(calib_dir)
    if robot_yaml.get("max_relative_target") is not None:
        # 必须转成 float。YAML 里写 `max_relative_target: 10` 解析出来是 int，
        # 而 ensure_safe_goal_position（robots/utils.py:86-99）只认 float 或 dict，
        # int 直接 `raise TypeError(max_relative_target)` —— 报错就是那个光秃秃的
        # "TypeError: 10"，看不出是配置类型问题。走 lerobot-record 时 draccus 会按
        # 字段类型转，所以 eval.py 没这个坑，只有直接构造 config 的这里要自己转。
        robot_kwargs["max_relative_target"] = parse_relative_target(robot_yaml["max_relative_target"])
    else:
        warn(
            "robot.max_relative_target 未设置——策略瞎输出时没有软件层限幅。\n"
            "      新 checkpoint 第一次上真机建议设 5~10。"
        )

    robot = SO101Follower(SO101FollowerConfig(**robot_kwargs))
    joints = list(robot.bus.motors.keys())
    if joints != JOINT_ORDER:
        warn(f"关节顺序与预期不同：{joints}\n      按实际顺序生成特征表（names 顺序即为动作维度顺序）")

    features, joint_names = build_features(robot_yaml, joints)

    print()
    info("将要执行:")
    print(f"  策略      {policy_ref}")
    print(f"  任务指令  {task!r}")
    print(f"  机器人    {robot_kwargs['port']}  id={robot_kwargs['id']}  限幅={robot_kwargs.get('max_relative_target')}")
    print(f"  标定      {robot.calibration_fpath}")
    cam_desc = ", ".join(f"{k} {v.get('width')}x{v.get('height')}" for k, v in cam_cfg.items())
    print(f"  相机      {len(cam_cfg)} 路：{cam_desc}")
    if duration_s == float("inf"):
        print(f"  rollout   连续跑，直到 Ctrl-C @ {fps:.0f}fps")
    else:
        print(f"  rollout   {n_episodes} 次 × 最多 {duration_s:.0f}s @ {fps:.0f}fps")
    print("  录制      不录制（本脚本不写任何数据集）")
    print()

    if args.dry_run:
        info("--dry-run，未执行")
        return 0

    # ---- 上电、验相机 ----
    # connect(calibrate=False)：标定文件已存在时，connect() 里的 calibrate() 会
    # input() 等你敲回车（so_follower.py:115），自动化场景直接跳过这步。
    #
    # 注意 —— 这只是跳过**交互**，并不代表标定被应用了：
    #   * 写标定进电机只在 calibrate() → write_calibration()（feetech.py:272，写
    #     Homing_Offset / Min_Position_Limit / Max_Position_Limit）里发生；
    #   * configure()（so_follower.py:156）只写增益和限矩，**不碰标定**。
    # 所以走 calibrate=False 时，电机用的是它 EEPROM 里原有的标定。下面显式核对一次
    # 二者是否一致，不一致就让用户明确决定，而不是默默用错的那份。
    info(f"连接机器人（{len(cam_cfg)} 路相机）…")
    try:
        robot.connect(calibrate=False)
    except Exception as e:
        fail(f"连接失败: {e}")
        return 1

    # ---- 重新标定（--calibrate / --calibrate-only）----
    # 放在「核对标定」之前：这两个 flag 的语义就是「手上这份标定不作数，重新来」，
    # 先核对再标会平白拦一次。
    if args.calibrate or args.calibrate_only:
        backup = _backup_calibration(robot)
        try:
            _run_calibration(robot, backup)
        except KeyboardInterrupt:
            print()
            warn("标定被中断——电机 EEPROM / 标定文件可能处于半写状态，建议重标一次")
            return 130
        if args.calibrate_only:
            # 在验相机、加载策略之前就退——标定不该白读 7GB 权重（断由 finally 负责）
            info("--calibrate-only，标定完成即退出")
            return 0
        # 标完立刻回读核对，确认真的写进去了
        if robot.is_calibrated:
            info("核对通过：标定文件与电机 EEPROM 一致")
        else:
            warn("标定完成但仍与电机不一致——标定过程可能中途出错，建议重跑一次")

    try:
        try:
            _check_calibration(robot)
        except RuntimeError as e:
            # 这里是「需要人来拿主意」的分叉，不是程序错误，别让 traceback 糊住那段说明
            fail(str(e))
            return 1

        obs = robot.get_observation()
        for key in list(features):
            if not key.startswith("observation.images."):
                continue
            cam_name = key.removeprefix("observation.images.")
            if cam_name not in obs:
                fail(f"相机 {cam_name} 没有产出图像，检查 YAML 里的 index_or_path")
                return 1
            shape = tuple(obs[cam_name].shape)
            want = tuple(features[key]["shape"])
            if shape != want:
                fail(f"相机 {cam_name} 实际分辨率 {shape}，YAML 声明 {want}")
                return 1
        info(f"机器人已连接，{len(joint_names)} 个关节 + {len(cam_cfg)} 路相机就绪")

        # ---- 加载策略 ----
        import torch

        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_policy, make_pre_post_processors

        info("加载策略…")
        device = torch.device(policy_yaml.get("device", "cuda"))
        # checkpoint 的 config.json 里 pretrained_path 还指着 pi05_base（训练时的底模），
        # 必须显式改成这份 checkpoint 自己，否则 make_policy 会去加载底模权重。
        policy_cfg = PreTrainedConfig.from_pretrained(policy_ref)
        policy_cfg.pretrained_path = policy_ref
        policy_cfg.device = str(device)

        check_features_against_policy(features, policy_cfg)
        check_camera_resolution(features, dataset_root)

        # make_policy（factory.py:438）的守卫是 `if bool(ds_meta) == bool(env_cfg): raise`，
        # 所以两个都不传和两个都传一样会抛错——必须**恰好给一个**。
        # 给真实数据集元数据是错的：dataset_to_policy_features 会拿它覆盖
        # cfg.input_features/output_features，而本地数据集的 state 是 6 维、
        # checkpoint 声明的是 32 维（max_state_dim，pi05 在
        # Pi05PrepareStateTokenizerProcessorStep 里 pad 到 32），覆盖完就走偏了。
        # 这里给一个只用于过守卫的 stub，features 直接由 checkpoint 自己的声明反推。
        policy = make_policy(cfg=policy_cfg, ds_meta=_PolicyFeatureStub.from_policy_cfg(policy_cfg))
        policy.eval()

        # 归一化统计来自 checkpoint 里的 normalizer safetensors，不是数据集
        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=policy_cfg,
            pretrained_path=policy_ref,
            preprocessor_overrides={"device_processor": {"device": str(device)}},
        )
        info(f"策略已就绪（device={device}, n_action_steps={policy_cfg.n_action_steps}）")

        if args.check_only:
            info("--check-only，校验通过，不跑 rollout")
            return 0

        # ---- 跑 rollout ----
        print()
        info("控制：Ctrl-C 提前结束整个会话")
        total_steps = 0
        for ep in range(n_episodes):
            print()
            if duration_s == float("inf"):
                info("=== 连续 rollout  (Ctrl-C 结束) ===")
            else:
                info(f"=== Episode {ep + 1}/{n_episodes}  (最多 {duration_s:.0f}s) ===")
            steps = run_rollout(
                robot=robot,
                policy=policy,
                preprocessor=preprocessor,
                postprocessor=postprocessor,
                features=features,
                task=task,
                joint_names=joint_names,
                episode_idx=ep,
                duration_s=duration_s,
                fps=fps,
                device=device,
                use_amp=bool(getattr(policy_cfg, "use_amp", False)),
            )
            total_steps += steps
            if duration_s != float("inf"):
                info(f"Episode {ep + 1} 结束：{steps} 步")

        print()
        if duration_s == float("inf"):
            info(f"连续 rollout 结束，共 {total_steps} 步，未写任何数据集")
        else:
            info(f"全部完成，共 {total_steps} 步，未写任何数据集")
        return 0

    except KeyboardInterrupt:
        print()
        info("收到 Ctrl-C，正在断开机器人…")
        return 130
    finally:
        # 用 try/except 兜底：机器人可能已经掉了，别让 disconnect 的异常盖住真正的错误
        try:
            robot.disconnect()
        except Exception as e:
            warn(f"断开机器人时出错（忽略）：{e}")


if __name__ == "__main__":
    sys.exit(main())
