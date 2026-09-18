"""SO101 IK：迭代到收敛 + 重试阶梯。

## placo 的 inverse_kinematics 是单步 QP，不是收敛求解

这是本机实测出来的、也是最容易踩的一条：单次调用位置误差 0.0719 m，但**把它
自己的输出再喂回去，3 次迭代就收敛到 0**（0.0742 -> 0.0143 -> 0.0004 -> 0）。
所以"单次调用不可靠"的真因不是求解器陷入局部解，而是它只走了一步 Gauss-Newton。
02_air_hockey 那边用几十组随机初始猜测绕过这个问题，实际上是掩盖了真因 ——
迭代够了之后，随机重试基本用不上（实测 1200 帧全部 warm-start 一轮内收敛）。

重试阶梯保留，但降级成兜底：

    warm-start 迭代（最多 MAX_QP_ITERS 次）→ 零位迭代 → N 组随机初始猜测

warm-start 排第一是为了**帧间连续性**：求解器从当前构型附近走几步，解天然跟
上一帧连续。air-hockey 那边试过"每帧从候选池挑姿态最好的解"，帧间跳变平均
17.3deg / 最大 64.8deg，真机上是严重抖动。

**全部尝试失败时保持上一帧关节角，绝不下发未收敛的解。** 未收敛的中间解会在
空间里乱跳，比"原地不动"危险得多。

## orientation_weight = 0.001，且默认**不**降维

这两个默认值是同一组实验定的。度量方式很关键：所有误差都相对**操作员实际
下发的那个 6-DOF 目标**，而不是相对降维后的目标 —— 降维会改目标，拿改过的
目标当基准，收敛率高是必然的，不是优点。

叠加 VR 增量跑 1000 帧（pitch_center=90 的轨迹）：

| 方案 | 保持帧 | 位置 | 仰角误差 | 方位误差 | roll 误差 |
|---|---|---|---|---|---|
| 降维 + ow=0.005 | 0% | 0.28mm | 0.01deg | 16.82deg | 2.29deg |
| **不降维 + ow=0.001** | **0%** | **1.24mm** | 0.54deg | 16.44deg | **0.55deg** |
| 不降维 + ow=0.005 | 55.8% | 21.26mm | 3.43deg | 15.43deg | 3.77deg |
| 不降维 + ow=0.05 | 95.2% | 54.57mm | 6.40deg | 12.06deg | 3.15deg |

两条结论，都和最初的设想不同：

1. **方位角误差在所有方案里都是 ~16deg，包括不降维的。** 方位角本来就给不了
   （雅可比零空间实测可达度 0.02~0.47），降维并没有扔掉机械臂本来能给的东西。
   所以降维的收益不在"避免和位置抢权重"。
2. **不降维 + ow=0.001 每一项都不输，roll 还明显更好**（0.55 vs 2.29deg，
   pitch=55 的轨迹上是 0.51 vs 7.92deg）。降维是绕世界 z 的刚体旋转，不改变
   body 系内的 roll（实测 max 1.5e-06deg），但它把目标转到了一个 roll 更难
   达成的分支上。

所以默认关掉降维。它保留为 `reduce_orientation=True` 选项，用途是让 ow 能取
更大的值 —— 如果将来发现 ow=0.001 在别的轨迹上太靠近 0（ow=0 是"姿态完全
自由"，会退化成 air-hockey 踩过的 63.5deg 偏差那个坑），降维是把 ow 挪离
悬崖的手段。

`--no-reduce` 现在是默认行为，`--reduce` 打开降维做对照。
"""

from __future__ import annotations

import numpy as np

from .pose_utils import align_gripper_azimuth, pose_to_matrix

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]

# URDF so101_new_calib.urdf 的 limit 标签，单位 deg
JOINT_LIMITS_DEG = [
    (-110.0, 110.0),    # shoulder_pan
    (-100.0, 100.0),    # shoulder_lift
    (-96.83, 96.83),    # elbow_flex
    (-95.0, 95.0),      # wrist_flex
    (-157.21, 162.79),  # wrist_roll
]

POS_TOL = 0.005          # 5mm。比 air-hockey 的击球场景松一点，接管是人在闭环
MAX_QP_ITERS = 8         # 实测 3 次内收敛，8 次留足余量；不收敛的加到 60 也不会收敛
RETRY_RANDOM_INITS = 12  # 兜底路径，迭代够了之后基本走不到

# 兜底路径（零位/随机初始猜测）解出来的关节角，允许离上一帧多远。
# 这条护栏是实测加的：没有它时兜底路径把解跳到了另一个臂形分支，帧间跳变
# 171.27deg —— 位置误差是收敛的（<5mm），但真机上这是甩臂。
# 位置对了不等于解可用，连续性是独立的约束。
# 8deg @50Hz = 400deg/s，比 SO101 舵机实际能跟上的速度还快，所以不会误拦正常运动。
MAX_FALLBACK_JUMP_DEG = 8.0

# warm-start 自己也会跳分支：实测在 elbow_flex 顶到 96.83deg 限位时，
# shoulder_lift 和 wrist_flex 会互换角色，一帧跳 37.58deg。位置是收敛的
# （<5mm），所以"检查位置误差"根本发现不了这类问题。
#
# 这里不能像兜底路径那样直接拒绝：warm-start 失败会一路退到随机初始猜测，
# 而在限位附近往往只有这一个解，拒绝等于让机械臂卡住不动。改成**限速**：
# 把这一帧的关节角变化裁到 MAX_STEP_DEG 以内，下一帧从裁过的位置继续
# warm-start。代价是末端会短暂滞后于目标（限位附近本来也跟不上），
# 换来的是关节空间连续。
MAX_STEP_DEG = 6.0       # 6deg @50Hz = 300deg/s，SO101 舵机的实际上限之内


class IKSolver:
    """封装 placo RobotKinematics + 重试阶梯 + yaw 投影。

    降维（`align_gripper_azimuth`）放在这里、每帧求解前做，是刻意的：Slerp 走
    四元数球面测地线，**不保持任何标量约束**（实测两个方位角已对齐的姿态之间
    Slerp，中途会偏出去），所以过渡期的插值结果必须在进 IK 前再对齐一次。
    放在增量入口只做一次是不够的。见 pose_utils.align_gripper_azimuth。
    """

    def __init__(self, urdf_path: str, target_frame: str = "gripper_frame_link",
                 position_weight: float = 1.0, orientation_weight: float = 0.001,
                 reduce_orientation: bool = False, seed: int = 0):
        from lerobot.model.kinematics import RobotKinematics

        self.kin = RobotKinematics(urdf_path, target_frame_name=target_frame,
                                   joint_names=ARM_JOINTS)
        self.position_weight = position_weight
        self.orientation_weight = orientation_weight
        self.reduce_orientation = reduce_orientation
        self._rng = np.random.default_rng(seed)

        # 统计，用来事后判断重试阶梯是不是真的在起作用
        self.n_solve = 0
        self.n_warm_ok = 0
        self.n_zero_ok = 0
        self.n_random_ok = 0
        self.n_fail = 0
        self.n_rejected_jump = 0   # 位置收敛但跳变超限，被连续性护栏拦下的解（兜底路径）
        self.n_rate_limited = 0    # warm-start 跳分支，被限速裁过的帧

    def forward(self, joint_deg) -> np.ndarray:
        """FK：关节角(deg) -> 4x4。"""
        return self.kin.forward_kinematics(np.asarray(joint_deg, dtype=float))

    def _try(self, init_deg: np.ndarray, T_target: np.ndarray):
        """从一个初始猜测**迭代到收敛**，返回 (关节角 or None, 位置误差)。

        迭代是必需的，不是优化：placo 的 inverse_kinematics 每次只走一步 QP。
        """
        q = np.asarray(init_deg, dtype=float).copy()
        err = float("inf")
        for _ in range(MAX_QP_ITERS):
            try:
                q = self.kin.inverse_kinematics(
                    q, T_target,
                    position_weight=self.position_weight,
                    orientation_weight=self.orientation_weight,
                )
            except Exception:
                return None, float("inf")
            err = float(np.linalg.norm(self.forward(q)[:3, 3] - T_target[:3, 3]))
            if err < POS_TOL:
                return q, err
        return None, err

    def solve(self, current_joint_deg, target_pose):
        """求解目标位姿。返回 (关节角 deg or None, 位置误差 m, 实际用的目标位姿)。

        契约：
        - 返回 None => 没有可用解，调用方**必须保持上一帧关节角**
        - 返回关节角 => 这一帧该下发的值。**位置误差不保证 < POS_TOL**：
          限速生效时（分支跳变被裁）返回的是裁过的关节角，末端会短暂滞后于
          目标，误差可以超过容差。这是刻意的取舍 —— 关节空间连续比末端精确
          更重要，而且限位附近本来也跟不上。要区分这两种情况看 `rate_limited`
          统计，或比较返回的 err 与 POS_TOL。
        """

        self.n_solve += 1
        target_pose = np.asarray(target_pose, dtype=float).copy()
        if self.reduce_orientation:
            target_pose = align_gripper_azimuth(target_pose)
        T = pose_to_matrix(target_pose)
        current_joint_deg = np.asarray(current_joint_deg, dtype=float)

        q, err = self._try(current_joint_deg, T)
        if q is not None:
            self.n_warm_ok += 1
            jump = float(np.max(np.abs(q - current_joint_deg)))
            if jump > MAX_STEP_DEG:
                # 分支跳变：限速，不拒绝（见 MAX_STEP_DEG 说明）
                self.n_rate_limited += 1
                q = current_joint_deg + np.clip(
                    q - current_joint_deg, -MAX_STEP_DEG, MAX_STEP_DEG)
                err = float(np.linalg.norm(self.forward(q)[:3, 3] - T[:3, 3]))
            return q, err, target_pose

        # 兜底路径：解必须同时满足位置收敛**和**帧间连续。只看位置会放过
        # 分支跳变（实测 171deg）。
        def _continuous(qc):
            return float(np.max(np.abs(qc - current_joint_deg))) <= MAX_FALLBACK_JUMP_DEG

        q, err0 = self._try(np.zeros(len(ARM_JOINTS)), T)
        if q is not None and _continuous(q):
            self.n_zero_ok += 1
            return q, err0, target_pose
        if q is not None:
            self.n_rejected_jump += 1

        best = min(err, err0)
        for _ in range(RETRY_RANDOM_INITS):
            init = np.array([self._rng.uniform(lo, hi) for lo, hi in JOINT_LIMITS_DEG])
            q, e = self._try(init, T)
            if q is not None:
                if _continuous(q):
                    self.n_random_ok += 1
                    return q, e, target_pose
                self.n_rejected_jump += 1
            best = min(best, e)

        self.n_fail += 1
        return None, best, target_pose

    def stats(self) -> dict:
        return {
            "solve": self.n_solve,
            "warm_ok": self.n_warm_ok,
            "zero_ok": self.n_zero_ok,
            "random_ok": self.n_random_ok,
            "fail": self.n_fail,
            "rejected_jump": self.n_rejected_jump,
            "rate_limited": self.n_rate_limited,
            "warm_rate": self.n_warm_ok / max(1, self.n_solve),
            "fail_rate": self.n_fail / max(1, self.n_solve),
        }
