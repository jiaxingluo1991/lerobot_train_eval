"""位姿/四元数工具。

约定（和 meta_astribot_eval 一致，换约定必炸）：
- 位姿表示为 7 元 list/array: [x, y, z, qx, qy, qz, qw]，**scalar-last**
- 增量（delta）同样 7 元，其中旋转部分是"当前相对锁存起点"的旋转
- 恒等增量 = [0, 0, 0, 0, 0, 0, 1]
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R

IDENTITY_DELTA = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])


def quat_mul(q1, q2) -> np.ndarray:
    """四元数乘法，scalar-last。等价于 astribot 的 quatdot(q1, q2)。

    语义：先施加 q2 再施加 q1（R(q1@q2) = R(q1) @ R(q2)）。
    组合目标位姿时用 quat_mul(delta_quat, base_quat)，顺序不能反。
    """
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ])


def nlerp_quat(q0, q1, alpha: float) -> np.ndarray:
    """归一化线性插值。比 Slerp 快，小角度间隔下精度足够（astribot 在 250Hz 用的就是这个）。

    先做符号对齐，否则会走远弧（180deg 的另一侧）。
    """
    q0 = np.asarray(q0, dtype=float)
    q1 = np.asarray(q1, dtype=float)
    if np.dot(q0, q1) < 0:
        q1 = -q1
    q = q0 * (1.0 - alpha) + q1 * alpha
    n = np.linalg.norm(q)
    return q0.copy() if n < 1e-12 else q / n


def slerp_quat(q0, q1, alpha: float) -> np.ndarray:
    """真 Slerp。过渡期（1.5s，角度可能很大）用这个，nlerp 在大角度下角速度不均匀。"""
    q0 = np.asarray(q0, dtype=float)
    q1 = np.asarray(q1, dtype=float)
    if np.dot(q0, q1) < 0:
        q1 = -q1
    dot = float(np.clip(np.dot(q0, q1), -1.0, 1.0))
    if dot > 0.9995:            # 几乎同向，Slerp 分母趋零，退化成 nlerp
        return nlerp_quat(q0, q1, alpha)
    theta = np.arccos(dot)
    s = np.sin(theta)
    return (np.sin((1 - alpha) * theta) * q0 + np.sin(alpha * theta) * q1) / s


def interpolate_pose(p0, p1, alpha: float) -> np.ndarray:
    """7 元位姿插值：位置线性，姿态 Slerp。"""
    out = np.empty(7)
    out[:3] = np.asarray(p0[:3]) * (1 - alpha) + np.asarray(p1[:3]) * alpha
    out[3:] = slerp_quat(p0[3:], p1[3:], alpha)
    return out


def blend_delta(d0, d1, alpha: float) -> np.ndarray:
    """两个增量之间插值。用于把接管瞬间的残留 delta 平滑衰减到实时 delta。"""
    out = np.empty(7)
    out[:3] = np.asarray(d0[:3]) * (1 - alpha) + np.asarray(d1[:3]) * alpha
    out[3:] = nlerp_quat(d0[3:], d1[3:], alpha)
    return out


def compose_target(delta, base) -> np.ndarray:
    """把增量叠加到锁存基准上，得到目标位姿。

    位置相加、姿态左乘 —— 和 astribot `_control_astribot` 的
    `base[:3] + delta[:3]` + `quatdot(delta[3:], base[3:])` 完全一致。

    注意位置是**世界系相加**而不是绕 base 姿态旋转后相加：这是原实现的选择，
    意味着操作员手往世界 +x 推，末端就往世界 +x 走，与机械臂当前朝向无关。
    直觉上更好用，也让位置和姿态两条链解耦。
    """
    out = np.empty(7)
    out[:3] = np.asarray(base[:3]) + np.asarray(delta[:3])
    out[3:] = quat_mul(delta[3:], base[3:])
    return out


def compute_delta_pose(init_pose, curr_pose) -> np.ndarray:
    """当前位姿相对锁存起点的增量。

    对应 astribot 的 compute_delta_pose_full_vr：位置直接相减，
    姿态取 `curr_R @ init_R.T`（世界系下的相对旋转，不是 body 系）。
    """
    init_pose = np.asarray(init_pose, dtype=float)
    curr_pose = np.asarray(curr_pose, dtype=float)
    out = np.empty(7)
    out[:3] = curr_pose[:3] - init_pose[:3]
    R_init = R.from_quat(init_pose[3:]).as_matrix()
    R_curr = R.from_quat(curr_pose[3:]).as_matrix()
    out[3:] = R.from_matrix(R_curr @ R_init.T).as_quat()
    return out


def align_gripper_azimuth(pose) -> np.ndarray:
    """SO101 的姿态降维：把夹爪指向的**方位角**对齐到位置的方位角。

    ## 为什么是这个操作，而不是"投影掉世界 z 的旋转分量"

    我一开始写的是后者（取 ZYX Euler 第一角、左乘 Rz(-psi)），是错的：那个角
    取的是 **body-x** 轴的方位角，而 SO101 夹爪的指向是 **body-z**
    （实测 wrist_roll 转动时只有 body-z 不变，dot=1.0000；body-x/y 都跟着转）。
    零位时 body-x 的方位角是 90deg，所以那个投影会把整个姿态拧掉 88deg —— 不是
    去掉不可达的维度，是把姿态搞烂。实测 IK 收敛率因此掉到 0/48。

    正确的降维要从机构出发：位置一旦定死，`shoulder_pan` 就被位置的方位角占用了，
    而它是唯一绕竖直轴的关节 —— 所以夹爪指向的方位角**不是自由变量，它由位置决定**。
    与其给 IK 一个它满足不了的方位角让它去和位置抢权重，不如直接把目标姿态的方位角
    改成位置本来就要求的那个值。剩下的 pitch（指向的仰角）和 roll（绕指向自转）
    完整保留，这两维机构给得起。

    实测对比（50Hz 跑 1200 帧，ow=0.005）：
    | 方案 | 收敛 | 帧间跳变 max | 指向误差 | roll 误差 |
    |---|---|---|---|---|
    | 原样喂 6-DOF 目标 | 347/1200 | 41.56deg | 5.0deg avg | - |
    | 方位角对齐（本函数） | 1200/1200 | 2.07deg | 2.77deg avg | 0.07deg avg |

    roll 误差 0.07deg 印证了雅可比零空间分析的结论：位置锁死后 roll 可达度 0.9997，
    是白给的一维。

    ## 退化情况

    位置接近竖直轴（x,y 都趋零）时位置方位角无定义；夹爪指向接近竖直时指向方位角
    无定义。两种情况都直接原样返回 —— 此时方位角本身没有意义，硬对齐会引入噪声。
    """
    p = np.asarray(pose, dtype=float).copy()
    if np.hypot(p[0], p[1]) < 1e-4:
        return p
    Rm = R.from_quat(p[3:]).as_matrix()
    d = Rm[:, 2]                                  # 夹爪指向 = body-z
    if np.hypot(d[0], d[1]) < 1e-4:
        return p
    dphi = np.arctan2(p[1], p[0]) - np.arctan2(d[1], d[0])
    p[3:] = R.from_matrix(R.from_euler("z", dphi).as_matrix() @ Rm).as_quat()
    return p


def gripper_azimuth_error_deg(pose) -> float:
    """夹爪指向方位角 与 位置方位角 的差，deg。降维是否生效的诊断量。"""
    p = np.asarray(pose, dtype=float)
    d = R.from_quat(p[3:]).as_matrix()[:, 2]
    if np.hypot(p[0], p[1]) < 1e-4 or np.hypot(d[0], d[1]) < 1e-4:
        return 0.0
    e = np.arctan2(p[1], p[0]) - np.arctan2(d[1], d[0])
    return float(np.rad2deg(np.arctan2(np.sin(e), np.cos(e))))


def yaw_deg(q) -> float:
    """绕世界 z 的分量，单位 deg。诊断/验证用。"""
    Rm = R.from_quat(np.asarray(q, dtype=float)).as_matrix()
    return float(np.rad2deg(np.arctan2(Rm[1, 0], Rm[0, 0])))


def pose_to_matrix(pose) -> np.ndarray:
    """7 元位姿 -> 4x4 齐次矩阵（placo IK 要这个）。"""
    T = np.eye(4)
    T[:3, :3] = R.from_quat(np.asarray(pose[3:], dtype=float)).as_matrix()
    T[:3, 3] = np.asarray(pose[:3], dtype=float)
    return T


def matrix_to_pose(T) -> np.ndarray:
    """4x4 齐次矩阵 -> 7 元位姿。"""
    out = np.empty(7)
    out[:3] = T[:3, 3]
    out[3:] = R.from_matrix(T[:3, :3]).as_quat()
    return out


def pose_diff(p0, p1) -> tuple[float, float]:
    """两个位姿的差异：(位置距离 m, 姿态夹角 deg)。跳变检测用。"""
    dp = float(np.linalg.norm(np.asarray(p1[:3]) - np.asarray(p0[:3])))
    q0 = np.asarray(p0[3:], dtype=float)
    q1 = np.asarray(p1[3:], dtype=float)
    if np.dot(q0, q1) < 0:
        q1 = -q1
    ang = 2.0 * np.arccos(float(np.clip(abs(np.dot(q0, q1)), 0.0, 1.0)))
    return dp, float(np.rad2deg(ang))
