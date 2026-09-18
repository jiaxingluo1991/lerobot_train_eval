"""fake-VLA：输出笛卡尔目标位姿的 dummy 轨迹。

**输出笛卡尔而不是关节角**是刻意的决定。真机上 pi0.5 输出关节角，接上去时
base 锁存要先 FK 一次；dummy 阶段直接给笛卡尔，能让"双原点锁存"这条路径先
独立验证干净，等接真 VLA 时再加 FK 那一步，两个问题是隔离的。

将来接真 VLA 时的注意点（写在这里免得忘）：base 锁存必须 FK **策略发出去的
目标关节角**，不能读仿真/真机的实测关节角 —— 后者带跟踪误差，锁进 base 会
让接管第一帧多出一个非零增量，正好破坏"接管不跳"这个性质。
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R


class FakeVLACartesian:
    """在工作空间内画一条平滑闭合轨迹，姿态跟着缓慢摆动。

    默认参数是扫出来的，不是随手写的。**叠加 VR 增量之后**跑 1000 帧的结果：

    | center | pitch | IK 失败 | jump max | 限位帧 |
    |---|---|---|---|---|
    | (0.30,0,0.20) | 55 | 201 | 35.62deg | 390 |
    | (0.30,0,0.20) | 90 | 0 | 3.36deg | 106 |
    | (0.30,0,0.24) | 75 | 0 | 2.12deg | 136 |
    | **(0.30,0,0.24)** | **90** | **0** | **1.89deg** | **0** |
    | (0.26,0,0.20) | 90 | 147 | 111.01deg | 307 |

    pitch=90（夹爪竖直朝下）是关键：pitch=55 会把 wrist_flex 推到 -95deg 限位，
    然后 shoulder_lift/wrist_flex 互换角色造成分支跳变。竖直朝下也正好是
    桌面抓取的自然构型。中心别往 0.26 以内收（离底座太近，接近奇异）
    也别超 0.39（零位末端就在 x=0.391，那是臂长上限）。
    """

    def __init__(self, center=(0.30, 0.0, 0.24), radius: float = 0.05,
                 z_amp: float = 0.025, period: float = 12.0,
                 pitch_center_deg: float = 90.0, pitch_amp_deg: float = 12.0,
                 roll_amp_deg: float = 20.0,
                 gripper_period: float = 6.0):
        self.center = np.asarray(center, dtype=float)
        self.radius = radius
        self.z_amp = z_amp
        self.period = period
        self.pitch_center = np.deg2rad(pitch_center_deg)
        self.pitch_amp = np.deg2rad(pitch_amp_deg)
        self.roll_amp = np.deg2rad(roll_amp_deg)
        self.gripper_period = gripper_period

    def pose(self, t: float) -> np.ndarray:
        """7 元笛卡尔目标位姿。"""
        w = 2.0 * np.pi / self.period
        pos = np.array([
            self.center[0] + self.radius * np.cos(w * t),
            self.center[1] + self.radius * np.sin(w * t),
            self.center[2] + self.z_amp * np.sin(2 * w * t),
        ])
        # 姿态：pitch 绕 y 摆（夹爪抬头/低头），roll 绕 x 拧。
        # 不给 yaw —— 位置锁死后 SO101 拿不到这一维（雅可比零空间实测可达度
        # 0.02~0.47），给了也只会被 align_gripper_azimuth 改掉。
        rot = R.from_euler("y", self.pitch_center + self.pitch_amp * np.sin(w * t)) * \
              R.from_euler("x", self.roll_amp * np.sin(1.5 * w * t))
        return np.concatenate([pos, rot.as_quat()])

    def gripper(self, t: float) -> float:
        """0~100。方波化的缓变，模拟抓取/释放节奏。"""
        w = 2.0 * np.pi / self.gripper_period
        return float(20.0 + 40.0 * (0.5 - 0.5 * np.cos(w * t)))
