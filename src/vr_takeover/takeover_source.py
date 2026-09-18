"""接管信号源：接口 + dummy 实现。

把"接管信号从哪来"藏在这个接口后面，是为了让将来接真 VR 只是换一个实现类，
而不是改状态机。真 VR 版本要做的是在 `update()` 里读 SharedMemory
（`left_offset` / `gripper_cmd` / `filter_timestamp` / `control_from_VLA`），
其余方法签名不用动。

**增量是相对值，不需要初始同步。** 这是整套方案的核心：
- 源侧在接管起始瞬间锁存自己的原点（真 VR = 手柄当前位姿；dummy = 轨迹相位零点）
- 机器人侧锁存自己的原点（VLA 最后输出的目标位姿）
两个原点毫无关系，绝对位姿从头到尾没被用过。所以操作员手在任意姿态按下 grip、
机械臂待在任意位置，接上去都不跳 —— 因为接管第一帧的增量恒等于零。
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
from scipy.spatial.transform import Rotation as R

from .pose_utils import IDENTITY_DELTA, compute_delta_pose


class TakeoverSource(Protocol):
    """接管信号源。主循环每帧调一次 update()，然后查询三个状态。"""

    def update(self, t: float) -> None:
        """推进到时刻 t（秒，主循环时钟）。"""

    def is_taking_over(self) -> bool:
        """True = 接管中（对应 astribot 的 control_from_VLA == False）。"""

    def get_delta(self) -> np.ndarray:
        """7 元增量 [dx,dy,dz,qx,qy,qz,qw]，相对接管起始点。

        未接管时必须返回 IDENTITY_DELTA —— 状态机依赖这个来做松手后的平滑归零。
        """

    def get_gripper(self) -> float:
        """夹爪目标 0~100。**绝对值，不是增量**（真 VR 是 trigger 0~255 直接映射）。"""


class DummyTakeoverSource:
    """按时间表触发接管的 dummy 源，用来在没有 VR 硬件时验证整条链路。

    为什么用时间表而不是键盘：可复现、可写进日志事后核对。手按键每次时序都不一样，
    没法比较两次跑的跳变指标。

    接管期间的手部轨迹是小幅正弦：位置在 xz 平面画椭圆，姿态绕 y（pitch）
    和绕自身指向（roll）各摆一点。**故意也加了 yaw 分量** —— 降维那一层必须
    在有 yaw 输入的情况下证明自己работает，喂零输入等于没测。

    幅度刻意小（默认 ±3cm / ±12deg）：目标一旦出工作空间，IK 就全帧失败，
    测出来的只是"IK 够不够得到"，不是接管逻辑对不对。
    """

    def __init__(
        self,
        schedule: list[tuple[float, float]],
        pos_amp: float = 0.03,
        rot_amp_deg: float = 12.0,
        yaw_amp_deg: float = 10.0,
        period: float = 4.0,
        gripper_idle: float = 30.0,
        gripper_amp: float = 35.0,
    ):
        """schedule: [(接管开始秒, 接管结束秒), ...]，按时间升序，不重叠。"""
        self.schedule = sorted(schedule)
        self.pos_amp = pos_amp
        self.rot_amp = np.deg2rad(rot_amp_deg)
        self.yaw_amp = np.deg2rad(yaw_amp_deg)
        self.period = period
        self.gripper_idle = gripper_idle
        self.gripper_amp = gripper_amp

        self._taking_over = False
        self._delta = IDENTITY_DELTA.copy()
        self._gripper = gripper_idle
        self._init_pose: np.ndarray | None = None   # 锁存的"手柄"起始位姿
        self._session_count = 0

    # -- 虚拟手柄的绝对位姿。真 VR 里这是 vr_joy 读出来的东西。 --
    def _hand_pose(self, t: float) -> np.ndarray:
        """虚拟手柄在自己坐标系下的绝对位姿。

        故意给一个非零的常数偏置和非单位的初始姿态：如果代码里某处偷懒
        假设了"手柄从原点/单位姿态开始"，这里就会暴露出来。
        """
        w = 2.0 * np.pi / self.period
        pos = np.array([
            0.7 + self.pos_amp * np.sin(w * t),
            -0.3 + self.pos_amp * 0.5 * np.sin(2 * w * t),
            1.1 + self.pos_amp * np.cos(w * t),
        ])
        rot = R.from_euler(
            "xyz",
            [
                self.rot_amp * np.sin(w * t),          # roll
                self.rot_amp * 0.8 * np.cos(w * t),    # pitch
                self.yaw_amp * np.sin(0.7 * w * t),    # yaw —— 必须留着，用来验证降维
            ],
        ) * R.from_euler("y", 35, degrees=True)        # 非单位初始姿态
        return np.concatenate([pos, rot.as_quat()])

    def update(self, t: float) -> None:
        active = any(t0 <= t < t1 for t0, t1 in self.schedule)

        if active and not self._taking_over:
            # 触发接管：锁存当前"手柄"位姿作为增量原点
            self._init_pose = self._hand_pose(t)
            self._taking_over = True
            self._session_count += 1
        elif not active and self._taking_over:
            # 释放：增量归零，交给状态机的过渡逻辑平滑衰减
            self._taking_over = False
            self._init_pose = None
            self._delta = IDENTITY_DELTA.copy()

        if self._taking_over:
            self._delta = compute_delta_pose(self._init_pose, self._hand_pose(t))
            # 夹爪：绝对值，模拟 trigger 连续按压
            w = 2.0 * np.pi / self.period
            self._gripper = float(
                np.clip(self.gripper_idle + self.gripper_amp * (0.5 - 0.5 * np.cos(w * t)), 0.0, 100.0)
            )
        else:
            self._delta = IDENTITY_DELTA.copy()

    def is_taking_over(self) -> bool:
        return self._taking_over

    def get_delta(self) -> np.ndarray:
        return self._delta.copy()

    def get_gripper(self) -> float:
        return self._gripper

    @property
    def session_count(self) -> int:
        return self._session_count
