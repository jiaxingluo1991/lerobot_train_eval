"""SO101 VR 接管（笛卡尔层，方案 A）。

模块划分：
- pose_utils          四元数/位姿工具 + align_gripper_azimuth 降维
- takeover_source     接管信号源接口 + dummy 实现（换真 VR 只换这一个类）
- offset_filter       One Euro 增量滤波 + 夹爪指数平滑
- takeover_controller 控制权状态机 + 双向 1.5s 过渡（输出笛卡尔位姿）
- ik_solver           带重试阶梯的 IK + yaw 投影
- fake_vla            dummy VLA，输出笛卡尔轨迹
"""

from .fake_vla import FakeVLACartesian
from .ik_solver import ARM_JOINTS, JOINT_LIMITS_DEG, IKSolver
from .offset_filter import GripperSmoother, OneEuroOffsetFilter
from .pose_utils import (
    IDENTITY_DELTA,
    compose_target,
    compute_delta_pose,
    matrix_to_pose,
    pose_diff,
    pose_to_matrix,
    align_gripper_azimuth,
    gripper_azimuth_error_deg,
    yaw_deg,
)
from .takeover_controller import ControlOutput, SwitchEvent, TakeoverController
from .takeover_source import DummyTakeoverSource, TakeoverSource

__all__ = [
    "ARM_JOINTS", "JOINT_LIMITS_DEG", "IKSolver",
    "IDENTITY_DELTA", "compose_target", "compute_delta_pose",
    "matrix_to_pose", "pose_diff", "pose_to_matrix", "align_gripper_azimuth", "gripper_azimuth_error_deg", "yaw_deg",
    "GripperSmoother", "OneEuroOffsetFilter",
    "ControlOutput", "SwitchEvent", "TakeoverController",
    "DummyTakeoverSource", "TakeoverSource",
    "FakeVLACartesian",
]
