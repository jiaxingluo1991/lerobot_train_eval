"""接管状态机：把 VLA 输出和接管增量合成为一个笛卡尔目标位姿。

对应 astribot 的 `control_base._control_astribot` + `_smooth_transition_*`。
输出笛卡尔位姿，IK 是下游的事 —— 这样状态机本身可以脱离机械臂单独测试。

## 双原点机制（整套方案的核心）

接管**不需要任何初始同步**：
- 源侧在 grip 按下瞬间锁存自己的原点（真 VR = 手柄位姿；dummy = 轨迹相位）
- 机器人侧在同一瞬间锁存 `self.base` = **VLA 最后输出的目标位姿**

两个原点毫无关系。接管第一帧增量恒等于零，所以目标 == base == VLA 最后输出，
末端不动。松手时增量归零，同样连续。

`base` 必须取 VLA 的**目标(desired)**位姿，不是仿真/真机的实测位姿。
astribot 那边是 `get_desired_wbc_pose`（control_base.py:480）。取实测值的话，
跟踪误差会被当成一个非零增量锁进 base，接管第一帧就跳了 —— 跳的幅度正好
等于当时的跟踪误差。

## 双向 1.5s 过渡

原点切换本身是连续的，但**增量在切换瞬间不一定为零**：滤波器可能还带着上一次
session 的残留，或者源侧在按下瞬间就已经有非零输出。所以两个方向都要过渡：
- VLA→VR：把按下瞬间的残留 delta 用 `decay_alpha = min(1, alpha*2)` 在前半段
  衰减到实时 delta，同时整体位姿从 VLA 最后输出 smoothstep 混合到 VR 目标
- VR→VLA：从 VR 最后一帧位姿 Slerp/lerp 到 VLA 输出
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .offset_filter import GripperSmoother, OneEuroOffsetFilter
from .pose_utils import (
    IDENTITY_DELTA,
    blend_delta,
    compose_target,
    interpolate_pose,
    pose_diff,
)

TRANSITION_S = 1.5


@dataclass
class ControlOutput:
    """一帧的控制输出。"""
    pose: np.ndarray            # 7 元笛卡尔目标位姿
    gripper: float              # 0~100
    taking_over: bool
    in_transition: bool
    phase: str                  # "vla" | "vla_to_vr" | "vr" | "vr_to_vla"


@dataclass
class SwitchEvent:
    """一次控制权切换。跳变指标事后从这里读。"""
    t: float
    direction: str              # "vla_to_vr" | "vr_to_vla"
    pose_before: np.ndarray
    pose_after: np.ndarray
    pos_jump_m: float
    rot_jump_deg: float
    delta_at_switch: np.ndarray = field(default_factory=lambda: IDENTITY_DELTA.copy())


class TakeoverController:
    """VLA / VR 接管的控制权状态机。

    每帧调 `step(t, vla_pose, vla_gripper)`，返回该帧应该下发的笛卡尔目标。
    调用方负责 IK 和下发。
    """

    def __init__(self, source, freq: float, filter_min_cutoff: float = 1.5,
                 filter_beta: float = 0.015, gripper_alpha: float = 0.3,
                 transition_s: float = TRANSITION_S):
        self.source = source
        self.freq = freq
        self.transition_s = transition_s
        self._filter_kwargs = dict(min_cutoff=filter_min_cutoff, beta=filter_beta)
        self.filt = OneEuroOffsetFilter(freq, **self._filter_kwargs)
        self.grip_smooth = GripperSmoother(gripper_alpha)

        # 锁存的机器人侧原点（= VLA 最后输出的目标位姿）
        self.base: np.ndarray | None = None
        self.last_taking_over = False

        # VLA->VR 过渡状态
        self._v2r_end_t: float | None = None
        self._v2r_start_pose: np.ndarray | None = None
        self._v2r_start_delta: np.ndarray | None = None
        self._v2r_start_grip: float | None = None
        # VR->VLA 过渡状态
        self._r2v_end_t: float | None = None
        self._r2v_start_pose: np.ndarray | None = None
        self._r2v_start_grip: float | None = None

        self.last_output_pose: np.ndarray | None = None
        self.last_output_grip: float | None = None
        self.switch_events: list[SwitchEvent] = []

    # ------------------------------------------------------------------
    def step(self, t: float, vla_pose, vla_gripper: float) -> ControlOutput:
        """推进一帧。

        vla_pose / vla_gripper 是 fake-VLA 这一帧的输出，**始终要传**，
        哪怕正在接管 —— 因为松手时要以它为过渡终点，而且它一直在跑，
        不能因为接管就冻结（真机上 pi0.5 也是一直在推理）。
        """
        vla_pose = np.asarray(vla_pose, dtype=float)
        self.source.update(t)
        taking_over = self.source.is_taking_over()

        if taking_over:
            out = self._step_vr(t, vla_pose, vla_gripper)
        else:
            out = self._step_vla(t, vla_pose, vla_gripper)

        self.last_taking_over = taking_over
        self.last_output_pose = out.pose.copy()
        self.last_output_grip = out.gripper
        return out

    # ------------------------------------------------------------------
    def _step_vla(self, t: float, vla_pose: np.ndarray, vla_gripper: float) -> ControlOutput:
        """VLA 控制分支。"""
        # 刚从 VR 切回来：启动 VR->VLA 过渡，起点是 VR 的最后一帧输出
        if self.last_taking_over:
            self._r2v_start_pose = self.last_output_pose.copy()
            self._r2v_start_grip = self.last_output_grip
            self._r2v_end_t = t + self.transition_s
            self._v2r_end_t = None
            self._v2r_start_pose = None
            self._v2r_start_delta = None

            pj, rj = pose_diff(self._r2v_start_pose, vla_pose)
            self.switch_events.append(SwitchEvent(
                t=t, direction="vr_to_vla",
                pose_before=self._r2v_start_pose.copy(), pose_after=self._r2v_start_pose.copy(),
                pos_jump_m=0.0, rot_jump_deg=0.0,
                delta_at_switch=self.source.get_delta(),
            ))
            # 记一下过渡要跨越多大的距离（不是跳变，是过渡幅度，两者不能混）
            self.switch_events[-1].transition_span_m = pj      # type: ignore[attr-defined]
            self.switch_events[-1].transition_span_deg = rj    # type: ignore[attr-defined]

        # base 在 VLA 控制期间持续跟随 VLA 输出：接管随时可能发生，
        # base 必须是"接管那一瞬间 VLA 的最后输出"，所以每帧都更新。
        self.base = vla_pose.copy()

        if self._r2v_end_t is not None and t < self._r2v_end_t:
            alpha = 1.0 - (self._r2v_end_t - t) / self.transition_s
            alpha = float(np.clip(alpha, 0.0, 1.0))
            a = alpha * alpha * (3.0 - 2.0 * alpha)     # smoothstep
            pose = interpolate_pose(self._r2v_start_pose, vla_pose, a)
            grip = self._r2v_start_grip * (1 - a) + vla_gripper * a
            return ControlOutput(pose, float(grip), False, True, "vr_to_vla")

        if self._r2v_end_t is not None:
            self._r2v_end_t = None
            self._r2v_start_pose = None
            self._r2v_start_grip = None

        self.grip_smooth.reset(vla_gripper)
        return ControlOutput(vla_pose.copy(), float(vla_gripper), False, False, "vla")

    # ------------------------------------------------------------------
    def _step_vr(self, t: float, vla_pose: np.ndarray, vla_gripper: float) -> ControlOutput:
        """VR 接管分支。"""
        # 刚从 VLA 切过来：锁存 base + 启动 VLA->VR 过渡
        if not self.last_taking_over:
            # 关键：base 取 VLA 最后输出的**目标**位姿。取实测值会把跟踪误差
            # 锁进 base，接管第一帧就跳，跳幅正好等于当时的跟踪误差。
            self.base = vla_pose.copy()

            # 滤波器整体重建，不能沿用上一次 session 的历史（astribot 同样处理）
            self.filt = OneEuroOffsetFilter(self.freq, **self._filter_kwargs)
            self.grip_smooth.reset(vla_gripper)

            raw_delta = self.source.get_delta()
            self._v2r_start_delta = self.filt(raw_delta)
            # 过渡起点必须是**上一帧实际输出的位姿**，不是 vla_pose。
            # 两者在稳态下相同，但如果上一次的 vr_to_vla 过渡还没走完就再次接管
            # （真 VR 上点两下 grip 就会发生），实际输出还在混合途中，
            # 拿 vla_pose 当起点会跳 —— 实测 108.6mm。
            self._v2r_start_pose = (self.last_output_pose.copy()
                                    if self.last_output_pose is not None
                                    else vla_pose.copy())
            self._v2r_start_grip = (self.last_output_grip
                                    if self.last_output_grip is not None
                                    else vla_gripper)
            self._v2r_end_t = t + self.transition_s
            self._r2v_end_t = None
            self._r2v_start_pose = None

            # 跳变指标：接管第一帧的目标 vs **本帧** VLA 输出。双原点机制成立的话
            # 这两个数恒等于 0（增量恒等于零 => 目标 == base == VLA 本帧输出）。
            #
            # 基准是 vla_pose 而不是 _v2r_start_pose（上一帧实际输出），这两者
            # 测的是不同的东西，别混：
            # - 相对 vla_pose：测双原点机制是否成立，是恒等式，必须是 0
            # - 相对上一帧输出：里面含 VLA 自己每帧的位移（1~2mm），永远不是 0，
            #   拿它当"跳变"会把正常运动误判成跳变
            # 过渡的连续性由 _v2r_start_pose 作为过渡起点保证，是另一回事。
            first_target = compose_target(self._v2r_start_delta, self.base)
            pj, rj = pose_diff(vla_pose, first_target)
            self.switch_events.append(SwitchEvent(
                t=t, direction="vla_to_vr",
                pose_before=vla_pose.copy(), pose_after=first_target,
                pos_jump_m=pj, rot_jump_deg=rj,
                delta_at_switch=raw_delta.copy(),
            ))

        raw_delta = self.source.get_delta()
        delta = self.filt(raw_delta)
        grip = self.grip_smooth(self.source.get_gripper())

        if self._v2r_end_t is not None and t < self._v2r_end_t:
            alpha = 1.0 - (self._v2r_end_t - t) / self.transition_s
            alpha = float(np.clip(alpha, 0.0, 1.0))
            a = alpha * alpha * (3.0 - 2.0 * alpha)         # smoothstep
            # 按下瞬间的残留 delta 在前半段(0.75s)衰减掉，保持响应性
            decay = min(1.0, alpha * 2.0)
            d = blend_delta(self._v2r_start_delta, delta, decay)
            vr_target = compose_target(d, self.base)
            pose = interpolate_pose(self._v2r_start_pose, vr_target, a)
            g = self._v2r_start_grip * (1 - a) + grip * a
            if alpha >= 1.0:
                self._v2r_end_t = None
                self._v2r_start_pose = None
                self._v2r_start_delta = None
            return ControlOutput(pose, float(g), True, True, "vla_to_vr")

        if self._v2r_end_t is not None:
            self._v2r_end_t = None
            self._v2r_start_pose = None
            self._v2r_start_delta = None

        return ControlOutput(compose_target(delta, self.base), float(grip), True, False, "vr")

    # ------------------------------------------------------------------
    def switch_summary(self) -> list[dict]:
        """切换事件摘要，写日志用。"""
        out = []
        for e in self.switch_events:
            d = {
                "t": round(e.t, 3),
                "direction": e.direction,
                "pos_jump_m": round(e.pos_jump_m, 6),
                "rot_jump_deg": round(e.rot_jump_deg, 4),
                "delta_pos_norm_m": round(float(np.linalg.norm(e.delta_at_switch[:3])), 6),
            }
            for k in ("transition_span_m", "transition_span_deg"):
                if hasattr(e, k):
                    d[k] = round(getattr(e, k), 4)
            out.append(d)
        return out
