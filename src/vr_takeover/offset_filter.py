"""增量滤波：One Euro。

astribot 那边 Kalman / One Euro 两选一（`vr_filter_type`）。这里只实现 One Euro：
它不需要速度输入，而 dummy 源没有 twist 话题；Kalman 那套的价值在于能吃 VR 的
角速度观测，没有速度输入时它退化得跟 One Euro 差不多，先不背这个复杂度。

One Euro 的关键性质：截止频率随信号速度自适应（`cutoff = min_cutoff + beta*|dx|`）。
慢速时截止低、抖动压得狠；快速时截止高、跟随不拖。固定低通做不到这一点，
要么慢速抖要么快速拖。

**滤波器在每次新的接管 session 开始时必须重建**（astribot 也是这么做的）。
沿用上一次 session 的历史会让接管第一帧的输出被上次松手前的状态污染，
而接管第一帧的增量本该恒等于零 —— 这正是"接管不跳"依赖的前提。
"""

from __future__ import annotations

import numpy as np

from .pose_utils import IDENTITY_DELTA, nlerp_quat


class _LowPass:
    def __init__(self):
        self.y_prev: np.ndarray | None = None

    def __call__(self, x: np.ndarray, alpha: float) -> np.ndarray:
        if self.y_prev is None:
            self.y_prev = np.asarray(x, dtype=float).copy()
        else:
            self.y_prev = alpha * np.asarray(x, dtype=float) + (1 - alpha) * self.y_prev
        return self.y_prev.copy()


class OneEuroOffsetFilter:
    """对 7 元增量滤波：位置逐轴 One Euro，姿态用 nlerp 做自适应插值。

    姿态不能像位置那样逐分量低通 —— 四元数分量独立滤波会滤出非单位四元数，
    归一化之后的结果不等于"姿态低通"。改成把 alpha 当 nlerp 系数用，
    等价于在球面上做一阶低通。
    """

    def __init__(self, freq: float, min_cutoff: float = 1.5, beta: float = 0.015,
                 d_cutoff: float = 1.0):
        self.freq = freq
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self) -> None:
        """重置全部内部状态。新 session 开始时调用。"""
        self._x_lp = _LowPass()
        self._dx_lp = _LowPass()
        self._x_prev: np.ndarray | None = None
        self._q_prev: np.ndarray | None = None

    @staticmethod
    def _alpha(cutoff: float, freq: float) -> float:
        tau = 1.0 / (2.0 * np.pi * cutoff)
        te = 1.0 / freq
        return 1.0 / (1.0 + tau / te)

    def __call__(self, delta) -> np.ndarray:
        delta = np.asarray(delta, dtype=float)
        pos, quat = delta[:3], delta[3:]

        # --- 位置：标准 One Euro ---
        if self._x_prev is None:
            dx = np.zeros(3)
        else:
            dx = (pos - self._x_prev) * self.freq
        self._x_prev = pos.copy()

        dx_hat = self._dx_lp(dx, self._alpha(self.d_cutoff, self.freq))
        cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(dx_hat))
        pos_hat = self._x_lp(pos, self._alpha(cutoff, self.freq))

        # --- 姿态：同一个自适应 alpha，走球面插值 ---
        if self._q_prev is None:
            quat_hat = quat.copy()
        else:
            quat_hat = nlerp_quat(self._q_prev, quat, self._alpha(cutoff, self.freq))
        self._q_prev = quat_hat.copy()

        return np.concatenate([pos_hat, quat_hat])


class GripperSmoother:
    """夹爪的固定系数指数平滑。

    astribot 用固定 alpha=0.3，不走 Kalman/One Euro —— 夹爪是标量、量程 0~100、
    对相位滞后不敏感，自适应截止频率在这儿没有收益。照搬。
    """

    def __init__(self, alpha: float = 0.3):
        self.alpha = alpha
        self.value: float | None = None

    def reset(self, value: float | None = None) -> None:
        self.value = value

    def __call__(self, target: float) -> float:
        if self.value is None:
            self.value = float(target)
        else:
            self.value = self.alpha * float(target) + (1 - self.alpha) * self.value
        return self.value
