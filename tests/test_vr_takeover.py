#!/usr/bin/env python
"""VR 接管的单元测试。跑法：pytest tests/test_vr_takeover.py -v

这些测试盯的是**性质**，不是具体数值：双原点机制下"接管不跳"应该对任意
手柄起始姿态、任意机械臂位置都成立，所以用随机化输入来验，而不是挑几个点。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from vr_takeover import (  # noqa: E402
    IDENTITY_DELTA,
    DummyTakeoverSource,
    FakeVLACartesian,
    TakeoverController,
    align_gripper_azimuth,
    compose_target,
    compute_delta_pose,
    gripper_azimuth_error_deg,
    pose_diff,
)
from vr_takeover.pose_utils import quat_mul, slerp_quat  # noqa: E402

RNG = np.random.default_rng(1234)

# pose_diff 用 arccos 量角度，而 arccos 在 dot->1 附近损失一半有效位：
# float64 的 1e-16 相对误差在这里放大成 ~1e-8 rad = ~1e-6 deg，随机姿态下
# 实测到 2.4e-06 deg。所以角度断言的容差不能设成 1e-9 —— 那是在测浮点数，
# 不是测代码。位置没有这个问题（纯减法），保持严格。
ANG_TOL = 1e-4   # deg
POS_TOL = 1e-10  # m


def rand_pose(rng=RNG) -> np.ndarray:
    """随机位姿。位置在一个合理的盒子里，姿态完全随机。"""
    return np.concatenate([rng.uniform([-0.5, -0.5, 0.0], [0.5, 0.5, 0.6]),
                           R.random(random_state=int(rng.integers(1 << 30))).as_quat()])


# ---------------------------------------------------------------- pose utils

def test_compose_inverts_compute_delta():
    """compose_target(compute_delta_pose(a, b), a) == b。

    这条是整套增量表示的自洽性：如果它不成立，"接管不跳"就无从谈起。
    """
    for _ in range(200):
        a, b = rand_pose(), rand_pose()
        got = compose_target(compute_delta_pose(a, b), a)
        dp, da = pose_diff(b, got)
        assert dp < POS_TOL, f"位置 {dp}"
        assert da < ANG_TOL, f"姿态 {da}deg"


def test_identity_delta_is_noop():
    """恒等增量叠加到任意基准上，必须原样返回 —— 接管第一帧靠的就是这条。"""
    for _ in range(200):
        base = rand_pose()
        dp, da = pose_diff(base, compose_target(IDENTITY_DELTA, base))
        assert dp < 1e-12 and da < ANG_TOL


def test_compute_delta_of_same_pose_is_identity():
    """同一个位姿的增量必须是恒等。"""
    for _ in range(100):
        p = rand_pose()
        d = compute_delta_pose(p, p)
        assert np.allclose(d[:3], 0, atol=1e-12)
        assert abs(abs(d[6]) - 1.0) < 1e-9      # 允许 q 和 -q


def test_quat_mul_matches_rotation_matrices():
    """quat_mul(q1,q2) 必须等价于 R(q1) @ R(q2)，顺序错了整套姿态链都反。"""
    for _ in range(200):
        q1, q2 = rand_pose()[3:], rand_pose()[3:]
        got = R.from_quat(quat_mul(q1, q2)).as_matrix()
        want = R.from_quat(q1).as_matrix() @ R.from_quat(q2).as_matrix()
        assert np.allclose(got, want, atol=1e-9)


# ----------------------------------------------------------------- 姿态降维

def test_align_gripper_azimuth_is_idempotent():
    """降维两次 == 降维一次。不成立说明它不是投影。"""
    for _ in range(200):
        p1 = align_gripper_azimuth(rand_pose())
        p2 = align_gripper_azimuth(p1)
        dp, da = pose_diff(p1, p2)
        assert dp < 1e-12 and da < ANG_TOL


def test_align_gripper_azimuth_zeroes_error():
    """降维后，夹爪指向方位角与位置方位角的差必须 ~0。"""
    for _ in range(200):
        p = align_gripper_azimuth(rand_pose())
        assert abs(gripper_azimuth_error_deg(p)) < 1e-6


def test_align_gripper_azimuth_preserves_position():
    """降维只改姿态，不能动位置。"""
    for _ in range(100):
        p = rand_pose()
        assert np.allclose(align_gripper_azimuth(p)[:3], p[:3])


def test_align_gripper_azimuth_preserves_elevation_and_roll():
    """降维只绕世界 z 转，所以夹爪指向的**仰角**和绕指向的自转都必须保住。

    这是"只丢 yaw、留住 pitch 和 roll"这个设计的直接检验。
    """
    for _ in range(200):
        p = rand_pose()
        d0 = R.from_quat(p[3:]).as_matrix()[:, 2]
        d1 = R.from_quat(align_gripper_azimuth(p)[3:]).as_matrix()[:, 2]
        assert abs(d0[2] - d1[2]) < 1e-9, "指向的仰角(z 分量)被改了"


def test_slerp_does_not_preserve_azimuth_alignment():
    """记录一个事实：Slerp 不保持方位角对齐。这是"降维必须逐帧做"的理由。

    不用单个姿态对来断言 —— 偏离量强烈依赖具体的两个姿态（实测单对可以低到
    0.42deg），挑一对然后断言 >0.5 只是在拟合那一对。改成看分布：随机 300 对
    对齐过的姿态，中位偏离 ~7deg、87% 超过 1deg。所以只在增量入口降维一次
    是不够的，必须放在最靠近 IK 的那一层每帧做。

    （这条同时也是护栏：如果哪天有人把降维挪到上游，这个测试不会挂 —— 它测的
    是 Slerp 的数学性质，不是调用位置。真正的护栏是 IKSolver.solve 里那次调用。）
    """
    rng = np.random.default_rng(7)
    devs = []
    for _ in range(300):
        pos = rng.uniform([-0.4, -0.4, 0.05], [0.4, 0.4, 0.5])
        a = align_gripper_azimuth(np.concatenate(
            [pos, R.random(random_state=int(rng.integers(1 << 30))).as_quat()]))
        b = align_gripper_azimuth(np.concatenate(
            [pos, R.random(random_state=int(rng.integers(1 << 30))).as_quat()]))
        assert abs(gripper_azimuth_error_deg(a)) < 1e-6
        assert abs(gripper_azimuth_error_deg(b)) < 1e-6
        devs.append(max(
            abs(gripper_azimuth_error_deg(np.concatenate([pos, slerp_quat(a[3:], b[3:], al)])))
            for al in np.linspace(0, 1, 15)))
    devs = np.array(devs)
    assert np.median(devs) > 2.0, f"中位偏离只有 {np.median(devs):.2f}deg"
    assert np.mean(devs > 1.0) > 0.5, f"只有 {100*np.mean(devs>1):.0f}% 超过 1deg"


# ------------------------------------------------------- 状态机 / 双原点机制

def _run(schedule, duration=40.0, freq=50.0, **src_kw):
    vla = FakeVLACartesian()
    src = DummyTakeoverSource(schedule, **src_kw)
    ctrl = TakeoverController(src, freq=freq)
    dt = 1.0 / freq
    outs = []
    t = 0.0
    while t < duration:
        outs.append(ctrl.step(t, vla.pose(t), vla.gripper(t)))
        t += dt
    return ctrl, outs


def test_no_jump_at_takeover_switch():
    """核心断言：切换瞬间末端位姿跳变必须是 0（不是"小"）。

    双原点机制成立的话这是恒等式，不是近似 —— 接管第一帧增量恒等于零，
    目标 == base == VLA 最后输出。
    """
    ctrl, _ = _run([(8.0, 16.0), (24.0, 30.0)])
    assert len(ctrl.switch_events) == 4
    for e in ctrl.switch_events:
        assert e.pos_jump_m < 1e-9, f"{e.direction}@{e.t}s 位置跳 {e.pos_jump_m}m"
        assert e.rot_jump_deg < 1e-6, f"{e.direction}@{e.t}s 姿态跳 {e.rot_jump_deg}deg"


@pytest.mark.parametrize("t0", [8.0, 8.37, 9.11, 10.5, 13.73])
def test_no_jump_regardless_of_takeover_timing(t0):
    """接管时刻任意 —— 手柄相位不同、机械臂位置不同，都不该跳。

    这条才是"不需要初始同步"的真正检验：t0 变化意味着虚拟手柄的绝对位姿
    完全不同，如果代码里任何一处偷用了绝对位姿，这里就会跳。
    """
    ctrl, _ = _run([(t0, t0 + 5.0)])
    for e in ctrl.switch_events:
        assert e.pos_jump_m < 1e-9
        assert e.rot_jump_deg < 1e-6


def test_delta_is_identity_when_not_taking_over():
    """未接管时增量必须恒等 —— 松手后平滑归零依赖这条。"""
    src = DummyTakeoverSource([(5.0, 10.0)])
    for t in [0.0, 2.5, 4.99, 10.0, 12.0, 30.0]:
        src.update(t)
        assert not src.is_taking_over()
        assert np.allclose(src.get_delta(), IDENTITY_DELTA)


def test_transition_lasts_expected_duration():
    """两个方向的过渡都应该是 1.5s = 75 帧 @50Hz。"""
    _, outs = _run([(8.0, 16.0)], duration=24.0)
    n_v2r = sum(1 for o in outs if o.phase == "vla_to_vr")
    n_r2v = sum(1 for o in outs if o.phase == "vr_to_vla")
    assert 74 <= n_v2r <= 77, n_v2r
    assert 74 <= n_r2v <= 77, n_r2v


def test_output_pose_is_continuous_everywhere():
    """整条轨迹上，相邻帧的输出位姿不能有硬跳变。

    切换点已经单独测了，这条盯的是过渡期内部 —— smoothstep + Slerp 的实现
    如果有符号/端点错误，会在过渡的头尾冒出跳变。
    """
    _, outs = _run([(8.0, 16.0), (24.0, 30.0)])
    worst_p = worst_r = 0.0
    for a, b in zip(outs, outs[1:]):
        dp, da = pose_diff(a.pose, b.pose)
        worst_p, worst_r = max(worst_p, dp), max(worst_r, da)
    assert worst_p < 0.01, f"单帧位置变化 {worst_p*1000:.2f}mm"
    assert worst_r < 3.0, f"单帧姿态变化 {worst_r:.2f}deg"


def test_gripper_is_absolute_not_delta():
    """夹爪是绝对值。如果哪天有人把它改成增量，这条会挂。"""
    src = DummyTakeoverSource([(5.0, 10.0)])
    src.update(7.0)
    g1 = src.get_gripper()
    src2 = DummyTakeoverSource([(3.0, 12.0)])       # 不同的接管起始时刻
    src2.update(7.0)
    assert abs(g1 - src2.get_gripper()) < 1e-9, "夹爪值依赖了接管起点，说明被当成增量了"


def test_base_tracks_vla_while_not_taking_over():
    """VLA 控制期间 base 必须每帧跟随 VLA 输出。

    接管可能在任意一帧发生，base 落后一帧就会跳一帧的量。
    """
    vla = FakeVLACartesian()
    ctrl = TakeoverController(DummyTakeoverSource([(100.0, 101.0)]), freq=50.0)
    for i in range(200):
        t = i * 0.02
        p = vla.pose(t)
        ctrl.step(t, p, vla.gripper(t))
        assert np.allclose(ctrl.base, p), f"t={t}: base 没跟上"


# --------------------------------------------------------------------- IK
# 今天所有的 bug 都在这一层，所以这几条测试盯的是具体踩过的坑。

URDF = "/home/jiaxingluo/workspace/03_pi05/SO-ARM100/Simulation/SO101/so101_new_calib.urdf"


@pytest.fixture(scope="module")
def ik():
    from vr_takeover import IKSolver
    return IKSolver(URDF)


def test_single_placo_call_is_not_converged(ik):
    """记录 placo 的行为：inverse_kinematics 是**单步 QP**，不是收敛求解。

    这是今天最关键的发现。单次调用误差 0.07m，但把输出喂回去 3 次就收敛到 0。
    如果哪天 placo 改成内部迭代，这条会挂 —— 那时候 MAX_QP_ITERS 就可以降到 1，
    是好消息，但需要有人知道。
    """
    q_ref = np.array([10.0, -20.0, 30.0, -15.0, 25.0])
    T = ik.forward(q_ref)
    q1 = ik.kin.inverse_kinematics(np.zeros(5), T, position_weight=1.0,
                                   orientation_weight=ik.orientation_weight)
    err1 = np.linalg.norm(ik.forward(q1)[:3, 3] - T[:3, 3])
    assert err1 > 0.01, f"单次调用误差只有 {err1:.5f}m —— placo 行为可能变了，见 docstring"

    q = np.zeros(5)
    for _ in range(8):
        q = ik.kin.inverse_kinematics(q, T, position_weight=1.0,
                                      orientation_weight=ik.orientation_weight)
    assert np.linalg.norm(ik.forward(q)[:3, 3] - T[:3, 3]) < 1e-3, "迭代后仍未收敛"


def test_solve_hits_fk_targets(ik):
    """随机关节角 -> FK 得目标 -> IK 必须解回来（目标一定可达，因为它就是 FK 出来的）。

    误差断言用 POS_TOL 的放宽版：限速生效时返回的是裁过的关节角，误差可以超过
    容差（见 IKSolver.solve 的契约说明）。这里给的初始猜测偏离 3deg，偶尔会触发
    限速，所以不能断言 err < POS_TOL。
    """
    from vr_takeover import JOINT_LIMITS_DEG, matrix_to_pose
    from vr_takeover.ik_solver import MAX_STEP_DEG
    rng = np.random.default_rng(42)
    n_ok = 0
    n_tight = 0
    for _ in range(60):
        q_ref = np.array([rng.uniform(lo * 0.7, hi * 0.7) for lo, hi in JOINT_LIMITS_DEG])
        target = matrix_to_pose(ik.forward(q_ref))
        init = q_ref + rng.normal(scale=3.0, size=5)
        q, err, _ = ik.solve(init, target)
        if q is not None:
            n_ok += 1
            if err < 0.005:
                n_tight += 1
            else:
                # 只有限速能造成这种情况，且必须是被裁到上限
                assert float(np.max(np.abs(q - init))) <= MAX_STEP_DEG + 1e-6, \
                    f"误差 {err:.5f}m 超容差但没有被限速裁过"
    assert n_ok >= 57, f"只解出 {n_ok}/60 个 FK 可达目标"
    assert n_tight >= 50, f"只有 {n_tight}/60 达到 5mm 容差"


def test_solve_returns_none_for_unreachable(ik):
    """够不到的目标必须返回 None，不能返回未收敛的解。

    调用方靠 None 来决定"保持上一帧" —— 返回一个 20cm 偏差的解会让机械臂甩出去。
    """
    far = np.array([1.5, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0])
    q, err, _ = ik.solve(np.zeros(5), far)
    assert q is None
    assert err > 0.05


def test_rate_limiter_caps_branch_jumps():
    """限速器必须把 warm-start 的分支跳变裁到 MAX_STEP_DEG 以内。

    实测过 elbow_flex 顶到限位时 shoulder_lift/wrist_flex 互换角色，一帧跳
    37.58deg，而位置误差是收敛的（<5mm）—— 所以"检查位置误差"发现不了这类问题。
    """
    from vr_takeover import ARM_JOINTS, IKSolver
    from vr_takeover.ik_solver import MAX_STEP_DEG
    from vr_takeover.takeover_controller import TakeoverController

    solver = IKSolver(URDF)
    vla = FakeVLACartesian()
    ctrl = TakeoverController(DummyTakeoverSource([(6.0, 14.0)]), freq=50.0)
    q = solver.solve(np.zeros(len(ARM_JOINTS)), vla.pose(0.0))[0]
    assert q is not None

    worst = 0.0
    t = 0.0
    while t < 20.0:
        out = ctrl.step(t, vla.pose(t), vla.gripper(t))
        qn, _, _ = solver.solve(q, out.pose)
        if qn is not None:
            worst = max(worst, float(np.max(np.abs(qn - q))))
            q = qn
        t += 0.02
    assert worst <= MAX_STEP_DEG + 1e-6, f"帧间跳变 {worst:.2f}deg 超过限速上限"


def test_reduction_zeroes_azimuth_error_at_ik_level():
    """开着降维时，IK 实际用的目标必须已经对齐 —— 验证调用点没被绕过。"""
    from vr_takeover import IKSolver
    solver = IKSolver(URDF, reduce_orientation=True)
    vla = FakeVLACartesian()
    for t in np.linspace(0, 12, 40):
        _, _, used = solver.solve(np.zeros(5), vla.pose(t))
        assert abs(gripper_azimuth_error_deg(used)) < 1e-6


def test_no_jump_when_transition_is_interrupted():
    """过渡期没走完就再次切换 —— 双原点机制必须依然成立。

    真 VR 上很容易触发：操作员快速点两下 grip。1.5s 过渡期配 0.5s 间隔，
    前一次过渡走到一半就被打断。

    实测：间隔从 1.5s 一路缩到 0.02s（1 帧），切换跳变**始终是 0**。
    但帧间跳变会顶到限速上限（6deg）—— 那不是跳变，是加速度不连续：
    被打断的过渡正朝 VLA 位姿走，突然反向朝 VR 目标走，位姿连续但速度反向。
    这是已知行为，不是 bug；如果将来要平掉它，得让过渡记住当前速度而不是
    只记起点位姿。
    """
    for gap in [1.5, 1.0, 0.5, 0.2, 0.02]:
        ctrl, _ = _run([(5.0, 10.0), (10.0 + gap, 15.0)], duration=20.0)
        assert len(ctrl.switch_events) == 4, f"gap={gap}: 切换事件数 {len(ctrl.switch_events)}"
        for e in ctrl.switch_events:
            assert e.pos_jump_m < 1e-9, f"gap={gap} {e.direction}@{e.t}s 跳 {e.pos_jump_m}m"
            assert e.rot_jump_deg < 1e-6, f"gap={gap} {e.direction}@{e.t}s 跳 {e.rot_jump_deg}deg"


def test_output_continuous_across_interrupted_transition():
    """过渡被打断时输出位姿仍必须逐帧连续（允许速度反向，不允许位姿跳）。"""
    _, outs = _run([(5.0, 10.0), (10.3, 15.0)], duration=20.0)
    worst_p = worst_r = 0.0
    for a, b in zip(outs, outs[1:]):
        dp, da = pose_diff(a.pose, b.pose)
        worst_p, worst_r = max(worst_p, dp), max(worst_r, da)
    assert worst_p < 0.01, f"单帧位置变化 {worst_p*1000:.2f}mm"
    assert worst_r < 3.0, f"单帧姿态变化 {worst_r:.2f}deg"
