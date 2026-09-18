#!/usr/bin/env python
"""VR 接管仿真验证主循环（笛卡尔层，方案 A）。

数据流：

    fake-VLA (笛卡尔位姿)  ──┐
                            ├─> TakeoverController ─> 笛卡尔目标 ─> IKSolver ─> 关节角
    DummyTakeoverSource ────┘        (双原点 + 1.5s 双向过渡)    (方位角降维)      │
                                                                                  v
                                                              ZMQ PUSH :5566 ─> robot_simulation
                                                              ZMQ SUB  :5567 <─ 关节状态回传

配套的仿真接收端在 robot_simulation 仓库：
    scripts/so101_vr_takeover_sim_receiver.py

用法：
    # 终端 1（robot_simulation 仓库）
    python scripts/so101_vr_takeover_sim_receiver.py --log-switches

    # 终端 2（本仓库）
    python scripts/vr_takeover_sim.py --duration 40
    python scripts/vr_takeover_sim.py --no-sim --report /tmp/r.json   # 不连仿真，只跑逻辑

关键验证指标（--report 输出）：
    switch_events[].pos_jump_m / rot_jump_deg   接管瞬间的末端跳变，双原点机制成立就该 ~0
    joint_jump_max_deg                          帧间关节角跳变，>5deg 真机上就是可见抖动
    ik.fail_rate                                IK 失败率，非零说明目标出了工作空间
    azimuth_err_after_reduce_deg                降维后残留，应该 ~0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from vr_takeover import (  # noqa: E402
    ARM_JOINTS,
    DummyTakeoverSource,
    FakeVLACartesian,
    IKSolver,
    TakeoverController,
    gripper_azimuth_error_deg,
    matrix_to_pose,
    pose_diff,
)

DEFAULT_URDF = "/home/jiaxingluo/workspace/03_pi05/SO-ARM100/Simulation/SO101/so101_new_calib.urdf"
DEFAULT_SCHEDULE = "8:16,24:30"


class SimLink:
    """到仿真接收端的 ZMQ 链路。

    命令 PUSH（配 receiver 的 PULL+CONFLATE），状态 SUB。
    单位和 lerobot 一致：臂关节 deg，gripper 0-100。**两种换算公式不同，
    不能共用一个函数** —— 这条在 receiver 那边也写了，两处必须一致。
    """

    def __init__(self, host: str, port_cmd: int, port_state: int):
        import zmq

        self._zmq = zmq
        ctx = zmq.Context()
        self.cmd = ctx.socket(zmq.PUSH)
        self.cmd.setsockopt(zmq.CONFLATE, 1)
        self.cmd.connect(f"tcp://{host}:{port_cmd}")

        self.state = ctx.socket(zmq.SUB)
        self.state.setsockopt(zmq.CONFLATE, 1)
        self.state.setsockopt_string(zmq.SUBSCRIBE, "")
        self.state.connect(f"tcp://{host}:{port_state}")

        self.ctx = ctx
        self.n_sent = 0
        self.n_recv = 0

    def send(self, joint_deg: np.ndarray, gripper: float, taking_over: bool) -> None:
        msg = {f"{n}.pos": float(v) for n, v in zip(ARM_JOINTS, joint_deg)}
        msg["gripper.pos"] = float(gripper)
        msg["takeover"] = bool(taking_over)      # receiver 据此记录切换时刻的实际位姿
        self.cmd.send_string(json.dumps(msg))
        self.n_sent += 1

    def poll_state(self) -> dict | None:
        try:
            s = self.state.recv_string(self._zmq.NOBLOCK)
        except self._zmq.Again:
            return None
        self.n_recv += 1
        return json.loads(s)

    def close(self) -> None:
        self.cmd.close()
        self.state.close()
        self.ctx.term()


def parse_schedule(s: str) -> list[tuple[float, float]]:
    """"8:16,24:30" -> [(8.0,16.0),(24.0,30.0)]"""
    out = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        a, b = part.split(":")
        out.append((float(a), float(b)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="VR 接管仿真验证（笛卡尔层）")
    ap.add_argument("--urdf", default=DEFAULT_URDF)
    ap.add_argument("--duration", type=float, default=40.0, help="总时长（秒）")
    ap.add_argument("--freq", type=float, default=50.0,
                    help="控制频率。不抄 astribot 的 250Hz：那边 WBC 在 C++ 里，"
                         "我们这条路每帧要跑 placo IK，250Hz(4ms) 扛不住最坏情况重试")
    ap.add_argument("--schedule", default=DEFAULT_SCHEDULE,
                    help='接管时间表 "开始:结束,开始:结束"（秒）')
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port-cmd", type=int, default=5566)
    ap.add_argument("--port-state", type=int, default=5567)
    ap.add_argument("--no-sim", action="store_true", help="不连仿真，只跑控制逻辑")
    ap.add_argument("--reduce", action="store_true",
                    help="打开方位角降维。默认关闭 —— 实测不降维 + ow=0.001 每项都不输，"
                         "roll 还明显更好（0.55 vs 2.29deg）。见 ik_solver 文档表格")
    ap.add_argument("--ow", type=float, default=0.001, help="orientation_weight")
    ap.add_argument("--realtime", action="store_true", help="按墙钟节流；不加则全速跑完")
    ap.add_argument("--report", type=Path, default=None, help="指标写到这个 JSON")
    ap.add_argument("--verbose-every", type=float, default=4.0, help="每 N 秒打印一行")
    args = ap.parse_args()

    dt = 1.0 / args.freq
    schedule = parse_schedule(args.schedule)

    vla = FakeVLACartesian()
    source = DummyTakeoverSource(schedule)
    ctrl = TakeoverController(source, freq=args.freq)
    ik = IKSolver(args.urdf, orientation_weight=args.ow,
                  reduce_orientation=args.reduce)

    link = None if args.no_sim else SimLink(args.host, args.port_cmd, args.port_state)
    if link is not None:
        time.sleep(0.3)   # ZMQ 慢连接：PUB/SUB 建链需要时间，不等的话开头几帧会丢

    # 初始关节角：反复解第一帧目标直到稳定，再进主循环。
    #
    # 为什么要迭代到稳定而不是解一次：初始猜测是零位，离轨迹起点 25mm，
    # 单次 solve 会被限速裁成 6deg/帧，于是主循环头两帧都在补这个距离，
    # 报告里就出现「3 帧触发限速 / 25mm 跟踪误差」—— 那是启动瞬态，不是
    # 稳态指标，会掩盖真正的问题（实测跨 4 种配置这个数字一模一样，
    # 正是它和配置无关的证据）。
    #
    # 启动阶段本来就该允许大位移（没有"上一帧"需要连续），所以这里绕过限速：
    # 反复 solve，每次以上次结果 warm-start，直到不再被裁。
    q = np.zeros(len(ARM_JOINTS))
    for _ in range(20):
        q_next, err0, _ = ik.solve(q, vla.pose(0.0))
        if q_next is None:
            print(f"[fatal] 第一帧 IK 没收敛（err={err0:.4f}m）。轨迹中心可能出了工作空间。")
            return 1
        if np.max(np.abs(q_next - q)) < 1e-6:
            q = q_next
            break
        q = q_next
    else:
        print(f"[warn] 初始位姿 20 次迭代未稳定（err={err0*1000:.2f}mm），继续但指标可能失真")
    # 归零启动阶段的统计，让报告只反映稳态
    ik.n_solve = ik.n_warm_ok = ik.n_zero_ok = ik.n_random_ok = 0
    ik.n_fail = ik.n_rejected_jump = ik.n_rate_limited = 0

    n_ik_fail = 0
    joint_jumps: list[float] = []
    azim_err: list[float] = []
    track_err: list[float] = []
    phase_frames: dict[str, int] = {}
    t_wall0 = time.perf_counter()
    next_verbose = 0.0
    solve_ms: list[float] = []

    t = 0.0
    while t < args.duration:
        vla_pose = vla.pose(t)
        out = ctrl.step(t, vla_pose, vla.gripper(t))
        phase_frames[out.phase] = phase_frames.get(out.phase, 0) + 1

        t0 = time.perf_counter()
        q_new, err, used_pose = ik.solve(q, out.pose)
        solve_ms.append((time.perf_counter() - t0) * 1e3)

        if q_new is None:
            n_ik_fail += 1          # 保持上一帧关节角，绝不下发未收敛的解
        else:
            joint_jumps.append(float(np.max(np.abs(q_new - q))))
            q = q_new
            track_err.append(err)
            azim_err.append(abs(gripper_azimuth_error_deg(matrix_to_pose(ik.forward(q)))))

        if link is not None:
            link.send(q, out.gripper, out.taking_over)
            link.poll_state()

        if args.verbose_every and t >= next_verbose:
            next_verbose = t + args.verbose_every
            print(f"  t={t:6.2f}s {out.phase:10s} grip={out.gripper:5.1f} "
                  f"pos_err={err*1000:5.2f}mm q=[{', '.join(f'{v:6.1f}' for v in q)}]")

        t += dt
        if args.realtime:
            target = t_wall0 + t
            now = time.perf_counter()
            if target > now:
                time.sleep(target - now)

    wall = time.perf_counter() - t_wall0
    n_frames = int(args.duration / dt)

    report = {
        "config": {
            "freq": args.freq, "duration": args.duration, "schedule": schedule,
            "reduce_orientation": args.reduce,
            "orientation_weight": ik.orientation_weight,
        },
        "frames": n_frames,
        "wall_s": round(wall, 2),
        "phase_frames": phase_frames,
        "takeover_sessions": source.session_count,
        "switch_events": ctrl.switch_summary(),
        "ik": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in ik.stats().items()},
        "ik_fail_frames": n_ik_fail,
        "solve_ms": {
            "avg": round(float(np.mean(solve_ms)), 3),
            "p99": round(float(np.percentile(solve_ms, 99)), 3),
            "max": round(float(np.max(solve_ms)), 3),
        },
        "joint_jump_deg": {
            "avg": round(float(np.mean(joint_jumps)), 4),
            "max": round(float(np.max(joint_jumps)), 4),
            "n_over_5deg": int(np.sum(np.array(joint_jumps) > 5.0)),
        },
        "track_err_mm": {
            "avg": round(float(np.mean(track_err)) * 1000, 3),
            "max": round(float(np.max(track_err)) * 1000, 3),
        },
        "azimuth_err_after_reduce_deg": {
            "avg": round(float(np.mean(azim_err)), 4),
            "max": round(float(np.max(azim_err)), 4),
        },
    }
    if link is not None:
        report["zmq"] = {"sent": link.n_sent, "state_recv": link.n_recv}
        link.close()

    print("\n=== 报告 ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))

    if args.report:
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        print(f"\n[report] 写入 {args.report}")

    # --- 判定 ---
    # 核心指标是切换瞬间的末端跳变：双原点机制成立就必须是 0，不是"小"。
    # 帧间关节跳变的阈值取限速器的上限 + 余量：超过它说明限速器没拦住
    # （限速器只管 warm-start 路径，兜底路径走的是拒绝而不是限速）。
    from vr_takeover.ik_solver import MAX_STEP_DEG

    bad = []
    for e in report["switch_events"]:
        if e["pos_jump_m"] > 1e-6:
            bad.append(f"{e['direction']}@{e['t']}s 位置跳变 {e['pos_jump_m']*1000:.3f}mm")
        if e["rot_jump_deg"] > 1e-3:
            bad.append(f"{e['direction']}@{e['t']}s 姿态跳变 {e['rot_jump_deg']:.4f}deg")
    if report["joint_jump_deg"]["max"] > MAX_STEP_DEG + 0.01:
        bad.append(f"帧间关节跳变 max {report['joint_jump_deg']['max']:.2f}deg "
                   f"> 限速上限 {MAX_STEP_DEG}deg")
    if report["ik"]["fail_rate"] > 0.005:
        bad.append(f"IK 失败率 {report['ik']['fail_rate']*100:.2f}%")

    if bad:
        print("\n[FAIL] " + "; ".join(bad))
        return 1

    print("\n[PASS] 切换瞬间末端跳变 = 0（双原点机制成立）｜"
          f"帧间跳变 max {report['joint_jump_deg']['max']:.2f}deg ≤ {MAX_STEP_DEG}deg｜"
          f"IK 全程收敛（warm-start {report['ik']['warm_rate']*100:.1f}%）")
    if report["ik"]["rate_limited"]:
        print(f"       注：{report['ik']['rate_limited']} 帧触发限速（分支跳变被裁），"
              f"末端跟踪误差峰值 {report['track_err_mm']['max']:.1f}mm")
    return 0


if __name__ == "__main__":
    sys.exit(main())
