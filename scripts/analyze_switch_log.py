#!/usr/bin/env python
"""分析仿真接收端记录的切换窗口，独立验证末端连续性。

为什么需要这个：`vr_takeover_sim.py` 报告的 `pos_jump_m` 是**发送端自己算的**
目标位姿跳变。它证明状态机的输出连续，但证明不了机械臂实际动作连续 ——
中间还隔着 IK 和仿真的 PD 跟踪。这个脚本读 receiver 用 `--switch-log` 写出的
实测关节角窗口，FK 出末端位姿，算相邻帧的真实跳变。

用法：
    # receiver 侧
    python scripts/so101_vr_takeover_sim_receiver.py --switch-log /tmp/sw.json

    # 事后
    python scripts/analyze_switch_log.py /tmp/sw.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from vr_takeover import IKSolver, matrix_to_pose, pose_diff  # noqa: E402

DEFAULT_URDF = "/home/jiaxingluo/workspace/03_pi05/SO-ARM100/Simulation/SO101/so101_new_calib.urdf"


def analyze(entry: dict, ik: IKSolver) -> dict:
    """一次切换的窗口分析。"""
    frames = list(entry.get("before") or []) + list(entry.get("after") or [])
    if len(frames) < 3:
        return {"error": "窗口帧数不足，receiver 是不是没开 --window-frames？"}

    poses = [matrix_to_pose(ik.forward(np.array(f["qpos_deg"]))) for f in frames]
    times = [f["sim_time"] for f in frames]

    # 相邻帧跳变
    dps, das, dqs = [], [], []
    for i in range(1, len(frames)):
        dp, da = pose_diff(poses[i - 1], poses[i])
        dps.append(dp)
        das.append(da)
        dqs.append(float(np.max(np.abs(
            np.array(frames[i]["qpos_deg"]) - np.array(frames[i - 1]["qpos_deg"])))))

    # 切换那一刻在窗口里的位置
    n_before = len(entry.get("before") or [])
    at = max(1, n_before) - 1

    return {
        "t": entry["sim_time"],
        "direction": f"{entry['from']}->{entry['to']}",
        "frames": len(frames),
        "span_s": round(times[-1] - times[0], 3),
        "ee_step_mm": {
            "avg": round(float(np.mean(dps)) * 1000, 4),
            "max": round(float(np.max(dps)) * 1000, 4),
            "at_switch": round(dps[at] * 1000, 4) if at < len(dps) else None,
        },
        "ee_rot_step_deg": {
            "avg": round(float(np.mean(das)), 4),
            "max": round(float(np.max(das)), 4),
            "at_switch": round(das[at], 4) if at < len(das) else None,
        },
        "joint_step_deg": {
            "avg": round(float(np.mean(dqs)), 4),
            "max": round(float(np.max(dqs)), 4),
            "at_switch": round(dqs[at], 4) if at < len(dqs) else None,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="分析切换窗口，独立验证末端连续性")
    ap.add_argument("switch_log", type=Path)
    ap.add_argument("--urdf", default=DEFAULT_URDF)
    ap.add_argument("--max-step-mm", type=float, default=3.0,
                    help="相邻仿真步的末端位移上限。0.002s 内走 3mm = 1.5m/s，"
                         "对 SO101 这个尺寸的臂已经很快了")
    args = ap.parse_args()

    if not args.switch_log.exists():
        print(f"[error] 找不到 {args.switch_log}")
        return 1

    entries = json.loads(args.switch_log.read_text())
    if not entries:
        print("[error] 切换记录是空的")
        return 1

    ik = IKSolver(args.urdf)
    results = [analyze(e, ik) for e in entries]

    print(f"\n=== {args.switch_log}（{len(entries)} 次切换）===")
    print("这些数字来自**仿真实测关节角**，不是发送端的目标位姿。\n")
    bad = []
    for r in results:
        if "error" in r:
            print(f"  {r['error']}")
            return 1
        print(f"  t={r['t']:7.2f}s {r['direction']:10s} 窗口 {r['frames']:4d} 帧 / {r['span_s']}s")
        print(f"      末端位移/步  avg={r['ee_step_mm']['avg']:7.4f}mm  max={r['ee_step_mm']['max']:7.4f}mm  切换处={r['ee_step_mm']['at_switch']}mm")
        print(f"      末端转角/步  avg={r['ee_rot_step_deg']['avg']:7.4f}deg max={r['ee_rot_step_deg']['max']:7.4f}deg 切换处={r['ee_rot_step_deg']['at_switch']}deg")
        print(f"      关节变化/步  avg={r['joint_step_deg']['avg']:7.4f}deg max={r['joint_step_deg']['max']:7.4f}deg 切换处={r['joint_step_deg']['at_switch']}deg")
        if r["ee_step_mm"]["max"] > args.max_step_mm:
            bad.append(f"{r['direction']}@{r['t']}s 单步位移 {r['ee_step_mm']['max']:.2f}mm")

    if bad:
        print(f"\n[FAIL] " + "; ".join(bad))
        return 1
    print(f"\n[PASS] 所有切换窗口内，实测末端单步位移 ≤ {args.max_step_mm}mm，无跳变")
    return 0


if __name__ == "__main__":
    sys.exit(main())
