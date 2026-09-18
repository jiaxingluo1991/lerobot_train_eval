# VR 接管移植进度

**日期**：2026-09-06 ~ 09-07
**目标**：把 `meta_astribot_eval/doc/vr_takeover.md` 的 VR 接管移植到 SO101，先在仿真里跑通（无需 VR 硬件）
**方案**：笛卡尔层接管（方案 A），用 FK/IK，不走关节层捷径

设计细节和实测数据在 [vr_takeover_sim.md](vr_takeover_sim.md)。这份只记进度和待办。

---

## 当前状态：全部验证通过，接管方案已确认

**2026-09-07：用户看过效果，确认接管方案可行（1.5s 过渡保持）。** 下一步 =
接真 pi0.5，其余功能未做/已知问题见待办。

```bash
source ~/workspace/miniconda3/etc/profile.d/conda.sh
conda activate so101_vr_sim
cd ~/workspace/03_pi05/lerobot_train_eval
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_vr_takeover.py -q
# 27 passed
```

`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` 是必需的：系统 ROS jazzy 的 `PYTHONPATH` 会漏进
conda 环境，pytest 自动加载 ROS 的 `launch_testing` 插件然后因为缺 `lark` 崩掉。

仿真闭环（含"过渡被打断"场景，间隔 1s < 过渡期 1.5s）：

| | 结果 |
|---|---|
| 切换瞬间末端跳变（发送端目标位姿） | **0.0000mm / 0.0000°**，4 次全部 |
| 切换处实测末端位移（接收端实测关节角 FK） | 0.018 ~ 0.066mm/步，**低于各自窗口均值** |
| 帧间关节跳变 max | 1.91° |
| IK | warm-start 2000/2000，fail 0，限速 0 次 |
| 仿真时钟漂移 | −0.01s / 45.7s |
| ZMQ | 2000/2000 命令 + 2000 状态 |

---

## 已确定的设计决策

用户明确定过的，不要再改：

| 决策 | 内容 |
|---|---|
| 方案 | **A（笛卡尔层 + FK/IK）**，不用关节层 |
| 接管输入 | **不用游戏手柄**，dummy 简单轨迹即可 |
| conda | 用 `~/workspace/miniconda3`，**不要**在 `~/miniconda3` 下新增环境 |
| 环境名 | `so101_vr_sim`（Python 3.11 / torch 2.10.0+**cpu** / lerobot 0.4.4 editable / placo 0.9.25 / mujoco 3.12.0） |
| 代码位置 | 仿真电机位置接收脚本放 **robot_simulation**；其他全部放本项目 |
| receiver | 在 robot_simulation **另写一个**，不改 `so101_zmq_sim_receiver.py` |
| 姿态降维 | 原始意图"只去掉 yaw"，但实测反转 → **默认关闭显式降维**（`reduce_orientation=False`），保留 `--reduce` 做对照。✓ 已和用户确认 |
| fake-VLA 输出 | **笛卡尔位姿**（不是关节角） |

torch 用 CPU 版是刻意的：这个环境只跑 MuJoCo + placo IK，不和 air-hockey 的
GPU 任务抢显存（GPU 现在被强化学习气垫球项目占着）。

### 相对值机制（用户特别强调过）

接管**不要求初始位姿同步**。VR 侧锁存自己的原点（按下 grip 瞬间的手柄位姿），
机器人侧锁存自己的原点（VLA 最后输出的**目标**位姿），两个原点毫无关系。
增量恒等于零 ⇒ 接管第一帧末端不动。已验证成立（切换跳变 = 0.0000mm）。

---

## 主要发现（都有实测数据，细节见 vr_takeover_sim.md）

### 1. placo 的 `inverse_kinematics` 是单步 QP

单次调用误差 0.0719m，喂回自己的输出 3 次收敛到 0。air-hockey 那边用几十组随机
初始猜测绕过去，归因为"局部解"—— 实际是没迭代够。迭代之后随机重试用不上
（2001 帧全部 warm-start 一轮内收敛），求解耗时 0.277ms → 0.091ms。

### 2. 位置收敛 ≠ 解可用

- 兜底路径分支跳变 **171.27°**，位置误差却是收敛的
- warm-start 自己也跳：`elbow_flex` 顶限位时 `shoulder_lift`/`wrist_flex` 互换，**37.58°**

两处处理不同：兜底路径**拒绝**（还有其他候选），warm-start **限速**到 6°/帧
（限位附近往往只有这一个解，拒绝等于卡住）。

### 3. 降维结论反转 ⚠️

最初按用户的思路做了"去掉 yaw"的显式降维，实测后**默认关掉了**：

- 方位角误差在所有方案里都是 ~16°，**包括不降维的** —— 方位角本来就给不了，
  降维没有省下任何被它挤占的位置精度
- 不降维 + `ow=0.001` 每项都不输，**roll 还明显更好**（0.55° vs 2.29°）

雅可比零空间分析（yaw 可达度 0.02~0.47、roll 0.9997、pitch 1.0000）**结论仍然正确**，
只是"显式投影掉 yaw"这个手段没有收益。降维保留为 `--reduce` 选项。

**✓ 已和用户确认**：默认关闭显式降维。用户拍的方案是"只去掉 yaw"，实测说不必显式去掉。

### 4. 第一版降维实现是错的

取 ZYX Euler 第一角 = body-x 的方位角，但 SO101 夹爪指向是 **body-z**。
零位时差 90°，把整个姿态拧掉 88°，IK 收敛率 **0/48**，报错看起来像"工作空间不够"。

### 5. 仿真必须实时同步

`sleep(timestep)` 是开环的：40s 墙钟跑出 42.8s 仿真时间。发送端不加 `--realtime`
时全速跑完，receiver 的 CONFLATE 只留最新一条，**实测只有 176/2000 条命令到达**。
两边都改成闭环同步后漂移 −0.01s。

---

## 文件清单

本项目（`lerobot_train_eval`），全部**未提交**：

```
src/vr_takeover/
├── __init__.py
├── pose_utils.py           四元数/位姿 + align_gripper_azimuth 降维
├── takeover_source.py      信号源接口 + dummy   ← 接真 VR 只换这个
├── offset_filter.py        One Euro + 夹爪平滑
├── takeover_controller.py  状态机 + 双向 1.5s 过渡
├── ik_solver.py            迭代 IK + 连续性护栏
└── fake_vla.py             dummy VLA（笛卡尔输出）
scripts/
├── vr_takeover_sim.py      主循环 + 指标报告
└── analyze_switch_log.py   接收端实测轨迹独立分析
tests/test_vr_takeover.py   27 条，全部通过
vr_takeover_sim.md          设计文档 + 实测数据
vr_takeover_progress.md     本文件
```

robot_simulation 仓库：

```
scripts/so101_vr_takeover_sim_receiver.py   新写的，改过 3 次：
                                           + SIGTERM 处理（否则 kill 时 switch-log 丢）
                                           + 实时同步步进（--free-run 关掉）
                                           + 切换窗口记录（--window-frames，默认 250）
```

本项目其他未提交内容（这次之前就有的）：`configs/`、`scripts/`（训练/推理 launcher）、
`train_pi05_expert_only.md`、`third_party/lerobot` submodule（已 staged 未 commit）。

---

## 待办

按优先级。

### 立刻

1. **跟用户确认降维结论**（发现 #3）。用户拍的方案是"只去掉 yaw"，实测说显式去掉
   没有收益（方位角误差不降维时同样是 ~16°，而 roll 反而更好）。现在默认关闭 +
   保留 `--reduce` 做对照是我自己定的，需要用户点头。

### 明天可以直接测的

3. **开 viewer 用眼睛看一遍**。所有验证到现在都是数字，没有一次是肉眼看着机械臂动的：

   ```bash
   # 终端 1
   cd ~/workspace/03_pi05/robot_simulation
   python scripts/so101_vr_takeover_sim_receiver.py --log-switches --switch-log /tmp/sw.json
   # 终端 2
   cd ~/workspace/03_pi05/lerobot_train_eval
   python scripts/vr_takeover_sim.py --duration 40 --realtime
   # 事后
   python scripts/analyze_switch_log.py /tmp/sw.json
   ```

4. **调 dummy 轨迹和接管幅度**，看接管手感对不对。`--schedule "8:16,24:30"` 改时间表，
   `DummyTakeoverSource` 的 `pos_amp`（默认 3cm）/ `rot_amp_deg`（12°）改幅度。
   幅度别调太大，目标出工作空间的话测出来的只是 IK 够不够得到。

### 未做的功能

5. **跨进程时间插值**（`_read_vr_offset_interpolated`）。dummy 源和主循环同进程同时钟，
   不需要；真 VR 是独立子进程、频率不对齐，必须补。要点：两个滤波快照按
   `filter_timestamp` 判新旧，位置线性插值 + 四元数 nlerp，
   `staleness > dt_filter * 2` 退化成零阶保持、**不外推**。

6. **Kalman 滤波器**。现在只有 One Euro（dummy 源没有 twist 话题，Kalman 吃不到
   角速度观测就退化得和 One Euro 差不多）。真 VR 有 twist 时值得加。

7. **接真 pi0.5**。策略输出关节角，base 锁存要先 FK，且必须 FK **策略发出的目标关节角**，
   不能读实测值 —— 否则跟踪误差被锁进 base，接管第一帧就跳。

8. **录制信号**。astribot 那套（ROS `/astribot/vr_control_pub` + HTTP POST 到
   `192.168.0.10:5141`）完全没做。注意原仓库里也**没有**节点订阅它、没有写 hdf5 的
   调用点，真正落盘在外部存储服务里。要不要做取决于是否需要接管数据回流训练。

### 已知问题

9. **`--reduce` 的 roll 退化**没查根因。默认关闭所以不影响主路径。
10. **限速时 25mm 跟踪误差**只在 dummy 轨迹上量过，真 VR 手抖频率更高，可能不同。
11. **仿真 PD 增益没调**，用 MJCF 默认值。和真机动力学差异未知。
12. **`analyze_switch_log.py` 的 3mm/步阈值是估的**，没和 SO101 舵机实际速度上限核对。

### 这次之前就欠着的

13. `configs/pick_cube_eval.yaml` 的 `robot.cameras` 还是空的（要在这台机器上实测探测）。
14. README 里说 `check_cameras.py` "探测"相机 —— 它其实是读配置，不探测。措辞不准。
15. 真机 eval 一次都没跑过。
16. `third_party/lerobot` submodule staged 未 commit；`configs/`、`scripts/`、
    `train_pi05_expert_only.md` 仍未跟踪。
