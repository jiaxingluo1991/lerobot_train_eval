# SO101 VR 接管（仿真验证）

把 `meta_astribot_eval/doc/vr_takeover.md` 描述的 VR 接管移植到 SO101，先在仿真里跑通。
硬件不在手上也能验证：接管信号源是 dummy 时间表，机械臂是 MuJoCo。

**当前状态**：仿真闭环跑通，切换瞬间末端跳变 = 0（发送端目标位姿）且实测轨迹连续
（仿真关节角独立验证）。真 VR 硬件、真 pi0.5 策略都还没接。

---

## 快速开始

```bash
source ~/workspace/miniconda3/etc/profile.d/conda.sh
conda activate so101_vr_sim

# 终端 1：仿真接收端（robot_simulation 仓库）
cd ~/workspace/03_pi05/robot_simulation
python scripts/so101_vr_takeover_sim_receiver.py --log-switches --switch-log /tmp/sw.json

# 终端 2：控制端（本仓库）
python scripts/vr_takeover_sim.py --duration 40 --realtime

# 事后独立验证
python scripts/analyze_switch_log.py /tmp/sw.json
```

不想开仿真只验证控制逻辑：`python scripts/vr_takeover_sim.py --no-sim --duration 40`

单元测试（27 条）：

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_vr_takeover.py -q
```

`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` 是必需的：系统 ROS jazzy 的 `PYTHONPATH`
会漏进 conda 环境，pytest 自动加载 ROS 的 `launch_testing` 插件然后因为缺 `lark` 崩掉。

---

## 核心机制：双独立锁存原点

**接管不需要任何初始同步。** 这是整套方案的地基，也是最容易搞错的地方：

- **源侧**在接管触发瞬间锁存自己的原点（真 VR = 手柄当前位姿；dummy = 轨迹相位零点），
  之后每帧只算「当前相对这个起点」的增量
- **机器人侧**在同一瞬间锁存 `base` = **VLA 最后输出的目标位姿**

两个原点毫无关系，手柄的绝对位姿从头到尾没被用过。所以操作员的手可以在任意姿态
按下 grip，机械臂可以待在任意位置，接上去末端都不跳 —— 因为接管第一帧的增量
**恒等于零**，目标 == base == VLA 最后输出。松手同理：增量归零，滤波器平滑衰减。

这条性质是恒等式，不是近似。测试里的断言是 `< 1e-9`，不是「足够小」。
`test_no_jump_regardless_of_takeover_timing` 用 5 个不同的接管时刻验证 ——
时刻变了意味着虚拟手柄的绝对位姿完全不同，代码里任何一处偷用绝对位姿都会暴露。

### base 必须是 desired，不是 measured

`base` 取 VLA 的**目标**位姿。astribot 那边是 `get_desired_wbc_pose`
（`control_base.py:480`）。取实测位姿的话，跟踪误差会被当成一个非零增量锁进 base，
接管第一帧就跳，**跳的幅度正好等于当时的跟踪误差**。

`test_base_tracks_vla_while_not_taking_over` 还盯着另一件事：VLA 控制期间 base
必须**每帧**更新。接管可能在任意一帧发生，base 落后一帧就跳一帧的量。

### 过渡起点必须是上一帧实际输出，不是 VLA 位姿

稳态下两者相同，所以这个 bug 只在**过渡被打断**时暴露：1.5s 过渡期还没走完就
再次接管（真 VR 上点两下 grip 就会触发），实际输出还在混合途中，拿 `vla_pose`
当过渡起点会跳 —— 实测 **108.6mm**。

这里有两个量容易混，它们测的是不同的东西：

| 量 | 基准 | 含义 |
|---|---|---|
| `pos_jump_m` | 本帧 `vla_pose` | 双原点机制是否成立。**恒等式，必须是 0** |
| 过渡起点 | 上一帧实际输出 | 过渡的连续性 |

一开始我把跳变指标也改成了相对上一帧输出，结果 7 条测试挂掉 —— 因为 VLA 轨迹
每帧自己就在动（1~2mm），拿它当基准永远不是 0，等于把正常运动误判成跳变。

修复后间隔 1s（< 过渡期 1.5s）的实测：切换处末端位移 0.0548mm/步，低于窗口均值。

### 夹爪是绝对值，不是增量

trigger 0~255 直接映射 0~100，固定 α=0.3 指数平滑，不走 One Euro。照搬 astribot。
`test_gripper_is_absolute_not_delta` 用两个不同接管起点验证同一时刻夹爪值相同。

---

## 姿态降维：结论和最初的设想不同

SO101 只有 5 个臂关节，VR 给的是 6-DOF 位姿，必须决定丢什么。

### 先用雅可比零空间量出机构能给什么

位置锁死后（`J_lin` 的零空间映射过 `J_ang`），四组构型下**恰好 2 个姿态自由度**：

| 语义轴 | zero | typical_reach | gripper_down | side_reach |
|---|---|---|---|---|
| roll（绕夹爪指向自转） | 0.9997 | 0.9997 | 0.9995 | 0.9998 |
| pitch（臂平面法线） | 1.0000 | 1.0000 | 1.0000 | 0.9999 |
| yaw（世界竖直轴） | 0.0224 | 0.2335 | 0.4720 | 0.1533 |

（1.0 = 完全可给，0 = 给不了）

- **roll 白给**：`wrist_roll` 专门做这个，且 `|J_lin[:, wrist_roll]| = 0.0079 m/rad`
  （四组构型完全相同）—— 转它几乎不动位置
- **yaw 给不了**：`shoulder_pan` 是唯一绕竖直轴的关节，位置一锁死它就被位置的
  方位角占用了，末端 yaw 没有独立来源
- **pitch 完全可给**：`shoulder_lift`/`elbow_flex`/`wrist_flex` 三轴平行且垂直于臂平面，
  位置只用掉其中两个自由度，多出来的那个落在 pitch 上

自由度算术对上：3（位置）+ pitch + roll = 5 = SO101 关节数。

注意 yaw 在折叠构型（`gripper_down`）下升到 0.4720，**不是干净的结构零**。

### 但「显式降维」实测不划算

最初的方案是把不可达的 yaw 显式投影掉。实现了两版，第一版还写错了（见下），
修对之后做了公平对照 —— 关键是**所有误差都相对操作员实际下发的那个 6-DOF 目标**，
而不是相对降维后的目标。降维会改目标，拿改过的目标当基准，收敛率高是必然的：

| 方案 | 保持帧 | 位置 | 仰角误差 | 方位误差 | roll 误差 |
|---|---|---|---|---|---|
| 降维 + ow=0.005 | 0% | 0.28mm | 0.01° | 16.82° | 2.29° |
| **不降维 + ow=0.001（默认）** | **0%** | **1.24mm** | 0.54° | 16.44° | **0.55°** |
| 不降维 + ow=0.005 | 55.8% | 21.26mm | 3.43° | 15.43° | 3.77° |
| 不降维 + ow=0.05 | 95.2% | 54.57mm | 6.40° | 12.06° | 3.15° |

两条结论都和设想不同：

1. **方位角误差在所有方案里都是 ~16°，包括不降维的。** 方位角本来就给不了，
   降维并没有「省下」被它挤占的位置精度 —— 这个收益不存在。
2. **不降维 + 小权重每项都不输，roll 还明显更好**（0.55° vs 2.29°；
   在 pitch_center=55° 的轨迹上是 0.51° vs 7.92°）。降维是绕世界 z 的刚体旋转，
   不改变 body 系内的 roll（实测 max 1.5e-06°），但它把目标转到了一个
   roll 更难达成的分支上。

**所以默认关掉降维**，保留 `--reduce` 做对照。它唯一的真实用途是让
`orientation_weight` 能取更大的值：`ow=0.001` 离 0 很近，而 `ow=0` 是
「姿态完全自由」（air-hockey 那边踩过，解偏离竖直 63.5°）。如果将来在别的轨迹上
发现 0.001 不够稳，降维是把 ow 挪离悬崖的手段。

### 写错的那一版，和它暴露的事

第一版 `strip_yaw_quat` 取 ZYX Euler 的第一角、左乘 `Rz(-psi)`。那个角是 **body-x**
轴的方位角，但 SO101 夹爪的指向是 **body-z**（实测 `wrist_roll` 转动时只有 body-z
不变，dot=1.0000）。零位时 body-x 方位角是 90°，所以它把整个姿态拧掉 88° ——
不是去掉不可达的维度，是把姿态搞烂。**IK 收敛率 0/48**，而且报错信息看起来
完全像「工作空间不够」。

教训：降维操作必须从机构定义出发验证，不能靠「取某个 Euler 角」这种表述想当然。
现在 `align_gripper_azimuth` 有 4 条性质测试（幂等、误差归零、保位置、保仰角）。

---

## IK：三个必须知道的坑

### 1. placo 的 `inverse_kinematics` 是单步 QP，不是收敛求解

最重要的一条。单次调用位置误差 **0.0719 m**，但把它自己的输出喂回去：

```
0.0742m -> 0.0143m -> 0.0004m -> 0.0000m
```

3 次迭代就收敛。02_air_hockey 那边用几十组随机初始猜测绕过这个问题
（`dummy_rl_to_arm_sender.py:solve_ik_converged`，记录了 0.05~0.26m 的误差抖动），
把原因归结为「求解器陷入局部解」—— 实际上是**根本没迭代够**。

迭代之后随机重试几乎用不上：实测 2001 帧全部 warm-start 一轮内收敛，
`zero_ok=0, random_ok=0`。求解耗时也从 0.277ms 降到 0.091ms（重试路径不再触发）。

`test_single_placo_call_is_not_converged` 把这个行为钉住 —— 如果哪天 placo 改成
内部迭代，测试会挂，那时 `MAX_QP_ITERS` 就能降到 1。

### 2. 位置收敛 ≠ 解可用（分支跳变）

实测两处：

- **兜底路径**：warm-start 失败后从零位/随机初始猜测求解，解跳到另一个臂形分支，
  帧间跳变 **171.27°**。位置误差是收敛的（<5mm），所以「检查位置误差」发现不了。
- **warm-start 自己**：`elbow_flex` 顶到 96.83° 限位时，`shoulder_lift` 和
  `wrist_flex` 互换角色，一帧跳 **37.58°**。同样位置收敛。

两处的处理不同，因为可选项不同：

| 路径 | 处理 | 为什么 |
|---|---|---|
| 兜底（零位/随机） | **拒绝**，跳变 >8° 的解不用 | 还有其他候选可试，最后失败就保持上一帧 |
| warm-start | **限速**，裁到 6°/帧 | 限位附近往往只有这一个解，拒绝等于让机械臂卡住 |

限速的代价是末端短暂滞后于目标（实测峰值 25mm）。这是刻意的取舍：关节空间连续
比末端精确更重要，而且限位附近本来也跟不上。`solve()` 的契约因此是
**返回非 None 不保证误差 < POS_TOL** —— 这条是被 `test_solve_hits_fk_targets` 逼出来的，
原来的实现会静默返回超容差的解。

### 3. `orientation_weight = 0` 不是「锁定姿态」

是「姿态完全自由」。air-hockey 那边用它试过，解偏离竖直 63.5°。所以「只要位置」
不是回避权重权衡的办法。

---

## 频率：50Hz，不抄 astribot 的 250Hz

astribot 的 WBC 在 C++ 里，我们这条路每帧要跑 placo IK。

| | 周期预算 | 实测 IK 耗时 |
|---|---|---|
| 250Hz | 4ms | p99 = 0.101ms，但兜底路径触发时 max 1.5ms |
| **50Hz** | **20ms** | 余量充足 |

50Hz 也和 lerobot 真机录制的典型 fps 对得上。

---

## 两层验证，缺一不可

### 发送端自报（`vr_takeover_sim.py --report`）

证明**状态机输出**连续。40s / 2000 帧 / 4 次切换：

```
switch_events:  pos_jump_m = 0.0    rot_jump_deg = 0.0   （全部 4 次）
ik:             warm_ok 2000/2000,  fail 0,  rate_limited 0
joint_jump_deg: avg 0.54,  max 1.91
solve_ms:       avg 0.091,  p99 0.101
```

启动阶段的统计被刻意归零：初始猜测是零位，离轨迹起点 25mm，会触发限速。
那是启动瞬态不是稳态指标，混进去会掩盖真问题 —— 实测跨 4 种配置那个数字
一模一样（"3 帧 / 25.0mm"），正是它和配置无关的证据。

### 接收端实测（`analyze_switch_log.py`）

证明**机械臂实际动作**连续 —— 中间隔着 IK 和仿真 PD 跟踪，发送端算不出来。
receiver 记录切换前后各 250 个仿真步（0.5s）的实测关节角，FK 出末端位姿：

| 切换 | 末端位移/步 avg | max | **切换处** |
|---|---|---|---|
| 12.66s VLA→VR | 0.0391mm | 0.0933mm | 0.0571mm |
| 20.66s VR→VLA | 0.1092mm | 0.2770mm | 0.0536mm |
| 28.66s VLA→VR | 0.0470mm | 0.0966mm | 0.0536mm |
| 34.66s VR→VLA | 0.1294mm | 0.3038mm | 0.0494mm |

**切换处的单步位移低于窗口平均值** —— 交接瞬间机械臂连一下都没顿。

单个采样点证明不了连续性（跳变是相邻帧之差），所以 receiver 记的是窗口不是瞬时值。

### 仿真必须实时同步

原来的 `sleep(timestep)` 是开环的，没扣掉 `mj_step` 和 ZMQ 的耗时：
40s 墙钟跑出 **42.8s** 仿真时间。漂移让 receiver 的切换记录没法和发送端日志对齐，
而那是独立证据的唯一来源。改成睡到「这一步本该结束的墙钟时刻」后漂移 −0.01s。

发送端不加 `--realtime` 会全速跑完（2000 帧 <1s），receiver 的 CONFLATE 只留最新一条，
**实测只有 176/2000 条命令到达**。要验证 ZMQ 链路就必须两边都实时。

---

## 代码结构

```
src/vr_takeover/
├── pose_utils.py           四元数/位姿工具 + align_gripper_azimuth 降维
├── takeover_source.py      接管信号源接口 + dummy 实现  ← 接真 VR 只换这一个类
├── offset_filter.py        One Euro 增量滤波 + 夹爪指数平滑
├── takeover_controller.py  控制权状态机 + 双向 1.5s 过渡（输出笛卡尔位姿）
├── ik_solver.py            迭代收敛 IK + 连续性护栏
└── fake_vla.py             dummy VLA，输出笛卡尔轨迹
scripts/
├── vr_takeover_sim.py      主循环 + 指标报告
└── analyze_switch_log.py   接收端实测轨迹的独立分析
tests/test_vr_takeover.py   27 条
```

仿真接收端在 **robot_simulation** 仓库：`scripts/so101_vr_takeover_sim_receiver.py`
（按「仿真电机位置接收脚本放仿真那边」的约定）。它和同目录 air-hockey 的
`so101_zmq_sim_receiver.py` 是两个独立脚本，共享 ZMQ 协议但互不影响。

### 接真 VR 要改什么

只有 `takeover_source.py`：实现同样的 `update()` / `is_taking_over()` / `get_delta()` /
`get_gripper()`，内部读 SharedMemory（`left_offset` / `gripper_cmd` / `filter_timestamp` /
`control_from_VLA`）。状态机、IK、过渡逻辑都不用动。

还没做的：`_read_vr_offset_interpolated` 那套跨进程时间插值。dummy 源和主循环同进程、
同时钟，不需要它。真 VR 是独立子进程、频率不对齐，必须补上（零阶保持会在低频侧抖动，
且 `staleness > dt_filter * 2` 时不能外推）。

### 接真 pi0.5 要改什么

fake-VLA 现在输出**笛卡尔位姿**，真策略输出**关节角**。base 锁存要先 FK 一次，
且必须 FK **策略发出的目标关节角**，不能读实测关节角 —— 否则跟踪误差被锁进 base，
接管第一帧就跳。这一点在 `fake_vla.py` 的模块 docstring 里也记着。

---

## 已知未解决

- **`--reduce` 的 roll 退化**没查根因。已知它是绕世界 z 的刚体旋转、不改 body 系内的
  roll，但会把目标转到 roll 更难达成的分支。默认关闭所以不影响主路径。
- **`analyze_switch_log.py` 的 3mm/步阈值是估的**（0.002s 走 3mm = 1.5m/s）。
  实测最大 0.3mm，余量 10 倍，但这个阈值没有和 SO101 舵机的实际速度上限核对过。
- **限速在默认轨迹上已经不触发**（稳态 0 次）。它仍会在接管间隔很短
  （< 0.5s）时触发，实测 8~10 帧、跟踪误差峰值 15mm。真 VR 的手抖频率更高，
  触发频率可能不同。
- **仿真 PD 增益没调**，用的是 MJCF 默认值。实测跟踪误差不影响接管逻辑验证
  （双原点机制用的是 desired 位姿），但和真机的动力学差异未知。
