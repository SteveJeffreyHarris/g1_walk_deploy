# HumanX G1 接球策略：笔记本端详细交接说明

本文是服务器端交给笔记本端 `g1_walk_deploy` agent 的完整操作说明。职责划分已经明确：服务器端负责从训练、评估、导出、部署包、Sim2Sim 到修复发布的整个流程；笔记本端只负责拉取发布版本、检查硬件环境、执行真机部署和回传日志。服务器端会先把 Sim2Sim 和部署合同全部验证通过，再交给笔记本端。

## 1. 当前 Git 状态

远端 `main` 已包含：

```text
5134cbd Fix HumanX standing and catch dynamics
4ca410b Add ball physics and catch metrics to HumanX Sim2Sim
8ae3521 Fix HumanX observation order and Sim2Sim initialization
2d8072d Add rubber hand deployment variant
3892b33 Add HumanX catch policy deployment runtime and assets
49734c3 Add D435 ball and marker ground-frame localization
```

笔记本端第一步：

```bash
cd /path/to/g1_walk_deploy
git pull origin main
git log -5 --oneline
```

必须看到 `5134cbd`、`4ca410b` 和 `8ae3521`。

服务器端已经在完整 1.58 秒参考动作上验证：Dex3 与橡胶假手均站立稳定并接住篮球。报告：

```text
deploy_logs/humanx_sim2sim_fixed/summary.json
deploy_logs/humanx_ball_physics/summary.json
```

视频统一放在：

```text
humanx/videos/
```

## 2. 最终模型和策略合同

最终 checkpoint：

```text
model_13900.pt
```

策略文件：

```text
humanx/policy/model_13900.onnx
humanx/policy/model_13900.pt
```

ONNX 合同：

```text
input:  actor_obs, float32, [1, 572]
output: action, float32, [1, 29]
opset: 13
```

JIT/ONNX 随机输入一致性：

```text
max_abs_error = 8.106231689453125e-06
```

控制频率：

```text
policy_hz = 100
recommended_low_level_pd_hz = 1000
```

不要使用 SuperMimic 的 50Hz。

## 3. 两种手的配置

### 3.1 Dex3-1 最大张开夹爪

配置文件：

```text
humanx/deploy_config.json
```

URDF：

```text
humanx/robot/g1_29dof_dex3_open.urdf
```

夹爪姿态：

```text
left_hand_thumb_0  = -1.0471975512 rad (-60°)
right_hand_thumb_0 = +1.0471975512 rad (+60°)
其他手指关节      = 0
```

注意：29 维身体策略不输出手指关节。真机必须通过 Unitree 手部 SDK 单独发送 Dex3-1 手指命令。

### 3.2 旧橡胶假手

配置文件：

```text
humanx/deploy_config_rubber.json
```

URDF：

```text
humanx/robot/g1_29dof_rubber_hand.urdf
```

网格：

```text
humanx/robot/meshes/left_rubber_hand.STL
humanx/robot/meshes/right_rubber_hand.STL
```

橡胶假手是固定手，不需要手指命令。

### 3.3 切换方式

所有 HumanX 脚本都支持 `--config`：

```bash
# Dex3-1
python scripts/humanx/sim2sim.py --config deploy_config.json

# 橡胶假手
python scripts/humanx/sim2sim.py --config deploy_config_rubber.json
```

真机：

```bash
# Dex3-1
python scripts/humanx/run_real.py --iface <网卡> --config deploy_config.json

# 橡胶假手
python scripts/humanx/run_real.py --iface <网卡> --config deploy_config_rubber.json
```

## 4. 目录结构

```text
humanx/
├── AGENT_PROMPT.md
├── LAPTOP_HANDOFF.md
├── deploy_config.json
├── deploy_config_rubber.json
├── obs_layout.json
├── verification.json
├── policy/
│   ├── model_13900.onnx
│   └── model_13900.pt
├── reference/
│   ├── basketball_catch_only_80_dex3_1.pkl
│   └── catch_reference.npz
├── robot/
│   ├── g1_29dof_dex3_open.urdf
│   ├── g1_29dof_rubber_hand.urdf
│   └── meshes/
│       ├── left_rubber_hand.STL
│       └── right_rubber_hand.STL
└── tools/
    └── verify_bundle.py

src/humanx_deploy/
├── __init__.py
├── config.py
├── math_utils.py
├── urdf_fk.py
├── reference.py
├── obs_builder.py
├── policy.py
└── hand.py

scripts/humanx/
├── sim2sim.py
└── run_real.py

tests/
└── test_humanx_deploy.py
```

## 5. 观测结构

`actor_obs` 总维度 572，顺序必须严格为：

```text
actions                      29
base_ang_vel                  3
dof_pos                      29
dof_vel                      29
history_actor               384
local_curr_ball_position      3
pd_error                     29
projected_gravity             3
reference_command            63
```

训练代码使用 `sorted(obs_config)` 拼接，因此必须按字母序，不能按 YAML 列表顺序。

缩放：

```text
base_ang_vel              × 0.25
projected_gravity         × 1.0
dof_pos                   × 1.0
dof_vel                   × 0.05
actions                   × 1.0
pd_error                  × 1.0
local_curr_ball_position  × 1.0
reference_command         × 1.0
history_actor             × 1.0
```

`pd_error`：

```text
pd_error = target_q - measured_q
```

`history_actor` 为 4 帧历史，每帧 96 维：

```text
actions                      29
base_ang_vel                  3
dof_pos                      29
dof_vel                      29
local_curr_ball_position      3
projected_gravity             3
```

历史缓冲语义：

```text
长度：4
顺序：最新帧在前
初始化：全零
更新：先构造当前 obs，再把当前帧写入历史，供下一步使用
```

`reference_command` 为 63 维：

```text
9 个未来时刻
× 2 只手
× 3 维位置
+ 9 个接触标志
```

未来时刻：

```text
[0, 1, 3, 6, 10, 15, 20, 25, 30]
```

身体：

```text
left_hand_link
right_hand_link
```

## 6. 动作和 PD

动作映射：

```text
target_q = default_q + action_scale * action
```

`action_scale` 是逐关节向量：

```text
action_scale_i = 0.25 × effort_limit_i / kp_i
```

必须从配置读取：

```text
joints.default_q
joints.kp
joints.kd
joints.action_scale
joints.effort_limit
joints.pos_lower_limit
joints.pos_upper_limit
joints.vel_limit
joints.dof_names
```

PD：

```text
tau = kp * (target_q - q) - kd * dq
tau = clip(tau, -effort_limit, effort_limit)
```

## 7. 参考动作

部署 NPZ：

```text
humanx/reference/catch_reference.npz
```

参考帧率：

```text
50fps
```

接触时间：

```text
contact_time = 0.92s
```

动作起点公式：

```text
motion_start_time = contact_time - flight_time
```

Sim2Sim 和真机 runner 现在使用动态 TTC：

```text
TTC = 预测球进入接球范围的时间
motion_time = contact_time - TTC
```

球静止时 `TTC = inf`，参考保持第 0 帧；球发出后参考时间自动增加。

运行时需要：

1. 根据当前时间读取参考动作；
2. 生成未来 9 个时刻的左右手参考位置；
3. 生成 9 个接触标志；
4. 将参考位置从世界坐标转换到机器人当前 heading-local 坐标；
5. 使用相同的时间插值方式。

## 8. 笔记本端第一步：环境检查

确认 Python 环境具备：

```text
numpy
onnxruntime
mujoco
opencv-python
pyrealsense2
matplotlib
Pillow
pygame
cyclonedds==0.10.2
unitree_sdk2_python
```

如果使用仓库现有虚拟环境：

```bash
cd /path/to/g1_walk_deploy
source env.sh
python - <<'PY'
import numpy, onnxruntime, mujoco
print('numpy', numpy.__version__)
print('onnxruntime', onnxruntime.__version__)
print('mujoco', mujoco.__version__)
PY
```

如果 `mujoco` 不存在，先安装：

```bash
pip install mujoco
```

## 9. 第二步：部署包校验

```bash
cd /path/to/g1_walk_deploy
python humanx/tools/verify_bundle.py
```

必须输出：

```text
status: passed
max_abs_error_jit_vs_onnx: 8.106231689453125e-06
```

该脚本会校验两个配置中列出的所有文件大小和 SHA256。

## 10. 第三步：运行合同测试

```bash
cd /path/to/g1_walk_deploy
python -m pytest -q tests/test_humanx_deploy.py
```

应通过 4 项：

```text
test_config_and_policy_contract
test_reference_and_observation_contract
test_fixed_hand_pose
test_rubber_hand_config_and_runtime
```

如果没有 pytest：

```bash
pip install pytest
```

## 11. 第四步：MuJoCo Sim2Sim

### 11.1 Dex3-1 配置

```bash
python scripts/humanx/sim2sim.py \
  --config deploy_config.json \
  --output deploy_logs/humanx_sim2sim_dex3.json
```

### 11.2 橡胶假手配置

```bash
python scripts/humanx/sim2sim.py \
  --config deploy_config_rubber.json \
  --output deploy_logs/humanx_sim2sim_rubber.json
```

默认 MuJoCo 模型：

```text
unitree_mujoco/unitree_robots/g1/scene_29dof.xml
```

可通过 `--model` 指定其他 MJCF。

### 11.3 当前 Sim2Sim 的含义

当前 Sim2Sim：

- 使用官方 G1 29-DoF MJCF；
- 默认从参考动作首帧开始；
- 默认运行完整参考时长 `1.58s`；
- 默认不执行 ONNX 静态待机；
- 100Hz 策略；
- 1kHz PD；
- 使用参考动作中的脚本球轨迹作为 `local_curr_ball_position`；
- 不模拟真实 D435 视觉；
- 不使用 Dex3 精确手指网格；
- 不模拟真实球与 Dex3 手指的接触动力学。

可选 `--standby-seconds` 现在是参考首帧的纯 PD 保持，不是 ONNX 静态待机。默认值为 0。

因此它主要验证：

- ONNX 是否能运行；
- 572 维观测是否能构造；
- 参考命令是否能生成；
- PD 和关节顺序是否正确；
- 策略是否能持续输出有限动作；
- 机器人是否明显摔倒。

### 11.4 Sim2Sim 验收标准

至少检查：

```text
status = passed
num_aborts = 0
min_pelvis_height > 0.5
max_tilt_rad 合理
max_joint_velocity_fraction < 1.0
```

默认已经运行完整参考时长。重复多次即可：

```bash
python scripts/humanx/sim2sim.py --config deploy_config.json
python scripts/humanx/sim2sim.py --config deploy_config_rubber.json
```

不要把 `--seconds` 设置为超过参考时长来评估策略稳定性；训练 episode 在参考结束后结束，超时运行属于分布外测试。

### 11.5 篮球物理与接球判定

Sim2Sim 现在默认加入：

- 半径 `0.1m`、质量 `0.5kg` 的篮球刚体；
- 参考动作给出的初始球位置和速度；
- 球与地面、机器人、手部的碰撞；
- 使用仿真球位置构造 `local_curr_ball_position`；
- 手球接触检测；
- 最小手球距离、首次接触时间、最终球高和球速；
- `catch_success` 判定。

Dex3 使用训练手部偏移处的盒形手掌碰撞代理；橡胶手使用官方 MJCF 的橡胶手网格。手指级接触尚未模拟。

修复后的真实物理结果：

```text
Dex3：发射后 0.906s 接触，最终手球距离 0.183m，catch_success = true
橡胶手：发射后 0.917s 接触，最终手球距离 0.166m，catch_success = true
两种手：policy_stable = true，num_aborts = 0
```

本次修复的关键点：

- `dof_pos` 必须是 `q - default_dof_pos`；
- reset 后 `actions` 必须为 0；
- `pd_error` 使用上一帧原始策略目标，不是限速后的命令；
- 默认关闭实际目标限速，`--target-rate` 默认 `1000rad/s`；
- Sim2Sim 默认运行完整 `1.58s` 参考 episode。

报告和视频：

```text
deploy_logs/humanx_ball_physics/summary.json
deploy_logs/humanx_ball_physics/dex3.json
humanx/videos/sim2sim/dex3.mp4
deploy_logs/humanx_ball_physics/rubber.json
humanx/videos/sim2sim/rubber.mp4
```

当前两种手的 Sim2Sim 接球门均已通过。Dex3 仍使用盒形手掌代理，手指级接触尚未模拟；真机前仍需验证精确手部几何和实际夹持策略。

### 11.6 动态 TTC 参考时钟

Sim2Sim 现在按以下逻辑更新参考帧：

```text
TTC = 预测球进入接球范围所需时间
t_ref = 0.92 - TTC
```

具体行为：

- 球静止：`TTC = inf`，`t_ref = 0`；
- 球缓慢但不可达：`TTC = inf`，`t_ref = 0`；
- 球发出：`TTC` 有限，`t_ref` 从 0 开始增加；
- 球接近接球范围：`t_ref` 接近 `0.92s`；
- 接触后：锁定 `t_ref = 0.92s`，随后按真实时间继续到 `1.58s`；
- 发射后 `t_ref` 单调不回退。

默认场景：

```text
WAIT_BALL 0.1s
→ ALIGN 0.1s
→ 发球
→ POLICY 1.58s
```

长静止等待不应运行接球策略，应由独立 ready 控制器保持；发球瞬间才 reset 策略历史并启动动态时钟。

## 12. 第五步：D435 球观测联调

现有球观测适配已经存在：

```text
scripts/perception/run_humanx_ball_observation.py
src/ball_perception/humanx.py
```

真机 runner 默认读取：

```text
/tmp/g1_humanx_ball_obs.sock
```

启动方式：

```bash
python scripts/perception/run_humanx_ball_observation.py \
  --calibration <标定文件> \
  --input-socket /tmp/g1_ball_state.sock \
  --output-socket /tmp/g1_humanx_ball_obs.sock \
  --print
```

消息格式：

```json
{
  "timestamp": 123.0,
  "local_curr_ball_position": [x, y, z],
  "local_curr_ball_velocity": [vx, vy, vz],
  "valid": true,
  "reason": "ok",
  "confidence": 0.9,
  "source_timestamp": 122.9
}
```

真机 runner 只使用：

```text
valid
local_curr_ball_position
```

如果 `valid=false` 或位置不是有限三维向量，runner 会进入 DAMP。

runner 使用连续球观测估计世界坐标速度：

```text
world_pos = base_pos + R_heading^T @ local_pos
ball_vel = (world_pos(t) - world_pos(t-1)) / dt
```

`WAIT_BALL` 只有在球速超过 `--min-launch-speed` 且 TTC 小于 `--max-start-ttc` 时才进入 `POLICY`。

### 12.1 先不使用视觉

第一轮真机建议使用脚本球轨迹：

```bash
python scripts/humanx/run_real.py \
  --iface <网卡> \
  --config deploy_config.json \
  --scripted-ball
```

这种模式不会绑定球观测 socket。

## 13. 第六步：DDS 和 Bridge 检查

真机 runner 复用：

```text
scripts/deploy/bridge/g1_bridge_io.py
scripts/deploy/bridge/g1_bridge.cpp
scripts/deploy/g1_common.py
```

需要确认：

```text
g1_bridge 已编译
libg1bridge_client.so 存在
网卡正确
DDS domain 正确
mode_machine = 5
遥控器按键正常
500Hz 命令线程正常
```

默认要求：

```text
mode_machine = 5
```

如机器人型号不同，可显式指定：

```bash
--expected-mode-machine 5
```

## 14. 第七步：理解真机状态机

当前 `run_real.py` 的状态：

```text
DAMP
→ ALIGN
→ HOLD
→ WAIT_BALL
→ POLICY
→ DAMP
```

遥控器：

```text
L2+up   从 DAMP 开始首帧对齐
R1+X    从 HOLD 进入 WAIT_BALL；检测到球发出后自动启动 POLICY
L2+B    立即 DAMP
```

启动顺序：

1. 机器人悬吊；
2. 启动 runner；
3. 等待低层状态和 `mode_machine` 检查；
4. 按 `L2+up` 对齐首帧；
5. 等待进入 `HOLD`；
6. 检查姿态、温升、电流；
7. 按 `R1+X` 进入 `WAIT_BALL`；
8. 保持球静止，确认参考停在第 0 帧；
9. 发球，runner 根据球速度和 TTC 自动进入 `POLICY`；
10. 任意异常按 `L2+B`。

`--scripted-ball` 保留旧的固定时间调试模式，不经过 `WAIT_BALL`。

## 15. 当前真机 runner 的限制

以下内容必须在真机前处理或确认。

### 15.1 Base 位置

当前真机 runner 使用：

```text
runtime.reference.root_pos[0]
```

作为固定 base 位置。

这意味着第一版假设：

- 机器人初始位置与参考坐标对齐；
- 测试过程中 base 平移很小。

如果机器人位置不一致，参考手部位置会产生平移偏差。正式部署应增加：

- 里程计；
- 外部定位；
- 或初始 base pose 标定。

### 15.2 Dex3 手指命令

当前 29-DoF bridge 不发送 Dex3 手指命令。

Dex3-1 测试时，必须单独实现：

```text
left_hand_thumb_0  = -60°
right_hand_thumb_0 = +60°
其他手指关节      = 0
```

建议使用 Unitree 手部 SDK，在策略启动前发送并确认到达。

### 15.3 真机未经硬件验证

`run_real.py` 是初版真机适配，还没有在真实 G1 上运行过。

真机前必须 review：

- 安全状态机；
- 遥控器映射；
- DDS 时序；
- 低层状态超时；
- 电机温升；
- base 坐标；
- 球观测延迟；
- 手指独立控制。

### 15.4 Sim2Sim 模型不是精确 Dex3 手部模型

当前 Sim2Sim 使用官方 G1 MJCF，不包含精确 Dex3 手指碰撞。

如果 Dex3 手部接触对结果影响很大，需要：

1. 将 `g1_29dof_dex3_open.urdf` 转成 MJCF；
2. 保留相同 29 个身体关节；
3. 添加 Dex3 固定手部网格；
4. 用转换后的模型重新跑 Sim2Sim。

## 16. 真机分阶段验收

### 阶段 A：悬吊、无策略

- 机器人吊架承重；
- 只发送 DAMP；
- 检查关节方向；
- 检查 IMU 方向；
- 检查遥控器急停；
- 检查 DDS 网卡和 domain；
- 检查 `mode_machine`。

### 阶段 B：首帧对齐

- `L2+up` 对齐参考首帧；
- 检查关节误差；
- 检查重力方向；
- 检查是否有异常温升。

### 阶段 C：双脚接地待机

- 吊架逐渐放松；
- 双脚平放承重；
- 保持首帧；
- 观察 10～30 秒；
- 检查膝盖、腰部和手臂温升。

### 阶段 D：单次脚本抛球

- 使用 `--scripted-ball`；
- 低速、单次；
- 记录接触时刻；
- 检查是否摔倒、误接触、漏接。

### 阶段 E：多次统计

- 连续 20 次；
- 记录成功率；
- 记录失败原因；
- 记录温升；
- 再考虑加入 D435 视觉。

## 17. 两种手的测试矩阵

至少完成：

| 测试 | Dex3-1 | 橡胶假手 |
|---|---|---|
| 部署包校验 | 必须 | 必须 |
| 合同测试 | 必须 | 必须 |
| Sim2Sim smoke | 必须 | 必须 |
| Sim2Sim 完整动作 | 必须 | 必须 |
| 真机悬吊 DAMP | 必须 | 必须 |
| 真机首帧对齐 | 必须 | 必须 |
| 真机接地待机 | 必须 | 必须 |
| 脚本抛球 | 必须 | 必须 |
| D435 视觉闭环 | 后续 | 后续 |

## 18. 常见问题

### ONNX 输入维度错误

检查是否误用了 SuperMimic 的 `obs[1,930] + goal[1,680]`。

HumanX 是：

```text
actor_obs [1,572] -> action [1,29]
```

### 策略频率错误

不要使用 50Hz。HumanX 使用 100Hz。

### 动作缩放错误

不要使用统一 0.25。必须使用配置中的逐关节 `action_scale`。

### 球观测无效

检查：

```text
/tmp/g1_humanx_ball_obs.sock
```

以及消息中的：

```text
valid = true
local_curr_ball_position 为有限三维向量
```

### 真机 runner 立即退出

检查：

```text
mode_machine = 5
g1_bridge 是否编译
libg1bridge_client.so 是否存在
网卡和 domain 是否正确
```

### Dex3 手指不动

这是预期：29 维 bridge 不控制手指。必须单独发送手部 SDK 命令。

## 19. 笔记本端最终交付

完成后应提交：

1. 环境验证结果；
2. `verify_bundle.py` 输出；
3. pytest 输出；
4. Dex3 Sim2Sim 报告和视频；
5. 橡胶假手 Sim2Sim 报告和视频；
6. D435 球观测联调结果；
7. 真机分阶段测试记录；
8. 两种手的接球成功率；
9. 已知 sim-to-real 差异；
10. 是否需要重训或调整参考轨迹。

## 20. 安全要求

- 真机测试必须使用吊架；
- 必须有独立急停；
- 必须有第二个 SSH 终端；
- 不要把 SSH 断开当作急停；
- 不在 Sim2Sim 通过前运行真机策略；
- 不在无球观测且非 `--scripted-ball` 模式下启动策略；
- 发现温升、抖动、姿态异常立即 `L2+B` DAMP；
- 真机运行前必须由用户明确确认。
