# HumanX G1 接球策略部署任务提示词

你是在笔记本侧 `g1_walk_deploy` 文件夹工作的部署 agent。之前的 agent 已经部署过 SuperMimic，因此你已经具备 Unitree G1 的 DDS、遥控器、PD 控制、阻尼、急停、Sim2Sim 和真机安全流程经验。

现在要部署的是 **HumanX 篮球接球策略**，不是 SuperMimic。请复用已有基础设施，但不要复用 SuperMimic 的模型输入、输出、50Hz 时序或动作缩放。

## 1. 最终资源包

服务器侧已生成并验证：

```text
/mnt/Ddisk/HumanX/xmimic/logs/HumanX/20261231_192836-CatchDex3BimanualOpen13300R8-motion_tracking-g1_29dof/humanx_deploy_bundle_13900.tar.gz
```

请把该文件复制到笔记本，解压到：

```text
g1_walk_deploy/humanx/
```

解压后应包含：

```text
humanx/
├── deploy_config.json
├── obs_layout.json
├── verification.json
├── policy/
│   ├── model_13900.onnx
│   └── model_13900.pt
├── reference/
│   └── basketball_catch_only_80_dex3_1.pkl
├── robot/
│   └── g1_29dof_dex3_open.urdf
└── tools/
    └── verify_bundle.py
```

首先运行：

```bash
cd g1_walk_deploy/humanx
python tools/verify_bundle.py
```

必须输出：

```text
status: passed
max_abs_error_jit_vs_onnx: 8.106231689453125e-06
```

## 2. 模型合同

最终策略：

```text
checkpoint: model_13900.pt
ONNX: policy/model_13900.onnx
JIT: policy/model_13900.pt
```

ONNX 合同：

```text
input:  actor_obs, float32, [1, 572]
output: action, float32, [1, 29]
opset: 13
```

策略频率：

```text
100Hz
```

不是 SuperMimic 的 50Hz。

动作：

```text
target_q = default_q + action_scale * action
```

`action_scale` 是逐关节向量，不是统一 0.25。必须从 `deploy_config.json` 读取：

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

`pd_error`：

```text
pd_error = target_q - measured_q
```

## 3. 观测结构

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

训练代码按字母序拼接观测字段，不能按 YAML 列表顺序。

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

`history_actor` 为 4 帧历史，每帧 96 维：

```text
actions                      29
base_ang_vel                  3
dof_pos                      29
dof_vel                      29
local_curr_ball_position      3
projected_gravity             3
```

历史为 4 帧、最新在前、初始全零；先构造当前观测，再更新历史。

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

## 4. 参考动作与抛球时间

参考文件：

```text
reference/basketball_catch_only_80_dex3_1.pkl
```

参考帧率：

```text
50fps
```

接触帧：

```text
contact_time = 0.92s
```

动作起点：

```text
motion_start_time = contact_time - flight_time
```

运行时需要：

1. 根据当前时间读取参考动作；
2. 生成未来 9 个时刻的左右手参考位置；
3. 生成未来 9 个接触标志；
4. 将参考位置转换到机器人当前 base 坐标系；
5. 保持与训练时一致的 heading 对齐方式。

第一版真机使用脚本化抛球，不接视觉。`local_curr_ball_position` 使用脚本轨迹或外部给定球轨迹，不允许填 0。

## 5. 夹爪

策略只输出 29 个身体关节，不输出手指关节。

真机夹爪固定为：

```text
left_hand_thumb_0  = -1.0471975512 rad  (-60°)
right_hand_thumb_0 = +1.0471975512 rad  (+60°)
其他手指关节      = 0
```

请把夹爪控制做成独立安全状态：

- DAMP 时保持或缓慢放松；
- 策略启动前确认夹爪已到目标位置；
- 不要把 14 个手指关节塞进 29 维策略输出；
- 如果真机手指模型不同，保留独立夹爪命令接口。

## 6. 需要实现的文件

请在 `g1_walk_deploy` 中新增 HumanX 适配层，建议结构：

```text
g1_walk_deploy/
├── humanx/
│   ├── config.yaml
│   ├── runtime/
│   │   ├── onnx_runner.py
│   │   ├── obs_builder.py
│   │   ├── reference_provider.py
│   │   ├── pd_controller.py
│   │   ├── hand_commander.py
│   │   └── state_machine.py
│   ├── sim2sim/
│   │   ├── run_sim2sim.py
│   │   └── mujoco_env.py
│   └── deploy/
│       ├── run_humanx.py
│       └── safety.py
└── tools/
    └── verify_humanx_contract.py
```

必须实现：

### `onnx_runner.py`

- 加载 ONNX Runtime；
- 输入 `actor_obs [1,572]`；
- 输出 `action [1,29]`；
- 检查 NaN/Inf；
- 记录推理耗时。

### `obs_builder.py`

- 按第 3 节顺序构造 572 维观测；
- 维护 4 帧历史；
- 计算 `pd_error = target_q - measured_q`；
- 处理 base 坐标系转换；
- 处理球位置时间戳。

### `reference_provider.py`

- 读取 PKL；
- 计算 `motion_start_time = 0.92 - flight_time`；
- 输出未来 9 帧左右手位置；
- 输出 9 个接触标志；
- 支持 heading 对齐。

### `pd_controller.py`

- 使用 `deploy_config.json` 的 `kp/kd/default_q/action_scale`；
- 输出 PD 力矩或关节目标；
- 100Hz 策略；
- 低层 PD 建议 1000Hz；
- 力矩和关节限位必须启用。

### `hand_commander.py`

- 独立发送 Dex3-1 夹爪目标；
- 左右拇指 ±60°；
- 其他手指 0；
- 提供 ready/damping 状态。

### `state_machine.py`

状态顺序：

```text
DAMP
→ ALIGN_FIRST_FRAME
→ HOLD_FIRST_FRAME
→ FEET_IDLE
→ CATCH_READY
→ CATCH_RUNNING
→ DAMP
```

安全规则：

- 上电默认 DAMP；
- 未完成首帧对齐禁止策略；
- 接地未稳定禁止完整接球；
- 任意异常立即 DAMP；
- 通信中断立即 DAMP；
- 不把 SSH 断开当作急停。

## 7. Sim2Sim 验收

先在 MuJoCo 完成：

1. 加载 HumanX ONNX；
2. 使用相同 URDF/MJCF；
3. 100Hz 推理；
4. 相同 PD 参数；
5. 相同观测构造；
6. 脚本化球轨迹；
7. 从首帧开始完整接球。

验收指标：

- 无 NaN/Inf；
- 无异常摔倒；
- 关节顺序正确；
- 目标角与仿真角误差合理；
- 球手接触时刻与参考一致；
- 连续 20 次脚本抛球统计接球率；
- 保存日志和视频。

Sim2Sim 未通过前不要运行真机策略。

## 8. 真机分阶段验收

必须保持吊架保护、独立急停和第二个 SSH 终端。

阶段 A：悬吊、无策略

- DAMP；
- 检查关节方向；
- 检查 IMU 方向；
- 检查 DDS 网卡和域 ID；
- 遥控器急停阻尼。

阶段 B：首帧对齐

- 平滑对齐参考首帧；
- 保持首帧；
- 检查关节误差和重力方向；
- 建议阈值：

```text
单关节误差 < 0.15 rad
重力方向差异 < 0.35
```

阶段 C：双脚接地待机

- 吊架逐渐放松；
- 双脚平放承重；
- 同一个 ONNX 跑固定首帧待机；
- 观察 10～30 秒稳定性、温升、电流。

阶段 D：单次脚本抛球

- 低速、单次；
- 记录接触时刻；
- 检查是否摔倒、误接触、球没接到；
- 任意异常立即 DAMP。

阶段 E：多次统计

- 连续 20 次；
- 记录成功率、失败原因、温升；
- 再考虑加入视觉。

## 9. 遥控器建议

复用 SuperMimic 习惯：

```text
Start  对齐首帧并保持
A      启动策略/接地待机
B      立即 DAMP，最高优先级
X/Y    重置或切换脚本轨迹，仅 DAMP 状态允许
```

如果现有 `g1_walk_deploy` 遥控映射不同，优先保留现有安全映射，并在配置中说明。

## 10. 不要做的事

- 不要把 SuperMimic 的 `obs[1,930] + goal[1,680]` 套到 HumanX；
- 不要把策略频率改成 50Hz；
- 不要使用统一 action scale 0.25；
- 不要忽略 `pd_error`；
- 不要把 `local_curr_ball_position` 填 0；
- 不要直接使用旧橡胶手 `g1_29dof.xml`；
- 不要让 29 维身体策略控制手指；
- 不要在 Sim2Sim 通过前真机运行；
- 不要在无吊架、无独立急停情况下测试。

## 11. 最终交付

完成后请交付：

1. HumanX 适配层代码；
2. `humanx/config.yaml`；
3. MuJoCo Sim2Sim 脚本和视频；
4. ONNX 合同验证结果；
5. 真机分阶段运行脚本；
6. 安全状态机说明；
7. 遥控器映射；
8. 已知 sim-to-real 风险和待验证项；
9. 不要自动运行真机，先向用户报告并等待明确许可。
