# HumanX 视频索引

所有视频已纳入 Git，拉取最新 `main` 后直接打开即可。

## 1. 最终训练随机测试

模型：`model_13900.pt`，Dex3-1 最大张开夹爪。

```text
humanx/videos/training/model_13900_seed_606.mp4
humanx/videos/training/model_13900_seed_607.mp4
humanx/videos/training/model_13900_seed_608.mp4
humanx/videos/training/model_13900_seed_609.mp4
humanx/videos/training/model_13900_seed_610.mp4
```

## 2. Sim2Sim 接球视频

### Dex3-1

```text
humanx/videos/sim2sim/dex3.mp4
```

结果：

```text
hand_contact = true
first_contact_time = 0.901s
catch_success = true
```

### 橡胶假手

```text
humanx/videos/sim2sim/rubber.mp4
```

结果：

```text
hand_contact = true
first_contact_time = 0.916s
catch_success = true
```

## 3. 对应报告

```text
deploy_logs/humanx_ball_physics/summary.json
deploy_logs/humanx_ball_physics/dex3.json
deploy_logs/humanx_ball_physics/rubber.json
deploy_logs/humanx_sim2sim_fixed/summary.json
```

## 4. 如果找不到视频

先确认仓库和分支：

```bash
cd /path/to/g1_walk_deploy
git branch --show-current
git pull origin main
git log -1 --oneline
```

然后确认文件存在：

```bash
ls -lh humanx/videos/training
ls -lh humanx/videos/sim2sim
```

如果文件不存在，说明还没有拉取最新提交。
