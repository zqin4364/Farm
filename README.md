# FarmEnv


- 环境：`FarmEnv.envs.farm`
- 训练入口：`FarmEnv.scripts.train`
- 评估入口：`FarmEnv.scripts.eval`
- Runner：`FarmEnv.runners.*`
- Buffer：`FarmEnv.buffers.*`


## 统一入口

训练：

```bash
python3 -m FarmEnv.scripts.train --algo mappo --policy_mode shared --experiment_name exp_mappo
python3 -m FarmEnv.scripts.train --algo ippo --policy_mode shared --experiment_name exp_ippo_shared
python3 -m FarmEnv.scripts.train --algo ippo --policy_mode separate --experiment_name exp_ippo_separate
```

评估：

```bash
python3 -m FarmEnv.scripts.eval --algo mappo --policy_mode shared --experiment_name exp_mappo
python3 -m FarmEnv.scripts.eval --algo ippo --policy_mode shared --experiment_name exp_ippo_shared
python3 -m FarmEnv.scripts.eval --algo ippo --policy_mode separate --experiment_name exp_ippo_separate
```

```

## 结果目录

训练和评估统一使用：

```text
FarmEnv/results/<experiment_name>/<env_variant>/
```

默认 `env_variant=farm`，因此常见目录是：

```text
FarmEnv/results/<experiment_name>/farm/
```

评估日志在：

```text
FarmEnv/results/<experiment_name>/farm/eval_log/
```

## 参数约束

- `--env_variant` 当前只支持 `farm`
- `--algo mappo` 目前只支持 `--policy_mode shared`
- `--algo ippo` 支持 `--policy_mode shared` 和 `--policy_mode separate`


