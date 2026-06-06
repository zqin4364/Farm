# FarmEnv

当前仓库已经收口为一条主实验路径：

- 环境：`FarmEnv.envs.farm`
- 训练入口：`FarmEnv.scripts.train`
- 评估入口：`FarmEnv.scripts.eval`
- Runner：`FarmEnv.runners.*`
- Buffer：`FarmEnv.buffers.*`
- 旧版本和多入口脚本：`FarmEnv/legacy/`

## 当前状态

这个仓库的代码结构已经统一，并已在 `conda activate farm` 环境下完成主路径验证。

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

Smoke test：

```bash
python3 -m FarmEnv.scripts.smoke_test --target all
python3 -m FarmEnv.scripts.smoke_test --target mappo_shared --run-eval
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

## 已完成的结构整理

- `farm_v0` 已扶正为 `FarmEnv.envs.farm`
- `runner/` 已重命名为 `runners/`
- `script/` 已重命名为 `scripts/`
- `shared_buffer.py` 和 `separate_buffer.py` 已拆到 `buffers/`
- 非主线路径已归档到 `legacy/`

## 本轮验证结果

已完成：

- `python3 -m compileall` 通过
- `python -m FarmEnv.scripts.train --help` 通过
- `python -m FarmEnv.scripts.eval --help` 通过
- `conda activate farm` 环境下训练入口验证通过
- `ParallelEnv` 的 `num_agents` 只读属性冲突已修复

建议在正式实验前继续做一次最小闭环检查：

- `python -m FarmEnv.scripts.smoke_test --target all`
- 如需评估闭环，再跑 `python -m FarmEnv.scripts.smoke_test --target mappo_shared --run-eval`

## 建议的下一步

1. 清理和收敛配置项，删掉已经无效或误导性的参数。
2. 给 `shared_runner`、`share_runner_ippo`、`separated_runner` 补最小 smoke test。
3. 检查 `eval` 对 shared 和 separate checkpoint 的加载路径是否都稳定。
4. 清理 `legacy/` 之外仍然残留的旧测试脚本和缓存文件。
