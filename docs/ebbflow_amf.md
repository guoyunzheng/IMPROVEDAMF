# 在 MetaWorld 低维 AMF 上测试 EbbFlow 区间采样

实验基于 `aea890e`，保留初版 `39c7399` 的 AMF 主干、动作归一化、预测方式、MeanFlow 目标和自适应 L2 损失，以及后续的纯 FM 阶段和批量工具。仅低维 AMF 的训练采样器支持新模式。其他批量配置不指定采样器时仍沿用原采样。

## 训练方法

依据 Yuan 等人《EbbFlow》[第 4 节、算法 1 和表 2](https://arxiv.org/abs/2611.11220v2)，FM 对应 `r=t`，速度目标直接来自数据和噪声。MF 对应 `r<t`，目标含网络自身的导数项 `(t-r) du/dt`。缩短区间能限制导数项前的显式系数，同时保留对整个时间轴的采样。导数本身也随输入变化，因此这不保证梯度或误差单调下降。

论文同时调度 FM 比例和 MF 区间。此实验用固定的两阶段比例替换原文从 100% 降至 65% 的 sigmoid 曲线，仅移植式 (10) 和 (11)。

* epoch 0–49 全部使用 FM，跳过 JVP。
* epoch 50–299 每批随机选取 `floor(B × 0.5)` 条序列做 FM，其他序列做 MF。满批 256 条时各 128 条，奇数尾批多一条 MF。FM 保留原先常规和单调时间采样。每条 MF 序列的每个动作位置独立抽取一对时间，替换原来的 min/max 或单调时间对。
* 设 `p = 已完成的优化器更新次数 / 全部 300 轮计划的更新次数`，计入 FM 预训练。将论文 40 万步中的第 10 万步和第 35 万步映射为 25% 与 87.5%。同一次梯度累积中的微批次使用相同上限，AMP 跳过的更新不计入进度。

```text
q = clip((p - 0.25) / 0.625, 0, 1)
H = 0.2 + (H_final - 0.2) q²
a, b 独立服从 LogitNormal(-0.4, 1.0²)
h = H a
r = (1 - h) b
t = r + h
```

这里 H 只限制区间长度 h。即使 H 很小，t 仍能接近 1。训练中没有额外的区间损失权重、KMF 子区间网络或 A2A 训练输入。验证损失始终沿用原版时间采样器，仿真推理沿用 AMF，环境重置时清空上一个回合的动作缓存。

`--ebbflow-max-horizon` 设置二次曲线的终点 `H_final`，取值范围为 0.2 到 1.0，省略时沿用原实验的 1.0。设置 0.5 会把整段增长幅度从 0.8 缩小到 0.3。对应的批量 JSON 项为 `ebbflow_max_horizon`，单任务 Hydra 参数为 `training.ebbflow_max_horizon`。该选项仅用于 `interval_sampler=ebbflow`。同一批次恢复训练时必须保持终点不变。

| 混合阶段的进度，按每轮等量更新估算 | 默认 H_final = 1.0 | H_final = 0.5 |
| --- | ---: | ---: |
| epoch 50 至 75 开始 | 0.200 | 0.200 |
| epoch 150 开始 | 0.328 | 0.248 |
| epoch 200 开始 | 0.556 | 0.333 |
| epoch 250 开始 | 0.897 | 0.461 |
| 约 epoch 262.5 至训练结束 | 1.000 | 0.500 |

## 在服务器启动

进入本分支根目录并激活已装好 MetaWorld 的环境。首次可在原服务器仓库根目录执行下列命令，独立检出本分支并共用原数据目录。若已有这个实验目录，直接进入它，无需重复创建。

```bash
git fetch origin codex/ebbflow-amf &&
git worktree add --detach ../IMPROVEDAMF-ebbflow FETCH_HEAD &&
mkdir -p data &&
ln -s "$PWD/data" ../IMPROVEDAMF-ebbflow/data &&
cd ../IMPROVEDAMF-ebbflow
```

以下命令在实验目录执行。默认是 16 个独立任务（含 bin-picking），seed 42，GPU 0 同时跑 4 个任务，每个任务使用 50 个仿真环境。显存或 CPU 紧张时可在预演与启动命令中加 `--jobs-per-gpu 1`。用 `--tasks reach` 可单独运行一个任务。每个任务需要 100 条成功演示，已有的完整演示会复用，缺失时自动生成。

```bash
cfg=batch_configs/metaworld_ebbflow.json
batch=EbbFlow_FM50_Mix250_s42_$(date +%Y%m%d_%H%M%S)
mkdir -p data/outputs
python scripts/train_metaworld_batch.py --config "$cfg" --batch-name "$batch" --dry-run
nohup python -u scripts/train_metaworld_batch.py --config "$cfg" --batch-name "$batch" \
  --num-epochs 300 --mf-epochs 250 --flow-ratio 0.5 --interval-sampler ebbflow \
  >"data/outputs/$batch.log" 2>&1 </dev/null &
echo "PID=$!  batch=$batch"
```

`--mf-epochs` 表示末尾混合阶段的轮数。纯 FM 轮数等于总轮数减去混合轮数。恢复时保留原来的批次名、配置和命令行覆盖项，追加 `--resume`。已完成的任务会跳过，失败的训练从最近的 latest.ckpt 继续，失败的复测可单独重试。不要将其他分支的检查点放入新实验。

### 两并行，区间上限增长至 0.5

在已有的独立检出目录用 `git fetch origin codex/ebbflow-amf && git merge --ff-only FETCH_HEAD` 更新代码。以下命令沿用原 300 轮配置中的 16 项任务、seed 42、GPU 0、每批 256、50 轮纯 FM 和 250 轮各半混合训练。每次实验使用新的批次名。

```bash
batch=AMF_EbbFlow_H05_FM50_Mix250_E300_P2_seed42_$(date +%Y%m%d_%H%M%S)
mkdir -p data/outputs
nohup python -u scripts/train_metaworld_batch.py \
  --config batch_configs/metaworld_ebbflow.json --batch-name "$batch" \
  --ebbflow-max-horizon 0.5 --jobs-per-gpu 2 \
  >"data/outputs/$batch.log" 2>&1 </dev/null &
echo "PID=$!  batch=$batch"
```

## 如何比较

每个对照均换用新批次名，保持任务、训练种子、训练预算和评测种子一致。

| 参数 | MF 采样 | 用途 |
| --- | --- | --- |
| `--interval-sampler original` | 原 AMF 的常规与单调时间对 | 保留 50+250 的采样基线 |
| `--interval-sampler left_full` | 式 (10)，H 恒为 1 | 分离采样分布的作用 |
| `--interval-sampler ebbflow` | 式 (10) 和 (11) | 与 left_full 比较区间上限调度的作用 |

论文表 2 中，一步生成的固定上限 FID 为 38.85，二次调度为 39.65，二步 ODE 的结果分别为 36.25 和 36.02。图像生成结果不能直接预测机器人任务成功率。建议首先比较三组的独立最终复测和最后三次评测均值，再看各任务峰值。

* `data/outputs/metaworld_batch/<batch>/manifest.json` 保存批次配置、提交号、训练命令和时间。`summary.csv` 汇总任务级指标、分阶段耗时及复测结果。
* 每个 `<task>_seed42/` 有 `resolved_config.yaml`、`logs.json.txt` 和 `checkpoints/`。训练日志的 `mf_h_max` 是该批允许的上限，`mf_h_mean` 和 `mf_h_observed_max` 是该批实际采样的均值和最大值。纯 FM 阶段没有这些字段。
* 训练评测的环境种子为 100000–100049。零基评测轮次为 0、50、100、150、200、250、279、289、299。日志中的 `test/mean_score` 是对应轮次的仿真成功率。保留排名前三的权重及最后一份权重。
* 默认用 200000–200049 复测最佳和最终 EMA 权重，对应 `best_eval_score` 和 `last_eval_score`。训练中选出的峰值与独立复测分列记录。只与此前的 15 项结果比较时，应从 16 项中剔除 bin-picking，并对相同评测轮次取平均。
