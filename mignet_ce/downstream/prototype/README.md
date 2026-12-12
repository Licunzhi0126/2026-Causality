# Prototype 消融

在服务器项目目录逐条执行。配置沿用 `configs/full_optimal/sensitivity.json` 的四组 Spot 数据。`configs/full_optimal/prototype.json` 固定初始 K 为 40、100、200、300、500，固定两阶段预算上限为 3,000 + 3,000，保存早停和占用门槛。

## 核对输入和任务数

```bash
python -B -u -m mignet_ce.downstream.prototype --batch-config configs/full_optimal/sensitivity.json --data-base '/home/jovyan/public/datasets' --output-root output/full_optimal_prototype --devices auto --compare-hks --dry-run
```

## 准备并验收统一 HKS

```bash
python -B -u -m mignet_ce.downstream.prototype --batch-config configs/full_optimal/sensitivity.json --data-base '/home/jovyan/public/datasets' --output-root output/full_optimal_prototype --devices auto --compare-hks --stage prepare
```

看 `results/hks_checks.json` 中四组的 `hks_repeat_identical`、残差、截断谱间隔，以及三个可用数据集的旧 / 新 HKS 和微观 PIJ 数值差异。蝾螈使用新策略独立复算两次。若出现 `near_degenerate_cutoff` 标记，先检查对应端的第 6/7 个特征值间距和 HKS 输出。每组五个 K 引用同一个已经封存的准备结果。

## 正式训练

```bash
python -B -u -m mignet_ce.downstream.prototype --batch-config configs/full_optimal/sensitivity.json --data-base '/home/jovyan/public/datasets' --output-root output/full_optimal_prototype --devices auto --compare-hks --stage train
```

重复执行相同命令可复用完整任务。每个任务按实际停止边界保存逐轮指标和 checkpoint。`L_within_dynamics`、`L_inter` 等零权重诊断按日志间隔采样，空白表示该轮未计算。选出的 checkpoint 会重新评估这些诊断。所有实际加权损失、EI、CQ、Gap 和 Hard K 均逐轮保存。

结果在 `results/prototype.csv`、`results/convergence.csv`、`figures/prototype/` 和 `figures/convergence/`。每阶段有 `plateau` 或 `epoch_cap` 状态，CPU 运行的 CUDA 显存列留空。

```bash
python -B -u -m mignet_ce.downstream.prototype --output-root output/full_optimal_prototype --stage collect
```

## 统一 K 和训练上限验证

在服务器项目目录逐条执行。`prototype_unified.json` 对四个样本统一使用初始 K=100、两阶段各 4000 轮上限和独立早停。Stage 2 比较相邻两个 200 轮窗口的 ΔEI 与 CQ 中位数，最近窗口还需要至少 80% 的轮次符合严格 checkpoint 条件。

先从旧实验的服务器目录重新验收 Keff 写出失败的任务。恢复会核对旧 Keff 公式、完整训练记录、所选 checkpoint 和其他验收指标，再把重新计算的 Keff 写进结果表。保留原始训练产物。

```bash
python -B -u -m mignet_ce.downstream.prototype --output-root output/full_optimal_prototype --stage collect --recover-keff
```

用旧实验逐轮 `metrics.csv` 回放 Stage 2。`replay_stop=none_observed` 表示已保存的训练轨迹内没有触发候选规则。`selected_after_replay_stop=True` 表示原本选出的 checkpoint 出现在候选停点之后。

```bash
python -B -u -m mignet_ce.downstream.prototype.replay --output-root output/full_optimal_prototype --profile configs/full_optimal/prototype_unified.json --prototype-k 100 500
```

确认 dry run 列出四个训练任务，再执行准备和训练。新结果写到独立目录，便于与原 3000 + 3000 的 K=100 结果对照。

```bash
python -B -u -m mignet_ce.downstream.prototype --profile configs/full_optimal/prototype_unified.json --batch-config configs/full_optimal/sensitivity.json --data-base '/home/jovyan/public/datasets' --output-root output/full_optimal_prototype_unified --seed 42 --devices auto --compare-hks --dry-run
python -B -u -m mignet_ce.downstream.prototype --profile configs/full_optimal/prototype_unified.json --batch-config configs/full_optimal/sensitivity.json --data-base '/home/jovyan/public/datasets' --output-root output/full_optimal_prototype_unified --seed 42 --devices auto --compare-hks --stage prepare
python -B -u -m mignet_ce.downstream.prototype --profile configs/full_optimal/prototype_unified.json --batch-config configs/full_optimal/sensitivity.json --data-base '/home/jovyan/public/datasets' --output-root output/full_optimal_prototype_unified --seed 42 --devices auto --compare-hks --stage train
```

在 `results/prototype.csv` 对照两阶段实际轮次、停止原因、所选 checkpoint 和最终指标，在 `figures/convergence/` 查看各阶段曲线。可对新的逐轮历史再运行回放命令，检查实际早停能否复现。
