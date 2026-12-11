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
