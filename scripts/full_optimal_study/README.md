# Full Optimal 论文图

整个流程从服务器项目目录执行。每个代码块是一条独立命令。默认数据根为 `/home/jovyan/public/datasets`。数据放在其他根目录时，在每条命令后加 `--data-base '/实际数据根'`。Spot、Seurat 和网络沿用 Data Factory 的目录结构。

```bash
cd '/work/2026 Causality'
```

## 1. 检查已有输入

```bash
python -B -u -m scripts.full_optimal_study --stage plan
```

六组都显示 `READY` 时直接运行第 3 步。检查只列输入文件的齐备情况。自然计算会再校验 CCI 行序、Spot 与 domain 的成员关系和实际域数量。

## 2. 有缺项时补 Data Factory

```bash
python -B -u -m scripts.full_optimal_study --stage factory-plan
```

只处理某组时，可在命令末尾加 `--dataset mouse_lung`，也可一次列出多个数据集。命令为缺输入的组生成只含所选三阶段、两个 K 的工厂配置，然后打印该组的执行命令。按输出顺序逐条复制。先在 Python 终端补 Spot 并列出缺少的 `Rscript` 命令，再到 R 终端运行每条 `Rscript`，随后回 Python 终端运行登记聚类和建网命令。最后重跑第 1 步。

若 COMMOT checkout 位于仓库 `reference/COMMOT`，在 `factory-plan` 命令后加 `--commot-reference-dir reference/COMMOT`。旧 GRN 目录如果只有边表，需要找到同一运行的 `grn_vim.npy` 和 `grn_summary.tsv`，或者用完整工厂产物替换该组输入路径。

## 3. 计算自然层级指标

```bash
python -B -u -m scripts.full_optimal_study --stage natural
```

沿用 Formal Core 的固定 α = 0.20、CCI Laplacian HKS、GRN legacy NMF 和 KL+OT。每个尺度用三个已选阶段联合标准化 HKS。每个时间对计算各尺度 EI，再计算 Spot→Level 1、Spot→Level 2 和 Level 1→Level 2 的 ΔEI、CQ 和 Direct JS。三个尺度的 Seurat K 和时间对由 `configs/full_optimal/paper_study.json` 指定。输入与协议匹配时可用同一命令继续，已经完成的组会校验并复用。

## 4. 运行 Full Optimal

```bash
python -B -u -m scripts.full_optimal_study --stage optimal --devices cuda:0
```

每组有三个输入尺度和两个时间对。Spot、Level 1 和 Level 2 的训练输出 prototype K 默认分别为 40、40、10。训练沿用 Full Optimal 的 Formal Two-stage，seed 42，1500 epochs。可用 `--devices cuda:0 cuda:1` 指定两张卡。要复用其他已有 Full Optimal 目录，加 `--reuse-optimal '/已有结果目录'`，多个目录可重复添加该参数。任务 ID 和完成标记都匹配时复用旧运行，其余只补缺的训练。分组计算时可加 `--dataset`，全部组完成后再统一作图。

## 5. 出图或独立重画

```bash
python -B -u -m scripts.full_optimal_study --stage render
```

每组生成 `natural_level1`、`natural_level2`、`delta_ei_cq`、`optimal_multiscale` 和 `direct_js`，各有 PNG 和 PDF。`output/full_optimal_study/figures/figure_data.csv` 保存柱状图与 JS 散点图数值。柱状图和 JS 图中 `Optimal` 代表 Spot 输入的最优训练。自然层级使用 Formal Core Spot PIJ，Optimal 使用训练 Spot PIJ。JS 图跨数据集共享刻度。多尺度图每个六格中的两对空间图各自读取该时间对的分组。

`output/full_optimal_study/natural/` 保存自然分析的两张指标表和来源清单。`output/full_optimal_study/optimal/` 是标准 Full Optimal 输出。`output/full_optimal_study/optimal_selection/` 记录绘图使用的已完成训练，包括来自其他目录的匹配运行。重画读取这些选择与原始空间映射。更换样本或已有自然分析的科学配置时使用新的 `--output-root`。

## 统一 Full Optimal 配置的 randomtest

小鼠心脏 Spot 12.5 → 13.5 的 14 个任务共用一份准备结果。随机性统计使用种子 42–51，复现性检查使用同一张 GPU 上的五次 seed 42 训练。第一条 seed 42 训练同时计入两组。训练使用 Full Optimal 的统一默认设置并在同一输出目录续跑未完成任务。

```bash
python -B -u -m scripts.full_optimal_study.randomtest --stage plan --config configs/full_optimal/randomtest_mouse_heart_unified.json --study-config configs/full_optimal/paper_study.json --data-base '/home/jovyan/public/datasets' --output-root output/full_optimal_study/randomtest_unified --devices auto --repeat-device cuda:0
python -B -u -m scripts.full_optimal_study.randomtest --stage train --config configs/full_optimal/randomtest_mouse_heart_unified.json --study-config configs/full_optimal/paper_study.json --data-base '/home/jovyan/public/datasets' --output-root output/full_optimal_study/randomtest_unified --devices auto --repeat-device cuda:0
python -B -u -m scripts.full_optimal_study.randomtest --stage report --output-root output/full_optimal_study/randomtest_unified
```

`runs.csv` 保存每次训练的指标、设备、所选 checkpoint、实际轮次和早停原因。`summary.csv` 汇总两组统计。检查 `results/determinism.json` 中同种子组的状态，并在 `figures/convergence/` 看每个任务的训练曲线。
