# Kselection_epoch2 · 新阶段和候选 K 运行命令

R 与 Python 分开执行。两个终端都从服务器项目目录开始。

```bash
cd '/home/jovyan/work/2026 Causality'
```

先同步以下三份配置。脚本使用上一轮已支持交叉 K 分组和 `--adjacent-pairs-only` 的版本。

- `configs/datasets/mouse_lung_late_k_search.json`
- `configs/datasets/salamandrid_development_meta_k_search.json`
- `configs/natural_k_candidates_epoch2.json`

聚类和网络继续写回各自的 `seurat_k<K>/`、`cci/seurat_k<K>/`、`grn/seurat_k<K>/`。小鼠肺聚类文件仍在 `seurat_k<K>/lung/`。Formal Core 输出写到 `/home/jovyan/work/2026 Causality/output/Kselection_epoch2/` 下。首次运行会重算对应配置中的全量候选，之后可用同一条命令校验已完成结果。

每组的 Python `--plan-r` 会逐个打印缺失样本的 R 命令。在 R 终端运行这些输出即可。每节的 R 示例可以用来核对路径和清单名。R 完成后可以先给对应的 Python 建网命令加 `--dry-run` 检查 Seurat 交接，再执行正式命令。

| 分析 | 候选 K | 相邻时间对 | 预计新增 K × 阶段 |
|---|---:|---:|---:|
| 小鼠肺后期 | 8 | 2 | 24 |
| 蝾螈端脑六阶段 | 8 | 5 | 27 |
| 斑马鱼胚胎发育 | 20 | 5 | 48 |
| 合计 | | 12 | 99 |

预计构建量按前两轮数据齐全计算。以下命令会校验并复用已有完整产物。另有 5 个新 Spot 样本需要准备 Spot 网络，小鼠肺 E14.5 的 Spot 网络会一并检查。

## 1. 小鼠肺 E14.5、E15.5、E16.5

Level 1 用 150、200、250、300。Level 2 用 40、60、80、100。

### Python · 从 E1S1 提取 15.5、16.5 的肺 Spot

已有 `spot/lung/spot_lung_14.5.h5ad`。下面只补 `spot_lung_15.5.h5ad` 和 `spot_lung_16.5.h5ad`，分别预期 2,878 和 3,760 个 Spot。

```bash
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/mouse_lung_late_k_search.json \
  --k-candidates configs/natural_k_candidates_epoch2.json \
  --data-root /home/jovyan/public/datasets/Mouse-embryo/E1S1_domain_factory \
  --mouse-raw-root /home/jovyan/public/datasets/Mouse-embryo/E1S1 \
  --stage-id 15.5 16.5 \
  --steps inputs --existing-factory --resume
```

### Python · 列出三个阶段缺失的聚类

```bash
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/mouse_lung_late_k_search.json \
  --k-candidates configs/natural_k_candidates_epoch2.json \
  --data-root /home/jovyan/public/datasets/Mouse-embryo/E1S1_domain_factory \
  --plan-r --existing-factory
```

### R · 执行上一步输出的 R 命令

下面是 E14.5 K150 缺失时的命令示例。

```bash
Rscript data_factory/scripts/03_run_seurat_k40.R \
  --spot-root /home/jovyan/public/datasets/Mouse-embryo/E1S1_domain_factory/spot \
  --output-root /home/jovyan/public/datasets/Mouse-embryo/E1S1_domain_factory/seurat_k150 \
  --output-layout nested --k 150 --sample-names spot_lung_14.5 \
  --manifest-name domain_manifest_lung_seurat_k150_14.5.csv
```

### Python · 校验 Seurat 并运行三个阶段的 Spot 和 K 网络

```bash
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/mouse_lung_late_k_search.json \
  --k-candidates configs/natural_k_candidates_epoch2.json \
  --data-root /home/jovyan/public/datasets/Mouse-embryo/E1S1_domain_factory \
  --commot-reference-dir COMMOT/reference/COMMOT \
  --steps domains cci grn --domains-in-place --existing-factory --resume
```

### Python · Formal Core 自然分析

配对为 `14.5→15.5`、`15.5→16.5`。

```bash
python -B -u -m mignet_ce.downstream.formal_core_analysis.run_pipeline \
  --stage natural --adjacent-pairs-only \
  --experiment-config configs/datasets/mouse_lung_late_k_search.json \
  --k-candidates configs/natural_k_candidates_epoch2.json \
  --data-root /home/jovyan/public/datasets/Mouse-embryo/E1S1_domain_factory \
  --cci-root /home/jovyan/public/datasets/Mouse-embryo/E1S1_domain_factory/cci \
  --grn-root /home/jovyan/public/datasets/Mouse-embryo/E1S1_domain_factory/grn \
  --output-root '/home/jovyan/work/2026 Causality/output/Kselection_epoch2/mouse_lung_late_k_search' \
  --figure-pair '15.5->16.5' --resume
```

## 2. 蝾螈端脑六阶段

Level 1 用 150、250、350、500。Level 2 用 40、75、90、100。

| 原始 H5AD | 阶段 ID | Spot 文件 | 预期 Spot 数 |
|---|---:|---|---:|
| `Control_Juv.h5ad` | 100 | `spot/spot_telencephalon_100.h5ad` | 11,698 |
| `Adult.h5ad` | 200 | `spot/spot_telencephalon_200.h5ad` | 8,243 |
| `Meta.h5ad` | 300 | `spot/spot_telencephalon_300.h5ad` | 7,441 |

原始 H5AD 放在 `/home/jovyan/public/datasets/salamandrid/`。100、200、300 是文件中的阶段 ID，分析图表使用 Juvenile、Adult、Meta。本节的所有命令统一使用 `salamandrid_development_meta_k_search.json`。

### Python · 准备 Juvenile、Adult 和 Meta 的 Spot

这条命令按 44、54、57、100、200、300 检查 Spot。已有完整 Spot 会校验复用，缺失的从对应 H5AD 生成。Juvenile 使用完整对照片。

```bash
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/salamandrid_development_meta_k_search.json \
  --k-candidates configs/natural_k_candidates_epoch2.json \
  --data-root /home/jovyan/public/datasets/salamandrid \
  --source-root /home/jovyan/public/datasets/salamandrid \
  --steps inputs --existing-factory --resume
```

### Python · 列出六阶段缺失的聚类

预计包含 Juvenile、Adult、Meta 各八个候选，以及 Stage44、54、57 的 K500。以当前实际缺失任务为准。

```bash
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/salamandrid_development_meta_k_search.json \
  --k-candidates configs/natural_k_candidates_epoch2.json \
  --data-root /home/jovyan/public/datasets/salamandrid \
  --source-root /home/jovyan/public/datasets/salamandrid \
  --plan-r --existing-factory
```

### R · 执行上一步输出的 R 命令

下面是 Meta K500 缺失时的命令示例。

```bash
Rscript data_factory/scripts/03_run_seurat_k40.R \
  --spot-root /home/jovyan/public/datasets/salamandrid/spot \
  --output-root /home/jovyan/public/datasets/salamandrid/seurat_k500 \
  --output-layout flat --k 500 --sample-names spot_telencephalon_300 \
  --manifest-name domain_manifest_telencephalon_seurat_k500_300.csv
```

### Python · 建 Juvenile、Adult、Meta 网络，并补早期三个阶段的 K500

```bash
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/salamandrid_development_meta_k_search.json \
  --k-candidates configs/natural_k_candidates_epoch2.json \
  --data-root /home/jovyan/public/datasets/salamandrid \
  --source-root /home/jovyan/public/datasets/salamandrid \
  --reference-root /home/jovyan/public/datasets/salamandrid/references \
  --commot-reference-dir COMMOT/reference/COMMOT \
  --stage-id 100 200 300 \
  --steps domains cci grn --domains-in-place --existing-factory --resume

python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/salamandrid_development_meta_k_search.json \
  --k-candidates configs/natural_k_candidates_epoch2.json \
  --data-root /home/jovyan/public/datasets/salamandrid \
  --source-root /home/jovyan/public/datasets/salamandrid \
  --reference-root /home/jovyan/public/datasets/salamandrid/references \
  --commot-reference-dir COMMOT/reference/COMMOT \
  --stage-id 44 54 57 --layer seurat_k500 \
  --steps domains cci grn --domains-in-place --existing-factory --resume
```

### Python · Formal Core 自然分析

五个相邻对为 `44→54`、`54→57`、`57→Juvenile`、`Juvenile→Adult`、`Adult→Meta`。五对一起进入候选热图和 K 排名。`--figure-pair` 指定 Figure 1 的展示对。

```bash
python -B -u -m mignet_ce.downstream.formal_core_analysis.run_pipeline \
  --stage natural --adjacent-pairs-only \
  --experiment-config configs/datasets/salamandrid_development_meta_k_search.json \
  --k-candidates configs/natural_k_candidates_epoch2.json \
  --data-root /home/jovyan/public/datasets/salamandrid \
  --cci-root /home/jovyan/public/datasets/salamandrid/cci \
  --grn-root /home/jovyan/public/datasets/salamandrid/grn \
  --output-root '/home/jovyan/work/2026 Causality/output/Kselection_epoch2/salamandrid_development_meta_k_search' \
  --figure-pair '100->200' --resume
```

## 3. 斑马鱼胚胎发育

已有六个 Spot 阶段。Level 1 新增 300、400、475、500、525，Level 2 新增 50、200、225。Formal Core 读取合并后的 20 个 K。

### Python · 列出六阶段缺失的聚类

```bash
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/zebrafish_hpf_k_search.json \
  --k-candidates configs/natural_k_candidates_epoch2.json \
  --data-root /home/jovyan/public/datasets/zebrafish_hpf \
  --source-root /home/jovyan/public/datasets/zebrafish_hpf \
  --plan-r --existing-factory
```

### R · 执行上一步输出的 R 命令

下面是 5.25 hpf K525 缺失时的命令示例。

```bash
Rscript data_factory/scripts/03_run_seurat_k40.R \
  --spot-root /home/jovyan/public/datasets/zebrafish_hpf/spot \
  --output-root /home/jovyan/public/datasets/zebrafish_hpf/seurat_k525 \
  --output-layout flat --k 525 --sample-names spot_section_5.25 \
  --manifest-name domain_manifest_section_seurat_k525_5.25.csv
```

### Python · 补八个新增 K 的 CCI 和 GRN

```bash
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/zebrafish_hpf_k_search.json \
  --k-candidates configs/natural_k_candidates_epoch2.json \
  --data-root /home/jovyan/public/datasets/zebrafish_hpf \
  --source-root /home/jovyan/public/datasets/zebrafish_hpf \
  --reference-root /home/jovyan/public/datasets/zebrafish_hpf/references \
  --commot-reference-dir COMMOT/reference/COMMOT \
  --layer seurat_k50 seurat_k200 seurat_k225 seurat_k300 seurat_k400 seurat_k475 seurat_k500 seurat_k525 \
  --steps domains cci grn --domains-in-place --existing-factory --resume
```

### Python · 重跑全量候选的 Formal Core 自然分析

五个相邻对为 `3.3→5.25`、`5.25→10`、`10→12`、`12→18`、`18→24`。

```bash
python -B -u -m mignet_ce.downstream.formal_core_analysis.run_pipeline \
  --stage natural --adjacent-pairs-only \
  --experiment-config configs/datasets/zebrafish_hpf_k_search.json \
  --k-candidates configs/natural_k_candidates_epoch2.json \
  --data-root /home/jovyan/public/datasets/zebrafish_hpf \
  --cci-root /home/jovyan/public/datasets/zebrafish_hpf/cci \
  --grn-root /home/jovyan/public/datasets/zebrafish_hpf/grn \
  --output-root '/home/jovyan/work/2026 Causality/output/Kselection_epoch2/zebrafish_hpf_k_search' \
  --figure-pair '12->18' --resume
```

## 检查输出

给 Formal Core 命令加 `--dry-run` 后，可以核对 `pairs`、`layers` 和 `inputs.ready`。待 `inputs.ready` 为 `true` 后，执行上面的正式命令。每个分析目录的 `natural_output_manifest.json` 应显示 `natural_complete`。全量候选结果在 `tables/candidate_delta_ei.csv` 和 `figures/candidate_delta_ei.png`，两级组合排名在 `tables/k_combination_coverage.csv`。
