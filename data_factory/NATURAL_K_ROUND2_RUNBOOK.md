# 第二轮候选 K 的 Data Factory 和 Formal Core

R 和 Python 分开执行。两个终端都从服务器项目目录开始。

```bash
cd '/home/jovyan/work/2026 Causality'
```

同步 `configs/natural_k_candidates_round2.json`、`mignet_ce/io/experiment_spec.py` 和 `mignet_ce/downstream/formal_core_analysis/k_search.py`。Formal Core 入口使用已经支持 `--adjacent-pairs-only` 的版本。

每组先在 Python 终端列出缺失聚类，再把输出的 `Rscript` 命令复制到 R 终端。R 完成后回 Python 终端建网。已有完整的 Spot、Seurat、CCI 和 GRN 直接用于分析。各组建网命令的 `--layer` 列出新增 K。若第一轮某个候选仍缺网络，确认 Seurat 产物齐全后，可在对应的建网命令里把该层也加进 `--layer`。

新 Seurat、CCI 和 GRN 写在原数据根的 `seurat_k<K>/`、`cci/seurat_k<K>/` 和 `grn/seurat_k<K>/`。小鼠肺 Seurat 文件在 `seurat_k<K>/lung/`。Formal Core 输出到 `output/Kselection/<数据集>`。首次运行会对全量新旧 K 重新计算 EI 和 ΔEI，再生成候选热图和 Figure 1。用同一条带 `--resume` 的命令可校验本轮已完成的结果。

| 数据组 | 新增 Level 1 | 新增 Level 2 | 新增 K × 时间点 | 全量 K | 相邻时间对 |
|---|---|---|---:|---:|---:|
| 小鼠肺 | 25、55、65、75、100、125 | 8、12、18 | 27 | 15 | 2 |
| 斑马鱼胚胎发育 | 250、350、450 | 15、75、175 | 36 | 12 | 5 |
| 蝾螈端脑 | 90、110、125 | 20、50、60 | 18 | 12 | 2 |
| 斑马鱼心脏损伤后再生 | 250、300、350 | 125、175、225 | 48 | 12 | 7 |

每个 K 都进入热图。两级组合覆盖率只统计 `K1 > K2` 的组合。可以先给 Formal Core 命令加 `--dry-run`，核对 `pairs`、`layers` 和 `inputs.ready`。

## 小鼠肺

### Python · 列出缺失的 R 命令

```bash
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/mouse_lung_k_search.json \
  --k-candidates configs/natural_k_candidates_round2.json \
  --data-root /home/jovyan/public/datasets/Mouse-embryo/E1S1_domain_factory \
  --source-root /home/jovyan/public/datasets/Mouse-embryo/E1S1_domain_factory --existing-factory --plan-r
```

### R · 运行上一步输出的全部命令

以下是缺少该样本时会打印的一条示例。已生成的样本以计划输出为准。

```bash
Rscript data_factory/scripts/03_run_seurat_k40.R \
  --spot-root /home/jovyan/public/datasets/Mouse-embryo/E1S1_domain_factory/spot \
  --output-root /home/jovyan/public/datasets/Mouse-embryo/E1S1_domain_factory/seurat_k25 \
  --output-layout nested --k 25 --sample-names spot_lung_11.5 \
  --manifest-name domain_manifest_lung_seurat_k25_11.5.csv
```

### Python · 校验新增 Seurat 并计算 CCI、GRN

```bash
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/mouse_lung_k_search.json \
  --k-candidates configs/natural_k_candidates_round2.json \
  --data-root /home/jovyan/public/datasets/Mouse-embryo/E1S1_domain_factory \
  --source-root /home/jovyan/public/datasets/Mouse-embryo/E1S1_domain_factory \
  --commot-reference-dir COMMOT/reference/COMMOT \
  --layer seurat_k8 seurat_k12 seurat_k18 seurat_k25 seurat_k55 seurat_k65 seurat_k75 seurat_k100 seurat_k125 \
  --steps domains cci grn --domains-in-place --existing-factory --resume
```

### Python · 重跑全量候选的 Formal Core 自然分析

若要纳入以前的小鼠肺 K150，先看文末的 K150 检查，选定候选配置后再启动 Formal Core。

```bash
python -B -u -m mignet_ce.downstream.formal_core_analysis.run_pipeline \
  --stage natural --adjacent-pairs-only --experiment-config configs/datasets/mouse_lung_k_search.json \
  --k-candidates configs/natural_k_candidates_round2.json \
  --data-root /home/jovyan/public/datasets/Mouse-embryo/E1S1_domain_factory \
  --cci-root /home/jovyan/public/datasets/Mouse-embryo/E1S1_domain_factory/cci \
  --grn-root /home/jovyan/public/datasets/Mouse-embryo/E1S1_domain_factory/grn \
  --output-root output/Kselection/mouse_lung_k_search \
  --figure-pair '12.5->13.5' --resume
```

## 斑马鱼胚胎发育

### Python · 列出缺失的 R 命令

```bash
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/zebrafish_hpf_k_search.json \
  --k-candidates configs/natural_k_candidates_round2.json \
  --data-root /home/jovyan/public/datasets/zebrafish_hpf \
  --source-root /home/jovyan/public/datasets/zebrafish_hpf --existing-factory --plan-r
```

### R · 运行上一步输出的全部命令

以下是缺少该样本时会打印的一条示例。已生成的样本以计划输出为准。

```bash
Rscript data_factory/scripts/03_run_seurat_k40.R \
  --spot-root /home/jovyan/public/datasets/zebrafish_hpf/spot \
  --output-root /home/jovyan/public/datasets/zebrafish_hpf/seurat_k250 \
  --output-layout flat --k 250 --sample-names spot_section_3.3 \
  --manifest-name domain_manifest_section_seurat_k250_3.3.csv
```

### Python · 校验新增 Seurat 并计算 CCI、GRN

```bash
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/zebrafish_hpf_k_search.json \
  --k-candidates configs/natural_k_candidates_round2.json \
  --data-root /home/jovyan/public/datasets/zebrafish_hpf \
  --source-root /home/jovyan/public/datasets/zebrafish_hpf \
  --reference-root /home/jovyan/public/datasets/zebrafish_hpf/references \
  --commot-reference-dir COMMOT/reference/COMMOT \
  --layer seurat_k15 seurat_k75 seurat_k175 seurat_k250 seurat_k350 seurat_k450 \
  --steps domains cci grn --domains-in-place --existing-factory --resume
```

### Python · 重跑全量候选的 Formal Core 自然分析

```bash
python -B -u -m mignet_ce.downstream.formal_core_analysis.run_pipeline \
  --stage natural --adjacent-pairs-only --experiment-config configs/datasets/zebrafish_hpf_k_search.json \
  --k-candidates configs/natural_k_candidates_round2.json \
  --data-root /home/jovyan/public/datasets/zebrafish_hpf \
  --cci-root /home/jovyan/public/datasets/zebrafish_hpf/cci \
  --grn-root /home/jovyan/public/datasets/zebrafish_hpf/grn \
  --output-root output/Kselection/zebrafish_hpf_k_search \
  --figure-pair '12->18' --resume
```

## 蝾螈端脑

### Python · 列出缺失的 R 命令

```bash
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/salamandrid_44_54_57.json \
  --k-candidates configs/natural_k_candidates_round2.json \
  --data-root /home/jovyan/public/datasets/salamandrid \
  --source-root /home/jovyan/public/datasets/salamandrid --existing-factory --plan-r
```

### R · 运行上一步输出的全部命令

以下是缺少该样本时会打印的一条示例。已生成的样本以计划输出为准。

```bash
Rscript data_factory/scripts/03_run_seurat_k40.R \
  --spot-root /home/jovyan/public/datasets/salamandrid/spot \
  --output-root /home/jovyan/public/datasets/salamandrid/seurat_k90 \
  --output-layout flat --k 90 --sample-names spot_telencephalon_44 \
  --manifest-name domain_manifest_telencephalon_seurat_k90_44.csv
```

### Python · 校验新增 Seurat 并计算 CCI、GRN

```bash
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/salamandrid_44_54_57.json \
  --k-candidates configs/natural_k_candidates_round2.json \
  --data-root /home/jovyan/public/datasets/salamandrid \
  --source-root /home/jovyan/public/datasets/salamandrid \
  --reference-root /home/jovyan/public/datasets/salamandrid/references \
  --commot-reference-dir COMMOT/reference/COMMOT \
  --layer seurat_k20 seurat_k50 seurat_k60 seurat_k90 seurat_k110 seurat_k125 \
  --steps domains cci grn --domains-in-place --existing-factory --resume
```

### Python · 重跑全量候选的 Formal Core 自然分析

```bash
python -B -u -m mignet_ce.downstream.formal_core_analysis.run_pipeline \
  --stage natural --adjacent-pairs-only --experiment-config configs/datasets/salamandrid_44_54_57.json \
  --k-candidates configs/natural_k_candidates_round2.json \
  --data-root /home/jovyan/public/datasets/salamandrid \
  --cci-root /home/jovyan/public/datasets/salamandrid/cci \
  --grn-root /home/jovyan/public/datasets/salamandrid/grn \
  --output-root output/Kselection/salamandrid_44_54_57 \
  --figure-pair '54->57' --resume
```

## 斑马鱼心脏损伤后再生

### Python · 列出缺失的 R 命令

心脏再生沿用上一轮的工厂清单命名。下方命令把打印出来的 R 命令中的清单名转成该入口读取的格式。

```bash
(
  set -o pipefail
  python -B -u data_factory/scripts/run_species_factory.py \
    --experiment-config configs/datasets/zebrafish_regenerate_k_search.json \
    --k-candidates configs/natural_k_candidates_round2.json \
    --data-root /home/jovyan/public/datasets/zebrafish-regenerate \
    --plan-r |
    sed 's/--manifest-name domain_manifest_heart_seurat_k/--manifest-name domain_manifest_seurat_k/'
)
```

### R · 运行上一步输出的全部命令

以下是缺少该样本时会打印的一条示例。已生成的样本以计划输出为准。

```bash
Rscript data_factory/scripts/03_run_seurat_k40.R \
  --spot-root /home/jovyan/public/datasets/zebrafish-regenerate/spot \
  --output-root /home/jovyan/public/datasets/zebrafish-regenerate/seurat_k250 \
  --output-layout flat --k 250 --sample-names spot_heart_0 \
  --manifest-name domain_manifest_seurat_k250_0.csv
```

### Python · 校验新增 Seurat 并计算 CCI、GRN

```bash
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/zebrafish_regenerate_k_search.json \
  --k-candidates configs/natural_k_candidates_round2.json \
  --data-root /home/jovyan/public/datasets/zebrafish-regenerate \
  --reference-root /home/jovyan/public/datasets/zebrafish-regenerate/references_natural_k_v1 \
  --commot-reference-dir COMMOT/reference/COMMOT \
  --layer seurat_k125 seurat_k175 seurat_k225 seurat_k250 seurat_k300 seurat_k350 \
  --steps domains cci grn --domains-in-place --resume
```

### Python · 重跑全量候选的 Formal Core 自然分析

```bash
python -B -u -m mignet_ce.downstream.formal_core_analysis.run_pipeline \
  --stage natural --adjacent-pairs-only --experiment-config configs/datasets/zebrafish_regenerate_k_search.json \
  --k-candidates configs/natural_k_candidates_round2.json \
  --data-root /home/jovyan/public/datasets/zebrafish-regenerate \
  --cci-root /home/jovyan/public/datasets/zebrafish-regenerate/cci \
  --grn-root /home/jovyan/public/datasets/zebrafish-regenerate/grn \
  --output-root output/Kselection/zebrafish_regenerate_k_search \
  --figure-pair '7->14' --resume
```

## 可选 · 小鼠肺纳入已有 K150

在第一次小鼠肺 Formal Core 之前运行。先在分析输出根下生成一个含旧 K150 的候选配置，再对全量候选做只读检查。

```bash
python -B - <<'PY'
import json
from pathlib import Path

source = Path("configs/natural_k_candidates_round2.json")
target = Path("output/Kselection/mouse_lung_candidates_round2_with_k150.json")
candidates = json.loads(source.read_text(encoding="utf-8"))
candidates["mouse_lung_k_search"]["fine"].append(150)
target.parent.mkdir(parents=True, exist_ok=True)
if target.is_file():
    if json.loads(target.read_text(encoding="utf-8")) != candidates:
        raise SystemExit(f"Existing candidate config differs: {target}")
else:
    with target.open("x", encoding="utf-8") as stream:
        json.dump(candidates, stream, indent=2)
        stream.write("\n")
PY
```

```bash
python -B -u -m mignet_ce.downstream.formal_core_analysis.run_pipeline \
  --stage natural --adjacent-pairs-only --experiment-config configs/datasets/mouse_lung_k_search.json \
  --k-candidates output/Kselection/mouse_lung_candidates_round2_with_k150.json \
  --data-root /home/jovyan/public/datasets/Mouse-embryo/E1S1_domain_factory \
  --cci-root /home/jovyan/public/datasets/Mouse-embryo/E1S1_domain_factory/cci \
  --grn-root /home/jovyan/public/datasets/Mouse-embryo/E1S1_domain_factory/grn \
  --output-root output/Kselection/mouse_lung_k_search \
  --figure-pair '12.5->13.5' --resume --dry-run
```

若 `inputs.ready` 为 `true`，去掉上条命令的 `--dry-run`，用 16 个候选运行。若 K150 任何阶段缺少所需文件或校验失败，使用小鼠肺章节的 15 候选命令。检查通过后只执行其中一条正式分析命令，两条命令使用同一个分析目录。

## 结果文件

每组 `output/Kselection/<数据集>/natural_output_manifest.json` 的状态应为 `natural_complete`。全量候选 ΔEI 在 `tables/candidate_delta_ei.csv`，两级组合覆盖率在 `tables/k_combination_coverage.csv`，候选热图在 `figures/candidate_delta_ei.png` 和 `figures/candidate_delta_ei.pdf`。
