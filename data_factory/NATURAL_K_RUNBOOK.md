# 多 K Data Factory 和 Formal Core 自然分析

## 上传与目录

`natural_k_inputs.zip` 在本地 `data/natural_k_full_build_v1/`。上传到服务器后在 datasets 目录解包。压缩包中的 `zebrafish-regenerate/h5ad/all_stage/` 对应本地的 `data/zebrafish_regenerate/h5ad/all_stage/`。把本轮代码和配置同步到仓库。

```bash
cd /home/jovyan/public/datasets
unzip -n /path/to/natural_k_inputs.zip
```

沿用 `zebrafish-regenerate` 数据根时，先确认上一轮作业均已停止，再移走旧的 `spot/`、所有旧 `seurat_k*/`、`cci/`、`grn/`、`developmental_features/` 以及 `manifests/species_input_manifest.json`、`manifests/species_factory_execution.json` 和 `manifests/{domain_manifest_,cci_manifest_,grn_manifest_}*.csv` 对应的旧文件。旧版 `h5ad/selected/`、原始 `h5ad/by_stage/` 和旧选片清单属于输入溯源。保留新版 `h5ad/all_stage/` 和 `manifests/selected_sections_all_stage.tsv`。本轮参考包写入 `references_natural_k_v1/`，旧 `references/` 无需参与。

斑马鱼发育、蝾螈端脑和小鼠肺沿用各自原来的数据根和已准备的 Spot。仅当某个配置阶段缺少 Spot 时，才从原始输入补齐这一阶段。旧的候选层和网络完整时在原目录登记和校验。

## R 与 Python 分开执行

R 与 Python 两边都在 `/home/jovyan/work/2026 Causality/` 执行，并访问同一个数据根。运行前同步最新版 `run_species_factory.py`，其 `--help` 会显示 `--domains-in-place`。

Python 先准备 Spot，R 直接把各 K 的聚类文件写入数据根下的正式 `seurat_k*/`。之后 Python 用 `--steps domains --domains-in-place` 在原地校验和登记，再运行 CCI、GRN、发育特征与 Formal Core。斑马鱼心脏再生的 Spot 和参考包如果已经通过，直接从 R 部分开始。

斑马鱼发育和蝾螈直接读取各自数据根下的 references/。小鼠 CCI 沿用 CellPhoneDB，GRN 默认用 GENIE3 筛出的全部高变基因作候选调控因子。COMMOT 路径按服务器已有的 COMMOT/reference/COMMOT 写；若实际位于仓库 reference/COMMOT，只改命令中的对应参数。

### 1. 斑马鱼心脏再生

**Python 终端｜准备 Spot**

```bash
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/zebrafish_regenerate_k_search.json --k-candidates configs/natural_k_candidates.json \
  --data-root /home/jovyan/public/datasets/zebrafish-regenerate \
  --steps inputs --resume
```

**Python 终端｜准备 LR/TF 参考包**

```bash
python -B -u data_factory/scripts/prepare_species_references.py \
  --experiment-config configs/datasets/zebrafish_regenerate_k_search.json --data-root /home/jovyan/public/datasets/zebrafish-regenerate \
  --output-root /home/jovyan/public/datasets/zebrafish-regenerate/references_natural_k_v1 \
  --lr-source /home/jovyan/public/datasets/zebrafish-regenerate/references/lr_pairs.tsv \
  --tf-source /home/jovyan/public/datasets/zebrafish_hpf/reference_sources/zebrafish_tf_symbols.txt \
  --resume
```

**R 终端｜直接写入正式 Seurat 目录**

```bash
Rscript data_factory/scripts/03_run_seurat_k40.R \
  --spot-root /home/jovyan/public/datasets/zebrafish-regenerate/spot \
  --output-root /home/jovyan/public/datasets/zebrafish-regenerate/seurat_k25 \
  --output-layout flat --k 25 \
  --sample-names spot_heart_0 spot_heart_0.25 spot_heart_0.5 spot_heart_1 spot_heart_3 spot_heart_7 spot_heart_14 spot_heart_28

Rscript data_factory/scripts/03_run_seurat_k40.R \
  --spot-root /home/jovyan/public/datasets/zebrafish-regenerate/spot \
  --output-root /home/jovyan/public/datasets/zebrafish-regenerate/seurat_k40 \
  --output-layout flat --k 40 \
  --sample-names spot_heart_0 spot_heart_0.25 spot_heart_0.5 spot_heart_1 spot_heart_3 spot_heart_7 spot_heart_14 spot_heart_28

Rscript data_factory/scripts/03_run_seurat_k40.R \
  --spot-root /home/jovyan/public/datasets/zebrafish-regenerate/spot \
  --output-root /home/jovyan/public/datasets/zebrafish-regenerate/seurat_k60 \
  --output-layout flat --k 60 \
  --sample-names spot_heart_0 spot_heart_0.25 spot_heart_0.5 spot_heart_1 spot_heart_3 spot_heart_7 spot_heart_14 spot_heart_28

Rscript data_factory/scripts/03_run_seurat_k40.R \
  --spot-root /home/jovyan/public/datasets/zebrafish-regenerate/spot \
  --output-root /home/jovyan/public/datasets/zebrafish-regenerate/seurat_k100 \
  --output-layout flat --k 100 \
  --sample-names spot_heart_0 spot_heart_0.25 spot_heart_0.5 spot_heart_1 spot_heart_3 spot_heart_7 spot_heart_14 spot_heart_28

Rscript data_factory/scripts/03_run_seurat_k40.R \
  --spot-root /home/jovyan/public/datasets/zebrafish-regenerate/spot \
  --output-root /home/jovyan/public/datasets/zebrafish-regenerate/seurat_k150 \
  --output-layout flat --k 150 \
  --sample-names spot_heart_0 spot_heart_0.25 spot_heart_0.5 spot_heart_1 spot_heart_3 spot_heart_7 spot_heart_14 spot_heart_28

Rscript data_factory/scripts/03_run_seurat_k40.R \
  --spot-root /home/jovyan/public/datasets/zebrafish-regenerate/spot \
  --output-root /home/jovyan/public/datasets/zebrafish-regenerate/seurat_k200 \
  --output-layout flat --k 200 \
  --sample-names spot_heart_0 spot_heart_0.25 spot_heart_0.5 spot_heart_1 spot_heart_3 spot_heart_7 spot_heart_14 spot_heart_28
```

**Python 终端｜就地校验并登记 R 产物**

```bash
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/zebrafish_regenerate_k_search.json --k-candidates configs/natural_k_candidates.json \
  --data-root /home/jovyan/public/datasets/zebrafish-regenerate \
  --steps domains --domains-in-place --resume
```

这一步通过后，本轮应有 48 个 Seurat 样本。

**Python 终端｜建网、生成发育特征并审计**

```bash
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/zebrafish_regenerate_k_search.json --k-candidates configs/natural_k_candidates.json \
  --data-root /home/jovyan/public/datasets/zebrafish-regenerate \
  --reference-root /home/jovyan/public/datasets/zebrafish-regenerate/references_natural_k_v1 \
  --commot-reference-dir COMMOT/reference/COMMOT --steps cci grn developmental --resume && \
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/zebrafish_regenerate_k_search.json --k-candidates configs/natural_k_candidates.json \
  --data-root /home/jovyan/public/datasets/zebrafish-regenerate --audit
```

审计预期为 `complete`，CCI 和 GRN 各 56 个样本。

**Python 终端｜Formal Core 自然分析**

```bash
python -B -u -m mignet_ce.downstream.formal_core_analysis.run_pipeline \
  --stage natural --adjacent-pairs-only --experiment-config configs/datasets/zebrafish_regenerate_k_search.json \
  --k-candidates configs/natural_k_candidates.json \
  --data-root /home/jovyan/public/datasets/zebrafish-regenerate \
  --cci-root /home/jovyan/public/datasets/zebrafish-regenerate/cci \
  --grn-root /home/jovyan/public/datasets/zebrafish-regenerate/grn \
  --output-root output/formal_core_analysis/natural_k_full_build_v1/zebrafish_regenerate_k_search \
  --figure-pair '7->14' --resume
```

自然分析有 7 个相邻时间对。结果目录内的 `natural_output_manifest.json` 应显示 `natural_complete`。

### 2. 斑马鱼发育

已有 Spot 是 10、12、18 hpf。第一条命令沿用这三个 Spot，从已上传的原始切片补齐 3.3、5.25、24 hpf，并统一写在 `zebrafish_hpf/spot/`。随后打印缺少的 R 任务，包含新增三个阶段的六个 K，以及旧阶段尚缺的候选 K。建网阶段按六个时间点验收。

**Python 终端｜登记现有 Spot，列出还缺哪些 R 任务**

```bash
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/zebrafish_hpf_k_search.json --k-candidates configs/natural_k_candidates.json \
  --data-root /home/jovyan/public/datasets/zebrafish_hpf --source-root /home/jovyan/public/datasets/zebrafish_hpf \
  --steps inputs --existing-factory --resume && \
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/zebrafish_hpf_k_search.json --k-candidates configs/natural_k_candidates.json \
  --data-root /home/jovyan/public/datasets/zebrafish_hpf --source-root /home/jovyan/public/datasets/zebrafish_hpf \
  --existing-factory --plan-r
```

**R 终端｜执行上一步打印的 R 命令**

每条 R 命令都包含完整输入和输出路径。已有完整聚类的样本不会出现在列表中。下面是该数据集的一条命令示例，如果上一条输出包含它，就在 R 终端执行：

```bash
Rscript data_factory/scripts/03_run_seurat_k40.R \
  --spot-root /home/jovyan/public/datasets/zebrafish_hpf/spot \
  --output-root /home/jovyan/public/datasets/zebrafish_hpf/seurat_k60 \
  --output-layout flat --k 60 --sample-names spot_section_5.25 \
  --manifest-name domain_manifest_section_seurat_k60_5.25.csv
```

**Python 终端｜登记聚类、生成缺失的 CCI/GRN 并审计**

```bash
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/zebrafish_hpf_k_search.json --k-candidates configs/natural_k_candidates.json \
  --data-root /home/jovyan/public/datasets/zebrafish_hpf --source-root /home/jovyan/public/datasets/zebrafish_hpf \
  --reference-root /home/jovyan/public/datasets/zebrafish_hpf/references \
  --commot-reference-dir COMMOT/reference/COMMOT \
  --steps domains cci grn --domains-in-place --existing-factory --resume && \
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/zebrafish_hpf_k_search.json --k-candidates configs/natural_k_candidates.json \
  --data-root /home/jovyan/public/datasets/zebrafish_hpf --source-root /home/jovyan/public/datasets/zebrafish_hpf \
  --steps inputs domains cci grn --existing-factory --audit
```

审计预期为 `complete`，CCI 和 GRN 各 42 个样本。

**Python 终端｜Formal Core 自然分析**

```bash
python -B -u -m mignet_ce.downstream.formal_core_analysis.run_pipeline \
  --stage natural --adjacent-pairs-only --experiment-config configs/datasets/zebrafish_hpf_k_search.json \
  --k-candidates configs/natural_k_candidates.json \
  --data-root /home/jovyan/public/datasets/zebrafish_hpf \
  --cci-root /home/jovyan/public/datasets/zebrafish_hpf/cci \
  --grn-root /home/jovyan/public/datasets/zebrafish_hpf/grn \
  --output-root output/formal_core_analysis/natural_k_full_build_v1/zebrafish_hpf_k_search \
  --figure-pair '12->18' --resume
```

自然分析有 5 个相邻时间对。结果目录内的 `natural_output_manifest.json` 应显示 `natural_complete`。

### 3. 蝾螈端脑

**Python 终端｜登记现有 Spot，列出还缺哪些 R 任务**

```bash
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/salamandrid_44_54_57.json --k-candidates configs/natural_k_candidates.json \
  --data-root /home/jovyan/public/datasets/salamandrid --source-root /home/jovyan/public/datasets/salamandrid \
  --steps inputs --existing-factory --resume && \
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/salamandrid_44_54_57.json --k-candidates configs/natural_k_candidates.json \
  --data-root /home/jovyan/public/datasets/salamandrid --source-root /home/jovyan/public/datasets/salamandrid \
  --existing-factory --plan-r
```

**R 终端｜执行上一步打印的 R 命令**

每条 R 命令都包含完整输入和输出路径。已有完整聚类的样本不会出现在列表中。下面是该数据集的一条命令示例，如果上一条输出包含它，就在 R 终端执行：

```bash
Rscript data_factory/scripts/03_run_seurat_k40.R \
  --spot-root /home/jovyan/public/datasets/salamandrid/spot \
  --output-root /home/jovyan/public/datasets/salamandrid/seurat_k250 \
  --output-layout flat --k 250 --sample-names spot_telencephalon_44 \
  --manifest-name domain_manifest_telencephalon_seurat_k250_44.csv
```

**Python 终端｜登记聚类、生成缺失的 CCI/GRN 并审计**

```bash
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/salamandrid_44_54_57.json --k-candidates configs/natural_k_candidates.json \
  --data-root /home/jovyan/public/datasets/salamandrid --source-root /home/jovyan/public/datasets/salamandrid \
  --reference-root /home/jovyan/public/datasets/salamandrid/references \
  --commot-reference-dir COMMOT/reference/COMMOT \
  --steps domains cci grn --domains-in-place --existing-factory --resume && \
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/salamandrid_44_54_57.json --k-candidates configs/natural_k_candidates.json \
  --data-root /home/jovyan/public/datasets/salamandrid --source-root /home/jovyan/public/datasets/salamandrid \
  --steps inputs domains cci grn --existing-factory --audit
```

审计预期为 `complete`，CCI 和 GRN 各 21 个样本。

**Python 终端｜Formal Core 自然分析**

```bash
python -B -u -m mignet_ce.downstream.formal_core_analysis.run_pipeline \
  --stage natural --adjacent-pairs-only --experiment-config configs/datasets/salamandrid_44_54_57.json \
  --k-candidates configs/natural_k_candidates.json \
  --data-root /home/jovyan/public/datasets/salamandrid \
  --cci-root /home/jovyan/public/datasets/salamandrid/cci \
  --grn-root /home/jovyan/public/datasets/salamandrid/grn \
  --output-root output/formal_core_analysis/natural_k_full_build_v1/salamandrid_44_54_57 \
  --figure-pair '54->57' --resume
```

自然分析有 2 个相邻时间对。结果目录内的 `natural_output_manifest.json` 应显示 `natural_complete`。

### 4. 小鼠肺

**Python 终端｜登记现有 Spot，列出还缺哪些 R 任务**

```bash
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/mouse_lung_k_search.json --k-candidates configs/natural_k_candidates.json \
  --data-root /home/jovyan/public/datasets/Mouse-embryo/E1S1_domain_factory \
  --mouse-raw-root /home/jovyan/public/datasets/Mouse-embryo/E1S1 \
  --steps inputs --existing-factory --resume && \
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/mouse_lung_k_search.json --k-candidates configs/natural_k_candidates.json \
  --data-root /home/jovyan/public/datasets/Mouse-embryo/E1S1_domain_factory \
  --existing-factory --plan-r
```

**R 终端｜执行上一步打印的 R 命令**

每条 R 命令都包含完整输入和输出路径。已有完整聚类的样本不会出现在列表中。下面是该数据集的一条命令示例，如果上一条输出包含它，就在 R 终端执行：

```bash
Rscript data_factory/scripts/03_run_seurat_k40.R \
  --spot-root /home/jovyan/public/datasets/Mouse-embryo/E1S1_domain_factory/spot \
  --output-root /home/jovyan/public/datasets/Mouse-embryo/E1S1_domain_factory/seurat_k30 \
  --output-layout nested --k 30 --sample-names spot_lung_11.5 \
  --manifest-name domain_manifest_lung_seurat_k30_11.5.csv
```

小鼠肺 H5AD 和映射在 `/home/jovyan/public/datasets/Mouse-embryo/E1S1_domain_factory/seurat_k30/lung/`。CCI 文件在 `/home/jovyan/public/datasets/Mouse-embryo/E1S1_domain_factory/cci/seurat_k30/`，GRN 在 `/home/jovyan/public/datasets/Mouse-embryo/E1S1_domain_factory/grn/seurat_k30/seurat30_lung_11.5/`。

**Python 终端｜登记聚类、生成缺失的 CCI/GRN 并审计**

```bash
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/mouse_lung_k_search.json --k-candidates configs/natural_k_candidates.json \
  --data-root /home/jovyan/public/datasets/Mouse-embryo/E1S1_domain_factory \
  --commot-reference-dir COMMOT/reference/COMMOT \
  --steps domains cci grn --domains-in-place --existing-factory --resume && \
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/mouse_lung_k_search.json --k-candidates configs/natural_k_candidates.json \
  --data-root /home/jovyan/public/datasets/Mouse-embryo/E1S1_domain_factory \
  --steps inputs domains cci grn --existing-factory --audit
```

审计预期为 `complete`，CCI 和 GRN 各 21 个样本。

**Python 终端｜Formal Core 自然分析**

```bash
python -B -u -m mignet_ce.downstream.formal_core_analysis.run_pipeline \
  --stage natural --adjacent-pairs-only --experiment-config configs/datasets/mouse_lung_k_search.json \
  --k-candidates configs/natural_k_candidates.json \
  --data-root /home/jovyan/public/datasets/Mouse-embryo/E1S1_domain_factory \
  --cci-root /home/jovyan/public/datasets/Mouse-embryo/E1S1_domain_factory/cci \
  --grn-root /home/jovyan/public/datasets/Mouse-embryo/E1S1_domain_factory/grn \
  --output-root output/formal_core_analysis/natural_k_full_build_v1/mouse_lung_k_search \
  --figure-pair '12.5->13.5' --resume
```

自然分析有 2 个相邻时间对。结果目录内的 `natural_output_manifest.json` 应显示 `natural_complete`。

### R 失败后的恢复

R 脚本会把单样本失败写进 CSV。先确认日志中的失败原因。已有完整聚类继续使用。如果有缺一部分文件的样本，工厂会报出该 K 和阶段，保留已有文件供核对。三个沿用老数据根的数据集可以再次运行 `--plan-r`，拿到当前缺失样本的 R 命令。

## 验收

| 数据集 | Spot | 聚类 | CCI | GRN | 自然时间对 |
|---|---:|---:|---:|---:|---:|
| 小鼠肺 | 3 | 18 | 21 | 21 | 3 |
| 斑马鱼发育 | 6 | 36 | 42 | 42 | 15 |
| 蝾螈端脑 | 3 | 18 | 21 | 21 | 3 |
| 斑马鱼心脏再生 | 8 | 48 | 56 | 56 | 7 |
| 合计 | 20 | 120 | 140 | 140 | 28 |

工厂审计应显示 `status: complete`。若某样本失败，查看控制台和该数据根的 `.factory_work/` 对应日志；同一数据根已验证的任务可按相同命令续跑。自然结果的 `natural_output_manifest.json` 应显示 `natural_complete`，写明入选层、筛选标准、输入和输出 SHA‑256。`tables/` 包含自然主表、每个 K 的 ΔEI 明细与两层组合覆盖率，`figures/` 包含候选热图和 Figure 1。
