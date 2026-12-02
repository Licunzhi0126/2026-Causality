# 多 K Data Factory 和 Formal Core 自然分析

## 上传与目录

`natural_k_inputs.zip` 在本地 `data/natural_k_full_build_v1/`。上传到服务器后在 datasets 目录解包。压缩包中的 `zebrafish-regenerate/h5ad/all_stage/` 对应本地的 `data/zebrafish_regenerate/h5ad/all_stage/`。把本轮代码和配置同步到仓库。

```bash
cd /home/jovyan/public/datasets
unzip -n /path/to/natural_k_inputs.zip
```

沿用 `zebrafish-regenerate` 数据根时，先确认上一轮作业均已停止，再移走旧的 `spot/`、所有旧 `seurat_k*/`、`cci/`、`grn/`、`developmental_features/` 以及 `manifests/species_input_manifest.json`、`manifests/species_factory_execution.json` 和 `manifests/{domain_manifest_,cci_manifest_,grn_manifest_}*.csv` 对应的旧文件。旧版 `h5ad/selected/`、原始 `h5ad/by_stage/` 和旧选片清单属于输入溯源。保留新版 `h5ad/all_stage/` 和 `manifests/selected_sections_all_stage.tsv`。本轮参考包写入 `references_natural_k_v1/`，旧 `references/` 无需参与。

小鼠肺直接从 `Mouse-embryo/E1S1/` 读取 E11.5、E12.5、E13.5 的原始 H5AD。发育和蝾螈按下方参数读既有数据根内的原始 H5AD，在 `natural_k_builds/` 下生成本轮结果。

## R 与 Python 分开执行

R 与 Python 两边都在 `/home/jovyan/work/2026 Causality/` 执行，并访问同一个数据根。运行前同步最新版 `run_species_factory.py`，其 `--help` 会显示 `--domains-in-place`。

Python 先准备 Spot，R 直接把各 K 的聚类文件写入数据根下的正式 `seurat_k*/`。之后 Python 用 `--steps domains --domains-in-place` 在原地校验和登记，再运行 CCI、GRN、发育特征与 Formal Core。斑马鱼心脏再生的 Spot 和参考包如果已经通过，直接从 R 部分开始。

斑马鱼两组使用这次已在服务器验证的 `zebrafish-regenerate/references/lr_pairs.tsv` 作为 LR 来源。已存在本轮参考包时，`--resume` 校验后接续。蝾螈的 human LR 表来自上传包的 `natural_k_reference_sources/`。下面的 COMMOT 路径按服务器已有的 `COMMOT/reference/COMMOT` 写；若实际在仓库 `reference/COMMOT`，只改对应命令中的该参数。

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
  --stage natural --experiment-config configs/datasets/zebrafish_regenerate_k_search.json \
  --k-candidates configs/natural_k_candidates.json \
  --data-root /home/jovyan/public/datasets/zebrafish-regenerate \
  --cci-root /home/jovyan/public/datasets/zebrafish-regenerate/cci \
  --grn-root /home/jovyan/public/datasets/zebrafish-regenerate/grn \
  --output-root output/formal_core_analysis/natural_k_full_build_v1/zebrafish_regenerate_k_search \
  --figure-pair '7->14' --resume
```

自然分析有 7 个时间对。结果目录内的 `natural_output_manifest.json` 应显示 `natural_complete`。

### 2. 斑马鱼发育

**Python 终端｜准备 Spot**

```bash
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/zebrafish_hpf_k_search.json --k-candidates configs/natural_k_candidates.json \
  --data-root /home/jovyan/public/datasets/natural_k_builds/zebrafish_hpf --source-root /home/jovyan/public/datasets/zebrafish_hpf \
  --steps inputs --resume
```

**Python 终端｜准备 LR/TF 参考包**

```bash
python -B -u data_factory/scripts/prepare_species_references.py \
  --experiment-config configs/datasets/zebrafish_hpf_k_search.json --data-root /home/jovyan/public/datasets/zebrafish_hpf \
  --output-root /home/jovyan/public/datasets/natural_k_builds/zebrafish_hpf/references_natural_k_v1 \
  --lr-source /home/jovyan/public/datasets/zebrafish-regenerate/references/lr_pairs.tsv \
  --tf-source /home/jovyan/public/datasets/zebrafish_hpf/reference_sources/zebrafish_tf_symbols.txt \
  --resume
```

**R 终端｜直接写入正式 Seurat 目录**

```bash
Rscript data_factory/scripts/03_run_seurat_k40.R \
  --spot-root /home/jovyan/public/datasets/natural_k_builds/zebrafish_hpf/spot \
  --output-root /home/jovyan/public/datasets/natural_k_builds/zebrafish_hpf/seurat_k25 \
  --output-layout flat --k 25 \
  --sample-names spot_section_3.3 spot_section_5.25 spot_section_10 spot_section_12 spot_section_18 spot_section_24

Rscript data_factory/scripts/03_run_seurat_k40.R \
  --spot-root /home/jovyan/public/datasets/natural_k_builds/zebrafish_hpf/spot \
  --output-root /home/jovyan/public/datasets/natural_k_builds/zebrafish_hpf/seurat_k40 \
  --output-layout flat --k 40 \
  --sample-names spot_section_3.3 spot_section_5.25 spot_section_10 spot_section_12 spot_section_18 spot_section_24

Rscript data_factory/scripts/03_run_seurat_k40.R \
  --spot-root /home/jovyan/public/datasets/natural_k_builds/zebrafish_hpf/spot \
  --output-root /home/jovyan/public/datasets/natural_k_builds/zebrafish_hpf/seurat_k60 \
  --output-layout flat --k 60 \
  --sample-names spot_section_3.3 spot_section_5.25 spot_section_10 spot_section_12 spot_section_18 spot_section_24

Rscript data_factory/scripts/03_run_seurat_k40.R \
  --spot-root /home/jovyan/public/datasets/natural_k_builds/zebrafish_hpf/spot \
  --output-root /home/jovyan/public/datasets/natural_k_builds/zebrafish_hpf/seurat_k100 \
  --output-layout flat --k 100 \
  --sample-names spot_section_3.3 spot_section_5.25 spot_section_10 spot_section_12 spot_section_18 spot_section_24

Rscript data_factory/scripts/03_run_seurat_k40.R \
  --spot-root /home/jovyan/public/datasets/natural_k_builds/zebrafish_hpf/spot \
  --output-root /home/jovyan/public/datasets/natural_k_builds/zebrafish_hpf/seurat_k125 \
  --output-layout flat --k 125 \
  --sample-names spot_section_3.3 spot_section_5.25 spot_section_10 spot_section_12 spot_section_18 spot_section_24

Rscript data_factory/scripts/03_run_seurat_k40.R \
  --spot-root /home/jovyan/public/datasets/natural_k_builds/zebrafish_hpf/spot \
  --output-root /home/jovyan/public/datasets/natural_k_builds/zebrafish_hpf/seurat_k150 \
  --output-layout flat --k 150 \
  --sample-names spot_section_3.3 spot_section_5.25 spot_section_10 spot_section_12 spot_section_18 spot_section_24
```

**Python 终端｜就地校验并登记 R 产物**

```bash
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/zebrafish_hpf_k_search.json --k-candidates configs/natural_k_candidates.json \
  --data-root /home/jovyan/public/datasets/natural_k_builds/zebrafish_hpf --source-root /home/jovyan/public/datasets/zebrafish_hpf \
  --steps domains --domains-in-place --resume
```

这一步通过后，本轮应有 36 个 Seurat 样本。

**Python 终端｜建网、生成发育特征并审计**

```bash
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/zebrafish_hpf_k_search.json --k-candidates configs/natural_k_candidates.json \
  --data-root /home/jovyan/public/datasets/natural_k_builds/zebrafish_hpf --source-root /home/jovyan/public/datasets/zebrafish_hpf \
  --reference-root /home/jovyan/public/datasets/natural_k_builds/zebrafish_hpf/references_natural_k_v1 \
  --commot-reference-dir COMMOT/reference/COMMOT --steps cci grn developmental --resume && \
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/zebrafish_hpf_k_search.json --k-candidates configs/natural_k_candidates.json \
  --data-root /home/jovyan/public/datasets/natural_k_builds/zebrafish_hpf --audit
```

审计预期为 `complete`，CCI 和 GRN 各 42 个样本。

**Python 终端｜Formal Core 自然分析**

```bash
python -B -u -m mignet_ce.downstream.formal_core_analysis.run_pipeline \
  --stage natural --experiment-config configs/datasets/zebrafish_hpf_k_search.json \
  --k-candidates configs/natural_k_candidates.json \
  --data-root /home/jovyan/public/datasets/natural_k_builds/zebrafish_hpf \
  --cci-root /home/jovyan/public/datasets/natural_k_builds/zebrafish_hpf/cci \
  --grn-root /home/jovyan/public/datasets/natural_k_builds/zebrafish_hpf/grn \
  --output-root output/formal_core_analysis/natural_k_full_build_v1/zebrafish_hpf_k_search \
  --figure-pair '12->18' --resume
```

自然分析有 15 个时间对。结果目录内的 `natural_output_manifest.json` 应显示 `natural_complete`。

### 3. 蝾螈端脑

**Python 终端｜准备 Spot**

```bash
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/salamandrid_44_54_57.json --k-candidates configs/natural_k_candidates.json \
  --data-root /home/jovyan/public/datasets/natural_k_builds/salamandrid --source-root /home/jovyan/public/datasets/salamandrid \
  --steps inputs --resume
```

**Python 终端｜准备 LR/TF 参考包**

```bash
python -B -u data_factory/scripts/prepare_species_references.py \
  --experiment-config configs/datasets/salamandrid_44_54_57.json --data-root /home/jovyan/public/datasets/salamandrid \
  --output-root /home/jovyan/public/datasets/natural_k_builds/salamandrid/references_natural_k_v1 \
  --lr-source /home/jovyan/public/datasets/natural_k_reference_sources/CellPhoneDBv4.0.human.csv \
  --tf-source /home/jovyan/public/datasets/salamandrid/reference_sources/human_tf_symbols_Lambert_v1.01.txt \
  --artista-annotation /home/jovyan/public/datasets/salamandrid/reference_sources/Summary_Gene_Annotaion_0707.tsv \
  --resume
```

**R 终端｜直接写入正式 Seurat 目录**

```bash
Rscript data_factory/scripts/03_run_seurat_k40.R \
  --spot-root /home/jovyan/public/datasets/natural_k_builds/salamandrid/spot \
  --output-root /home/jovyan/public/datasets/natural_k_builds/salamandrid/seurat_k40 \
  --output-layout flat --k 40 \
  --sample-names spot_telencephalon_44 spot_telencephalon_54 spot_telencephalon_57

Rscript data_factory/scripts/03_run_seurat_k40.R \
  --spot-root /home/jovyan/public/datasets/natural_k_builds/salamandrid/spot \
  --output-root /home/jovyan/public/datasets/natural_k_builds/salamandrid/seurat_k75 \
  --output-layout flat --k 75 \
  --sample-names spot_telencephalon_44 spot_telencephalon_54 spot_telencephalon_57

Rscript data_factory/scripts/03_run_seurat_k40.R \
  --spot-root /home/jovyan/public/datasets/natural_k_builds/salamandrid/spot \
  --output-root /home/jovyan/public/datasets/natural_k_builds/salamandrid/seurat_k100 \
  --output-layout flat --k 100 \
  --sample-names spot_telencephalon_44 spot_telencephalon_54 spot_telencephalon_57

Rscript data_factory/scripts/03_run_seurat_k40.R \
  --spot-root /home/jovyan/public/datasets/natural_k_builds/salamandrid/spot \
  --output-root /home/jovyan/public/datasets/natural_k_builds/salamandrid/seurat_k150 \
  --output-layout flat --k 150 \
  --sample-names spot_telencephalon_44 spot_telencephalon_54 spot_telencephalon_57

Rscript data_factory/scripts/03_run_seurat_k40.R \
  --spot-root /home/jovyan/public/datasets/natural_k_builds/salamandrid/spot \
  --output-root /home/jovyan/public/datasets/natural_k_builds/salamandrid/seurat_k250 \
  --output-layout flat --k 250 \
  --sample-names spot_telencephalon_44 spot_telencephalon_54 spot_telencephalon_57

Rscript data_factory/scripts/03_run_seurat_k40.R \
  --spot-root /home/jovyan/public/datasets/natural_k_builds/salamandrid/spot \
  --output-root /home/jovyan/public/datasets/natural_k_builds/salamandrid/seurat_k350 \
  --output-layout flat --k 350 \
  --sample-names spot_telencephalon_44 spot_telencephalon_54 spot_telencephalon_57
```

**Python 终端｜就地校验并登记 R 产物**

```bash
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/salamandrid_44_54_57.json --k-candidates configs/natural_k_candidates.json \
  --data-root /home/jovyan/public/datasets/natural_k_builds/salamandrid --source-root /home/jovyan/public/datasets/salamandrid \
  --steps domains --domains-in-place --resume
```

这一步通过后，本轮应有 18 个 Seurat 样本。

**Python 终端｜建网、生成发育特征并审计**

```bash
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/salamandrid_44_54_57.json --k-candidates configs/natural_k_candidates.json \
  --data-root /home/jovyan/public/datasets/natural_k_builds/salamandrid --source-root /home/jovyan/public/datasets/salamandrid \
  --reference-root /home/jovyan/public/datasets/natural_k_builds/salamandrid/references_natural_k_v1 \
  --commot-reference-dir COMMOT/reference/COMMOT --steps cci grn developmental --resume && \
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/salamandrid_44_54_57.json --k-candidates configs/natural_k_candidates.json \
  --data-root /home/jovyan/public/datasets/natural_k_builds/salamandrid --audit
```

审计预期为 `complete`，CCI 和 GRN 各 21 个样本。

**Python 终端｜Formal Core 自然分析**

```bash
python -B -u -m mignet_ce.downstream.formal_core_analysis.run_pipeline \
  --stage natural --experiment-config configs/datasets/salamandrid_44_54_57.json \
  --k-candidates configs/natural_k_candidates.json \
  --data-root /home/jovyan/public/datasets/natural_k_builds/salamandrid \
  --cci-root /home/jovyan/public/datasets/natural_k_builds/salamandrid/cci \
  --grn-root /home/jovyan/public/datasets/natural_k_builds/salamandrid/grn \
  --output-root output/formal_core_analysis/natural_k_full_build_v1/salamandrid_44_54_57 \
  --figure-pair '54->57' --resume
```

自然分析有 3 个时间对。结果目录内的 `natural_output_manifest.json` 应显示 `natural_complete`。

### 4. 小鼠肺

**Python 终端｜准备 Spot**

```bash
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/mouse_lung_k_search.json --k-candidates configs/natural_k_candidates.json \
  --data-root /home/jovyan/public/datasets/natural_k_builds/mouse_lung --mouse-raw-root /home/jovyan/public/datasets/Mouse-embryo/E1S1 \
  --steps inputs --resume
```

**R 终端｜直接写入正式 Seurat 目录**

```bash
Rscript data_factory/scripts/03_run_seurat_k40.R \
  --spot-root /home/jovyan/public/datasets/natural_k_builds/mouse_lung/spot \
  --output-root /home/jovyan/public/datasets/natural_k_builds/mouse_lung/seurat_k10 \
  --output-layout nested --k 10 \
  --sample-names spot_lung_11.5 spot_lung_12.5 spot_lung_13.5

Rscript data_factory/scripts/03_run_seurat_k40.R \
  --spot-root /home/jovyan/public/datasets/natural_k_builds/mouse_lung/spot \
  --output-root /home/jovyan/public/datasets/natural_k_builds/mouse_lung/seurat_k15 \
  --output-layout nested --k 15 \
  --sample-names spot_lung_11.5 spot_lung_12.5 spot_lung_13.5

Rscript data_factory/scripts/03_run_seurat_k40.R \
  --spot-root /home/jovyan/public/datasets/natural_k_builds/mouse_lung/spot \
  --output-root /home/jovyan/public/datasets/natural_k_builds/mouse_lung/seurat_k20 \
  --output-layout nested --k 20 \
  --sample-names spot_lung_11.5 spot_lung_12.5 spot_lung_13.5

Rscript data_factory/scripts/03_run_seurat_k40.R \
  --spot-root /home/jovyan/public/datasets/natural_k_builds/mouse_lung/spot \
  --output-root /home/jovyan/public/datasets/natural_k_builds/mouse_lung/seurat_k30 \
  --output-layout nested --k 30 \
  --sample-names spot_lung_11.5 spot_lung_12.5 spot_lung_13.5

Rscript data_factory/scripts/03_run_seurat_k40.R \
  --spot-root /home/jovyan/public/datasets/natural_k_builds/mouse_lung/spot \
  --output-root /home/jovyan/public/datasets/natural_k_builds/mouse_lung/seurat_k40 \
  --output-layout nested --k 40 \
  --sample-names spot_lung_11.5 spot_lung_12.5 spot_lung_13.5

Rscript data_factory/scripts/03_run_seurat_k40.R \
  --spot-root /home/jovyan/public/datasets/natural_k_builds/mouse_lung/spot \
  --output-root /home/jovyan/public/datasets/natural_k_builds/mouse_lung/seurat_k50 \
  --output-layout nested --k 50 \
  --sample-names spot_lung_11.5 spot_lung_12.5 spot_lung_13.5
```

**Python 终端｜就地校验并登记 R 产物**

```bash
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/mouse_lung_k_search.json --k-candidates configs/natural_k_candidates.json \
  --data-root /home/jovyan/public/datasets/natural_k_builds/mouse_lung --mouse-raw-root /home/jovyan/public/datasets/Mouse-embryo/E1S1 \
  --steps domains --domains-in-place --resume
```

这一步通过后，本轮应有 18 个 Seurat 样本。

**Python 终端｜建网、生成发育特征并审计**

```bash
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/mouse_lung_k_search.json --k-candidates configs/natural_k_candidates.json \
  --data-root /home/jovyan/public/datasets/natural_k_builds/mouse_lung --mouse-raw-root /home/jovyan/public/datasets/Mouse-embryo/E1S1 \
  --mouse-tf-source /home/jovyan/public/datasets/Mouse-embryo/reference/GENIE3/mouse_tf_list.txt \
  --commot-reference-dir COMMOT/reference/COMMOT --steps cci grn developmental --resume && \
python -B -u data_factory/scripts/run_species_factory.py \
  --experiment-config configs/datasets/mouse_lung_k_search.json --k-candidates configs/natural_k_candidates.json \
  --data-root /home/jovyan/public/datasets/natural_k_builds/mouse_lung --audit
```

审计预期为 `complete`，CCI 和 GRN 各 21 个样本。

**Python 终端｜Formal Core 自然分析**

```bash
python -B -u -m mignet_ce.downstream.formal_core_analysis.run_pipeline \
  --stage natural --experiment-config configs/datasets/mouse_lung_k_search.json \
  --k-candidates configs/natural_k_candidates.json \
  --data-root /home/jovyan/public/datasets/natural_k_builds/mouse_lung \
  --cci-root /home/jovyan/public/datasets/natural_k_builds/mouse_lung/cci \
  --grn-root /home/jovyan/public/datasets/natural_k_builds/mouse_lung/grn \
  --output-root output/formal_core_analysis/natural_k_full_build_v1/mouse_lung_k_search \
  --figure-pair '12.5->13.5' --resume
```

自然分析有 3 个时间对。结果目录内的 `natural_output_manifest.json` 应显示 `natural_complete`。

### 处理单个 R 样本失败

R 批量脚本会把单样本失败写进 CSV。Python 登记会指出缺失或失败的 K 和阶段。处理原因后可在 R 用同一个 `--output-root`、仅指定失败阶段的 `--sample-names` 重跑，并加 `--manifest-name domain_manifest_seurat_k<K>_<阶段>.csv`，例如 `domain_manifest_seurat_k25_7.csv`。如果失败样本留下半成品，先将该样本的半成品移出该 Seurat 目录，再重跑该阶段。Python 优先读逐阶段清单，同一条登记命令接续已校验的样本。

## 同容器不同 Conda 环境的入口

每个数据根只运行一个工厂命令。函数每次运行一个数据集，任一预检或计算失败会中止当前数据集。先对一个阶段的 Spot、最小和最大候选 K 做实际建网验证，再补齐全部样本。重复同一命令会验证本轮已完成任务并接续。候选 K 增补后以同一套命令补齐工厂数据，并为自然分析选一个新结果目录。

```bash
conda activate causality
cd '/home/jovyan/work/2026 Causality'

DATASETS=/home/jovyan/public/datasets
K_CONFIG=configs/natural_k_candidates.json
COMMOT_REF="$PWD/reference/COMMOT"
# 如果服务器把 COMMOT checkout 放在旧目录，改成实际路径。
[[ -d "$COMMOT_REF/commot" ]] || COMMOT_REF="$PWD/COMMOT/reference/COMMOT"
MOUSE_TF="$DATASETS/Mouse-embryo/reference/GENIE3/mouse_tf_list.txt"
INPUT_REFS="$DATASETS/natural_k_reference_sources"
FRESH="$DATASETS/natural_k_builds"
NATURAL="$PWD/output/formal_core_analysis/natural_k_full_build_v1"

run_profile() (
    set -euo pipefail
    local dataset=$1 source=$2 build=$3 stage=$4 smallest=$5 largest=$6 figure_pair=$7
    local profile="configs/datasets/$dataset.json"
    local refs="$build/references_natural_k_v1"
    local -a factory=(python -B -u data_factory/scripts/run_species_factory.py
        --experiment-config "$profile" --k-candidates "$K_CONFIG"
        --data-root "$build" --source-root "$source" --reference-root "$refs"
        --commot-reference-dir "$COMMOT_REF" --r-conda-env base)

    if [[ "$dataset" == mouse_lung_k_search ]]; then
        factory+=(--mouse-raw-root "$source" --mouse-tf-source "$MOUSE_TF")
    fi
    "${factory[@]}" --steps inputs --dry-run
    "${factory[@]}" --steps inputs --resume

    local -a references=(python -B -u data_factory/scripts/prepare_species_references.py
        --experiment-config "$profile" --data-root "$source" --output-root "$refs")
    case "$dataset" in
        zebrafish*)
            "${references[@]}" --lr-source "$INPUT_REFS/zebrafish_lr_pairs.tsv" \
                --tf-source "$DATASETS/zebrafish_hpf/reference_sources/zebrafish_tf_symbols.txt" --resume
            ;;
        salamandrid*)
            "${references[@]}" --lr-source "$INPUT_REFS/CellPhoneDBv4.0.human.csv" \
                --tf-source "$source/reference_sources/human_tf_symbols_Lambert_v1.01.txt" \
                --artista-annotation "$source/reference_sources/Summary_Gene_Annotaion_0707.tsv" --resume
            ;;
    esac

    "${factory[@]}" --steps domains cci grn developmental --dry-run
    "${factory[@]}" --steps domains cci grn --stage-id "$stage" \
        --layer spot "seurat_k$smallest" "seurat_k$largest" --resume
    "${factory[@]}" --steps domains cci grn developmental --resume
    "${factory[@]}" --audit

    local -a natural=(python -B -u -m mignet_ce.downstream.formal_core_analysis.run_pipeline
        --stage natural --experiment-config "$profile" --k-candidates "$K_CONFIG"
        --data-root "$build" --cci-root "$build/cci" --grn-root "$build/grn"
        --output-root "$NATURAL/$dataset" --figure-pair "$figure_pair")
    "${natural[@]}" --dry-run
    "${natural[@]}" --resume
)

# 优先跑再生。四行也可以按需逐条执行。
run_profile zebrafish_regenerate_k_search "$DATASETS/zebrafish-regenerate" \
    "$DATASETS/zebrafish-regenerate" 7 25 200 '7->14'
run_profile mouse_lung_k_search "$DATASETS/Mouse-embryo/E1S1" \
    "$FRESH/mouse_lung" 11.5 10 50 '12.5->13.5'
run_profile zebrafish_hpf_k_search "$DATASETS/zebrafish_hpf" \
    "$FRESH/zebrafish_hpf" 5.25 25 150 '12->18'
run_profile salamandrid_44_54_57 "$DATASETS/salamandrid" \
    "$FRESH/salamandrid" 44 40 350 '54->57'
```

## 验收

| 数据集 | Spot | 聚类 | CCI | GRN | 自然时间对 |
|---|---:|---:|---:|---:|---:|
| 小鼠肺 | 3 | 18 | 21 | 21 | 3 |
| 斑马鱼发育 | 6 | 36 | 42 | 42 | 15 |
| 蝾螈端脑 | 3 | 18 | 21 | 21 | 3 |
| 斑马鱼心脏再生 | 8 | 48 | 56 | 56 | 7 |
| 合计 | 20 | 120 | 140 | 140 | 28 |

工厂审计应显示 `status: complete`。若某样本失败，查看控制台和该数据根的 `.factory_work/` 对应日志；同一数据根已验证的任务可按相同命令续跑。自然结果的 `natural_output_manifest.json` 应显示 `natural_complete`，写明入选层、筛选标准、输入和输出 SHA‑256。`tables/` 包含自然主表、每个 K 的 ΔEI 明细与两层组合覆盖率，`figures/` 包含候选热图和 Figure 1。
