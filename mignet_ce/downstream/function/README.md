# GESSO 功能评分

每份空间转录组 H5AD 生成一份 `{sample_name}_GESSO_scores.csv`。CSV 的行是 GMT 基因集，第一列列名为空。从第二列开始，每列是一个 spot，名称和顺序与 H5AD 的 `obs_names` 一致。评分可用 `pandas.read_csv(path, index_col=0)` 读取。

## 安装

本机 `causality` 使用 Python 3.10。GESSO 0.2.0 要求 Python 3.12 或更新版本，可在本机和 Linux 服务器创建同名评分环境。`[anndata]` 会安装 H5AD 读取依赖。

```bash
conda create -n causality-gesso python=3.12 pip -y
conda activate causality-gesso
python -m pip install 'gesso-py[anndata]==0.2.0'
python -c "from gesso import GESSO; print('GESSO OK')"
```

## 输入

扫描 H5AD 文件或目录时，每个样本独立评分。H5AD 提供原始 counts、`obsm["spatial"]` 中的二维坐标、`obs_names` 中的 spot ID 和 `var_names` 中的基因 ID。默认依次查找 `layers["count"]`、`layers["counts"]`。针对 BCD 的原始 `X`，传入 `--counts-source X`。

`--gene-sets-gmt` 指向本地 GMT。每行以制表符分隔，依次是基因集名称、描述和基因 ID。基因 ID 与 `var_names` 按原样匹配。与 AUCell 或 UCell 比较时，使用同一份 GMT。下面是心脏 11.5 验证所用的公开小鼠 Hallmark GMT 下载命令。

```bash
curl -fL -o mh.all.v2025.1.Mm.symbols.gmt \
  https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2025.1.Mm/mh.all.v2025.1.Mm.symbols.gmt
```

## 运行

从仓库根目录运行以下命令。将 GMT 和数据路径替换成服务器上的实际位置。

```bash
python mignet_ce/downstream/function/score_gesso.py \
  --input data/mouse_all_spot_scores \
  --gene-sets-gmt mh.all.v2025.1.Mm.symbols.gmt \
  --output-root output/function/gesso/mouse_all_spot_scores

python mignet_ce/downstream/function/score_gesso.py \
  --input data/BCD_PIJ --counts-source X \
  --gene-sets-gmt mh.all.v2025.1.Mm.symbols.gmt \
  --output-root output/function/gesso/BCD_PIJ
```

批量模式保留输入目录中的分组路径。比如第一条命令会写出 `output/function/gesso/mouse_all_spot_scores/heart/spot_heart_11.5/spot_heart_11.5_GESSO_scores.csv`。单样本模式将 `--input` 改为 H5AD 文件，并将 `--output-root` 指向样本目录的上一级。

GESSO 使用 CPU、`k=6`、`beta=0.33` 和 `normalize-log1p`。可通过 `--n-jobs` 设置 CPU worker 数，默认为 1。脚本遇到已有的同名输出会报告该样本失败，批量计算中的其他样本会继续运行。使用新的输出路径可重新评分。

## 全局 ΔEI 簇贡献与功能相关性

从仓库根目录运行分析入口。使用一对完整切片对应的全局 Spot Full Optimal `run/` 目录，其中应有 `PIJ_micro_train.npy`、`PIJ_macro_train.npy`、`S_t.npy`、`S_tp.npy`、`assignments_t.csv`、`assignments_tp.csv` 和 `summary.json`。两份 GESSO 表按实际的源、目标时间点传入，通过 `spot_id` 对齐。分析可在已有 `causality` 环境运行，需要 NumPy、Pandas 和 SciPy 1.11 或更新版本。

```bash
conda activate causality
python -B -u -m mignet_ce.downstream.function.associate_gesso \
  --run-dir '/path/to/full-optimal/spot/11.5_to_12.5/k40/seed42/task-id/run' \
  --scores-t '/home/jovyan/shared/zhangdisong/causality/function_EI/gesso_scores/mouse_all_spot_scores/heart/spot_heart_11.5/spot_heart_11.5_GESSO_scores.csv' \
  --scores-tp '/home/jovyan/shared/zhangdisong/causality/function_EI/gesso_scores/mouse_all_spot_scores/heart/spot_heart_12.5/spot_heart_12.5_GESSO_scores.csv' \
  --output-dir '/home/jovyan/shared/zhangdisong/causality/function_EI/gesso_association/mouse_heart/11.5_to_12.5'
```

BCD 分析用 Day 7（`072`）的评分表作 `--scores-t`，Day 21（`071`）作 `--scores-tp`。例如 B1 对应 `GSM8281387_V10A20-072-B1` 和 `GSM8281399_V10A20-071-B1`。`--run-dir` 指向同一组两张完整切片的全局训练结果。

- `source_cluster_contributions.csv` 和 `target_cluster_contributions.csv` 每个宏观状态一行，保留微观、宏观和 ΔEI 的带符号贡献（bit），以及 `n_spots` 和以 `score_` 为前缀的簇平均功能分数。
- `association_tests.csv` 每个端点及每个可用功能一行，给出普通 Spearman `rho`、有效簇数 `n_clusters`、双侧 `p_value` 和端点内 BH `q_value`。空簇保留贡献，功能分数留空，相关性只用有实际 spot 的簇。有效簇少于三个或任一变量为常数时，相关性和显著性留空。

脚本使用训练矩阵的全局效应边缘概率，把微观 EI 按 `hard_cluster` 归到宏观原型对，再计算宏观减微观的带符号差值。源端按行、目标端按列加总。程序检查两个加总各自与同一对 PIJ 重算的全局 ΔEI 一致，并将重算值与 `summary.json` 中的训练指标对照。
