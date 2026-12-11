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
