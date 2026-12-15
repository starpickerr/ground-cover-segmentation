# 组员复现｜下载评分时的检查点

[主讲材料](../../REPORT_GUIDE.md) · [15 组实验索引](../../release-data/report/README.md) · [从零训练](replication.md#如何复现)

从仓库根目录执行。下载只使用 Python 标准库，默认保存到 Git 忽略的 `models/`。不需要 Kaggle 账号，也不会自动提交。

```bash
python download_models.py presentation   # 原版四组，约 233 MiB
python download_models.py supplementary  # 含双尺度 U-Net 的十一组，约 638 MiB
python download_models.py all            # 两组都取，已安装的包跳过
```

也可以从 [v1.0-course](https://github.com/starpickerr/ground-cover-segmentation/releases/tag/v1.0-course) 手动下载附件。用[仓库校验值](../../release-data/report/checkpoints.sha256)核对 ZIP，分别解压到 `models/presentation/` 和 `models/supplementary/`。每个子目录名与[成绩表](../../release-data/report/results.csv)的 run 列相同。每组只包含选中轮次的完整模型和配置，适用于验证、推理；不含续训用的优化器状态。

**复现当前五组主讲实验：** v1.0-course 保留原来的 4 + 11 分包。下载 `presentation` 后，第五个权重可直接使用仓库中的 [双尺度 U-Net best.pt](../../release-data/scratch/main-ablation-v1/unet-multiscale/best.pt) 和[配置](../../release-data/scratch/main-ablation-v1/unet-multiscale/config.json)，无需再下载整个补充包。若已下载 `all`，也可使用下表的解压路径。

| 检查点目录（相对 models/） | 轮次 | Kaggle 提交编号 |
|---|---:|---:|
| presentation/unet-baseline | 24 | 59558110 |
| supplementary/unet-multiscale | 25 | 59592211 |
| presentation/hrnet-w18 | 24 | 59654238 |
| presentation/hrnet-detail | 24 | 59665842 |
| presentation/deeplab-r50 | 23 | 59700738 |

## 复查合成验证指标

先按[数据与环境](../../README.md#数据与环境)安装依赖、设置 `GROUNDCOVER_ROOT`、准备合成数据并审计。以下命令使用一张支持 BF16 的空闲 GPU，设备编号按本机选择。

```bash
export CUDA_VISIBLE_DEVICES=3
model=models/presentation/deeplab-r50
out=$(mktemp -d "$GROUNDCOVER_ROOT/recheck.XXXXXX")
python -m groundcover evaluate --checkpoint "$model/best.pt" \
  --batch-size 16 --workers 6 --output "$out/validation.json"
```

对照第 23 轮[原始验证日志](../../release-data/scratch/architecture-v2/deeplab-r50/metrics.json)：Mean Dice 0.95518。不同推理精度和硬件可能带来小幅数值差异。

## 只复现真实集推理

只需模型、依赖和[官方图像与提交模板](../../HANDOFF.md#运行环境与数据)，无需合成训练集。指定上面相同的单卡环境和数据根目录。

```bash
model=models/presentation/deeplab-r50
official="$GROUNDCOVER_ROOT/data/kaggle/official"
out=$(mktemp -d "$GROUNDCOVER_ROOT/predict.XXXXXX")
python -m groundcover infer --split real_test --images "$official/real_test" \
  --sample-submission "$official/submission_template.csv" --checkpoint "$model/best.pt" \
  --output "$out/real_test" --rle-order C --tta none
sha256sum "$out/real_test/submission.csv"
```

将输出与成绩表的 `prediction_sha256` 列对照。该列对应预测 CSV，不是 ZIP 的哈希。历史 Public 和 Private 由平台给出，查看记录无需重交。
