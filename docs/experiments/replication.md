# 答疑备查｜成像增强的效果能复现吗？

[返回主讲](../../REPORT_GUIDE.md) · [原始配置与成绩索引](../../release-data/report/README.md)

## 为什么主讲没有把成像增强当作改进？

标准训练对每幅图生成几何对齐的弱、强两种视图。额外的[成像增强](../../groundcover/train.py)只改强视图：先按 0.55–1.00 的随机比例下采样，双线性恢复原尺寸，再将每个 RGB 通道独立乘以 0.85–1.15 的随机增益。标签和模型结构保持不变。两项变换一起施加，因此这里只评价组合效果。

| 架构 | 种子 | 基线 Private | 增强 Private | 增强 − 基线 | Public 差值 |
|---|---:|---:|---:|---:|---:|
| DeepLabV3+ | 42 | 0.60098 | 0.56288 | −0.03810 | −0.01553 |
| DeepLabV3+ | 43 | 0.57674 | 0.54419 | −0.03255 | −0.00153 |
| HRNet-W18 | 42 | 0.48238 | 0.54057 | +0.05819 | +0.04866 |
| HRNet-W18 | 43 | 0.58846 | 0.54682 | −0.04164 | −0.00012 |

**DeepLabV3+ 两次都降分，HRNet 的变化方向翻转。** HRNet 增强版两次 Private 相差 0.00625，基线却相差 0.10608。第一轮的正差值很大程度上来自该轮较低的基线。两个种子可检验方向是否重复，尚不足以估计稳定的平均增益。精修头仅测种子 42，不套用这组复验的结论。

## 为什么精修头值得单独讲？

精修头的对照只改变 HRNet 的预测路径。合成验证集平均边界 IoU 从 0.49483 提高到 0.52119，树木 Dice 从 0.92610 提高到 0.93030。[逐类指标与混淆矩阵](../../release-data/report/classes.md)可核对各类变化。边界诊断在同一像素集合内比较两模型；精修前后的混淆矩阵则按每一类全部真值像素归一化。

## 如何复现？

从仓库根目录按 [README](../../README.md#数据与环境) 安装依赖、指定数据根目录、核验数据并选定单张空闲 GPU。所有组使用原始划分，忽略 255；不加载预训练参数。以下命令复现 DeepLabV3+ 基线，运行目录应为新目录。

```bash
python -m groundcover train --architecture scratch-deeplabv3plus-r50 \
  --run "$GROUNDCOVER_ROOT/reproduction/deeplab-r50-seed42" \
  --epochs 25 --seed 42 --batch-size 16 --workers 6 --dual-views \
  --color-jitter 0.15 --dice-weight 0.25 --lr 0.0003 \
  --lr-schedule cosine --weight-decay 0.0001 \
  --save-epoch 5 --save-epoch 15 --save-epoch 25
```

- HRNet 基线改用 `scratch-hrnet-w18-v1`；精修版为 `scratch-hrnet-w18-detail-v1`，不加成像增强。U-Net 基线与双尺度版分别运行 `sh run_experiment.sh train unet-baseline` 和 `sh run_experiment.sh train unet-multiscale`，复现时使用新的输出目录，详见[早期记录](../../HANDOFF.md)。
- 配对实验为同一架构、相同种子分别关闭和打开 `--imaging-aug`。第二轮设 `--seed 43`。每次更换输出目录。训练目标为交叉熵加 0.25 倍 Soft Dice 损失，优化器为 AdamW。
- 先按干净合成验证 Mean Dice 选检查点，同分取最早。只用固定检查点对真实测试图做单次推理，关闭 TTA，按 C 顺序编码。验证集损失曲线使用交叉熵；训练像素准确率取弱视图。
- [实验索引](../../release-data/report/README.md)按运行列出选中轮次、完整配置、逐轮日志与外部评分。真实测试图不用于训练、拟合变换参数或选择轮次。
