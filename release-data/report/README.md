# 实验索引｜15 次从零训练，375 轮

[汇报主线](../../REPORT_GUIDE.md) · [全量成绩 CSV](results.csv) · [逐轮 loss 与 accuracy](curves.svg) · [逐类 Dice 与混淆矩阵](classes.md)

这里是备查档案。课堂展示使用[五组核心实验对照表](../../REPORT_GUIDE.md)。点击实验名查看逐轮训练与验证结果。轮次由合成验证 Mean Dice 最高值决定，同分取早。Boundary IoU 为四类平均，宽度 2 px。光照测试使用同一检查点，在合成验证图上施加水平亮度渐变。

| 实验 | 种子 | 轮次 | Mean Dice | Boundary IoU | 光照 Dice | Public | Private | 提交编号 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [unet-baseline](../scratch/boundary-study-v1/unet-baseline/metrics.json) | [42](../scratch/boundary-study-v1/unet-baseline/config.json) | 24 | 0.96818 | 0.65459 | [0.96533](../scratch/boundary-study-v1/unet-baseline/illumination_stress.json) | 0.46660 | 0.45363 | 59558110 |
| [unet-multiscale](../scratch/main-ablation-v1/unet-multiscale/metrics.json) | [42](../scratch/main-ablation-v1/unet-multiscale/config.json) | 25 | 0.96854 | 0.66026 | [0.96603](../scratch/main-ablation-v1/unet-multiscale/illumination_stress.json) | 0.47508 | 0.42614 | 59592211 |
| [unet-multiscale-geometry](../scratch/main-ablation-v1/unet-multiscale-geometry/metrics.json) | [42](../scratch/main-ablation-v1/unet-multiscale-geometry/config.json) | 25 | 0.96824 | 0.65842 | [0.96562](../scratch/main-ablation-v1/unet-multiscale-geometry/illumination_stress.json) | 0.46926 | 0.46384 | 59595725 |
| [unet-geometry](../scratch/main-ablation-v1/unet-geometry/metrics.json) | [42](../scratch/main-ablation-v1/unet-geometry/config.json) | 25 | 0.96777 | 0.65356 | [0.96482](../scratch/main-ablation-v1/unet-geometry/illumination_stress.json) | 0.42533 | 0.40588 | 59623153 |
| [unet-style](../scratch/style-factorial-v1/unet-style/metrics.json) | [42](../scratch/style-factorial-v1/unet-style/config.json) | 25 | 0.96811 | 0.65767 | [0.96523](../scratch/style-factorial-v1/unet-style/illumination_stress.json) | 0.46066 | 0.44661 | 59637654 |
| [smg-no-geometry](../scratch/style-factorial-v1/smg-no-geometry/metrics.json) | [42](../scratch/style-factorial-v1/smg-no-geometry/config.json) | 25 | 0.96806 | 0.65588 | [0.96515](../scratch/style-factorial-v1/smg-no-geometry/illumination_stress.json) | 0.44156 | 0.43296 | 59648201 |
| [hrnet-w18](../scratch/hrnet-study-v1/hrnet-w18/metrics.json) | [42](../scratch/hrnet-study-v1/hrnet-w18/config.json) | 24 | 0.95024 | 0.49483 | [0.94904](../scratch/hrnet-study-v1/hrnet-w18/illumination_stress.json) | 0.44797 | 0.48238 | 59654238 |
| [hrnet-detail](../scratch/architecture-v2/hrnet-detail/metrics.json) | [42](../scratch/architecture-v2/hrnet-detail/config.json) | 24 | 0.95319 | 0.52119 | [0.95192](../scratch/architecture-v2/hrnet-detail/illumination_stress.json) | 0.49669 | 0.52986 | 59665842 |
| [hrnet-imaging](../scratch/architecture-v2/hrnet-imaging/metrics.json) | [42](../scratch/architecture-v2/hrnet-imaging/config.json) | 24 | 0.95006 | 0.49162 | [0.94907](../scratch/architecture-v2/hrnet-imaging/illumination_stress.json) | 0.49663 | 0.54057 | 59671196 |
| [deeplab-imaging](../scratch/architecture-v2/deeplab-imaging/metrics.json) | [42](../scratch/architecture-v2/deeplab-imaging/config.json) | 23 | 0.95474 | 0.53096 | [0.95391](../scratch/architecture-v2/deeplab-imaging/illumination_stress.json) | 0.54705 | 0.56288 | 59673911 |
| [deeplab-r50](../scratch/architecture-v2/deeplab-r50/metrics.json) | [42](../scratch/architecture-v2/deeplab-r50/config.json) | 23 | 0.95518 | 0.53426 | [0.95423](../scratch/architecture-v2/deeplab-r50/illumination_stress.json) | 0.56258 | 0.60098 | 59700738 |
| [deeplab-r50-seed43](../scratch/architecture-v2/deeplab-r50-seed43/metrics.json) | [43](../scratch/architecture-v2/deeplab-r50-seed43/config.json) | 25 | 0.95509 | 0.53286 | [0.95410](../scratch/architecture-v2/deeplab-r50-seed43/illumination_stress.json) | 0.54188 | 0.57674 | 59705021 |
| [deeplab-imaging-seed43](../scratch/architecture-v2/deeplab-imaging-seed43/metrics.json) | [43](../scratch/architecture-v2/deeplab-imaging-seed43/config.json) | 24 | 0.95457 | 0.52931 | [0.95369](../scratch/architecture-v2/deeplab-imaging-seed43/illumination_stress.json) | 0.54035 | 0.54419 | 59708967 |
| [hrnet-w18-seed43](../scratch/architecture-v2/hrnet-w18-seed43/metrics.json) | [43](../scratch/architecture-v2/hrnet-w18-seed43/config.json) | 25 | 0.95036 | 0.49573 | [0.94976](../scratch/architecture-v2/hrnet-w18-seed43/illumination_stress.json) | 0.53167 | 0.58846 | 59714759 |
| [hrnet-imaging-seed43](../scratch/architecture-v2/hrnet-imaging-seed43/metrics.json) | [43](../scratch/architecture-v2/hrnet-imaging-seed43/config.json) | 24 | 0.95012 | 0.49039 | [0.94913](../scratch/architecture-v2/hrnet-imaging-seed43/illumination_stress.json) | 0.53155 | 0.54682 | 59719223 |

种子列链接到训练配置，光照列链接到固定压力测试。带 `seed43` 的目录为第二次运行。U-Net 中 `smg-no-geometry` 是 MixStyle 与双尺度头的组合，未使用几何损失。HRNet 的 detail 与 imaging 是独立实验。

CSV 另含参数量、逐类指标、提交时间与预测文件 SHA-256。前四组沿用[原始账本](../experiment_scores.csv)及其目录；其余实验目录只保留配置和数值日志。15 组最佳检查点均按[v1.0 的两个发布包](../../docs/experiments/checkpoints.md)分发，预测文件不随包提供。早期 U-Net 与后续实验的 PyTorch CUDA 构建分别为 cu128、cu118，环境信息以各组配置为准。
