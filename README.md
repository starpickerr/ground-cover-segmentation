# Ground Cover Segmentation

用 SyntheWorld 合成图像训练四类地表覆盖分割模型，在独立真实航拍图上评测。课程实验均从随机权重开始。[课程要求](AGENTS.md)

**[10 分钟汇报｜从多尺度特征融合到边界细化与跨域泛化](REPORT_GUIDE.md)**

合成验证集中，超过一半的树木像素靠近边界。我们先选用 U-Net 来兼顾上下文和空间细节。双尺度预测头提高了合成边界精度，但真实集评分下降。接下来对比 HRNet、残差精修版 HRNet 和 DeepLabV3+，检验更换架构后的边界精度与跨域表现。

- [下载模型与复现推理](docs/experiments/checkpoints.md)：五组检查点位置、原版发布包与 SHA-256 校验。
- [答疑备查](docs/experiments/replication.md)：换一个随机种子，成像增强还有效吗？另附复现命令。
- [实验归档](release-data/report/README.md)：按实验查训练配置、逐轮指标、固定光照测试与 Kaggle 提交编号。
- [早期 U-Net 权重与复现](HANDOFF.md)：下文保留第一阶段的设计和命令，和课堂主讲分开。

<details>
<summary>展开第一阶段 U-Net 消融记录与备选方法</summary>

## 第一阶段记录：U-Net 消融

下表的四组均训练 25 轮，按干净合成验证 Mean Dice 选择检查点。点击配置名可查看该组权重和逐轮日志。

| 配置及交付目录 | 最佳轮次 | 合成验证 Mean Dice | 合成验证 Boundary IoU（2 px） | Kaggle Public | Kaggle Private | 提交 ID |
|---|---:|---:|---:|---:|---:|---:|
| [A · U-Net](release-data/scratch/boundary-study-v1/unet-baseline/) | 24 | 0.96818 | 0.65459 | 0.46660 | 0.45363 | 59558110 |
| [A+M · 双尺度预测头](release-data/scratch/main-ablation-v1/unet-multiscale/) | 25 | 0.96854 | 0.66026 | **0.47508** | 0.42614 | 59592211 |
| [A+G · 几何辅助监督](release-data/scratch/main-ablation-v1/unet-geometry/) | 25 | 0.96777 | 0.65356 | 0.42533 | 0.40588 | 59623153 |
| [A+M+G · 两者结合](release-data/scratch/main-ablation-v1/unet-multiscale-geometry/) | 25 | 0.96824 | 0.65842 | 0.46926 | **0.46384** | 59595725 |

四次 Kaggle 成绩均为课程赛后外部测评，不是合成验证成绩或正式排名。双尺度头的合成指标与 Public 最高，并未取得最高 Private；两种改动组合的 Private 最高，不能据单个种子断言某个组件一定提分。[逐次提交记录（含时间和文件哈希）](release-data/experiment_scores.csv) · [合成验证消融汇总](release-data/ablation_summary.csv)。

## 已有实现：基线 A 与可选 B/C/D 对照

对于跨真实类别边界的一对相邻像素 `i, j`，设其真值分别为 `a, b`，定义相对间隔为 `[(z_i[a] - z_i[b]) - (z_j[a] - z_j[b])]`。同一幅合成图的两次外观增强保留像素位置。目标先对两视图做监督分割，再约束边界相对间隔的二元分布在两视图间一致。若相邻位置受到相同的逐类 logit 平移，相对间隔不变；这不是对实际域差异的普遍保证。相对间隔除以 2 取两端平均证据，经 sigmoid 得到二元分布，以 Jensen–Shannon 散度比较。方法不增加模型参数，推理只做一次 U-Net 前向。

固定使用右、下方向的四邻域边，跨类别且两端都不是 255 才计入；每条边只计一次。在 C 和 D 中逐边平均，使用完全相同的端点和重复计数方式。

| 预设 | 双视图监督之外的改动 |
| --- | --- |
| `unet-baseline` | A：无一致性项 |
| `unet-pixel` | B：全图有效像素的类别分布一致性 |
| `unet-boundary-pixel` | C：对每条有效边的两个端点计算像素一致性，再平均 |
| `unet-boundary-margin` | D：同一批有效边的相对类别间隔一致性 |

四组固定数据、初始化种子 42、增强、25 轮、批大小 16（每张图两视图），以及 AdamW、峰值学习率 0.0003、余弦调度。所有组使用相同的 CE + 0.25 Soft Dice；B/C/D 的一致性权重均为 0.1，不用真实测试分数选权重。C 对 D 是核心对照，B 对 C 另检验边界采样的影响。

## U-Net：用 2×2 消融区分预测头与几何监督的贡献

A 已完成 25 轮：按干净合成验证 Mean Dice 选出的第 24 轮为 **0.96818**，平均 2 px Boundary IoU 为 **0.65459**，其中树木边界为 **0.49540**。同一检查点在课程赛后外部评价中为 Public 0.46660、Private 0.45363（ID `59558110`）。这说明区域和边界应分开报告；无真实标签，不能据此断言真实图像的误差来自哪个类别。

| 顺序 | 配置 | 唯一变化 | 对照回答的问题 |
| --- | --- | --- | --- |
| 已完成 | A：原 U-Net | 分类头读取最后一级解码特征，编码器跳连不变 | 零新增训练，复用原始基线 |
| 1 | A+M：双尺度残差预测头 | 从倒数第二级额外读取 64 通道特征，用零初始化的 1×1 卷积映射到四类；双线性上采样后与末级四类 logits 相加 | (A+M) − A：额外的粗尺度预测对区域/边界有无帮助？ |
| 2 | A+M+G：双尺度头加几何监督 | 只在训练时从最终特征加一个 32→1 的距离辅助头；推理与 A+M 的计算结构相同 | (A+M+G) − (A+M)：固定双尺度头后，几何目标有无额外贡献？ |
| 3 | A+G：原预测头加几何监督 | 相对 A 只增加与 A+M+G 完全相同的距离目标与辅助头 | (A+G) − A：原头上 G 是否有益？与另一行 G 的增益是否一致？ |

**为什么不直接融合四层？** 基线 U-Net 已通过跳连融合编码器的不同尺度；实验变量是分类头**显式读取几级解码特征**，不是整网有没有多层信息。先从一级到两级，只多 260 个参数。它能检验第二级的边际贡献，不能证明两级优于四级。四级读取不列入本次队列。

**几何目标。** 掩码中水平或竖直相邻、类别不同且均有效的两个像素标为边界；计算到边界的棋盘距离，截断到 8 像素后除以 8。不把图框当边界，距 255 不超过 9 像素的位置不贡献辅助损失。固定使用 Sigmoid + Smooth L1（β=0.1），权重 0.1。目标只来自合成训练标签；推理无需距离图。

**控制与判读。** 各组分别从相同种子 42 随机初始化，均不是在 A 的权重上续训。固定原划分、双视图增强、25 轮、批量 16、AdamW、余弦调度、CE + 0.25 Soft Dice 与单次推理。G 的额外损失是含 G 的组相对其对应无 G 组的唯一目标变化。各组只按干净合成验证 Mean Dice 选择最佳 epoch（同分取最早）；主表同时列 Mean Dice、2 px Boundary IoU、四类指标和参数量，并以同一固定光照压力测试作补充。Kaggle 仅用于固定模型的外部评价，不用于选择检查点。若边界改善而区域下降，报告取舍；单种子不能据小差异宣称稳定提分。在 Mean Dice 和 Boundary IoU 上分别计算交互差值 [(A+M+G) − (A+M)] − [(A+G) − A]；它描述此种子下两个增益的差异，不作统计显著性结论。

**后续实验。** 在[原始研究计划](EXPERIMENT_PLAN.md)之后，我们补做了 MixStyle 和 MixStyle＋双尺度头两组对照。结果见[实验归档](release-data/report/README.md)。

</details>

## 数据与环境

- [课程数据发布版 809a459](https://huggingface.co/datasets/emiliiia/SyntheWorld-Ground-Cover-4Class/tree/809a459b5cdff5b73586d15b93bd26682a7d71eb)：24,080 对原始训练、6,020 对原始验证，保留 512×512 RGB 和 uint8 掩码。类别为 Other/Buildings/Water/Trees，对应 0–3；255 不参与损失或评估。
- [Kaggle 官方真实图像](https://www.kaggle.com/competitions/ground-cover-segmentation-challenge-by-duality-ai-lunate-ai/data)：真实验证仅可视化，真实测试只用于固定模型的最终推理。两者都不进入训练或 checkpoint 选择。
- 指定一张已核验空闲的 GPU；仓库不包含数据、模型缓存或凭据。训练和记录实验不需要 TensorBoard，预测本地校验需要 `requests`。用于联系 Kaggle 的官方 SDK 单独安装，不是训练依赖。

在 Python 3.10 虚拟环境中执行 `python -m pip install -r requirements.txt requests`。典型服务器配置与数据准备（已经核验过的数据不必重下）：

```sh
export GROUNDCOVER_ROOT=/path/to/your/ground-cover-segmentation-data
export GROUNDCOVER_PYTHON=/path/to/your/venv/bin/python
# 只有缺少课程数据时才需要下载。
sh fetch_synthetic.sh "$GROUNDCOVER_ROOT/data/synthetic"
"$GROUNDCOVER_PYTHON" -m groundcover audit
# 缺少官方推理目录时，先按 Kaggle 规则取得原数据压缩包，再运行：
"$GROUNDCOVER_PYTHON" -m groundcover prepare-kaggle \
  --archive /path/to/kaggle-archive.zip --output "$GROUNDCOVER_ROOT/data/kaggle/official"
```

## 从零复现与已有权重

**查看或使用已有成果不必训练。** 从仓库根执行 `(cd release-data && sha256sum --quiet -c SHA256SUMS)` 核对[交付文件清单](release-data/SHA256SUMS)。每组的 `best.pt` 是完整分割模型，对应上表分数；`last.pt` 另含优化器和逐轮历史，用于同一配置发生中断时恢复。最终 `last.pt` 已到 25/25，普通 resume 不会接着跑第 26 轮。若明确要研究更长训练预算，用 [`extend` 建立独立的追加实验](HANDOFF.md#从零复现中断恢复与独立追加训练)，保留父模型和优化器状态，不改原记录。部署、校验环境及用新目录重跑推理见[交接说明](HANDOFF.md)。

如需**从头重现实验**，使用已准备好数据且没有上述历史运行的新输出根目录。从仓库根按如下顺序在同一张已核验空闲的卡上串行运行：

```sh
export CUDA_VISIBLE_DEVICES="替换为一张空闲GPU的UUID"
sh run_experiment.sh train unet-baseline  # 从零复现 A；不要用无参 run_study.sh
sh run_study.sh --main-ablation
sh run_study.sh --geometry-control  # 同一 GPU 串行，前一条完成后执行
```

[run_study.sh](run_study.sh) 加 `--main-ablation` 在 `$GROUNDCOVER_ROOT/runs/scratch/main-ablation-v1/` 串行训练 `unet-multiscale → unet-multiscale-geometry`，不重新训练 A。每组独立从零开始；同命令重启时从该组最后完成的 epoch 恢复。训练结束后补 A 的固定光照评价，逐组运行压力测试、真实推理及本地提交格式检查。完成一轮后即可查看各组的 `metrics.json`；首批次 CE 只用于核验已开始优化，并非成绩。

`--geometry-control` 仅运行补充的 A+G 及同样的评价。不带模式参数的历史队列在 `$GROUNDCOVER_ROOT/runs/scratch/boundary-study-v1/` 内依次训练四组，之后统一进行压力测试、真实分割预测及格式校验。脚本**不上传**任何预测。在当前服务器可用个人 `tmux` 启动，断开 SSH 后任务仍在后台。单组训练可用 [run_experiment.sh](run_experiment.sh) 的 `train <preset> [run-directory]`。

- 每组的 `config.json` 记录训练配置、数据版本与审计摘要；`metrics.json` 每轮保存训练与合成验证的 loss、像素 accuracy、Mean Dice 和逐类结果，续训时保留已完成轮次。绘制 loss / accuracy 曲线时使用 `epochs` 下的 `synthetic_train` 和 `synthetic_validation` 两组指标。双视图训练的准确率和 Dice 取弱视图；验证使用干净的单视图。
- 批量实验的 `<preset>.log` 保留该组的批次进度、逐轮结果及推理输出；`series.log` 记录各组开始训练与评价的时间。单独运行某个预设时，若要保留同样的文本日志，可将输出追加到单独文件（`>> my-run.log 2>&1`）。
- 原训练脚本还会写出第 5、15、25 轮的评估快照。复现上表直接用交付的 `best.pt`；这些定期快照不是额外提交的模型。
- 合成验证另报各类 Dice 和 2 像素内边界带的 Boundary IoU，排除 Ignore 及距其 2 像素以内的位置。固定光照压力测试在同一合成验证集上沿水平方向施加亮度渐变（0.55 到 1.0，按索引交替方向），其结果不用于选 checkpoint。
- 局部校验使用官方模板，期望 946 张真实测试图、3,784 条 `id,class,predicted` 记录。按竞赛 starter 输出 C 行优先 RLE；脚本对比训练配置与推理来源，并检查四类 RLE 的像素覆盖。真实测试结果与合成指标分开记录。

如需仅重跑已训练模型的推理，请按[新目录推理示例](HANDOFF.md#用已有权重推理)直接指定交付的 `best.pt`，无需合成数据或训练，不会覆盖既有预测。

SyntheWorld 是课程指定训练数据，不代表满足原竞赛对外部数据的限定。生成和校验本地预测与上传是两步；只按课程及平台允许的渠道提交，不把赛后评分当成正式参赛结果。

### Kaggle 赛后成绩如何保存

训练队列本身不上传。原评分进程核对最佳轮次、模板和 CSV 的 SHA-256 后提交预测，不上传图像、检查点或凭据；对已提交内容或状态未知的请求先对账，不盲目重发。四个最终成绩与 ID 已列于本页开头，不需要在新服务器启动评分进程或重复提交。

## 测试与参考

```sh
python -m unittest discover -s tests -v
```

测试校验边界配对、共享 logit 偏移的抵消性质、忽略像素和 Boundary IoU。参考：[U-Net](https://arxiv.org/abs/1505.04597)、[Adaptive Affinity Fields](https://arxiv.org/abs/1803.10335)、[不访问目标域的模拟到真实一致性](https://openaccess.thecvf.com/content_ICCV_2019/papers/Yue_Domain_Randomization_and_Pyramid_Consistency_Simulation-to-Real_Generalization_Without_Accessing_Target_ICCV_2019_paper.pdf)、[Boundary IoU](https://openaccess.thecvf.com/content/CVPR2021/papers/Cheng_Boundary_IoU_Improving_Object-Centric_Image_Segmentation_Evaluation_CVPR_2021_paper.pdf)。
