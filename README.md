# Ground Cover Segmentation

地表覆盖语义分割课程项目。汇报主方案是 **DINOv3 ViT-L/16（SAT-493M）＋四层特征＋线性头**，不切换骨干做主线。只用课程指定的 SyntheWorld 训练；Kaggle 官方真实验证图像用于可视化，真实测试图像用于赛后评分。

## 课程作业提交要求

1. **最终代码和检查点（checkpoint）**：提交最终代码及对应的检查点，允许通过外部文件链接提供。
2. **训练日志（training logs）**：记录训练过程中的关键信息，例如 loss / accuracy 曲线、每个 epoch 的训练与验证结果、训练配置等。日志无固定格式要求。
3. **课程论文（experiment report）**：采用 **CVPR 2027 双栏模板**，提交 **PDF**；正文（不含参考文献）**不超过 8 页**。完整说明任务背景、方法设计、实验设置、结果展示、分析与讨论，做到逻辑清晰、数据充分。鼓励方法创新、算法改进和充分实验，避免把工作重点放在参数调优上。

## 方案目录

| 位置 | 内容 |
| --- | --- |
| [experiments/main/](experiments/main/) | 汇报主方案：SAT-493M＋四层特征 |
| [experiments/ablations/](experiments/ablations/) | 原 Baseline、训练策略、卷积头、自适应四层融合与等参数量对照 |
| [experiments/exploratory/](experiments/exploratory/) | LVD-1689M 换权重对照，作为附录 |
| [groundcover/](groundcover/) | 所有方案共用的数据审计、模型、训练、推理和评分代码 |

每个方案目录只放本方案的参数，不复制代码、数据和权重。实验输出仍分别保存在 `runs/<方案名>/`，已保存的 checkpoint、CSV 和历史评分不移动。

完成数据和环境准备后，可从仓库根目录运行主方案：

```sh
export GROUNDCOVER_ROOT=/nfs_share/xiongyiran/ground-cover-segmentation
export GROUNDCOVER_PYTHON=/nfs_share/xiongyiran/robosnap-conda/envs/robosnap-lyra/bin/python
sh run_experiment.sh train sat493m-multilayer-1ep
sh run_experiment.sh infer-test sat493m-multilayer-1ep
```

训练前在服务器上选择有余量的 GPU（可通过 `CUDA_VISIBLE_DEVICES` 指定）。已有同名运行时，训练从已有 checkpoint 恢复，推理不会覆盖已有目录；如需独立复现，在命令末尾追加新的运行目录。真实验证使用 `infer-val`。这些命令不会提交 Kaggle。

## 队友接手：下载权重、继续训练和推理

私有仓库协作者应先接受 GitHub 邀请并克隆仓库。以下命令在克隆目录执行。两套方案都是 **DINOv3 ViT-L/16 冻结骨干＋四层特征＋线性分类头**，两种骨干与各自训练出的分类头不能混用。

| 方案 | 官方骨干下载 | 随仓库提供的分类头 | Kaggle Public / Private |
| --- | --- | --- | --- |
| SAT-493M 四层（汇报主方案） | [Meta / ModelScope SAT-493M](https://www.modelscope.cn/models/facebook/dinov3-vitl16-pretrain-sat493m) | [best.pt](checkpoints/sat493m-multilayer-1ep/best.pt) · [last.pt](checkpoints/sat493m-multilayer-1ep/last.pt) | 0.62829 / 0.64720 |
| LVD-1689M 四层（换骨干对照） | [Meta / ModelScope LVD-1689M](https://www.modelscope.cn/models/facebook/dinov3-vitl16-pretrain-lvd1689m) | [best.pt](checkpoints/lvd1689m-multilayer-1ep/best.pt) · [last.pt](checkpoints/lvd1689m-multilayer-1ep/last.pt) | 0.69232 / 0.68098 |

仓库包含两套四层线性分类头及其续训状态，也包含 [SAT 3×3 卷积头](checkpoints/sat493m-multilayer-conv-1ep/best.pt) 和对应配置、验证指标。卷积头仅发布用于推理和 `--init-head` 的 checkpoint，不发布其优化器状态。仓库**不包含**两套官方骨干文件、数据集、预测原文件或账号凭据。[SHA256SUMS](checkpoints/SHA256SUMS) 可在仓库根目录用 `sha256sum -c checkpoints/SHA256SUMS` 验证。分类头交接附 [DINOv3 许可](checkpoints/DINOv3-LICENSE.md)，课程训练数据只通过其发布源获取。

### 下载并核验官方骨干

在个人目录安装项目依赖（见 [requirements.txt](requirements.txt)）；下载命令所在环境另外安装 ModelScope。以下以 SAT 为例，切换方案只需将 `backbone` 改为 `lvd1689m`。

```sh
export GROUNDCOVER_ROOT="$PWD"  # 可改为自己有读写权限的 NFS 项目目录
backbone=sat493m
model_dir="$GROUNDCOVER_ROOT/models/dinov3-vitl16-pretrain-$backbone"

python - "$backbone" "$model_dir" <<'PY'
import sys
from modelscope import snapshot_download
variant, output = sys.argv[1:]
revision = {"sat493m": "a993a98ceb649a650b1481954912563615ff4077", "lvd1689m": "master"}
snapshot_download(f"facebook/dinov3-vitl16-pretrain-{variant}",
                  revision=revision[variant], local_dir=output)
PY

python -m groundcover verify-model --backbone "$backbone" --head multilayer --model-dir "$model_dir"
```

本地验证会核对两种权重各自固定的 SHA-256、预处理配置和 Meta 上游 Git LFS 指针，再实际前向到 `[1, 4, 512, 512]`。LVD 下载使用 ModelScope 的 `master` 入口，但项目只接受已锁定的那份权重；不会在校验失败后回退到另一套。没有 CUDA 时可在验证命令末尾加 `--device cpu --precision fp32`。

### 在已有分类头上继续训练

**换机器或换数据路径：**下载课程数据并按下文重新审计后，用 `--init-head` 从已训练的参数开启新实验。不会恢复旧优化器或轮数，也不会覆盖下载的 checkpoint。

```sh
source_run="checkpoints/$backbone-multilayer-1ep"
next_run="$GROUNDCOVER_ROOT/runs/$backbone-multilayer-from-head"
python -m groundcover train --backbone "$backbone" --head multilayer \
  --model-dir "$model_dir" --init-head "$source_run/best.pt" \
  --color-jitter 0.15 --epochs 4 --run "$next_run"
```

**相同训练环境与原始数据审计：**如果保留了原数据路径、同一份审计文件和原训练配置，复制 `last.pt` 与 `config.json` 到一个新的输出目录，再用 `--resume`。例如把原 1 轮续训到总共 5 轮：

```sh
resume_run="$GROUNDCOVER_ROOT/runs/$backbone-multilayer-resume"
mkdir -p "$(dirname "$resume_run")"
mkdir "$resume_run" &&
  cp "$source_run/last.pt" "$source_run/config.json" "$resume_run/" &&
  python -m groundcover train --backbone "$backbone" --head multilayer \
    --model-dir "$model_dir" --color-jitter 0.15 --epochs 5 --run "$resume_run" --resume
```

严格续训恢复优化器和历史，从第 2 轮开始再跑 4 轮。原运行核验 Torch、Transformers、批大小、精度及审计文件；如果本机重建了审计或改变了配置，使用上面的 `--init-head`，不要绕过核对。两种方式都只训练分类头。

### 直接用已训练分类头推理

准备 Kaggle 图像目录和模板后，在同一个克隆目录执行：

```sh
official="$GROUNDCOVER_ROOT/data/kaggle/official"
python -m groundcover infer --backbone "$backbone" --head multilayer \
  --model-dir "$model_dir" --checkpoint "$source_run/best.pt" \
  --split real_test --images "$official/real_test" \
  --sample-submission "$official/submission_template.csv" --rle-order C \
  --output "$GROUNDCOVER_ROOT/runs/$backbone-multilayer-infer"
```

推理只写本地掩码和 `submission.csv`，不会自动提交 Kaggle。续训后要推理新结果，把 `--checkpoint` 换成新运行的 `best.pt` 并使用新的输出目录。

## 数据与用途

| 数据 | 原始划分 | 用途 |
| --- | --- | --- |
| SyntheWorld 合成训练集 | train，24,080 对 | 仅训练线性头 |
| SyntheWorld 合成验证集 | validation（文件中为 val），6,020 对 | 计算 Mean Dice、选取最佳 checkpoint |
| Kaggle 真实验证集 | 官方无标注验证图像 | 仅生成掩码、叠加图，不计算 Dice |
| Kaggle 真实测试集 | 官方无标注测试图像 | 仅生成掩码和本地 `submission.csv`，不自动上传 |

SyntheWorld 固定为 [发布版本 809a459](https://huggingface.co/datasets/emiliiia/SyntheWorld-Ground-Cover-4Class/tree/809a459b5cdff5b73586d15b93bd26682a7d71eb)。保留原始划分，不采入其他训练数据。每张 RGB 图与单通道 uint8 PNG 掩码应为 512×512；类别为 `0 Other`、`1 Buildings`、`2 Water`、`3 Trees`、`255 Ignore`。审计会逐对解码原始文件，检查清单、同尺寸、ID/配对、掩码类别、跨划分相同 RGB，并按划分报告像素数量、全像素占比和有效像素占比。训练要求完整审计通过；归档可直接读取，无需双份存储。

[SyntheWorld 数据卡](https://huggingface.co/datasets/emiliiia/SyntheWorld-Ground-Cover-4Class)注明 CC BY-NC 4.0，报告应注明来源和 [原论文](https://openaccess.thecvf.com/content/WACV2024/html/Song_SyntheWorld_A_Large-Scale_Synthetic_Dataset_for_Land_Cover_Mapping_and_WACV_2024_paper.html)。[Kaggle Rules](https://www.kaggle.com/competitions/ground-cover-segmentation-challenge-by-duality-ai-lunate-ai/rules) 允许符合条件的外部数据，具体仍受主办方限制；[本场比赛 Data FAQ](https://www.kaggle.com/competitions/ground-cover-segmentation-challenge-by-duality-ai-lunate-ai/data) 进一步限定外部数据需由 FalconEditor、FalconCloud 或 Vibe Sim 生成。SyntheWorld 不是这些工具所生成的，不符合正式参赛数据要求，因此本项目仅是**课程实验，非正式参赛结果**。Kaggle 官方真实数据页面标明 CC BY-NC-ND 4.0；数据及相关可视化保留在个人 NFS，不进入 Git，不公开转发。[比赛主页](https://www.kaggle.com/competitions/ground-cover-segmentation-challenge-by-duality-ai-lunate-ai/overview) 显示比赛已关闭。

## 本机目录和环境

从仓库根目录运行；数据、权重、日志与输出放在 NFS，不进入 Git。复用现有只读训练环境，不修改其他项目依赖。

```sh
project=/nfs_share/xiongyiran/ground-cover-segmentation
py=/nfs_share/xiongyiran/robosnap-conda/envs/robosnap-lyra/bin/python
```

其他服务器可用 Python 3.10+ 创建项目独立环境，并按 [requirements.txt](requirements.txt) 安装；CUDA 版 PyTorch wheel 应按服务器驱动选择。纯 CPU 检查时为模型命令显式加 `--device cpu --precision fp32`。各命令接受显式路径参数。

## 1. 下载和审计

```sh
sh fetch_synthetic.sh "$project/data/synthetic"
"$py" -m groundcover audit --synthetic "$project/data/synthetic" \
  --output "$project/data/synthetic_audit.json"
```

下载复用现有代理及缓存，断点续传并核验发布方归档 SHA-256。也可直接使用已经解压、保留原始目录层级并带原始 `pairs.csv`、`class_map.json` 的目录。

## 2. 权重检查、训练与验证

权重来自 ModelScope [facebook/dinov3-vitl16-pretrain-sat493m](https://www.modelscope.cn/models/facebook/dinov3-vitl16-pretrain-sat493m)，固定快照 `a993a98ceb649a650b1481954912563615ff4077`。模型文件 1,212,559,808 字节，SHA-256 为 `4e6356d992c1301b5e7c275f465e47296c5c4ad17052e262b29fc21e82ccc698`。该 SHA-256 与 [Meta 上游 Hugging Face 固定版本](https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m/tree/f692fa42da72c6797b67cd73494a168d1120d3ee) 的 Git LFS 指针一致。不会退回 LVD-1689M 或随机初始化。随权重的 `LICENSE.md` 是 2025-08-19 修订版 DINOv3 License；公开研究结果应注明使用 DINOv3，若分发权重或衍生物，应附对应协议并遵守 [Meta 条款](https://ai.meta.com/resources/models-and-libraries/dinov3-license/)。Built with DINOv3.

如需重新下载，在独立环境安装 `modelscope==1.40.3`，然后运行：

```sh
model_dir="$project/models/dinov3-vitl16-pretrain-sat493m"
modelscope download --revision a993a98ceb649a650b1481954912563615ff4077 \
  --local-dir "$model_dir" facebook/dinov3-vitl16-pretrain-sat493m
"$py" -m groundcover verify-model --model-dir "$model_dir" --output "$project/runs/model_verification.json"

GROUNDCOVER_PYTHON="$py" sh run_baseline.sh "$project/runs/baseline"
"$py" -m groundcover evaluate --checkpoint "$project/runs/baseline/best.pt" \
  --output "$project/runs/baseline/validation.json"
```

默认：单 GPU、BF16 backbone、FP32 线性头，AdamW（学习率 0.001、无权重衰减），batch size 8，seed 42，完整跑 1 epoch。Backbone 始终冻结并处于 eval 模式；按 SAT-493M 配置归一化 RGB，去除 CLS 和 4 个 register token，将 32×32 patch tokens 交给一个 1024→4 的线性层，再双线性上采样至图像大小。损失是非忽略像素的普通交叉熵。验证先在全部样本累计 4×4 混淆矩阵，再按类计算 Dice 并取宏平均；`255` 像素不参与计数。全验证集既无真值也无预测的类别记为空，不参加平均。这里报告的是**合成验证 Mean Dice**，不是 Kaggle 排行榜成绩。

每个完整 epoch 写出 `metrics.json`、`last.pt`（线性头、优化器、历史）和 `best.pt`（验证 Mean Dice 最优线性头）。提高 `EPOCHS` 并重复以上训练命令，可从已完成的 epoch 继续；独立实验使用新输出路径。调试可给 train/evaluate 加 `--smoke N`，只跑原始两个 split 首卷各 N 张，用独立运行目录，结果不计作完整基线。尚未完成的 epoch 会从该轮开头重新执行。

## 3. 官方真实数据推理

使用 [Kaggle Data 页](https://www.kaggle.com/competitions/ground-cover-segmentation-challenge-by-duality-ai-lunate-ai/data) 对应的官方压缩包。若已有文件，跳过下载命令。准备步骤只解出两个无标注 RGB 图像划分，并核对格式、尺寸、完整性和数量。官方包未提供样例 CSV；准备步骤按官方 Evaluation 的列定义和测试图像 ID 生成 3,784 行本地模板。

```sh
slug=ground-cover-segmentation-challenge-by-duality-ai-lunate-ai
kaggle competitions download -c "$slug" -p "$project/data/kaggle"
official="$project/data/kaggle/official"
"$py" -m groundcover prepare-kaggle --archive "$project/data/kaggle/$slug.zip" --output "$official"

"$py" -m groundcover infer --split real_val --images "$official/real_val" \
  --checkpoint "$project/runs/baseline/best.pt" --output "$project/runs/real_val"
"$py" -m groundcover infer --split real_test --images "$official/real_test" \
  --sample-submission "$official/submission_template.csv" \
  --checkpoint "$project/runs/baseline/best.pt" --output "$project/runs/real_test"
```

推理保留原图尺寸，写单通道类别 PNG，并默认给前 16 张保存「原图 | 叠加 | 分类着色」。测试 CSV 校验模板的列、ID 和覆盖范围，每张图四行，RLE 起始位置从 1 开始。真实数据无标签，推理只汇总预测，不产生真实 Mean Dice；本地推理命令不会自动上传 Kaggle。

**评分勘误：**[Kaggle Evaluation](https://www.kaggle.com/competitions/ground-cover-segmentation-challenge-by-duality-ai-lunate-ai/overview/evaluation) 写的是列优先，随数据发布的 starter 用的是行优先。用「1 轮＋颜色增强」的同一份掩码做对照：列优先（提交 59403716）得 0.25132 Public / 0.23605 Private，行优先（提交 59417876）得 0.53297 / 0.52039。项目的新评分统一按实测表现和 starter 采用 **C 行优先**；早期 **F 列优先**成绩只保留作历史比较，不能与修正后的分数混用。复现旧 CSV 可传 `--rle-order F`。修正已有预测时不需要重训或重跑推理：

```sh
"$py" -m groundcover reencode --source "$project/runs/real_test" \
  --sample-submission "$official/submission_template.csv" --rle-order C \
  --output "$project/runs/rle-c-rescore/baseline"
```

## TensorBoard

本次运行的曲线由现有终端日志回填，每 100 个 batch 一个点；显示的是从当前 epoch 开始累计的交叉熵，不是单 batch loss。完成后，Scalars 另外显示合成验证的 Mean Dice 和各类 Dice，Images 显示真实验证与测试图的预测对照。

本机 TensorBoard 仅监听 `127.0.0.1:16006`。通过 VS Code Remote SSH 的「端口」面板转发远程端口 `16006`，打开 [http://localhost:16006/](http://localhost:16006/)。需要重启查看服务时，使用 NFS 上独立的 TensorBoard 环境：

```sh
"$project/tensorboard-env/bin/python" -m tensorboard.main \
  --logdir "$project/runs/tensorboard" --host 127.0.0.1 --port 16006
```

后续训练可用已安装 TensorBoard 的训练环境运行 `python -m groundcover train --run <新运行目录> --tensorboard-logdir <TensorBoard 下的新日志目录>`，直接记录 Scalars，不需要回填。

## 对照实验：训练轮数与颜色增强

保留原始 1 epoch、无增强的 Baseline。以下三组从相同随机种子重新训练，构成 1/5 epoch × 无/有颜色增强的 2×2 消融。四组均冻结 SAT-493M，沿用相同的数据划分、线性头、损失和优化器。颜色增强组只对训练 RGB 施加亮度、对比度和饱和度扰动（各自在 `[0.85, 1.15]` 内采样），不改掩码，不作用于验证或推理。

```sh
"$py" -m groundcover train --epochs 5 --run "$project/runs/linear-5ep"
"$py" -m groundcover train --epochs 1 --color-jitter 0.15 --run "$project/runs/linear-1ep-color"
"$py" -m groundcover train --epochs 5 --color-jitter 0.15 --run "$project/runs/linear-5ep-color"
```

各组都先按合成验证 Mean Dice 选取 `best.pt`，再运行第 3 节。同一实验的预测分别写入其运行目录下的 `real_val/`、`real_test/`。评分使用对应实验的 `config.json`，并以训练目录名作为 `--run-id`。**每组都以同一种 RLE 编码下的 Kaggle Public / Private Score 作为消融结果**；合成验证分数仅用于选 checkpoint 和辅助诊断。固定增强开关对比 1 与 5 轮可看训练预算的影响；固定轮数对比增强开关可看颜色增强的影响。单种子不能证明变化具有统计显著性。

## 长训对照：余弦学习率与 CE＋Soft Dice

沿用冻结的 SAT-493M＋线性头及之前的训练颜色增强。训练 10 个 epoch；AdamW 使用峰值 LR 0.0003、权重衰减 0.01，首 1/4 epoch 预热，然后按 step 衰减至峰值的 5%。目标为交叉熵加权重 0.25 的多类 Soft Dice；两项都排除标签 255，Soft Dice 只对本 batch 真值中出现的类别取平均。Baseline 默认设置不变。

```sh
"$py" -m groundcover audit --synthetic "$project/data/synthetic" \
  --output "$project/data/synthetic_reaudit.json"
"$py" -m groundcover train --audit "$project/data/synthetic_reaudit.json" \
  --run "$project/runs/linear-cosine-dice-10ep" --epochs 10 \
  --lr 0.0003 --lr-schedule cosine --weight-decay 0.01 --dice-weight 0.25 \
  --color-jitter 0.15 --save-epoch 1 --save-epoch 10
```

按第 3 节分别对 `epoch-001.pt` 和 `epoch-010.pt` 做真实图推理，用 `linear-cosine-dice-ep001`、`linear-cosine-dice-ep010` 两个 run ID 记录 Kaggle 分数。不用早期 Kaggle 成绩调整长训配置或选择其他轮次。若中断，可使用相同参数加 `--resume`，从上一个完整 epoch 恢复。

## 骨干与特征层对照

新增 `--head multilayer`：拼接 DINOv3 ViT-L/16 第 5、12、18、24 个 block 的归一化 patch 特征，再接 1×1 四分类头。层位置参考 [Meta 的公开分割探针](https://github.com/facebookresearch/dinov3/blob/main/dinov3/eval/segmentation/models/__init__.py)，本项目没有载入其 ADE20K 分割权重。先在相同的 1 轮和颜色增强配置下比较 SAT-493M 的单层与多层头，再固定多层头比较 SAT-493M 与 LVD-1689M。

```sh
for backbone in sat493m lvd1689m; do
  "$py" -m groundcover verify-model --backbone "$backbone" --head multilayer
  "$py" -m groundcover train --backbone "$backbone" --head multilayer \
    --epochs 1 --color-jitter 0.15 --run "$project/runs/$backbone-multilayer-1ep"
done
```

LVD-1689M 来自 [ModelScope 的 Meta 模型仓库](https://www.modelscope.cn/models/facebook/dinov3-vitl16-pretrain-lvd1689m/summary)，按 [Meta 上游版本 ea8dc286](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m/tree/ea8dc2863c51be0a264bab82070e3e8836b02d51) 的 Git LFS 指针校验权重。两种权重都保留，各自使用对应的 RGB 归一化配置；推理或恢复时传入与训练一致的 `--backbone`、`--head`。

在全程使用 C 编码、训练 1 轮且颜色增强相同的对照中，SAT 末层为 0.53297 / 0.52039，课程主方案 SAT 四层为 **0.62829 / 0.64720**（提交 59418220），LVD 四层对照为 0.69232 / 0.68098（提交 59418408）。这里依次为 Public / Private。汇报使用 [SAT 四层预测](runs/sat493m-multilayer-1ep/real_test/submission.csv)；[完整表格](runs/kaggle_submissions/experiment_scores.csv)也保留其他模型、训练轮数和旧编码的记录。这些文件位于本机运行目录，不随源码分发。

## SAT 四层特征：卷积头和翻转 TTA 消融

固定 SAT-493M、四个特征层、数据划分、训练 1 轮、种子 42、颜色增强和 C 编码。两种头都以同样的训练参数独立训练。卷积头只把 patch 网格上的 1×1 分类卷积换为带一格填充的 3×3 分类卷积；TTA 不改 checkpoint，只在输出尺寸处把水平翻转分支的分数翻回，与原分支的 logits 等权平均后取类别。两项分别开关，不用 Kaggle 分数选择 checkpoint。

```sh
# 需要重训时才运行：sh run_experiment.sh train sat493m-multilayer-conv-1ep
# 已提供两个头的权重；直接复现四组预测，不需要重训。
official="$project/data/kaggle/official"
for head in multilayer multilayer-conv; do
  checkpoint="checkpoints/sat493m-$head-1ep/best.pt"
  for tta in none hflip; do
    "$py" -m groundcover infer --backbone sat493m --head "$head" --tta "$tta" \
      --checkpoint "$checkpoint" --split real_test --images "$official/real_test" \
      --sample-submission "$official/submission_template.csv" --rle-order C \
      --output "$project/runs/sat493m-$head-$tta/real_test"
  done
done
```

评分时为四组预测指定不同的 `--run-id`；`--config` 使用对应 checkpoint 目录的 `config.json`。TTA 不产生新训练配置。汇报优先推荐线性头＋TTA（无需重训）；卷积头＋TTA 作为本次最高分的 SAT 组合。

| SAT 四层分类头 | 水平翻转 TTA | Kaggle Public | Kaggle Private | 提交 ID |
| --- | --- | ---: | ---: | ---: |
| 1×1 线性头 | 否 | 0.62829 | 0.64720 | 59418220 |
| 1×1 线性头 | 是 | 0.64529 | 0.65039 | 59438339 |
| 3×3 卷积头 | 否 | 0.63945 | 0.63774 | 59438590 |
| 3×3 卷积头 | 是 | **0.65898** | **0.65096** | 59438712 |

两种头使用 TTA 都提高了 Public 和 Private。3×3 头不加 TTA 时 Private 下降；加 TTA 后，比加 TTA 的 1×1 头仅高 0.00057 Private。以上是固定种子下的课程赛后评分，不代表稳定性或正式名次。

## SAT 重复实验：特征层与训练轮数

固定 SAT-493M、线性分类头、数据划分、颜色增强 0.15、批大小 8、学习率 0.001、关闭 TTA，以及 Kaggle 的 C 编码。末层与四层方案各训练 1 轮，按种子配对：

| 随机种子 | 末层 Private Dice | 四层 Private Dice | 提升（百分点） |
| --- | ---: | ---: | ---: |
| 42 | 0.52039 | 0.64720 | 12.68 |
| 43 | 0.50902 | 0.65514 | 14.61 |
| 44 | 0.50446 | 0.65401 | 14.96 |

三个已完成的配对实验均有提升，平均提升 **14.08 个百分点**。四层拼接也扩大了分类头输入，因此这个对照验证的是整个特征方案，而不是在参数量相同的情况下单独验证特征层数。

长训只使用 seed 42，从原四层模型的 `last.pt` 续训。下面是固定轮次的赛后成绩；集成对等权平均第 1、20、75 轮的分类头参数，不重新训练，不按 Kaggle 分数选组合。

| 实验 | 合成验证 Dice | Kaggle Public | Kaggle Private | 提交 ID |
| --- | ---: | ---: | ---: | ---: |
| 第 1 轮 | 0.87364 | 0.62829 | 0.64720 | 59418220 |
| 第 5 轮 | 0.87787 | 0.59014 | 0.58273 | 59481442 |
| 第 75 轮 | 0.87709 | 0.57071 | 0.55537 | 59531475 |
| 第 1、20、75 轮等权集成 | 0.87829 | 0.59536 | 0.59128 | 59531511 |

在这组对照中，合成验证 Dice 上升不代表真实测试改善；集成只追回了部分差距。这个结果用于分析训练预算，不用真实分数继续选择轮次。完整提交记录仍保存在本机实验账本。

## SAT 四层特征：逐图块自适应融合

保持固定的 5、12、18、24 层特征与冻结的 SAT-493M 骨干。原 1×1 分类头可以写成四个分支的 logits 之和加偏置。门控头用同一图块的拼接特征计算四个分数，经 softmax 后乘以 4，按对应权重叠加四个分支。门控从零初始化，初始权重全为 1，因此初始函数与固定四层线性头一致（浮点舍入除外）。

等参数量的加法对照也用一个零初始化的 1×1 分支，但直接把 `tanh` 激活后的四类残差加到原始 logits，不重加权四个深度分支。两种新头各有 **32,776** 个可训练参数，原四层线性头有 **16,388** 个。门控和加法对照用相同的分类头初始化、同一数据划分、seed 42、训练 1 轮、批大小 8、学习率 0.001、颜色增强 0.15；推理关闭 TTA，用 C 顺序 RLE，都在同一批 946 张官方真实测试图上评分。该对照检验逐图块重加权是否优于加入等量参数的非门控改动。

在 12 张无标注的官方真实验证图上，按图像 ID 排序后等间隔抽样，观察到四层的平均门控概率为 **25.3%、12.8%、46.2%、15.6%**。各层在单张图内的空间标准差平均为 0.138–0.189，说明模型确实会随图块改变权重，而不只是学了一组全局常数；这项观察不是准确率评价。

| SAT 四层分类头 | 可训练参数 | 合成验证 Dice | Kaggle Public | Kaggle Private | 提交 ID |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原固定拼接 + 线性头 | 16,388 | 0.87364 | **0.62829** | **0.64720** | 59418220 |
| 等参数量加法对照 | 32,776 | 0.87805 | 0.60601 | 0.63234 | 59532253 |
| 逐图块门控 | 32,776 | **0.88149** | 0.61279 | 0.62265 | 59532282 |

门控头的合成验证 Dice 最高，但真实测试 Private 分别比原线性头和加法对照低 **2.46** 和 **0.97 个百分点**。本次没有证据表明逐图块门控改善了真实测试泛化，因此保留固定拼接线性头作为汇报主方案。这是固定 seed 42 的课程赛后对照，不能推断所有门控设计都无效。

从仓库根目录运行（环境和数据按前文准备）：

```sh
for variant in gated additive; do
  preset="sat493m-multilayer-$variant-1ep"
  sh run_experiment.sh train "$preset"
  sh run_experiment.sh infer-test "$preset"
done
```

也可以直接用随仓库发布的 [门控头](checkpoints/sat493m-multilayer-gated-1ep/) 或 [加法对照头](checkpoints/sat493m-multilayer-additive-1ep/) 推理。各目录包含训练配置、每轮 loss 和合成验证指标。以下以门控方案为例：

```sh
preset=sat493m-multilayer-gated-1ep
source_run="checkpoints/$preset"
output="$GROUNDCOVER_ROOT/runs/$preset-replica"
mkdir -p "$(dirname "$output")"
mkdir "$output" &&
  cp "$source_run/best.pt" "$source_run/config.json" "$source_run/metrics.json" "$output/" &&
  sh run_experiment.sh infer-test "$preset" "$output"
```

继续训练可用已发布的 `best.pt` 和 `--init-head` 开新的实验；严格续训的优化器状态保留在原运行的 `last.pt`，同环境下按前文复制后用 `--resume`。两种情况都要传与检查点相符的 `--head multilayer-gated` 或 `--head multilayer-additive`。两种新头共用前文的 SAT-493M 官方骨干。

## Kaggle 赛后课程评分

在仓库根目录运行。脚本优先连接 Kaggle 官方 [MCP Server](https://www.kaggle.com/docs/mcp)；本服务器若无法完成 MCP 握手，则使用与官方 CLI 相同的 Kaggle SDK。首次授权时，在 [Kaggle 账号设置](https://www.kaggle.com/settings/api) 生成令牌，按官方说明保存到个人 `~/.kaggle/access_token` 并将权限设为 `600`。令牌不写入项目。

如果不使用现成环境，可用 Python 3.11+ 创建单独的评分环境，安装 `kaggle==2.2.5` 与 `requests`，再把下方的 `kaggle_py` 指向该环境的 Python。训练和推理不需要 Kaggle 凭据。

```sh
project=/nfs_share/xiongyiran/ground-cover-segmentation
kaggle_py="$project/kaggle-env/bin/python"
"$kaggle_py" -m groundcover.kaggle_submission check
"$kaggle_py" -m groundcover.kaggle_submission submit --wait-seconds 120
```

`check` 只做本地校验（946 张图、每张四类、RLE 覆盖全部像素）。提交记录自动读取随附推理元数据里的 RLE 顺序；历史文件默认按 F 记录，没有推理元数据的新 CSV 可显式指定 `--rle-order C`。`submit` 先按预测文件 SHA-256 查本地记录和账号提交历史；同一文件只查分，没有匹配才上传。等待超时可用同样的文件参数运行 `status` 继续查分，不会上传；如果提交请求结果不明，脚本只查历史，不会自动重发。用 `tools` 查看 MCP 的竞赛工具，或用 `--transport sdk` 直接使用官方 SDK。

后续课程实验沿用同一个接口，指定本次预测文件和对应模型配置：

```sh
"$kaggle_py" -m groundcover.kaggle_submission submit \
  --csv /path/to/submission.csv --config /path/to/config.json \
  --run-id experiment-02 --training-source syntheworld --wait-seconds 120
```

汇报直接打开 [experiment_scores.csv](runs/kaggle_submissions/experiment_scores.csv)：一行对应一次实验的预测结果，分别列出合成验证 Mean Dice、各类别 Dice、Kaggle Public/Private Score、提交 ID、时间和状态。提交尚未评分时，分数留空；用原参数运行 `status` 后会更新，也可用 `export` 离线重建汇总表。

- 每次独立实验使用新的训练和推理输出目录，并指定不同的 `--run-id`（省略时用训练目录名）。查同一次实验时复用原来的 `--run-id` 和文件参数。同一实验的新预测会增加一行；不同实验若产生相同预测，各自保留一行，但共享同一 Kaggle 提交 ID，不重复上传。
- `runs/kaggle_submissions/experiments/` 保存每次实验的完整配置。汇总表从测试输出的 `inference.json` 识别 checkpoint epoch，再从相应训练目录的 `metrics.json` 提取该轮合成验证分数。无法匹配时该列留空，不用 Kaggle 分数补填。
- `runs/kaggle_submissions/<SHA-256>.json` 按预测文件保存 Kaggle 提交状态和分数。

原 Baseline（DINOv3 ViT-L/16 SAT-493M + Linear Head）的提交 **59394120** 是旧的 F 编码历史分数，**Public 0.25026，Private 0.23469**；修正后在汇总表中查看 C 编码行。所有 Kaggle 分数都是赛后课程结果，不是正式名次。SyntheWorld 合成验证集 Mean Dice **0.8527916** 单独记录。
