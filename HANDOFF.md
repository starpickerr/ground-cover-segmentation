# 新服务器交接：复现四组最终实验

**四组均已完成 25/25 轮并取得赛后成绩。** 获取代码和结果、在新机器复现预测、从头复现实验是三个独立操作。除非决定做新实验，否则不需要启动训练，也不要重新提交相同预测。第 15 轮的中间交接包不是最终交付。

## 获取权重与逐轮日志

有私有仓库读取权限的队友可直接克隆；查看结果或使用模型不需要 Kaggle 账号或 Token。从仓库根执行校验，返回码为 0 且无报错才继续。

```sh
git clone https://github.com/starpickerr/ground-cover-segmentation.git
cd ground-cover-segmentation
(cd release-data && sha256sum --quiet -c SHA256SUMS)
```

| 实验（链接即权重和日志目录） | 最佳轮次 | 合成验证 Mean Dice | Kaggle Public / Private | 提交 ID |
|---|---:|---:|---:|---:|
| [A](release-data/scratch/boundary-study-v1/unet-baseline/) | 24 | 0.96818 | 0.46660 / 0.45363 | 59558110 |
| [A+M](release-data/scratch/main-ablation-v1/unet-multiscale/) | 25 | 0.96854 | 0.47508 / 0.42614 | 59592211 |
| [A+G](release-data/scratch/main-ablation-v1/unet-geometry/) | 25 | 0.96777 | 0.42533 / 0.40588 | 59623153 |
| [A+M+G](release-data/scratch/main-ablation-v1/unet-multiscale-geometry/) | 25 | 0.96824 | 0.46926 / 0.46384 | 59595725 |

- **预测用 `best.pt`**：按干净合成验证 Mean Dice 选择，内含完整网络权重，无需其他骨干或单独的分类头。
- **续训用 `last.pt`**：第 25 轮整网参数、AdamW 优化器状态、历史最佳模型和逐轮历史。对 A 来说它不是第 24 轮的评分模型。
- **过程快照**：`epoch-005.pt`、`epoch-015.pt`、`epoch-025.pt` 是固定轮次的模型，可用于复查训练过程中预测如何变化，不是额外的提交成绩。
- **汇报用日志**：各组的 `config.json`、`metrics.json`（25 轮训练与验证，含 loss/accuracy/Dice）、`illumination_stress.json` 和批次训练日志；`origin_audit.json` 用于跨机核验训练数据身份。[成绩账本](release-data/experiment_scores.csv)含精确分数、提交时间/ID 和预测哈希；[消融汇总](release-data/ablation_summary.csv)为合成验证指标，不是正式比赛排名。

## 运行环境与数据

选个人大容量目录，不要使用他人环境。原环境 Python 3.10、PyTorch 2.7.1+cu128；下面示例假定本机安装了 Python 3.10 并有兼容驱动。已有对应环境可直接指定解释器，不必重装。

```sh
export GROUNDCOVER_ROOT=/你的个人大容量目录/ground-cover-segmentation-data
mkdir -p "$GROUNDCOVER_ROOT"
python3.10 -m venv "$GROUNDCOVER_ROOT/venv"
export GROUNDCOVER_PYTHON="$GROUNDCOVER_ROOT/venv/bin/python"
"$GROUNDCOVER_PYTHON" -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
"$GROUNDCOVER_PYTHON" -m pip install -r requirements.txt
"$GROUNDCOVER_PYTHON" -m unittest discover -s tests -v
```

- **只复现预测**：需要 [Kaggle 官方真实图像](https://www.kaggle.com/competitions/ground-cover-segmentation-challenge-by-duality-ai-lunate-ai/data)和测试模板，不需要合成训练集。已有准备好的 `data/kaggle/official` 可复用；没有时，从官方取得原压缩包，用下例解包，并按官方 starter 生成模板（只在目标目录不存在时执行）。
- **训练或验证合成指标**：需要[课程指定发布版](https://huggingface.co/datasets/emiliiia/SyntheWorld-Ground-Cover-4Class/tree/809a459b5cdff5b73586d15b93bd26682a7d71eb)的 24,080/6,020 个训练/验证配对。未下载时执行下例；已有整套数据就复用。在新机器或新根目录运行 audit 生成本地审计，不要把训练时的审计文件直接冒充本机审计。

```sh
# 根据用途执行相应命令；先替换压缩包路径。
"$GROUNDCOVER_PYTHON" -m groundcover prepare-kaggle \
  --archive /path/to/official.zip --output "$GROUNDCOVER_ROOT/data/kaggle/official"
sh fetch_synthetic.sh "$GROUNDCOVER_ROOT/data/synthetic"
"$GROUNDCOVER_PYTHON" -m groundcover audit
```

## 用已有权重推理

从仓库根继续运行。示例用 A+G；换组只需更换 `parent` 指向上表的其他目录。整套测试共 946 张，单次推理、不做翻转增强，按 starter 的 C 顺序编码。每次启动都创建独立的输出父目录，不会覆盖历史预测。

```sh
nvidia-smi
export CUDA_VISIBLE_DEVICES="替换为一张空闲且支持bf16的GPU的UUID"
parent="$PWD/release-data/scratch/main-ablation-v1/unet-geometry"
official="$GROUNDCOVER_ROOT/data/kaggle/official"
out=$(mktemp -d "$GROUNDCOVER_ROOT/inference-ag.XXXXXX")
"$GROUNDCOVER_PYTHON" -m groundcover infer --split real_test \
  --images "$official/real_test" --sample-submission "$official/submission_template.csv" \
  --checkpoint "$parent/best.pt" --output "$out/real_test" --rle-order C --tta none
"$GROUNDCOVER_PYTHON" -m groundcover.kaggle_submission check \
  --csv "$out/real_test/submission.csv" --config "$parent/config.json" \
  --official "$official" --ledger "$out/check" --rle-order C
```

`$out/real_test/submission.csv` 是唯一的预测提交文件（3,784 行数据）；同目录还有原分辨率掩码及推理摘要。`check` 仅本地校验，不联系 Kaggle 上传。真实验证图仅可视化；将 split/images/output 分别换成 real_val 对应值，并去掉 `--sample-submission`，即可生成无标签预测。

## 从零复现、中断恢复与独立追加训练

**从零复现四组**：不要先将交付权重复制到拟复现的输出目录。完成上面数据准备后，依次执行 [README 的三条训练命令](README.md#从零复现与已有权重)；第一条 `train unet-baseline` 复现 A，仅运行 `--main-ablation` 不会训练 A。每组使用相同划分、种子 42 和单卡预算；不同硬件和环境不承诺逐位相同结果。

**部署工作副本**：只看结果或直接推理不需要复制。要用项目默认运行布局，下面只向全新、空的 `runs/scratch` 写入；已存在时 `mkdir` 会失败，不会覆盖任何已有实验。若已在共享 NFS 上有这些完整运行，不要再复制。

```sh
(
  set -eu
  mkdir -p "$GROUNDCOVER_ROOT/runs"
  mkdir "$GROUNDCOVER_ROOT/runs/scratch"
  cp -a release-data/scratch/. "$GROUNDCOVER_ROOT/runs/scratch/"
)
```

**同一配置训练中断**：对自己的未完成 run，重复 `sh run_experiment.sh train <preset> <该run的目录>`，脚本从 `last.pt` 的下一完整轮恢复；需原始配置、训练数据及兼容的审计和 PyTorch 版本。最终交付的四组已经跑满 25 轮，不能用这种方式硬改目标轮数后 resume。

**显式追加训练（可选，不自动运行）**：若决定做更长预算的新实验，使用独立的 `extend` 入口。下面以 A+G 为例，将仓库交付目录作为只读来源，无需先部署副本；从第 25 轮的当前模型及 AdamW 状态继续，30 是累计目标，运行第 26–30 轮。请为新实验命名并另存，不覆盖交付目录。数据必须为同一课程发布版，先按上面步骤在本机生成审计。

```sh
parent="$PWD/release-data/scratch/main-ablation-v1/unet-geometry"
new_run="$GROUNDCOVER_ROOT/runs/scratch/extended-budget/unet-geometry-30ep"
"$GROUNDCOVER_PYTHON" -m groundcover extend \
  --from-run "$parent" --run "$new_run" --epochs 30 --workers 6
```

追加阶段沿用父模型、随机种子、增强和损失，将父实验最后实际使用的学习率（四组均为 `1.5e-5`）保持为常量，不重启原余弦预热。继承父历史及最佳权重，继续按干净合成验证选模。若这个**新目录**中的追加实验中断，在同一命令末尾添加 `--resume`，而不是写入父目录。在公共服务器长跑时可在个人 `tmux` 中运行；不要启动其他候选或自动提交任务。
