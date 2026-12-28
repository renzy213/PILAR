# PILAR 文件说明

安装和运行命令见 [README](README.md)。各示例的参考输出见[运行检查](VALIDATION.md)。

## 代码与权重

| 任务 | 入口 | 数据或权重 |
|---|---|---|
| 训练 | [预训练初始化](01_training/with_pretrained/train.py) 或 [随机初始化](01_training/from_scratch/train.py) | 两个入口读取相同的 [Extended XYZ 数据](01_training/data/custom/raw/)。预训练入口用 epoch 71 权重初始化第二个网络。 |
| 单点计算 | [ASE Calculator](02_ase_application/model/calculator.py) 和 [单点示例](02_ase_application/single_point.py) | 默认使用 epoch 381 权重，输入结构和电极电势，输出巨势、原子力和超额电子数。 |
| 伞形采样 | [ASE 与 PLUMED](02_ase_application/run_umbrella.py) | 使用 epoch 381 权重。按电势和窗口编号选取[初始结构](02_ase_application/umbrella_inputs/)，运行时显式指定采样参数。 |
| 局域特征分析 | [分析笔记本](02_ase_application/results/local_features/locpot.ipynb) | 使用 [epoch 100 权重](weights/feature_analysis/)比较局域特征与 DFT 局域静电势。 |

训练和 ASE 推理分别使用 [01_training/common](01_training/common/) 和 [02_ase_application/model](02_ase_application/model/) 中的模型实现。请按任务使用对应的入口和权重。

## 结果与绘图

[作图数据](02_ase_application/results/plot_data/)包含 NEB 路径能量、平均力势（PMF）和超额电子数。NEB 表中的相对能量以各自路径的首个构型为零点。PMF 表保留各电势下的最终自由能曲线及误差列。

[绘图脚本](02_ase_application/plot_results.py)直接读取保存的结果。如需从源文件重新生成表格，可运行 [export_plot_data.py](02_ase_application/export_plot_data.py)。

## 来源与校验

PILAR 基于 [AlphaNet](https://github.com/zmyybc/AlphaNet) 开发，随附 [AlphaNet 上游许可证](licenses/AlphaNet-LICENSE.txt)。下载 Git LFS 文件后，可使用 [SHA256SUMS.txt](SHA256SUMS.txt) 核对文件完整性。
