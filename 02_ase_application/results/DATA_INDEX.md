# 结果数据索引

## 自由能结果（对应初稿 Figure 4）

`pmf/ML/U-0.5`、`U-1`、`U-1.5`、`U-2` 分别保存服务器 umbrella/re-* 的 `pmf_prode.data`。
`pmf/DFT/U-1` 来自 DFT/-1；`pmf/DFT/U-1.5` 来自 DFT/re-1.5。
精确源路径标签见 `pmf/sources.json`。

原文件列为：反应坐标 Å、PMF eV、原文件报告的误差 eV、概率及其误差。
`#Window` 之后是窗口信息，不属于 PMF 曲线。保留原始 inf/nan 与原始自由能零点。
不根据文件名重新解释误差统计量；具体历史统计过程以作者原分析为准。

`plot_data/pmf.csv` 为同一结果的长表格式，保留原始数值和来源，绘图时跳过非有限 PMF 点。
仅包含最终自由能，没有历史采样轨迹、中间 COLVAR 或 WHAM 输入。

## NEB 与结构（对应初稿 Figure 3c–f）

`neb_plot_sources/` 来自 E:/应用/ET_NEB_2，含最终路径、端点 CIF、read.ipynb 及已有 CSV。
`plot_data/neb.csv` 的 ML 能量直接读取这些 XYZ 的存储能量；−2 V 使用 `neb_final_new.xyz`，其余使用 `neb_final.xyz`。
DFT 曲线从同目录 read.ipynb 的 `E_DFT` 数组原样提取，标明来源。
CSV 同时包含绝对 Ω 和相对各自第一幅图像的 Ω。DFT 与 ML 的 image_index 是各自路径序号，不代表完全相同的几何构型。

`neb_wsl/` 额外保存 WSL 中四电势的输入端点、优化端点、原始 NEB 结果及分析 notebook。
两个来源保留各自版本，未将它们拼接为一条新路径。特别是 −1 V 的额外图像路径及不同版本均以原文件名区分。
本包找到的是 DFT 作图能量数组；没有将 ML 结构冒充为 DFT 优化结构，也未宣称包含全部 DFT-NEB 原始计算目录。

## 数据分布（对应初稿 Figure 3a–b）

`plot_projects/chepot_fmax.csv` 和 `chepot_fmax_CO2.csv` 是 E 盘原作图数据；无表头，列为记录序号、电势、fmax。
原计算方法见同目录 fmax.ipynb。完整训练 XYZ 位于 `01_training/data/custom/raw/`。
`plot_projects/*.opju` 和 `plot_projects/pmf/*.opju` 保留原 Origin 工程。可通过 Origin 打开；不是运行模型的依赖。

## 局域标量与可视化（对应补充材料相关图）

`local_features/` 包含原 CSV、分析 notebook、小型结构及着色结构；`1.xyz`、`2.xyz`、`single.xyz` 保留原命名。
`locpot_compare_norm_elem.csv` 的字段明确区分 DFT 局域势、模型标量以及逐元素归一化值。
该历史 notebook 明确载入 epoch 100 权重，归档于 `weights/feature_analysis/`；不是主应用的 epoch 381 权重。
为了避免混淆，本包绘图直接使用已保存 CSV，不用 epoch 381 覆盖这组结果。

## 电子数（对应 Figure S3）

`electron_number/fcp_nelect.dat`：DFT 总电子数，原绘图减去 728 得到 ΔN。
`ne3.dat`：ML 轨迹上的 ML ΔN；`ne2.dat`：DFT 轨迹上的 ML ΔN。
`ne.dat` 为原目录中的另一份结果，作为原始附件保留，不自动替换原图使用的数据。
`plot_data/electron_number.csv` 保留原第一列，并按原 notebook 用顺序帧编号绘图。

所有导出的作图表由 `export_plot_data.py` 生成；`plot_results.py` 直接读取表格重绘。
