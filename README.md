# PILAR

**Potential-Informed Local Atomic Representations for Constant-Potential Machine-Learning Force Fields**

> **For testing only · 仅供测试**

PILAR couples two neural networks through potential-informed local atomic representations to predict the grand potential and atomic forces at electrochemical interfaces.

本仓库提供基于 [AlphaNet](https://github.com/zmyybc/AlphaNet) 的 PILAR 研究代码、训练数据、模型权重和计算示例。可以直接用已有权重测试 Cu(111) 上的 CO₂ 体系，也可以从保存的结果重绘反应路径和自由能曲线。

[训练数据](01_training/data/custom/raw/) · [模型权重](weights/) · [ASE 接口](02_ase_application/model/calculator.py) · [作图数据](02_ase_application/results/plot_data/) · [图形预览](02_ase_application/results/preview/)

## 下载

训练数据和模型权重通过 Git LFS 存储。安装 Git LFS 后，执行以下命令。

```bash
git lfs install
git clone https://github.com/renzy213/PILAR.git
cd PILAR
git lfs pull
git lfs fsck
```

后续命令均在仓库根目录执行。只想查看结果时，可以直接打开上方的作图数据或图形预览。

## 配置环境

以下示例适用于 Linux 或 WSL，使用 Python 3.8、PyTorch 2.1.2 和 CUDA 12.1。依赖版本见 [requirements.txt](environment/requirements.txt)。

```bash
conda create -n pilar python=3.8 pip -y
conda activate pilar
python -m pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install torch-scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.1.0+cu121.html
python -m pip install -r environment/requirements.txt
```

仅使用 CPU 时，将上面两个安装地址中的 `cu121` 均替换为 `cpu`。

## 单点计算

用随附的 Cu(111) 初态结构和 epoch 381 权重，在 −1.0 V 下进行一次 ASE 单点计算。

```bash
python 02_ase_application/single_point.py --potential -1.0
```

结果写入 `runs/single_point.json`，包括巨势 Ω（eV）、原子力（eV/Å）和超额电子数 ΔN。可用 `--structure` 指定结构文件，用 `--output` 指定输出路径。

在 ASE 中调用时，通过 `atoms.info["che_pot"]` 设置电极电势（V）。`atoms.get_potential_energy()` 返回巨势 Ω，`atoms.get_forces()` 返回原子力。

## 反应路径与自由能

| 数据 | 内容 |
|---|---|
| [NEB](02_ase_application/results/plot_data/neb.csv) | −0.5、−1.0、−1.5、−2.0 V 下 PILAR 与 DFT 的路径能量 |
| [PMF](02_ase_application/results/plot_data/pmf.csv) | 四个电势的 PILAR 自由能曲线及 −1.0、−1.5 V 的 DFT 对照 |
| [电子数](02_ase_application/results/plot_data/electron_number.csv) | 不同采样轨迹上的超额电子数 |
| [局域特征](02_ase_application/results/local_features/) | 原子局域特征与 DFT 局域静电势的对比数据 |

以下命令直接读取保存的结果，在 `runs/plots/` 生成图像。

```bash
python 02_ase_application/plot_results.py
```

## 伞形采样

[初始结构](02_ase_application/umbrella_inputs/)覆盖四个电势，每个电势包含九个窗口。脚本按电势和窗口编号选择结构，从文件名读取 Cu–C 距离约束中心。

该入口供单窗口测试使用。采样参数由运行者指定，仓库未提供生成各条 PMF 的完整逐窗口配置。重绘已保存的自由能曲线请使用上方的绘图命令。

在 Bash 中执行以下命令，按提示输入参数。`--dry-run` 只检查输入并显示设置。

```bash
python 02_ase_application/run_umbrella.py --help
read -rp 'Potential (V), window index, force constant (eV/Å²): ' U IW KAPPA
read -rp 'Equilibration steps, production steps: ' EQ PROD
read -rp 'Temperature (K), time step (fs), friction (1/fs): ' TEMP DT GAMMA
read -rp 'COLVAR stride, trajectory stride (steps): ' PRINT TRAJ
args=(--potential "$U" --iw "$IW" --kappa "$KAPPA"
      --equil-steps "$EQ" --prod-steps "$PROD"
      --temperature "$TEMP" --timestep-fs "$DT" --friction "$GAMMA"
      --print-stride "$PRINT" --traj-stride "$TRAJ")
python 02_ase_application/run_umbrella.py "${args[@]}" --dry-run
```

确认设置后，在同一个 Bash 会话中安装 PLUMED 并启动采样。输出写入 `runs/umbrella/`，其中 `settings.json` 记录本次运行的设置。

```bash
conda install -c conda-forge plumed=2.9 py-plumed=2.9
export PLUMED_KERNEL="$CONDA_PREFIX/lib/libplumedKernel.so"
python 02_ase_application/run_umbrella.py "${args[@]}"
```

## 模型训练

两种训练方式均读取 [Extended XYZ 数据](01_training/data/custom/raw/)。以下为单 GPU 示例，按需选择其中一条命令。

```bash
# 使用 epoch 71 权重初始化第二个网络
python 01_training/with_pretrained/train.py --devices 1 --strategy auto

# 从随机初始化开始训练
python 01_training/from_scratch/train.py --devices 1 --strategy auto
```

训练输出分别保存在 `runs/with_pretrained/` 和 `runs/from_scratch/`。可添加 `--fast-dev-run` 测试一个训练批次和一个验证批次。

## 文件与许可

[权重目录](weights/)中的 epoch 71 用于训练初始化，epoch 381 用于 ASE 计算，`feature_analysis/` 中的 epoch 100 用于局域特征分析。

[文件校验值](SHA256SUMS.txt) · [AlphaNet 上游许可证](licenses/AlphaNet-LICENSE.txt)
