# PILAR 运行检查

以下结果可用于检查本地安装和示例程序。测试环境为 Python 3.8.20、PyTorch 2.1.2、ASE 3.23.0 和 PLUMED 2.9.0。安装与运行命令见 [README](README.md)。

## 单点计算参考值

使用[示例初态结构](02_ase_application/results/neb_wsl/-1/CONTCAR_IS)和 epoch 381 权重，在 −1.0 V 下进行 CPU 单精度计算。

```bash
python 02_ase_application/single_point.py --potential -1.0
```

可将 `runs/single_point.json` 中的结果与下表对照。

| 输出字段 | 物理量 | 参考值 |
|---|---|---:|
| `grand_energy_eV` | 巨势 Ω（eV） | −262.037933 |
| `energy_head_eV` | 亥姆霍兹能 A（eV） | −267.026642 |
| `deltaN` | 超额电子数 ΔN | 1.385751 |

## 其他功能检查

| 功能 | 测试范围与结果 |
|---|---|
| 训练 | 预训练初始化与随机初始化两个入口均通过 `--fast-dev-run` 完成了一个训练批次和一个验证批次，每批一条记录。 |
| 伞形采样 | 36 个初始结构均通过 `--dry-run` 检查。显式传参运行单个窗口的短程测试，生成了 `settings.json`、日志、`COLVAR`、轨迹和最终结构。 |
| 数据导出 | 重新导出的 NEB、PMF 和电子数 CSV 文件均与[仓库中的表格](02_ase_application/results/plot_data/)逐字节一致。 |
| 绘图 | 生成了 NEB、PMF、电子数、局域特征和数据分布图。 |

这些短程测试用于检查软件功能，模型精度和自由能收敛性需单独评估。
