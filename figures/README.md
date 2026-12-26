# IMVFC-SPL 论文绘图

本目录可以单独运行。输入是论文使用的逐折成绩、计时记录和图形坐标。程序会重新计算统计量，绘制矢量 PDF，并把这些新画的图渲染为 PNG。无需打开论文、下载训练集或运行聚类模型。

## 运行

在本目录打开终端。若放在算法仓库的 `figures/` 下，先进入该目录，避免运行仓库根部的同名训练示例。实测环境为 Python 3.13.9，依赖版本见 `requirements.txt`。

```bash
python -m pip install -r requirements.txt
python reproduce.py --out output
```

安装好依赖以后，绘图全程可以离线运行。指定的输出目录可用相对路径或绝对路径，重复运行会更新同名输出。输入记录在 `data/` 下保持不变。

| 论文图号 | 会议稿页码 | Neurocomputing 稿页码 | 输出文件名，另有同名 PNG | 编辑入口 |
|---|---:|---:|---|---|
| 图 1　拟合、缺失行更新与隶属度传递 | 3 | 3 | `IMVFC_SPL_framework_architecture.pdf` | `framework.py` |
| 图 2　四项指标的平均名次 | 5 | 6 | `CD_fixed_52.pdf` | `charts.py` 的 `rank_panel` 和 `plot_ranks` |
| 图 3　系数敏感性 | 6 | 13 | `parameter_joint_acc_lines.pdf` | `charts.py` 的 `plot_grid` |
| 图 4　MNIST-4 单次 CPU 墙钟时间 | 6 | 14 | `runtime_mnist4.pdf` | `charts.py` 的 `plot_timing` |

两稿共用同一套图。图 2 的原文件横排四幅，论文用 LaTeX 将左右两半分成上下两行。`CD_print_2x2.pdf` 是按相同坐标重画的双行预览，行距为 3 pt。它与图 2 使用同一组数据。

```bash
python reproduce.py --out portable --font bundled --dpi 300
python reproduce.py --out notation --journal-symbol
```

默认先找本机已有的 Times New Roman 四种字形。找不到时使用 Matplotlib 自带的 STIXGeneral，也可以用 `--font bundled` 直接指定。`--font times` 要求本机已有完整的原稿字体。脚本不下载或分发字体。字体变化会影响字形和字宽，统计值不变。`--dpi` 只影响 PNG，默认为 360。

## 图 1 如何修改

`framework.py` 用 ReportLab 画矩阵、行向量、箭头、节点、椭圆和文字。画布宽 252 pt、高 197 pt。坐标从左上角开始，向右、向下为正。`views` 里四行小格和 `cluster_labels` 里三组标记都是符号示意，不表示某个数据集的样本量、实际聚类数或嵌入坐标。

- `state` 和 `fit_and_recover` 画图 1(a)。红线从同一自步权重 $s$ 分到两处。缺失行以 $w=s$ 参与拟合，再用 $f^{new}=(1-s)f^{old}+s\hat f$ 更新。观测行权重为 1，特征保持不动。两稿的权重和拟合见式 (2)、(4)，写回见会议稿式 (7) 和期刊稿式 (9)。
- `readout_panel` 和 `transfer_operator` 画图 1(b)。先汇总已观测视图的有向提议，令 $W_{ij}=\min(L_{ij},L_{ji})$。拟合完成后经接收者汇聚并返回一次，得到 $U^+=KU$。蓝线不进入拟合循环。对应会议稿式 (9)–(10) 和期刊稿式 (14)–(15)。
- 图中接收者的汇聚量原标为 $h_j$，期刊正文记为 $\boldsymbol p_j=\sum_iW_{ij}\boldsymbol u_i/b_j$，仅对 $b_j>0$ 定义。`--journal-symbol` 会另外输出 `framework_pj.pdf` 和 PNG，将圆心符号换为期刊记法，保留原图。要改变节点位置或箭头折点，可以直接改函数内的坐标元组。

## 图 2 如何从五个掩码算到平均名次

`derive.py` 的 `ranking` 读取两份 CSV。`rank_coverage.csv` 每行对应一个数据集与缺失率，七个方法列中的 1 表示有一组完整的五掩码结果，0 表示没有完整组。16 个数据集的 64 个条件中有 57 个集齐七种方法。要求同一个数据集的四个缺失率都齐，得到 13 个数据集、52 个条件。BDGP、Caltech101 和 Image segmentation 未进入该图。

`rank_folds.csv` 的 1,820 行来自 13 个数据集 × 4 档 × 7 个方法 × 5 个掩码。`dataset, rate, mask, init` 标识数据集、不完整对象比例、掩码编号和初始化种子。`method, device, source` 记录方法、设备和记录来源。`SIMVC_SA` 在图中显示为 SIMVC-SA。`uniform_R1` 对应 IMVFC-SPL，按最终条件目标选择可行初值并做一次互惠传递。`CUDA+CPU` 表示每折在 CUDA 上拟合、在 CPU 上传递，五折流程相同。

1. 对每个方法、数据集及缺失率，核对掩码 0–4 各出现一次且设备流程一致。`acc, nmi, ari, purity` 为原始分数，乘 100 后计算五折均值与样本标准差，写入 `rank_cells.csv`。ARI 可为负。
2. 各指标分开排名。百分制均值保留十位小数判断并列，从高到低给名次，并列者分配平均名次。`ranks.csv` 有 4 × 52 行。对每个方法平均 52 个名次，得到 `mean_ranks.csv`。例如 ACC 中 IMVFC-SPL 为 2.14423，ANIMC 为 3.11538。
3. 子图 (a)–(d) 依次为 ACC、NMI、ARI、Purity。用 SciPy 的学生化极差分位数计算 $CD=q_{0.95}(7,\infty)\sqrt{7\cdot8/(12\cdot52)}=1.249083$。`rank_groups.csv` 列出各条横线覆盖的最大连续组，组内名次跨度小于 CD。同一数据集四档共享对象，因此作描述性比较，不能把 52 个条件当作 52 个独立样本。

## 图 3 如何从联合搜索得到折线

`grid_folds.csv` 来自 4 个开发示例 × 3 档 × 392 组系数 × 5 个掩码，共 23,520 次拟合。得分取互惠传递之前。NGs、BDGP、BBC 和 3source 沿用消融实验展示的四个例子。每个数据集与缺失率组合只用一种设备。BBC 和 3source 的 70% 使用 CPU，其余十个条件使用 CUDA。不同设备的算术差异可能改变初始分组。

`study` 标明记录批次。`missing_rate, mask_seed, init_seed` 分别对应图 2 的 `rate, mask, init`。`n_views, n_samples` 是视图数和对象数。`initialization_branch` 是实际的共享或分视图初值。`gamma` 固定为 1。三个待扫系数和全部取值见 `grid_plan.json`。

- `sensitivity` 按 `lambda_c, lambda_r, lambda_g` 的顺序形成 $7\times7\times8$ 个点。三个轴都有 $10^{-3}$ 至 $10^3$ 的整数次幂，几何项另含 0。输出 `grid_cells.csv` 的每行是一个五掩码单元。`total_correct` 为五折正确数之和，`*_mean_pct` 为百分制均值，`*_sample_sd_pp` 为以百分点计的样本标准差。
- `joint_peak` 在同一条件内选总正确数最高的三元组。各折对象数相同，这与按平均 ACC 选择等价。并列时优先取距 $(0.1,1,1)$ 的绝对对数距离之和最小者，仍并列则按三元组字典序。仅在计算距离时把 0 代作 $10^{-4}$。`best.csv` 记录 12 个峰值。
- `lines.csv` 每行是一个绘图点。`varied_coefficient` 和 `coefficient_value` 指明改变哪个系数及其取值，其余两个保持在该条件的峰值设定。`selected=1` 画实心符号，`joint_maximum_attained=True` 包含其他并列最优点。三行分别改变隶属度一致性、特征重构和几何对齐，三列为 30%、50%、70%。每个子图四条曲线，共 36 条曲线、264 个点。横轴按网格位置等距绘制，0 单独占一格。
- 例如在 `lines.csv` 筛选 `BBC, 0.7, lambda_g`。固定另外两个系数为 10 和 10，几何系数为 0 时 ACC 为 71.71%，取任一正网格值时为 65.96%。选峰与展示使用同一批掩码和评价标签。这些曲线仅说明开发阶段的敏感性，不能替代图 2 的固定系数结果。

## 图 4 如何选择和读取计时记录

`timings.csv` 保留 BBC、Caltech101-20 和 MNIST-4 上 13 个方法、四档比例的 156 条状态。`status` 分为 115 次成功、5 次失败和 36 个双视图接口不适用的条件。后两类的 `wall_time_sec` 留空。`runtime` 检查 IMVFC-SPL、CPSPAN、GAVIM 和 IMVFCM-DRL 在四档上的覆盖，只有 MNIST-4 全部齐备。

`bars.csv` 的 16 行各对应一根柱。每根柱取一次实测秒数，掩码和初始化种子均为 0。`cpu_threads=2`，`cpu_ids` 为 0 和 1。计时从运行进程启动到输出，含处理、拟合和预测，不含预备公共输入和外部评分。纵轴为以 10 为底的对数轴，柱底 1 秒，柱顶为实测值。每个条件只有一次计时，不能据此计算方差。`initialization_strategy` 仅描述自研方法。MNIST-4 使用共享初值，包含互惠传递，但未计入图 2 主规则所需的第二次拟合。

## 输入来源和使用范围

- 图 2 取自同一实验的完整五折汇总和 CPU 补跑记录。`source` 的 `external/original` 和 `external/recovered` 分别为原记录和已恢复记录，`uniform` 为统一初值规则，另两种批次名标明补齐时逐条核实的来源。图 3 合并三个批次的完整搜索，图 4 来自独立的 CPU 计时实验。各图只使用各自的实验记录。
- `masks.csv` 按 `dataset, rate, mask` 关联三份数据，保留 275 个掩码及其对应数据的 SHA-256、视图数和对象数。`checksums.json` 验证包内六个数据文件，允许 Git 切换换行符。可以核查输入是否被修改，不能据此重建原始特征或掩码。`summary.json` 记录实际绘图字体、临界距离、平均名次与输出规格。
- 绘图代码和实验汇总来自 IMVFC-SPL 项目。框架图全部使用程序绘制的几何图元，没有外部照片、背景、图标或样本图像。包中不分发原始数据集、样本标签、模型文件及字体。研究代码和结果的使用遵循原仓库权利人明确给出的许可，未单独声明新的授权。外部软件及其字体沿用各自许可。
