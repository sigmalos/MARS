# MARS: Market-Aware Relational Stock Transformer

MARS 是在 [MASTER](https://github.com/SJTU-DMTai/MASTER)（AAAI 2024，*Market-Guided Stock Transformer for Stock Price Forecasting*）基础上做的**关系增强**改进。它保留 MASTER 的 Feature Gate、T-Attention、S-Attention 与 Temporal Attention 主干，并在 S-Attention 旁并联一个**多关系股票图注意力分支**：

- **按时点有效的行业关系图**：证监会行业，来自 baostock 月度快照；申万一/二/三级行业，来自巨潮资讯的行业变更记录；
- **动态收益相关图**：每只股票连向预测日之前 $W$ 个交易日收益最相关的 Top-$k$ 只股票。可选市场残差相关的**带符号边**（对冲关系）；
- 每种关系使用独立的 GAT，经**关系级注意力**融合后，与 S-Attention 的输出**门控相加**。新增模块均零初始化，因此训练初期与 MASTER 等价；
- 可选的**解耦式（两阶段）Student-t 预测不确定性**：冻结均值网络，只训练尺度头，因此不改变排序。

本仓库 fork 自 [SJTU-DMTai/MASTER](https://github.com/SJTU-DMTai/MASTER)。[MASTER 原始架构图](references/master/architecture.png)和 [Qlib 参考实现](references/master/qlib/) 保存在 `references/` 中。

## 主要结果

实验数据为 MASTER 官方开源数据（opensource 版本）：训练集 2008-01—2020-03，测试集 2020-07—2022-12。下表为 10 个随机种子的均值，$\Delta$ 为与同种子 MASTER 的配对差值，括号内为 [提升种子数/10]。

| 模型（官方停止准则：训练 MSE ≤ 0.95） | CSI300 IC | CSI300 RankIC | CSI800 IC | CSI800 RankIC |
| --- | --- | --- | --- | --- |
| MASTER（复现） | 0.0597 | 0.0668 | 0.0469 | 0.0596 |
| MARS：行业 + 相关图 | 0.0671（+0.0074 [10/10]） | 0.0731 | 0.0481 | 0.0606 |
| MARS：行业 + 相关 + 申万二级 | 0.0673（+0.0075 [9/10]） | 0.0727 | 0.0489（+0.0020 [9/10]） | 0.0605 |
| 随机图对照（度分布相同） | 0.0595 | 0.0647 | 0.0445 | 0.0592 |

- 官方停止准则会让参数更多的关系模型提前 5—7 轮停止。若按相同训练轮数比较，多关系模型在两个指数上 10/10 个种子同时提升 IC 与 RankIC：CSI300 为 +0.0070 / +0.0059，CSI800 为 +0.0048 / +0.0028，$p<0.001$。随机图对照没有提升，说明收益来自真实的股票关联。
- **换手约束**：组合仍取 top-30，但每日最多替换 3 只（CSI300）或 5 只（CSI800）股票，即 Qlib TopkDropout 的 `n_drop`。这样可在所有配置上把含费 IR 提高 0.5—1.1。CSI300 上“行业+相关”模型的含费超额年化为 23.5%、IR 1.94，官方设定下的 MASTER 为 14.2%、IR 1.15。
- **两阶段 Student-t 不确定性**：测试集 NLL 由常数方差的 1.426 降至 1.314，平均校准误差 0.011。
- **未能在测试集上稳定提升的方向**：20 日相关窗口、带符号边、在内部验证集上选出的停止规则、训练时的换手惩罚。其中换手惩罚会破坏预测信号。

**推荐配置**：行业 + 相关图（60 日窗口，无符号边），官方停止准则；组合采用 top-30，`n_drop`=3（CSI300）/ 5（CSI800）。各轮结果见[汇总索引](results/summary/README.md)。

## 目录

| 路径 | 内容 |
| --- | --- |
| `mars/master.py` | MARS 模型：多关系 GAT（边模式 none / weight / signed）、关系注意力、门控融合、动态相关图、可选联合尺度头 |
| `mars/base_model.py` | 训练与评估：按日向量化取数、官方停止准则与验证集选模、换手惩罚、固定轮数轨迹训练 |
| `mars/relations.py` | 把预计算的关系数组与收益矩阵挂到 Qlib `TSDataSampler` 上 |
| `mars/uncertainty.py` | 尺度头、高斯 / Student-t 似然、概率指标 |
| `mars/backtest.py` | Qlib 官方回测封装（TopkDropout），以及向量化 top-k 回测 |
| `main.py` | 训练 / 评估入口，同时记录官方准则（stop）与验证集最优（best）两种协议 |
| `run_traj.py` | 固定轮数训练并保存每轮预测，支持内部验证切分（`--protocol inner`） |
| `stage2_uncertainty.py` | 两阶段不确定性训练（冻结均值网络，只训练尺度头） |
| [`scripts/job_queue.py`](scripts/job_queue.py) | 各轮共用的作业队列 |
| [`scripts/data/`](scripts/data/) | 行业数据、关系数组、收益矩阵和模型索引 |
| [`scripts/r01_preexperiment/`](scripts/r01_preexperiment/) | 第 1 轮预实验与官方停止准则复验 |
| [`scripts/r02_relations/`](scripts/r02_relations/) | 第 2 轮任务生成、统计、回测、绘图和导出 LaTeX 表格 |
| [`scripts/r03_turnover/`](scripts/r03_turnover/) | 第 3 轮任务生成、内部验证选参、评估与报告 |
| [`scripts/r05_uncertainty/`](scripts/r05_uncertainty/) | 第 5 轮不确定性策略选择、回测与敏感性分析 |
| [`scripts/r06_residuals/`](scripts/r06_residuals/) | 第 6 轮截面训练、残差预测和分阶段筛选 |
| [`scripts/r07_rolling/`](scripts/r07_rolling/) | 静态与滚动训练、集成评估，第 8 轮和阈值重训也使用这里的训练入口 |
| [`scripts/r08_paper/`](scripts/r08_paper/) | 模拟盘每日更新（`daily.py`）、历史回放、回测、阈值重训和定时任务模板 |
| [`results/summary/`](results/summary/) | 纳入版本控制的实验汇总和报告表格 |
| `results/runs/`、`results/stage2/` | 训练、评估和逐轮预测，以及第二阶段不确定性结果 |
| `results/rNN_主题/` | 各轮本地输出，与脚本目录同名。第 2、3 轮的图表分别放在各自的 `figures/` 和 `tables/` |
| `results/r08_paper/` | `rolling/` 滚动训练、`predictions/` 预测、`replay/` 历史回放、`threshold/` 阈值重训。前向账本和账户仍在 `paper/forward/` |
| `data/`、`model/` | 本地数据与模型原件，获取方式见“数据准备” |
| `checkpoints/catalog/` | 按轮次、模型、股票池和窗口查找已有权重的本地软链接 |
| `docs/` | 本地实验方案与结果（`experiments/`，含第 8 轮模拟盘）、正式报告及图表（`report/`）、论文与答辩材料（`thesis/`） |

从旧版命令迁移时，可按文件名查阅[脚本索引与新旧路径对照](scripts/README.md)。为兼容已有任务清单和定时任务，`scripts/r6_fold.py`、`scripts/r7_run.py`、`scripts/paper_daily.py` 保留为软链接。

## 环境

Python 3.11、PyTorch 2.5、pandas 2.3、numpy 2.x、pyqlib 0.9.7、scipy、matplotlib。下载行业数据另需 `baostock` 与 `cryptography`。

## 数据准备

仓库运行时需要两个本地目录：`data/` 与 `model/`。它们不在版本控制中，可以是普通目录，也可以是指向数据盘的软链接。

- `data/`：
  - `csi_market_information.csv` 取自 MASTER 原仓库的 `data/`；
  - `csrc_pit.csv`、`sw_pit.csv`、`relation_stats.json` 由下面第 3 步的 `build_relations.py --data_out data` 生成；
  - `stock_industry.csv` 由 `fetch_industry.py snapshot` 生成。
- `model/` 存放 MASTER 官方权重（`csi{300,800}_{original,opensource}_0.pkl`）、`performance.xlsx` 和本机各轮训练权重。

运行 `python scripts/data/index_checkpoints.py` 可为 `model/` 和第 8 轮阈值重训权重建立本地索引。以 `checkpoints/catalog/r04_fusion/ic/csi300/full/seed_00_epoch_06.pkl` 为例，文件名保留原种子和轮次编号。索引直接指向原件，请只用于读取。新增权重后可再次运行命令补充链接。

1. **MASTER 数据**：从 MASTER 原 README 中的链接下载 opensource 版本数据，例如放到 `/data/dataset/MASTER/opensource/{csi300,csi800}_dl_{train,valid,test}.pkl`。
2. **Qlib 行情**：下载 [chenditc/investment_data](https://github.com/chenditc/investment_data/releases) 发布的 `qlib_bin.tar.gz` 并解压，用于计算相关图、历史波动率和回测。
3. **行业与关系数据**：
   ```bash
   python scripts/data/fetch_industry.py csrc --start 2007-12-01 --end 2022-12-31   # 证监会行业月度快照
   python scripts/data/fetch_industry.py cninfo                                    # 申万等行业变更记录（可断点续传）
   python scripts/data/build_relations.py --out /data/dataset/MASTER/MASTER_relations --data_out data --qlib_dir <qlib_bin>
   python scripts/data/build_returns.py   --out /data/dataset/MASTER/MASTER_relations --qlib_dir <qlib_bin>
   ```

各脚本的默认路径均为 `/data/dataset/...`，可以用 `--data_dir`、`--relation_dir`、`--qlib_dir` 等参数覆盖。

## 训练与评估

请从仓库根目录运行脚本。下列命令使用默认结果目录。若用 `--result_dir` 自定义训练输出，请将相同路径传给下游脚本的 `--results`。各轮分析默认写入同名结果目录。可用 `python scripts/r03_turnover/report.py --analysis results/summary/r03_turnover` 直接从已发布的汇总生成第 3 轮报告图表。

```bash
# MASTER 基准与 MARS（行业 + 相关图），一次训练同时记录官方准则与验证集选模两种协议
python main.py --universe csi300 --seeds 0 --tag base
python main.py --universe csi300 --seeds 0 --tag ind_corr --relations ind,corr
python main.py --universe csi300 --seeds 0 --tag multi    --relations ind,corr,fine

# 动态相关图（任意窗口 / 带符号边），固定 40 轮并保存每轮预测
python run_traj.py --universe csi300 --seed 0 --protocol full --relations ind,dcorr \
    --model_kwargs '{"corr_window": 60}' --tag ic_w60

# 两阶段 Student-t 不确定性（基于已训练的多关系模型）
python stage2_uncertainty.py --universe csi300 --seed 0 --stage1_tag multi --relations ind,corr,fine

# Qlib 回测：run_backtests.py 为官方设定（top-30，n_drop=30）；
# 换手约束回测用 mars.backtest.qlib_backtest(score, universe, start, end, n_drop=3)，见 scripts/r03_turnover/evaluate.py
python scripts/r02_relations/run_backtests.py --results results/runs --out results/r02_relations/backtest.json
```

可用的关系类型（`--relations`）：

| 关系 | 含义 |
| --- | --- |
| `ind` | 证监会行业，按时点有效 |
| `corr` | 60 日 Top-10 相关图（预计算） |
| `dcorr` | 动态相关图，窗口与符号由 `--model_kwargs` 的 `corr_window`、`corr_mode`、`corr_edge` 指定（仅 `run_traj.py`） |
| `fine` / `sw1` / `sw3` | 申万二 / 一 / 三级行业 |
| `snap` | 用当前行业快照回填历史（对照） |
| `rand` | 随机图（对照） |

## 致谢与引用

MARS 基于 MASTER 的代码与数据。使用本仓库时，请引用 MASTER：

```latex
@inproceedings{li2024master,
  title={Master: Market-guided stock transformer for stock price forecasting},
  author={Li, Tong and Liu, Zhaoyang and Shen, Yanyan and Wang, Xue and Chen, Haokun and Huang, Sen},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={38},
  number={1},
  pages={162--170},
  year={2024}
}
```

许可证沿用原仓库的 MIT License（见 `LICENSE`）。
