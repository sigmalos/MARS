# 脚本索引与新旧路径对照

下表的路径均相对于 `scripts/`。从仓库根目录运行命令，例如 `python scripts/r03_turnover/report.py --analysis results/summary/r03_turnover`。

各轮共用 [job_queue.py](job_queue.py) 调度。
旧任务清单和定时任务使用的 `r6_fold.py`、`r7_run.py`、`paper_daily.py` 保留为软链接。

## 数据准备与第 1 轮预实验

| 用途 | 当前路径 | 原文件名 |
| --- | --- | --- |
| 下载证监会行业快照和行业变更记录 | [`data/fetch_industry.py`](data/fetch_industry.py) | `fetch_industry.py` |
| 构建逐样本关系数组 | [`data/build_relations.py`](data/build_relations.py) | `build_relations.py` |
| 构建日收益矩阵和样本索引 | [`data/build_returns.py`](data/build_returns.py) | `build_returns.py` |
| 按轮次和股票池索引本地权重 | [`data/index_checkpoints.py`](data/index_checkpoints.py) | — |
| 筛选 MASTER 改进方向 | [`r01_preexperiment/screen.py`](r01_preexperiment/screen.py) | `run_preexperiment.py` |
| 按官方停止准则复验 | [`r01_preexperiment/train_to_threshold.py`](r01_preexperiment/train_to_threshold.py) | `run_preexperiment_stop.py` |

## 第 2 轮 · 多关系图与解耦不确定性

| 用途 | 当前路径 | 原文件名 |
| --- | --- | --- |
| 生成第 2 轮任务 | [`r02_relations/make_jobs.py`](r02_relations/make_jobs.py) | `make_jobs.py` |
| 汇总各配置，计算配对检验 | [`r02_relations/aggregate.py`](r02_relations/aggregate.py) | `aggregate.py` |
| 运行 Qlib 回测 | [`r02_relations/run_backtests.py`](r02_relations/run_backtests.py) | `run_backtests.py` |
| 比较不确定性估计和仓位策略 | [`r02_relations/analyze_uncertainty.py`](r02_relations/analyze_uncertainty.py) | `analysis_uncertainty.py` |
| 汇总正式实验并生成主表 | [`r02_relations/final_analysis.py`](r02_relations/final_analysis.py) | `final_analysis.py` |
| 导出其余 LaTeX 表格 | [`r02_relations/export_tables.py`](r02_relations/export_tables.py) | `tex_tables.py` |
| 绘制实验图表 | [`r02_relations/plot_figures.py`](r02_relations/plot_figures.py) | `figures.py` |

## 第 3 轮 · 训练轨迹与停止规则

| 用途 | 当前路径 | 原文件名 |
| --- | --- | --- |
| 生成第 3 轮任务 | [`r03_turnover/make_jobs.py`](r03_turnover/make_jobs.py) | `make_jobs_s.py` |
| 在内部验证集上选择配置和停止规则 | [`r03_turnover/select_inner.py`](r03_turnover/select_inner.py) | `select_inner.py` |
| 补充新配置的内部验证统计 | [`r03_turnover/add_inner_stats.py`](r03_turnover/add_inner_stats.py) | `add_inner_stats.py` |
| 评估已选规则并回测 | [`r03_turnover/evaluate.py`](r03_turnover/evaluate.py) | `final_s.py` |
| 生成报告图表 | [`r03_turnover/report.py`](r03_turnover/report.py) | `report_s.py` |
| 轨迹读取与指标计算模块 | [`r03_turnover/trajectories.py`](r03_turnover/trajectories.py) | `traj.py` |

## 第 5 轮 · 不确定性与换手控制

| 用途 | 当前路径 | 原文件名 |
| --- | --- | --- |
| 诊断验证期的预测信号 | [`r05_uncertainty/diagnostics.py`](r05_uncertainty/diagnostics.py) | `r5_diag.py` |
| 初选策略参数 | [`r05_uncertainty/select_rules.py`](r05_uncertainty/select_rules.py) | `r5_select.py` |
| 引入换仓分数门槛后重新选参 | [`r05_uncertainty/select_margins.py`](r05_uncertainty/select_margins.py) | `r5_select2.py` |
| 平滑验证结果并冻结参数 | [`r05_uncertainty/smooth_selection.py`](r05_uncertainty/smooth_selection.py) | `r5_smooth_select.py` |
| 评估冻结的策略 | [`r05_uncertainty/evaluate.py`](r05_uncertainty/evaluate.py) | `r5_eval.py` |
| 汇总配对统计 | [`r05_uncertainty/report.py`](r05_uncertainty/report.py) | `r5_report.py` |
| 用 Qlib 复核回测 | [`r05_uncertainty/run_qlib_backtest.py`](r05_uncertainty/run_qlib_backtest.py) | `r5_qlib.py` |
| 汇总 Qlib 回测 | [`r05_uncertainty/report_qlib.py`](r05_uncertainty/report_qlib.py) | `r5_qlib_report.py` |
| 分析敏感性 | [`r05_uncertainty/sensitivity.py`](r05_uncertainty/sensitivity.py) | `r5_sens.py` |
| 生成敏感性报告 | [`r05_uncertainty/report_sensitivity.py`](r05_uncertainty/report_sensitivity.py) | `r5_sens_report.py` |
| 预测与不确定性数据读取模块 | [`r05_uncertainty/forecasts.py`](r05_uncertainty/forecasts.py) | `r5lib.py` |
| 向量化回测模块 | [`r05_uncertainty/simulator.py`](r05_uncertainty/simulator.py) | `r5sim.py` |

## 第 6、7 轮 · 截面训练、残差预测与滚动评估

| 用途 | 当前路径 | 原文件名 |
| --- | --- | --- |
| 训练固定轮数的验证模型 | [`r06_residuals/train_fold.py`](r06_residuals/train_fold.py) | `r6_fold.py` |
| 评估已有检查点 | [`r06_residuals/score_checkpoint.py`](r06_residuals/score_checkpoint.py) | `r6_score_ckpt.py` |
| 判定完整截面训练是否通过筛选 | [`r06_residuals/gate_a.py`](r06_residuals/gate_a.py) | `r6_gateA.py` |
| 训练残差预测头 | [`r06_residuals/train_residuals.py`](r06_residuals/train_residuals.py) | `r6_resid.py` |
| 判定残差预测头是否通过筛选 | [`r06_residuals/gate_b.py`](r06_residuals/gate_b.py) | `r6_gateB.py` |
| 运行静态或滚动训练 | [`r07_rolling/train.py`](r07_rolling/train.py) | `r7_run.py` |
| 评估集成预测 | [`r07_rolling/evaluate.py`](r07_rolling/evaluate.py) | `r7_eval.py` |

## 第 8 轮 · 模拟盘

| 用途 | 当前路径 | 原文件名 |
| --- | --- | --- |
| 执行每日更新 | [`r08_paper/daily.py`](r08_paper/daily.py) | `paper_daily.py` |
| 构建当日数据 | [`r08_paper/build_dataset.py`](r08_paper/build_dataset.py) | `paper_build.py` |
| 检查重叠交易日的数据一致性 | [`r08_paper/check_dataset.py`](r08_paper/check_dataset.py) | `paper_check.py` |
| 生成冻结模型的预测 | [`r08_paper/predict.py`](r08_paper/predict.py) | `paper_infer.py` |
| 追加新交易日的信号并更新账户 | [`r08_paper/forward.py`](r08_paper/forward.py) | `paper_forward.py` |
| 回放历史信号 | [`r08_paper/replay.py`](r08_paper/replay.py) | `paper_replay.py` |
| 回测历史信号 | [`r08_paper/backtest.py`](r08_paper/backtest.py) | `paper_bt.py` |
| 按训练损失阈值重训并回放 | [`r08_paper/retrain_threshold.py`](r08_paper/retrain_threshold.py) | `paper_threshold.py` |
| 模型配置、信号和交易所辅助模块 | [`r08_paper/paper_lib.py`](r08_paper/paper_lib.py) | `paper_lib.py` |
| 每日更新的定时任务模板 | [`r08_paper/cron.txt`](r08_paper/cron.txt) | `paper_cron.txt` |

## 旧目录对照

脚本和本地结果使用相同轮次名。已收录的汇总文件见[实验汇总](../results/summary/README.md)。

| 原脚本目录 | 原本地结果目录 | 新目录名 |
| --- | --- | --- |
| `preexperiment/` | 预实验散放文件 | `r01_preexperiment/` |
| `analysis/`、`make_jobs.py` | `analysis/`、`figures/`、`tables/` | `r02_relations/` |
| `r3/` | `analysis/` 中的选参与评估、`figures3/`、`tables3/` | `r03_turnover/` |
| `r5/` | `analysis/r5/` | `r05_uncertainty/` |
| `r6/` | `r6/`、`analysis/r6/` | `r06_residuals/` |
| `r7/` | `r7/` | `r07_rolling/` |
| `paper/` | `paper/`、`r8/`、`r9_threshold/` | `r08_paper/` 下分别存放预测与回放、`rolling/` 和 `threshold/` |
