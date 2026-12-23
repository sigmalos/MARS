# 实验汇总

编号与[脚本索引](../../scripts/README.md)和本地实验记录一致。各轮工作文件放在 `results/` 下的同名目录，只有这里的精选结果纳入版本控制。

| 轮次 | 主要结果 |
| --- | --- |
| 01 预实验 | [初筛](r01_preexperiment/screen_csi300.json) · [阈值复验](r01_preexperiment/threshold_csi300.json) |
| 02 多关系图 | [配置汇总](r02_relations/summary.json) · [对照与消融](r02_relations/final.json) · [回测](r02_relations/backtest.json) · [不确定性](r02_relations/uncertainty.json) |
| 03 停止规则与换手约束 | [内部选参](r03_turnover/selection.json) · [训练配置](r03_turnover/full_b_configs.json) · [评估](r03_turnover/evaluation.json) |
| 04 关系融合 | 结果保存在第 4 轮独立工作树 |
| 05 不确定性与组合收益 | [诊断](r05_uncertainty/diagnostics.json) · [冻结参数](r05_uncertainty/selected_rules.json) · [统计表](r05_uncertainty/report_tables.md) · [Qlib 复核](r05_uncertainty/qlib_tables.md) · [敏感性](r05_uncertainty/sensitivity_tables.md) |
| 06 全截面训练与图残差 | [阶段 A](r06_residuals/gate_a.txt) · [阶段 B](r06_residuals/gate_b.txt) |
| 07 滚动重训 | 本地筛选结果见 `results/r07_rolling/screen_csi300*.json` |
| 08 模拟盘 | [固定轮数与前向执行](r08_paper/fixed_epochs.json) · [停止阈值对照](r08_paper/threshold.json) |
