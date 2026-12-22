# A 股收盘信号与次日开盘账户

Windows 系统 CPython 3.14，项目根目录运行 `python -s -E -B -S -X utf8 -u -m src.run`。全量重建采用 16 个工作进程，写入本项目 data_cache 和 outputs。请保留至少 25 GB 可用空间，勿在同一目录并发重跑。已有完整缓存时可用 `python -s -E -B -S -X utf8 -u -m src.run --reuse`，会先校验各层清单，重新执行验证选型、账户、复算和报告。另行运行下方 unittest 命令。若本机允许 PowerShell 脚本，可用 run.ps1 合并运行。所有 Python 调用都带 -s -E -B -S，无需安装任何包。

- 原始目录固定为同级 data-center 中两套日频 CSV。快照只比较两个保护目录的文件路径、尺寸与修改时间。首次运行的 source_before.json 作为基线，若源目录已变化应另建干净项目副本再建立新基线。未确认变化前不要混用旧结果。
- 分阶段执行时依次使用 `python -s -E -B -S -X utf8 -u -m src.stdlib_io`，再依次替换模块名为 panel、mining、replay、backtest、report。最后运行 `python -s -E -B -S -m unittest -v`。测试需要已完成的真实数据及 72 组交易文件。
- outputs/report.md 汇总结果。validation.csv 是选型依据，locked.json 保存入选顺序、方向、回归系数与配置。weights.csv 每行是已定向标准化因子的合成系数，岭回归截距不影响排序。quantiles.csv 的 1 组最高，5 组最低。
- trades_时期_股票池_调仓_滑点.csv 中 B 买入，S 卖出，A 公司行为。A 的 qty 是调整后的整数总数，price 是当日原始前收，cash_in_lieu 是补入现金。nav 同名文件中的 holdings 为按股票编号排序的持仓股数摘要，股票编号对应 data_cache/features_eod/meta.json 的 codes 从 0 开始。逐日原始估值由 replay 独立读取。
- 候选表达式见 src/features.py。收益与价量相关采用后复权价格，成交量为原始量。资金流按万元转元除以成交额，换手代理为成交额除以流通市值，Amihud 为绝对日收益除以亿元成交额。指数相对收益按同股记录日期配对。滚动标准差采用样本口径，下行风险用负收益平方均值开方，特质波动为对中证 500 单变量回归残差的波动。
- 保留缓存中间证据。features_eod 按股票分列，panel 的 eod.bin 和 factors.bin 按交易日和股票编号排列，labels.bin 单独存放开盘标签和成交约束，mining 按训练日存双倍平均秩与 IC，replay 是按股票编号和日期独立重读的原始开盘、收盘与前收。