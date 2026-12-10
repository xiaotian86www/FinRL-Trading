# BTC-USDT 现货强化学习回测指南

本文只说明这条回测流水线**怎么用、怎么读结果、怎么复现**。
每次实验的数据、日志与结论都存放在独立的 `results/<run_id>/` 目录中，不在文档里沉淀。
具体某次实验跑得如何，请直接看对应运行目录下的 `report.md`。

## 1. 流水线做什么

`scripts/rl_btc_backtest.py` 在 BTC-USDT 现货日线上训练 PPO，并在指定样本外区间做一次
long-only（只做多、无杠杆）回测，同时给出三条基准：买入持有、200 日均线趋势、空仓。

执行顺序：

1. 读取（或按需下载）Binance 日线；
2. 计算因果技术特征，只用训练集统计量做 z-score；
3. 在训练区间用随机起点 + 固定长度 episode 训练 PPO；
4. 在测试区间确定性走一遍，按逐日权重计费并记录净值；
5. 对齐基准、计算指标、画图、写报告。

## 2. 环境

- Python 3.11（本机为 `D:/miniconda/envs/finrl/python.exe`）
- 依赖：`stable-baselines3>=2.9`、`gymnasium`、`torch`、`pandas`、`numpy`、`matplotlib`、`pytest`
- 默认 CPU 训练；200k 步约 6 分钟（~550 steps/s，随机器变化）

## 3. 快速开始

```bash
# 1) 下载 Binance BTCUSDT 日线到 data/crypto/BTCUSDT_1d.csv（已存在则跳过）
python scripts/fetch_btc_usdt.py

# 2) 训练 + 样本外回测；不指定 --out-dir 时自动新建 results/<run_id>/
python scripts/rl_btc_backtest.py --timesteps 200000

# 3) 单元测试
python -m pytest tests/test_btc_env.py -q
```

跑完后终端会打印各策略指标表，并输出运行目录路径。

## 4. 运行目录约定

每次运行都会新建一个目录，默认名称为：

```
<YYYY-MM-DD>_<HHMMSS>_seed<seed>[_smooth<alpha>]
```

例如 `results/2026-12-10_105936_seed42/`。目录内部按用途再分子目录：

```
results/<run_id>/
├── model/
│   ├── ppo_btcusdt.zip          # 训练好的 PPO 模型
│   └── feature_scaler.json      # 训练集特征均值/方差
├── data/
│   ├── test_daily.csv           # 测试集逐日明细
│   └── equity_curves.csv        # 各策略逐日净值
├── figures/
│   └── equity_curves.png        # 净值曲线 + PPO 仓位
├── logs/
│   └── run.log                  # 本次运行完整 stdout/stderr
├── metrics.md                   # 指标表
├── report.md                    # 指标表 + 自动结论 + 注意事项
└── summary.json                 # 配置、窗口、指标、产物路径（机器可读）
```

`report.md` 与 `summary.json` 是每次实验的“结论入口”；前者给人看，后者给程序读。
`summary.json` 中的 `run_id` 与 `artifacts` 记录了本次运行所有产物的实际路径。

覆盖目录：`--out-dir results/my_run` 可指定固定目录（同名内容会被覆盖），
需要保留历史时不要复用目录名。

## 5. 命令行参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--data` | `data/crypto/BTCUSDT_1d.csv` | 日线 CSV 路径 |
| `--fetch` | 关闭 | CSV 缺失时先调用抓取脚本 |
| `--train-start` / `--train-end` | `2019-01-01` / `2023-12-31` | 训练区间（含端点） |
| `--test-start` / `--test-end` | `2024-01-01` / `""` | 测试区间；`test-end` 为空表示数据末尾 |
| `--timesteps` | `200000` | PPO 训练步数 |
| `--seed` | `42` | 随机种子，会影响数据顺序、网络初始化与采样 |
| `--window` | `10` | 观测窗口长度（天） |
| `--episode-length` | `365` | 训练 episode 长度；评估时走完整测试区间 |
| `--fee` | `0.001` | 每边手续费率（0.001 = 10 bps） |
| `--initial-cash` | `100000` | 初始资金 |
| `--learning-rate` | `3e-4` | PPO 学习率 |
| `--ent-coef` | `0.003` | 熵正则系数 |
| `--net-arch` | `128,128` | 策略/价值网络隐藏层 |
| `--threads` | `4` | torch CPU 线程数（0 = 不设置） |
| `--action-smoothing` | `1.0` | 每日向目标权重移动的比例，`0<α<=1`，1.0 表示不限制 |
| `--out-dir` | 自动生成 | 输出目录 |

示例：

```bash
python scripts/rl_btc_backtest.py \
  --timesteps 200000 --seed 7 --fee 0.001 \
  --train-start 2019-01-01 --train-end 2023-12-31 \
  --test-start 2024-01-01 \
  --action-smoothing 0.25
```

## 6. 指标口径

`metrics.md` / `report.md` 中的指标均由测试集逐日收益计算：

| 指标 | 口径 |
| --- | --- |
| total return | 期末净值 / 期初净值 - 1 |
| CAGR | 按 365 天/年折算的年化收益 |
| Sharpe | 年化收益 / 年化波动（无风险利率按 0） |
| Sortino | 年化收益 / 下行波动 |
| max drawdown | 净值峰谷最大回撤 |
| Calmar | CAGR / \|max drawdown\| |
| win rate | 日收益 > 0 的比例（空仓日不计为赢） |
| exposure | 平均 BTC 权重 |
| cost/yr | 年化手续费拖累 = 总费用 / 年数 |
| turnover | 日均换手 \|target - drifted weight\| |

三条基准与 PPO 对齐到同一批可交易日期、同一初始净值，并支付同样的每边手续费：
买入持有只在首次建仓付费，MA200 与 PPO 每次调仓付费。

## 7. 数据与特征

- 数据源：Binance 现货 `BTCUSDT` 日线（`GET /api/v3/klines`，UTC 日期）。
- 字段：`date, open, high, low, close, volume, quote_volume, trades`。
- 抓取脚本分页、重试、UTC 归一化，并校验时间单调、无重复、OHLC 合法、缺口不超过 3 天。
- 13 个特征：`ret1, ret5, ret20, vol20, rsi14, macd_hist, bb_pctb, atr14, vol_z,
  trend50, dd30, dow_sin, dow_cos`，全部只使用 t 及之前的数据（因果），
  warmup 期会被丢弃，z-score 参数只取自训练集。

## 8. 代码结构

| 路径 | 职责 |
| --- | --- |
| `scripts/fetch_btc_usdt.py` | Binance 日线抓取、校验、落盘 |
| `src/strategies/btc_env.py` | 特征工程、FeatureScaler、`BTCPositionEnv` |
| `scripts/rl_btc_backtest.py` | PPO 训练、基准对齐、指标、图表、报告 |
| `tests/test_btc_env.py` | 因果性、费用、截断、平滑、指标等单元测试 |

## 9. 常见问题

**Q: 测试怎么跑？**
`python -m pytest tests/test_btc_env.py -q`。pytest 装在 conda 环境的 Scripts 目录、未加入 PATH，
所以用 `python -m pytest` 而不是直接敲 `pytest`；测试文件也保留 `__main__` 入口，
`python tests/test_btc_env.py` 同样可以。

**Q: 数据下载失败？**
交易所 API 在部分网络下不可达。可换网络重试，或手动准备同样字段的 CSV 放到
`data/crypto/BTCUSDT_1d.csv`，再用 `--data` 指定。

**Q: 想比较不同 seed / 手续费 / 平滑系数？**
每次换参数重新运行即可，默认会生成新的 `results/<run_id>/`，不会覆盖旧实验；
对比时读取各自的 `summary.json` 或 `report.md`。

**Q: 训练太慢？**
减少 `--timesteps`、提高 `--threads`（不超过物理核数），或缩短训练区间。

**Q: 为什么结果与某次实验对不上？**
检查 `summary.json` 里的 `config`（seed、fee、窗口、平滑系数、训练/测试区间）与
`data` 的 CSV 是否有变动；PPO 对随机性敏感，同参数不同 seed 也可能有明显差异。

## 10. 使用注意

- 单一时间切分不代表未来表现，建议多 seed、多切分验证后再下结论。
- 回测按日线收盘成交，未建模滑点、买卖价差与市场冲击。
- `--action-smoothing` 会显著改变换手与收益特征，比较实验时应保持该参数一致。
