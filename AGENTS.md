# AGENTS.md — BTC-USDT 现货 RL 回测

## 运行

- 解释器：`D:/miniconda/envs/finrl/python.exe`（Python 3.11），CPU 训练，依赖见 `requirements.txt`。
- 抓数据：`python scripts/fetch_btc_usdt.py`
- 回测：`python scripts/rl_btc_backtest.py`
- 测试必须用 `python -m pytest tests -q`（pytest 不在 PATH）。

## 必须遵守

- 周期须整除 1440 分钟；默认 CSV 只覆盖 1m/5m/15m/30m/1h/4h/1d，其它周期必须用 `--data` 指定文件。
- `window` / `episode-length` / `ma-lookback` / `decision-interval` 一律按 bar 数解释，不随周期自动换算。
- 训练/测试区间为左闭右开 `[start, end)`；只写日期表示当天 00:00；测试结束留空表示数据末尾。
- 特征只能因果（只用 t 及之前的数据），z-score 参数只取自训练集，warmup 丢弃。
- 回测在 `close[t]` 决策、`t+1` 的 OHLC 撮合（限价 / 市价 / 止损），不引入未声明的滑点、买卖价差或市场冲击假设。
- Binance 2017-2018 缺口保留，不插值、不补数据。
- 复现或对比实验前核对 `summary.json` 的 `config` 与输入 CSV；跨实验比较须保持 `--action-smoothing` 一致。

## 产物

- 每次运行写独立的 `results/<run_id>/`，不得覆盖或改写历史 run 目录（`--out-dir` 同名会覆盖）。
- 实验结论只写进该 run 的 `report.md`，不写进本文件或其他文档。
- `summary.json` 是机器可读入口：多 seed 父目录为 `config / runs / aggregate / artifacts`，单 seed 明细在 `seed_<n>/summary.json`（`config / results / trades / stress / bootstrap / artifacts`）；不要把两者混用。

## 代码位置

`scripts/fetch_btc_usdt.py`（抓取校验）、`src/strategies/btc_env.py`（特征、FeatureScaler、`BTCPositionEnv`）、
`src/strategies/execution.py`（订单、撮合、费用）、`scripts/rl_btc_backtest.py`（训练、基准、指标、报告）、
`tests/test_btc_env.py`、`tests/test_btc_intraday.py`、`tests/test_execution.py` 与 `tests/test_reward.py`。

## 故障处理

交易所 API 不可达时，手动准备同字段 CSV（`date, open, high, low, close, volume, quote_volume, trades, taker_buy_base_volume, taker_buy_quote_volume`）
并用 `--data` 指定；训练过慢时减少 `--timesteps`、提高 `--threads`（不超过物理核数）或缩短训练区间。
