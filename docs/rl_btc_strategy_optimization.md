# BTC-USDT 量价抄底策略：现状诊断与优化路线（讨论稿）

- 文档状态：讨论稿 v0.4，2026-12-14
- 适用范围：BTC-USDT 现货、量价数据驱动的中低频策略
- 说明：本文是策略规划与讨论稿，不记录单次实验结果。实验结论仍写入对应 `results/<run_id>/report.md`（遵循 `AGENTS.md`）。
- 相关材料：`results/feature_ablation_2026-12-11/`、`results/wf15m_*_seed42/`、`scripts/rl_btc_backtest.py`、`src/strategies/btc_env.py`

## 0. 一页摘要

核心判断：当前项目实现的是“固定节奏、平滑调仓的仓位回归器”；你的策略是“事件驱动的抄底—确认—快速退出状态机”。最大错配在执行语义与评估口径，不在模型复杂度。

优先级：

1. P0 执行层：让“快速出场、限价抄底、止损、事件触发”可以被表达和回测。
2. P0 奖励与评估：从 bar-level 改为 event-level；加入非对称风险与确认窗口。
3. P1 特征与标签：把“买卖两股力量 / 试探结果”转成可计算量价特征与因果阶段标签。
4. P2 模型：在 P0/P1 完成后再考虑序列编码器、分层策略、离线 RL。

默认执行参数已于 2026-12-14 切换为组合 A：每根 bar 决策、一次到位、无免交易带；历史结果仍对应旧默认，不能与新股直接混比。

暂缓：在没有修好执行语义与评估口径前，换更大网络或端到端 RL 的收益有限。

## 1. 背景、约束与目标

### 1.1 背景（来自你的描述）

- 数据约束：个人数据有限，只从量价关系这类廉价、公开数据入手。
- 资金约束：资金量小，滑点 / 冲击成本相对可控；但手续费、固定成本仍是主要成本项。
- 市场观察：走势可分为趋势段、盘整段；从趋势到反转再到大尺度盘整，中间存在可挖掘的量价关系。
- 交易风格：尝试抄底；实时监控量价；若识别到没有进入反转，快速出场；等待下一次抄底机会；目标是在风险较小的情况下博取较大的行情段。
- 力量模型：把市场简化为买、卖两股力量；在趋势到反转阶段，双方反复试探、博弈；观察每次试探的结果，预判双方实际强弱，并做跟随。

### 1.2 目标（根据现有描述归纳，待确认）

1. 把“阶段判断 + 量价确认 + 快速退出”的认知，转成可回测、可执行、可解释的策略规则 / 模型。
2. 在严格限制单次风险和回撤的前提下，捕捉趋势段的主要收益；不追求高频、不追求全天候满仓。
3. 先证明事件级、含交易成本的 edge，再讨论模型复杂度。
4. 保持研究与实盘执行的一致性：回测成交假设、费用、延迟应尽量贴近真实执行。

### 1.3 待补充的背景 / 目标（后续讨论）

- 资金规模与可承受的最大回撤；
- 交易场所（现货 / 合约）、是否允许杠杆 / 做空；
- 标的范围（仅 BTC，还是多币种）；
- 预期持仓周期与年交易次数；
- 单笔风险上限、止损方式（固定百分比 / ATR / 结构位）；
- 数据获取限制（是否可接受 1m / 5m、资金费率、持仓量等）；
- 目标收益 / 风险指标与评估区间；
- “反转确认”的操作性定义（例如：突破某结构、连续 N 根、量价配合等）。

### 1.4 非目标（当前阶段）

- 不追求用更大模型直接提升收益；
- 不引入订单簿 / 逐笔等难以稳定获取的高频数据；
- 不做跨市场全天候配置。

## 2. 当前项目现状

### 2.1 模型与训练

- 算法：Stable-Baselines3 PPO，`MlpPolicy`，128×128 两层全连接，CPU。
- 自定义 `PPOModel`（`src/strategies/ppo_model.py:9`）：确定性推理时用 NumPy 手算 policy MLP，取 policy mean 并 clip；其他情况走原生 `predict`。
- 关键超参（`scripts/rl_btc_backtest.py:423-441`）：`learning_rate=3e-4`、`n_steps=2048`、`batch_size=256`、`n_epochs=10`、`gamma=0.998`、`gae_lambda=0.95`、`clip_range=0.2`、`ent_coef=0.003`、`vf_coef=0.5`、`max_grad_norm=0.5`。
- 默认训练 10 万步；约 49 次 rollout、约 35 个 2880-bar episode；参数约 12 万（按 353 维输入估算）。
- 无序列结构（RNN / TCN / Attention），32 根 bar 被展平为向量。

### 2.2 环境与执行

- 动作：一维连续 `target BTC weight ∈ [0,1]`；仅做多、无杠杆、无做空。
- 观测：`window × n_features + 当前权重`；默认 32×11+1=353 维。
- 奖励：`10 × log1p(clip(net_return, net_floor, net_ceiling))`；`net_return = equity_t / equity_{t-1} - 1`，费用在成交时从现金扣除。默认 `net_floor=-0.999`，不再把 -50% 与爆仓视为同一奖励；另可叠加非对称换手、回撤水平/持续期、按笔 MAE/时间、按笔尾部 CVaR、爆仓惩罚，见 4.2。
- 费用：默认 `fee=0.001` / 边；可用 `--maker-fee` / `--taker-fee` 分开设置。限价成交付 maker，市价 / 止损 / 跳空穿价付 taker。
- 执行约束：v0.1 历史默认为 `decision_interval=8`、`action_smoothing=0.03`、`rebalance_threshold=0.02`；2026-12-14 起 CLI 默认改为组合 A：`1 / 1.0 / 0`（见 4.1.1）。订单执行是唯一路径：`close[t]` 决策、`t+1` OHLC 撮合，支持限价、市价、保护性止损和 maker/taker 分费（见 4.1.3）；无滑点、无买卖价差、无市场冲击假设。
- 关键问题（v0.1 默认）：仓位降到 2% 以下后，免交易带会把目标设为当前漂移仓位，**无法真正清零**（`BTCPositionEnv.step` 的 no-trade band 分支）；组合 A 的 `threshold=0` 已消除该问题。

### 2.3 特征

- 默认 compact 集（`scripts/rl_btc_backtest.py:624-640`）：
  - 日线 10 个：`ret1, ret5, ret20, vol20, rsi14, macd_hist, bb_pctb, atr14, trend50, dd30`；
  - 日内 11 个：`ret1, ret1h, ret4h, ret1d, vol1d, rsi14, macd_hist, bb_pctb, atr14, trend5d, dd1d`。
- 完整日内 16 个另含 `vol_z, tod_sin, tod_cos, dow_sin, dow_cos`；可通过 `--features` 选择。
- 所有特征因果；z-score 只在训练集拟合。
- 特征集限定为 OHLCV 派生量；订单流、成交笔数结构、K 线形态 / 假突破 / 多尺度量能、阶段标签不参与默认训练。

### 2.4 评估证据

- walk-forward（`results/wf15m_*_seed42`，16 特征、100k 步）：
  - 2023：总收益 +35.30%，Sharpe 2.23，最大回撤 -7.85%；
  - 2024：+31.27%，Sharpe 1.40，最大回撤 -13.63%；
  - 2025：-6.22%，Sharpe -0.27，最大回撤 -16.18%；
  - 2026（至 12-10）：-12.32%，Sharpe -0.80，最大回撤 -20.43%；
  - 年化费用拖累约 4.8%–5.3%，换手约 47–53 倍 / 年。
- 特征消融（`results/feature_ablation_2026-12-11/`）：
  - 16 维对下一根 15m 收益的线性组合测试 IC -0.0068、R²≈0；
  - 单特征 IC 绝对值最大约 0.045（ret1）；
  - 去掉任何一组特征，Sharpe 变化在 ±0.065 内、逐 seed 符号混杂；
  - 所有消融臂 Sharpe 均低于同期买入持有 0.342；
  - 网络最依赖日历特征（仓位变化 0.245），而日历特征无预测力；`vol_z` 是单特征敏感度最高（0.1825）；
  - 同 seed 跨批不可复现，判断为 PPO + CPU 线程非确定性。

### 2.5 现状小结

- 当前模型不是“复杂动态模型”，而是一个低容量、低频、低换手的 beta 调节器。
- 主要瓶颈：信号弱、训练方差大、换手成本高、执行语义与目标风格不匹配。
- 模型复杂度不是当前的主要矛盾。

## 3. 核心诊断：策略语言错配

| 你的需求 | 当前实现 | 后果 |
|---|---|---|
| 识别未反转后快速出场 | 3% 平滑 + 每 8 根决策 + 2% 免交易带 | 满仓到空仓约 129 次决策 ≈ 10.7 天；且 2% 以下清不掉 |
| 支撑位限价抄底、跌破止损 | 仅 close→close 成交 | 无法表达挂单、止损、盘中触发 |
| 小止损、大止盈 | 单步 log 收益，风险中性 | 没有非对称风险、MAE、确认失败惩罚 |
| 先判阶段 / 试探强弱再跟随 | 无阶段标签、无主动买卖量 | 网络只能从单步收益里猜结构，样本效率低 |
| 稀有事件、少量机会 | bar-level Sharpe + 10 万步 | 评估被大量平庸 bar 稀释，事件级 edge 看不清 |

结论：应先把“策略语言”改成事件驱动状态机，再谈模型。

## 4. 优化路线

### 4.1 P0 执行层：先让策略能被表达

#### 4.1.1 纯参数可调（不改代码）

| 参数 | 改造前 | 组合 A（新默认） | 效果 | 代价 |
|---|---:|---|---|---|
| `--decision-interval` | 8 | 1 | 每根 bar 可决策，出场延迟从最多 8 根降到 1 根 | 换手 / 费用上升 |
| `--action-smoothing` | 0.03 | 1.0 | 一次决策到位，可立即清仓 | 进场也一步到位，费用上升 |
| `--rebalance-threshold` | 0.02 | 0 | 允许真正归零 | 小额调仓增多 |
| `--fee` | 0.001 | 0.0002 / 0.0005 | 改变成本假设，模拟 maker / 低费率 | 不改变行为，只改变经济性 |
| `--bar-minutes` | 15 | 5 | 决策粒度变细 | window / episode / MA / lookback 均按 bar 数，需手动缩放 |

2026-12-14 起 CLI 默认已切换为组合 A；上表“改造前”仅用于对照历史结果。

组合建议：

- 默认（组合 A，最快出场）：`--decision-interval 1 --action-smoothing 1.0 --rebalance-threshold 0`；
- 折中：`--decision-interval 1 --action-smoothing 0.5 --rebalance-threshold 0`；
- 保留低频但可清仓：`--decision-interval 8 --action-smoothing 1.0 --rebalance-threshold 0`。

注意：改这些参数会改变环境动力学，必须重新训练；不能拿旧模型直接推理。

#### 4.1.2 必须改代码

1. 非对称平滑：入场慢、出场快；风险退出 α=1。
2. 事件触发决策：跌破结构位、放量滞涨、确认失败立即决策。
3. 盘中成交：用 high / low 模拟限价 / 止损，部分成交与未成交概率。
4. maker / taker 分开计费；限价入场、市价止损的混合费率。
5. 结构化动作：`{flat, probe, add, trail, exit}`，或分层动作。
6. 完整状态机：空仓等待→试探→确认加仓→移动止损→退出。

#### 4.1.3 Phase 1 已实现（2026-12-14）

策略输出不变（仍为 `Box(0,1)` 的目标 BTC 权重），在 action 与会计之间插入确定性执行层 `src/strategies/execution.py`：

- 唯一执行路径：`close[t]` 决策，`t+1` 的 OHLC 撮合，结果不再一律按收盘价成交；
- 入场：默认 `--entry-order-type limit`，在决策收盘价下方 `--limit-offset-bps` 挂买单；`market` 则下一根开盘市价买入；
- 减仓 / 清仓：默认 `--exit-order-type market` 下一根开盘市价卖出；`limit` 则在决策收盘价上方 `--limit-offset-bps` 挂限价卖单；`--stop-loss-pct` > 0 时按 `avg_entry*(1-stop)` 维持一张保护性止损；
- 买卖方向都支持限价 / 市价：目标权重模式由 entry/exit 配置选择；显式订单模式用 `Order(side, kind, qty, limit_price=..., tag=...)`，通过 `OrderEngine.submit()` 或 `BTCPositionEnv.step_orders()` 提交。`tag` 必填且不能为空，是自由格式的审计标签，原样进入 `Fill.tag` 并在平仓成交时成为 `trades.csv` 的 `exit_reason`（引擎自己生成的订单用 `entry` / `exit` / `stop`）；订单簿的路由、覆盖与撤销只看槽位、买卖方向和订单类型，不依赖 `tag`。限价单必须给出正的 `limit_price`，市价单禁止携带价格；
- 订单生命周期（简化规则）：开仓方向（买单）都是日单，`t+1` 未成交自动撤销；平仓方向（卖单）不自动过期，限价卖单与止损单可跨 bar 挂起直到成交或被新单覆盖；平仓方向只有一个普通单槽位，限价 / 市价卖单不会同时存在，支持通过无参 `OrderEngine.cancel_exit()`（环境层用 `env.engine.cancel_exit()`）手工撤销当前平仓单；保护性止损不可手工撤销；
- 订单簿最多保留两笔单：一笔普通单（市价或限价，同一槽位新单覆盖旧单）和一笔止损单（新止损覆盖旧止损）；撮合优先级为止损单→市价单→限价单，止损触发后清掉同仓位的其他挂单，避免重复卖出；
- 市价单在下一根开盘直接按市价成交（未成交的剩余部分不保留）；若市价卖单尚未撮合，可在下一根 bar 撮合前用上述撤单接口撤销；显式订单模式同样支持撤销平仓方向的限价 / 市价卖单；
- 费用：`--maker-fee` / `--taker-fee` 分开；限价挂单成交付 maker，市价 / 止损 / 跳空穿价付 taker；
- 撮合优先级：先检查条件止损；若未触发，市价单在下一根开盘成交，最后撮合限价单；跳空按开盘价成交；
- 状态记录：`test_bars.csv` 增加 cash、btc_qty、avg_entry、realized/unrealized PnL、fill_count、maker/taker fee 列。

未实现：事件触发、非对称平滑、结构化动作、完整状态机、1m 盘中路径、移动止损、部分成交概率模型。

#### 4.1.4 验收标准

- [x] 满仓到空仓可在 N 根 bar 内完成：默认清仓是下一根开盘市价，N=1；若配置限价卖出，卖单会跨 bar 挂起直到触及、被覆盖或手工撤销，不保证 N=1 离场。
- [x] 每次交易有事件日志：`seed_<n>/data/trades.csv` 每笔连续多头一行，含入场/出场时间与均价、qty、pnl、return、fees、bars_held、MAE、MFE、n_fills、exit_reason；未平仓在 episode 结束按最后 close 标记为 `open / episode_end`。
- [x] 费用可按 maker / taker 分别设置。
- [x] 回测成交价不再一律用收盘价：按 t+1 OHLC 撮合。
- [x] 纯市价、零滑点时的权益路径可按下一根开盘价显式对账：`tests/test_execution.py` 断言数量、费用与权益。

### 4.2 P0 奖励与评估：从 bar-level 到 event-level

奖励建议：

- 入场后设置确认窗口 N 根；未确认则退出并给小惩罚；
- 事件回报 = 本段收益 − MAE 惩罚 − 时间成本 − 费用；
- 或用 CVaR / 回撤约束替代单步 log 收益；
- 空仓等待给机会成本，避免长期低仓位。

评估建议：

- 每年尝试次数、确认成功率、盈亏比、平均 MAE / MFE、确认所需 bar 数、假反转率；
- 每次事件的净收益（含双边费用）；
- 分 regime（趋势 / 盘整 / 高波动）统计；
- walk-forward、多 seed、block bootstrap；
- 与简单规则基线对比（放量下跌 + 缩量二次测试 + 突破小高点）。

已实现（2026-12-14，见 `src/strategies/reward.py` 与 `scripts/rl_btc_backtest.py`）：

- 按笔统计：胜率、平均/中位收益、盈亏比、期望、平均持仓 bar、平均 MAE/MFE、最优/最差交易；
- 多 seed：`--seeds 1,2,3` 每个 seed 独立训练到 `results/<run_id>/seed_<n>/`，父目录写均值 ± 标准差、逐 seed 表与聚合 `summary.json`；父 `summary.json` 为 `config / runs / aggregate`，单 seed 的 `results` 在 `seed_<n>/summary.json`，不与旧扁平结构兼容；
- block bootstrap：`--bootstrap 200 --bootstrap-block 0`（默认块长 n^(1/3)），给 total return / Sharpe / max drawdown 的 95% 区间；
- 费率与延迟敏感性：`--no-stress` 可关闭；默认重放 5bps/20bps 费率、+1 bar 延迟、+5bps 滑点四个场景；
- 奖励：`RewardConfig` 已改为可分解的 cost-aware 结构，逐 bar 记录 `reward_base / reward_turnover / reward_drawdown / reward_tail / reward_mae / reward_time / reward_ruin`。
  - 基础项：`10 × log1p(clip(net, net_floor, net_ceiling))`，默认 `net_floor=-0.999`。
  - 换手：`-λ_in × max(0, target - prev_weight) - λ_out × max(0, prev_weight - target)`；CLI 默认 `λ_in=0.02`、`λ_out=0.005`，出场更便宜。
  - 回撤：`-λ_dd × max(0, dd - dd_threshold)`，可选每 bar 持续期惩罚；默认关闭，阈值 20%。
  - 按笔：平仓时 `-λ_mae × max(0, -MAE)`、`-λ_time × max(0, bars_held - target_bars) / target_bars`；默认关闭。
  - 尾部：平仓时若本笔收益低于历史已平仓交易的分位阈值，`-λ_tail × (q - trade_return)`；窗口按笔数，默认 200 笔，默认关闭。
  - 爆仓：权益 ≤ `ruin_threshold × initial_cash` 时终止 episode，并加 `-ruin_penalty`；CLI 默认 10% / 5.0。
  - `summary.config.reward` 记录 `mode` 与全部系数；`test_bars.csv` 含各奖励分量。

### 4.3 P1 特征：把“两股力量”变成可计算量

优先补充：

- 主动买卖比：主动买入成交额 / 总成交额，滚动均值 / 分位；
- 成交结构：`quote_volume / trades`、trades 增速、大单代理；
- K 线形态：`CLV=(close-low)/(high-low)`、上下影线占比、实体 / 振幅；
- 试探与失败：假跌破、放量滞涨、缩量二次测试、支撑位触碰次数；
- 多尺度量能：1h / 4h / 1d 成交量分位与量比；
- regime：ADX、方差比、滚动自相关、布林带宽度分位、回撤持续期。

注意：

- 归一化改为滚动分位 / rank，降低非平稳影响；
- 默认 compact 集删掉了 `vol_z`，但置换实验显示它是最敏感单特征；建议做 A/B，不要一次性删掉；
- 特征数量控制在 8–12 个，避免 10 万步预算下过拟合。

### 4.4 P1 标签：因果阶段与事件样本

- 用因果 swing pivot / ZigZag（带确认延迟）或规则 + HMM 标注：
  `trend_up / trend_down / range / reversal_attempt / reversal_confirmed / failed_breakdown`。
- 为每次探底事件构造样本：入场时刻特征 → 未来 N 根 MFE / MAE、是否确认反转。
- 先训练反转确认分类器做入场过滤；RL 只负责仓位与退出。
- 所有标签只用 t 及之前信息，确认延迟显式建模，避免前视。

### 4.5 P2 模型：P0/P1 完成后再升级

- 因果序列编码器（TCN / GRU / 小 Transformer）替代展平 MLP；
- 分层策略：高层 regime / 是否试探，低层入场 / 加仓 / 止损；
- 多任务头：反转概率、波动率、阶段分类 + 策略头；
- 离线 RL / 监督预训练提升样本效率；
- ensemble / 不确定性驱动“未确认就退出”。

提醒：数据有限时，规则 / 监督模型 + 严格风控通常比端到端 PPO 更稳、更可解释。

### 4.6 数据与工程

- 抓取 1m / 5m 数据用于盘中确认与成交模拟；15m 继续做决策层；
- 保留主动买卖量与成交笔数字段；可叠加资金费率、持仓量、强平数据作为“被迫卖出 / 底部恐慌”代理；
- 特征计算重构成流式状态机，回测 / 实盘共用；
- 决策在 bar 收盘，成交在下一根开盘或盘中触发，避免收盘价成交的乐观假设。

## 5. 分阶段计划

| 阶段 | 时间 | 内容 | 交付物 | 验收 |
|---|---|---|---|---|
| Phase 0 | 1–2 天 | 执行语义、事件级指标、规则基线 | 改造后的 env / 回测、事件日志、基线报告 | 可快速清仓；事件指标可读 |
| Phase 1 | 3–5 天 | 量价特征、因果阶段标签、事件数据集 | 特征模块、标签脚本、数据集 | 标签无前视；特征 IC / 消融 |
| Phase 2 | 1 周 | 监督分类器 + 规则退出；与 PPO 对比 | 分类器、对比报告 | 事件级胜率 / 盈亏比 / 成本 |
| Phase 3 | 1 周 | 序列模型 / RL、1m 数据、maker 执行 | 新模型、walk-forward | 跨 regime 稳定；成本可控 |

## 6. 待确认问题（后续讨论）

1. 资金规模、最大回撤容忍、单笔风险上限？
2. 现货还是合约？是否允许杠杆 / 做空？
3. 只做 BTC 还是多币种？
4. 预期持仓周期、年交易次数？
5. “反转确认”的具体规则是什么？
6. 是否接受 1m / 5m 数据和合约衍生指标？
7. 目标评估区间与基准（买入持有 / 规则策略）？
8. 实盘执行方式（限价 / 市价、交易所、API 延迟）？

## 7. 附录

### 7.1 参数速查

- `--window`：观测窗口 bar 数（默认 32，15m 下 8 小时）；
- `--decision-interval`：每隔多少 bar 决策（默认 1）；
- `--action-smoothing`：每次向目标移动的比例（默认 1.0）；
- `--rebalance-threshold`：免交易带（默认 0.0）；
- `--fee`：单边费率（默认 0.001）；
- `--episode-length`：训练 episode bar 数（默认 2880）；
- `--gamma`：折扣因子（默认 0.998）；
- `--net-arch`：隐藏层（默认 128,128）；
- `--features`：特征子集（默认 compact）；
- `--seeds`：逗号分隔的随机种子（默认 42），每个 seed 独立训练并聚合；
- `--bootstrap` / `--bootstrap-block`：block bootstrap 次数与块长（默认 200 / 0=自动）；
- `--no-stress`：关闭费率 / 延迟 / 滑点敏感性重放；
- `--execution-delay-bars`：评估时动作延迟 bar 数（默认 0，仅评估，不参与训练）；
- `--reward-turnover-in` / `--reward-turnover-out`：非对称换手惩罚（默认 0.02 / 0.005）；
- `--reward-drawdown-penalty` / `--reward-drawdown-duration-penalty` / `--reward-dd-threshold`：回撤水平/持续期惩罚（默认关闭，阈值 20%）；
- `--reward-tail-penalty` / `--reward-tail-quantile` / `--reward-tail-window`：按笔尾部 CVaR，窗口单位为已平仓交易数（默认关闭 / 0.05 / 200）；
- `--reward-mae-penalty` / `--reward-time-penalty` / `--reward-target-bars`：按笔 MAE 与持仓时间惩罚（默认关闭）；
- `--reward-ruin-penalty` / `--reward-ruin-threshold`：爆仓惩罚与终止阈值（默认 5.0 / 10%）；
- `--reward-net-floor` / `--reward-net-ceiling`：log1p 前的净收益上下界（默认 -0.999 / 1.0）。

### 7.2 文件索引

- `scripts/rl_btc_backtest.py`：训练、评估、多 seed 聚合、stress/bootstrap、报告；
- `src/strategies/btc_env.py`：特征、缩放、环境、按笔交易日志；
- `src/strategies/reward.py`：奖励配置与逐 bar 分量分解；
- `src/strategies/execution.py`：订单、撮合、maker/taker 费用；
- `src/strategies/ppo_model.py`：PPO 确定性推理；
- `scripts/fetch_btc_usdt.py`：数据抓取与字段校验；
- `results/feature_ablation_2026-12-11/`：特征消融 / 置换证据；
- `results/wf15m_2026_seed42/` 等：walk-forward 结果；
- `AGENTS.md`：运行与实验约束。

### 7.3 术语

- MFE / MAE：最大有利 / 不利偏移；
- CLV：收盘位置值；
- regime：市场阶段 / 状态；
- maker / taker：挂单 / 吃单费率。

### 7.4 变更记录

| 版本 | 日期 | 变更 |
|---|---|---|
| v0.1 | 2026-12-14 | 初稿：现状诊断、P0/P1/P2 路线、待确认问题 |
| v0.2 | 2026-12-14 | CLI 默认改为组合 A（decision 1 / smoothing 1.0 / threshold 0），文档同步 |
| v0.3 | 2026-12-14 | 落地 trade_log/按笔指标、多 seed、block bootstrap、stress、R0/R1 RewardConfig |
| v0.4 | 2026-12-14 | 奖励改为 cost-aware：net floor、非对称换手、回撤水平/持续期、按笔 MAE/时间、按笔 CVaR、爆仓终止与惩罚；默认开启换手与爆仓项 |
