# Crypto Signal Classification

Terms used to describe market signals and exchange demo trading in this project.

## Language

**Signal**:
A market assessment classified as `LONG`, `SHORT`, or `NONE` for a particular instrument and candle timeframe.

**Research Label**:
A retrospective `LONG`, `SHORT`, or `NONE` assessment of a possible entry using Take Profit and allowed adverse movement, checked on later candles until both sides resolve; `label_end_time` records when that happened. It is a training target, whereas a **Signal** is a decision produced with information available at its decision time.

**Demo Account**:
An exchange-provided account funded with virtual assets, where the exchange processes orders and maintains positions.
_Avoid_: Local simulator

**Closed Candle**:
An OHLCV candle whose time interval has ended.

**Strategy**:
A decision method that uses market observations, news context, or both to produce a **Signal** for an instrument.

**News-driven Strategy**:
A **Strategy** in which an LLM assesses news context and selects the direction of a **Signal**, rather than only explaining another strategy's decision.

**Order**:
An instruction submitted to an exchange to enter, change, or exit market exposure.
_Avoid_: Position

**Position**:
The market exposure remaining after one or more **Orders** have been executed and before that exposure is fully closed.
_Avoid_: Active order

**Conditional Entry Order**:
An entry **Order** that becomes eligible for execution when its configured market-price trigger is reached. An untriggered conditional entry does not create a **Position**.

**Margin Budget**:
The configured USDT amount used with leverage to determine a planned entry's **Notional**, before fees and exchange quantity rounding.
_Avoid_: Position value

**Notional**:
The monetary size of an entry or **Position**; the planned entry value equals **Margin Budget** multiplied by leverage.
_Avoid_: Margin

**Risk Budget**:
The portion of a trade's **Margin Budget** designated as its planned loss at Stop Loss, before fees and slippage.
_Avoid_: Percentage price movement
