# Crypto Signal Classification

Based on the [ML Design Docs](https://github.com/eugeneyan/ml-design-docs).

## 1. Overview

This project gives LONG, SHORT, or NONE signals for BTC, ETH, and SOL USDT futures. It uses real market data and sends orders to a Bybit demo account. The main goal is to show the full MLOps process. Later stages add news, an LLM strategy, and an agent.

## 2. Motivation

The owner uses a CLI. Signals show data/model versions so results are easy to repeat.

Each strategy runs after each closed candle of its own timeframe. Wrong signals can lose demo money; NONE means no trade. Skip bad data.

## 3. Success metrics

| Type | Metric | Starting target or rule |
| --- | --- | --- |
| Business | Total trades, wins, losses, break-even trades | Report all counts; fewer than 30 trades is a small sample |
| Business | Win rate: wins / closed trades | Report with costs and reward/risk; no fixed 50% target |
| Business | Net return: `(final_equity / initial_equity - 1) * 100` | Goal above 0%; show start/end USDT equity and dates |
| Business | Maximum drawdown: largest fall from an equity peak | Goal at most 10%; state if equity includes open positions |
| Business | Profit factor: total profits / absolute total losses | Goal above 1; undefined when there are no losses |
| Business | Coverage: LONG/SHORT decisions / all decisions | Report by strategy and coin; link every order to a signal |
| Model | Macro-F1, precision/recall per class, confusion matrix | Match or beat the rule baseline on validation; report each coin |
| Model | Final test score | Test once after model choice; do not tune on test data |
| System | Repeat the same experiment | Same predictions; macro-F1 difference at most 0.0001 in the same environment |
| System | Speed, freshness, errors, alerts | Meet section 4 budgets; zero real-money orders |

Measure trades with demo records or an existing backtest tool. Include fees, funding, slippage, and the equity rule. Keep deposits/withdrawals at zero. Labels alone do not give trading results.

## 4. Requirements and constraints

### Functional requirements

| Caller and input | Action | Output |
| --- | --- | --- |
| Owner: `config.yaml` and credentials | Start one worker per exchange-coin pair | Worker logs; start with one worker |
| Worker: closed candles | Build features and run its strategy once per new candle | Typed LONG/SHORT/NONE signal |
| Runner: signal and risk settings | Check exchange state and send a valid demo entry | Order ID and response |
| Airflow: UTC time interval | Run `extract -> validate -> transform -> load -> quality_check` | Versioned data and feature table |
| Owner: training command | Compare models and register a candidate | Metrics, model, and version IDs |
| API caller: features | Run the selected model | Class, probabilities, model/feature version |
| News strategy: coin and time | Find news and choose a direction | Signal, short reason, source links; NONE if evidence is weak |
| Monitoring: old/current data | Check data, drift, and available labels | Report, metrics, and owner alert |

Each `TradingRunner` has one exchange, coin, and strategy. Bybit is primary; Binance needs separate tests. Use SDK adapters. The model picks direction, shared code sets levels, and adapters send orders.

Example settings: margin 20 USDT, leverage 10, risk 10% of margin, TP/SL ratio 2. Position value is `margin_usdt * leverage`. Planned loss is `margin_usdt * risk_pct / 100`. SL distance from entry is `risk_pct / (100 * leverage)`; TP distance is twice this. Fees and slippage can change the loss. Assume one-way positions and manual account setup.

Strategies use market entries; adapters may support other types. Open positions/active entries block new entries. Old conditional orders may still trigger. Use one Bybit account and one worker per pair; no second launcher or manual trades on that pair.

### Non-functional requirements

| Area | Starting assumption |
| --- | --- |
| Load | At most 3 pairs; up to 3 ML predictions/minute; test replay at 1 request/second |
| Freshness | Skip a decision if the needed closed candle is over 2 minutes late |
| Batches | Closed UTC daily Airflow intervals; output rows belong only to the requested day; RSS every 15 minutes |
| Batch time | Normal batch under 5 minutes; first two-year download under 2 hours |
| Speed | ML p95 at most 500 ms; LLM p95 at most 60 seconds; exchange timeout 10 seconds |
| Availability | At least 99% successful internal predictions in a 2-hour demo, excluding failure tests |
| Failure | No order on invalid/unready inference; unknown order result stops that worker |
| Repeatability | Save code/data/feature/label versions; repeat batches add 0 duplicate rows |
| Changes | Public settings come from `config.yaml`; credentials come from `.env` or environment variables |
| No labels yet | Check drift every 5 minutes on the last 10 minutes of requests; check quality only on rows whose labels have matured |
| Alerts | Email the owner within 2 minutes after the drift job reports a crossed threshold |
| Resources | Training under 30 minutes on CPU; Minikube 4 CPUs/6 GiB; other containers up to 8 GiB; files up to 20 GiB |
| API budget | USD 10/month for attended LLM experiments, plus any existing subscription |

## 5.1 Problem statement

Classify each possible entry as LONG, SHORT, or NONE. Use logistic regression for classes, not for a future price. A fixed-time price forecast was rejected because the app needs signals.

### LLM component (Stage 3)

The news strategy does the same task with an LLM: given a news item at its publication time, it returns the affected coin, LONG, SHORT, or NONE, and a one-sentence reason. It is independent of the Lab 2 models and is scored with the same macro-F1. Retrieval adds context: the item is embedded and the nearest chunks published before it go into the prompt.

The main corpus is `data/news/eval.jsonl`: 100 real crypto news items from January 2024 to December 2026, paraphrased with source URLs, each with an editorial reference asset and direction (13 LONG, 12 SHORT, 75 NONE) and an optional event group. The same file is the evaluation set; the labels are never sent to the model. A second corpus is snapshots of the public [CoinDesk RSS](https://www.coindesk.com/arc/outboundfeeds/rss/) feed: title and summary only, kept in DVC because the text belongs to the publisher.

### Historical labels

Three durations are separate. The **timeframe** is the candle size a strategy decides on. The **lookback** is how much past history its features read. The **position lifetime** lasts until the exchange closes the position at SL or TP. The timeframe and the batch never close a position, and no fixed time after the signal does either.

Each strategy sets its own timeframe and lookback in `config.yaml` as durations, for example `PT15M` and `PT24H`. A decision happens at the close of a timeframe bar and uses only bars closed by then, from `decision_time - lookback` to `decision_time`. Timeframe bars are built from the 5-minute base candles, so a timeframe must be a multiple of 5 minutes. Smaller candles need their own download; they are never invented.

The entry price `e` is the open of the first 5-minute candle after the decision. Research SL is 1%, TP is 3%, and the allowed move against the trade is 0.5%. These label settings are defined once in `config.yaml`.

> [!NOTE]
> The 1% SL is the trade's research stop level. The stricter 0.5% rule selects smoother entries for training. A trade can reach TP without hitting SL and still receive NONE if it fails this extra filter.

Labels check the following 5-minute candles until each side is resolved or the history ends. There is no fixed label horizon.

1. LONG: price reaches `e * (1 + TP)`, and the lowest price up to that first TP candle stays at or above `e * 0.995`.
2. SHORT: price reaches `e * (1 - TP)`, and the highest price up to that first TP candle stays at or below `e * 1.005`.
3. NONE: both sides are already rejected, because each crossed its 0.5% limit before its TP.

Check the whole TP candle. We cannot know which price came first inside one 5-minute candle. Reject the label if that candle also crosses the 0.5% limit. This may reject some good trades, but avoids guessing. Both directions cannot pass these rules.

> [!IMPORTANT]
> A missing base candle or the end of history before a side resolves means an unknown label. Exclude these rows; do not mark them NONE. Future prices are only for labels, never features.

Each labeled row stores `label_end_time`: the close of the last candle needed to decide its class. On the Stage 2 history of three coins with 15-minute decisions and a 3% TP, 209,603 rows get a label. They resolve in a median of 7 hours; 95% resolve within 46 hours and the longest takes 10.6 days. Classes are NONE 70.9%, SHORT 14.8%, and LONG 14.3%.

The 1% research SL never changes a label: the 0.5% limit rejects an entry before the SL is reached. It is kept as the research stop level, matching 10% margin risk at 10x leverage. Keep research labels fixed when users change live risk settings.

## 5.2 Data

Use [Bybit OHLCV](https://bybit-exchange.github.io/docs/v5/market/kline) for BTCUSDT, ETHUSDT, and SOLUSDT perpetual futures: category `linear`, interval 5 minutes, through `pybit`. `crypto-ingest` downloads the two-year history as Parquet; the Airflow `market_data` DAG fetches one UTC day per run. Fields: exchange, coin, UTC candle-open time, open, high, low, close, volume, turnover. Check product type with [instrument metadata](https://bybit-exchange.github.io/docs/v5/market/instrument). Do not mix Binance into the first training dataset.

| Data check | Plan |
| --- | --- |
| Time axis | Real 5-minute base timestamps; 5-minute candles need 5x fewer Bybit requests than 1-minute ones and build any timeframe that is a multiple of 5 minutes |
| Batch grain | One UTC day per Airflow run, keyed on the run's data interval, never the wall clock: 288 base candles per coin |
| History | `[2024-11-01, 2026-11-01)` UTC; two years, up to 630,720 rows across three coins |
| Missing history | Retry the interval or use a verified official archive. If gaps remain, agree a smaller complete period and report the change |
| Label delay | No fixed delay: a row gets its label once both sides resolve, in a median of 7 hours and 95% within 46 hours (section 5.1). The daily batch downloads later days until the day's labels resolve; unresolved rows keep an empty label |
| Data version | DVC hash of `data/raw`: `a8ad6d30a579693a1d0852f9e6a20e12.dir` (3 files, 25,028,986 bytes) on the MinIO remote `s3://dvc/raw`; `make data-pull` retrieves it on a clean clone. The dataset is under 200 MB, so it is not sampled |
| Text corpus | Labeled news set in Git (main) and [CoinDesk RSS](https://www.coindesk.com/arc/outboundfeeds/rss/) snapshots in DVC; each item keeps ID, title, text, URL, publication and collection time; runs log the corpus SHA-256 |

Save raw data as Parquet and track it with DVC in MinIO-compatible storage. Training rebuilds its rows from that raw version with the shared feature and label code, so the DVC hash and the Git commit identify the training data. The pipeline loads candles and features into the `warehouse` PostgreSQL database; `features` is keyed by coin, strategy, `feature_version`, and decision time. A rerun deletes and inserts the same day, so it adds no duplicates. MLflow records split bounds, row counts, and label settings with each run. Keep the full two-year dataset.

Check timestamps, duplicates, missing bars, positive finite prices, nonnegative volume, and valid OHLC bounds. A bad batch fails. Keep the last good dataset/model and rerun the failed interval. Do not invent missing prices. Save a raw version after validation and a training version after processing.

RSS has recent items, not two years of news. Start with 100 real items and 30 evaluation questions with document IDs and answers. If needed, import a historical corpus with clear sources and suitable usage rights. Only retrieve text published and available by the decision time. A text collected today does not prove it was available in the past.

X/Twitter and Telegram are useful alternatives. X has [search](https://docs.x.com/x-api/posts/search/introduction) and [paid API access](https://docs.x.com/x-api/getting-started/pricing). Telegram history can use [Telethon](https://docs.telethon.dev/en/stable/) and [iter_messages](https://docs.telethon.dev/en/stable/modules/client.html#telethon.client.messages.MessageMethods.iter_messages). Check [Telegram API terms](https://core.telegram.org/api/terms) and [content-use terms](https://telegram.org/tos/content-licensing): public posts are not automatically allowed for AI indexing/use. These collectors are outside the RSS MVP.

## 5.3 Techniques

Compare the majority class from train, a simple rule, and one [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html) model for all coins with balanced class weights. Rule: LONG if EMA(12) is above EMA(26) by over `train.rule_margin_pct` (0.1%) of close; SHORT if below by over that margin; otherwise NONE. A neural network is optional future work.

| Feature | Calculation | Training source | Serving-time source |
| --- | --- | --- | --- |
| Returns | Price changes over 1, 4, 16 bars | Raw DVC candles or `warehouse.features` | Windowed aggregate: the shared feature function on the last `lookback` of closed Bybit candles fetched at decision time |
| Candle shape | `(close-open)/open`, `(high-low)/close` | Same | Same window, latest closed bar |
| Trend | EMA(12)/close - 1, EMA(26)/close - 1 | Same | Same window; EMAs start at its first bar |
| Volatility | Standard deviation of 16 returns | Same | Same window |
| Relative volume | Volume / 16-bar mean - 1; reject zero mean | Same | Same window |
| Coin ID | One-hot coin code | Row symbol | The request itself: the worker's coin |

Use one shared feature function in ETL, training, and serving, with the strategy settings as parameters. EMAs start at the first bar of the lookback window, so a batch row equals the same window computed alone at serving time. Exclude rows whose lookback window has a gap or too few bars. Fit scaling on train data only. Save preprocessing with the model, feature order, feature version, timeframe, lookback, and label settings, and log them in MLflow. A model never runs on another feature configuration: a mismatch makes the service unready. No separate feature-store service is needed; the optional Feast step was skipped because one shared function already gives point-in-time correct windows.

For Stage 3, compare LLM-only (`top_k=0`) and RAG. Chunks are word windows (120 words, 20 overlap) embedded with `sentence-transformers/all-MiniLM-L6-v2` on CPU (384 dimensions) into a pgvector table in the `warehouse` database; search uses cosine distance and only news published by the decision time. The LLM is `openai/gpt-oss-20b` on Groq through its OpenAI-compatible API, temperature 0, JSON replies, low reasoning effort. All of these live in the `news` and `llm` sections of `config.yaml`; the key is in `.env`; prompts are files whose SHA-256 is logged on every run. Every evaluation case is an MLflow trace linked to its run, with retrieval, model, and judge spans and token counts; the reference label, trade credit, and judge score are attached to it as assessments. The Stage 5 agent writes its traces to the same MLflow server.

For Stage 5, one agent may call `retrieve(query)` and the deployed `predict`. `predict` takes an asset and sends the newest warehouse feature row of that asset to the ML service, because a language model must not invent feature values. A news signal does not need ML agreement or an ML call every time. Each run has a fixed `as_of`, so retrieval and features never look past it. Limit each run to 6 model calls, 6 tool calls, and 60 seconds: every task in the evaluation set needs at most 3 model calls and 2 tool calls, the evaluation used 2.25 model calls on average and 4 at most, and 6 leaves room for retries of a failing tool. On weak evidence or budget limits, return NONE with a reason. The agent cannot send orders, change risk, or promote models. Treat news as data, not instructions. The agent is a plain Python loop over Groq's native tool calling (`tool_choice="required"`, with `finish` as the tool that ends a run); the [agent README](../src/cryptosignal/agent/README.md) has the details.

## 5.4 Experimentation and validation

Use the same UTC split for all coins:

| Split | Interval | Use |
| --- | --- | --- |
| Train | `[2024-11-01, 2026-05-01)` | Fit model and preprocessing |
| Validation | `[2026-05-01, 2026-08-01)` | Choose settings and compare models |
| Test | `[2026-08-01, 2026-11-01)` | Final test only |

Keep a row in a split only if its decision time and its `label_end_time` both fall inside that split. This removes training rows whose labels use validation data, without a fixed margin. Features may use earlier history, never future data. Do not randomly split or change validation/test class ratios. Class weights may use train data only.

`crypto-train` logs macro-F1 per split and per coin, seed, strategy and label settings, split bounds, row counts, the requirements exported from `uv.lock`, and the tags `git_commit` and `dvc_data_hash` in MLflow. Compare candidates on validation, then test once. Keep poor results too. The owner chooses the serving alias manually with `make train ALIAS=champion`. `make reproduce RUN=<run_id>` retrains a run from its commit and DVC data version and fails if validation macro-F1 differs by more than 0.0001.

Stage 3: 100 labeled news items, 42 of them with a paraphrased retrieval question whose only relevant document is that item. Each `make news-eval` run logs hit rate and MRR at the run's top-k, macro-F1 of the direction, a trade score (half credit for the right direction on another coin), an LLM-judge score (1 if the reason is supported by the news it was given; versioned judge prompt), tokens, cost, and p50/p95 over all decision calls. Vary top-k over 0, 1, 3, and 5 with everything else fixed. The index stores the corpus SHA-256, and evaluation refuses an index built from another corpus. Stage 5: at least 10 tasks, refusal and budget-exhaustion cases, two evaluation runs, and traces using both tools. Good retrieval does not prove trading profit.

## 5.5 Human in the loop

The owner starts training, reviews results, and promotes a model with `make promote VERSION=<n>`: the alias `champion` moves to that version, the old one becomes `previous`, its drift reference is built, and the ML service restarts without a rebuild. Grafana emails every alert to the owner (`ALERT_EMAIL` in `.env`). In the first ten minutes the owner opens the Grafana dashboard, checks which feature and model version drifted and whether the request log and the ETL day behind it look normal, then keeps the model, promotes another version, or retrains. These steps are in the [serve README](../src/cryptosignal/serve/README.md).

The Stage 5 agent may, without a human, answer a question, search the news, fetch a model prediction, and draft a signal with its reason and sources. It may not place, change, or close orders, change risk or position size, promote or roll back models, or answer for assets other than BTC, ETH, and SOL; such a task ends with status `cannot` and signal NONE. The boundary is enforced in code, not only in the prompt: the model is offered only the allowlisted tools in `agent.tools` plus `finish`, none of which can act on orders or the registry, and `run_agent` in `src/cryptosignal/agent/loop.py` stops a run with `tool_not_allowed` on any other tool name. A drafted signal is advice for the owner; nothing the agent says reaches the exchange.

Orders are automatic after the owner starts the runner. Ctrl+C stops workers, not exchange orders or positions. Close those in the demo UI. Log a failed worker; keep others running. Retraining stays manual. The one automatic action is the Stage 4 stretch goal: the `relative_volume` drift alert moves `champion` back to `previous` once per alerted version. A rollback restores the last known good model but does not remove the input drift; the owner still investigates the data.

## 6.1 High-level design

These diagrams show the components; the first two include parts still planned. External APIs belong to their providers.

### System context

```mermaid
flowchart LR
    Market["Bybit / Binance market APIs"] -->|"Closed OHLCV candles"| System["Crypto Signal Classification"]
    Outcomes["Bybit later historical OHLCV"] -->|"Label evidence: TP and adverse movement"| System
    RSS["CoinDesk RSS publisher"] -->|"News text, URL, publication time"| System
    Owner["Project owner / CLI"] -->|"Configuration, training, model promotion"| System
    System -->|"Signals, versions, evaluation reports"| Owner
    System -->|"Demo order requests"| Demo["Bybit Demo account"]
    Demo -->|"Orders, positions, fills, equity"| System
    System -->|"Prompt and retrieved public context"| Provider["Groq or ChatGPT-plan provider"]
    Provider -->|"LLM decision / tool requests"| System
    System -->|"Grafana alert email"| Inbox["Owner inbox"]
```

### Seven-layer data flow

```mermaid
flowchart TB
    subgraph L1["1. Data ingestion"]
        Ingest["Airflow DAG market_data: daily Bybit batch + RSS collector"]
    end
    subgraph L2["2. Preprocessing and transformation"]
        Gate["QUALITY GATE: validate + quality_check tasks"]
        Version["DVC VERSION POINT: data/raw Parquet on MinIO s3://dvc/raw"]
        Transform["cryptosignal.dataset: features + labels; normalized RSS"]
        Gate --> Version --> Transform
    end
    subgraph L3["3. Feature store layer: offline and online paths"]
        Offline["OFFLINE: warehouse.features (feature_version) + DVC raw Parquet"]
        Online["ONLINE: shared feature function on closed exchange candles"]
        StoreNote["Separate online feature store: not needed for one source/model"]
        Corpus["RSS corpus -> pgvector index"]
    end
    subgraph L4["4. Training pipeline"]
        Train["crypto-train (manual): majority, EMA rule, LogisticRegression"]
        Evaluate["Temporal validation, macro-F1 and lineage"]
        Train --> Evaluate
    end
    subgraph L5["5. Registry and deployment"]
        Registry["MLflow: signal-classifier@champion, artifacts on MinIO"]
        Deploy["Owner promotes alias; FastAPI service restarts"]
        Registry --> Deploy
    end
    subgraph L6["6. Inference"]
        Features["Typed current features"]
        Predict["FastAPI ML /predict"]
        News["News strategy: retrieval + thin FastAPI LLM service"]
        Runner["TradingRunner: typed signal -> deterministic levels -> demo adapter"]
        Features --> Predict --> Runner
        News --> Runner
    end
    subgraph L7["7. Monitoring and manual retraining feedback"]
        Reports["Evidently: drift, data quality, matured label quality"]
        Metrics["Pushgateway -> Prometheus -> Grafana"]
        Traces["MLflow: LLM / retrieval / agent traces"]
        Alerts["Grafana alert rules -> email -> owner review"]
        Reports --> Metrics
        Reports --> Alerts
    end
    Ingest --> Gate
    Transform -->|"TRAINING PATH"| Offline
    Transform -.->|"SERVING PATH: same feature version"| Online
    Transform --> Corpus
    Offline --> Train
    Evaluate --> Registry
    Online --> Features
    Deploy --> Predict
    Corpus --> News
    Predict -->|"Inputs, predictions, timestamps"| Reports
    Offline -->|"Reference window and matured labels"| Reports
    News --> Traces
    Predict -->|"Direct /metrics scrape"| Metrics
    Alerts -.->|"Owner manually triggers training"| Train
```

Training uses stored features and future labels. Serving uses current features from the same code. Validate before the raw DVC version; check processed data again before release. Monitoring uses real API request logs, not hand-edited test files.

### Retrieval pipeline (Stage 3)

```mermaid
flowchart LR
    subgraph Ingest["make news-index"]
        Corpus["data/news/eval.jsonl\nor RSS snapshot"] --> Chunk["Chunk: 120 words, 20 overlap"]
        Chunk --> Embed["Embed: all-MiniLM-L6-v2 (CPU)"]
        Embed --> Index["pgvector table news_chunks\nwarehouse database"]
    end
    Config["config.yaml: news + llm sections"] -.-> Chunk
    Config -.-> Embed
    Config -.-> Retrieve
    subgraph Query["make news-eval"]
        Question["News item: title, text, publication time"] --> Retrieve["Retrieve top-k published before it"]
        Index --> Retrieve
        Retrieve --> LLM["Groq openai/gpt-oss-20b\nprompts/news_signal.md (hashed)"]
        LLM --> Answer["Coin + signal + reason"]
        Answer --> Judge["Judge: prompts/judge.md (hashed)"]
        Judge --> Run["MLflow run: params, hashes, metrics, tokens, cost, latency"]
    end
```

### Deployment (Stage 4)

```mermaid
flowchart TB
    Owner["Owner: make up, make replay, make promote"] -->|"kubectl exec: replay rows"| ML
    subgraph Cluster["Minikube 1.33.1, Kubernetes 1.30.0, namespace cryptosignal"]
        ML["ml-service: Deployment + Service\nimage cryptosignal-ml:<commit>\n/predict, /health/ready, /metrics"]
        News["news-service: Deployment + Service\nimage cryptosignal-news:<commit>\n/decide, /health/ready, /metrics"]
        Tracker["mlflow: Deployment + Service\nregistry, alias champion"]
        Drift["drift-monitor CronJob, every 5 minutes\nEvidently, image cryptosignal-ml:<commit>"]
        Push["pushgateway"]
        Prom["prometheus"]
        Grafana["grafana: dashboard + alert rules\nbuilt-in Alertmanager"]
        Config["ConfigMap: config.yaml\nSecret: keys from .env"]
        Stores["Services without selectors:\npostgres, minio"]
        ML -->|"load models:/signal-classifier@champion"| Tracker
        ML -->|"request log"| Stores
        News -->|"pgvector search"| Stores
        Tracker --> Stores
        Drift -->|"window + reference"| Stores
        Drift --> Push
        Prom -->|"scrape /metrics"| ML
        Prom --> News
        Prom --> Push
        Grafana -->|"query"| Prom
        Grafana -->|"webhook: rollback"| ML
        Config -.-> ML
        Config -.-> News
        Config -.-> Drift
        Config -.-> Grafana
    end
    subgraph Compose["Docker Compose on the minikube Docker network"]
        PG["PostgreSQL + pgvector: mlflow, warehouse"]
        Minio["MinIO: mlflow, dvc buckets"]
        Airflow["Airflow: market_data DAG"]
    end
    Stores --> PG
    Stores --> Minio
    Airflow --> PG
    News -->|"HTTPS"| Groq["Groq API: openai/gpt-oss-20b"]
    Grafana -->|"SMTP email"| Inbox["Owner inbox"]
```

Images are built by the host Docker from the repository with the tag equal to the short commit (`-dirty` when the tree has uncommitted changes) and loaded with `minikube image load`. PostgreSQL and MinIO stay in Compose, attached to Minikube's Docker network by `compose.minikube.yaml`; the cluster reaches them through Services without selectors and EndpointSlices that `make deploy` fills with their addresses. In AWS terms: EKS for the cluster, ECR for images, RDS and S3 for the stores, Amazon Managed Prometheus and Grafana for monitoring, and SES for the email.

### Agent loop (Stage 5)

```mermaid
flowchart LR
    Owner["Owner: make agent-ask, make agent-eval"] --> Task["Task + as_of"]
    Task --> Model["Groq openai/gpt-oss-20b\nprompts/agent.md (hashed)\ntool_choice required"]
    Model --> Check{"Tool call"}
    Check -->|"retrieve"| Retrieve["pgvector news search\npublished before as_of"]
    Check -->|"predict"| Predict["Warehouse features before as_of\n-> ml-service /predict\n(kubectl port-forward)"]
    Check -->|"finish"| Answer["answered or cannot:\nasset, signal, reason, sources"]
    Check -->|"not allowlisted"| Refuse["Stop: tool_not_allowed"]
    Retrieve --> Budget{"Within 6 model calls,\n6 tool calls, 60 s?"}
    Predict --> Budget
    Budget -->|"yes: tool result"| Model
    Budget -->|"no"| Stop["Stop: budget reason,\nsignal NONE"]
    Answer --> Trace["MLflow trace: every call, input, output,\ntokens, cost, time, stop reason"]
    Refuse --> Trace
    Stop --> Trace
```

The budget is checked before every model call and every tool call; the diagram shows it once. A tool error goes back to the model as text, and the prompt allows two retries before `cannot`.

## 6.2 Infra

| Component | Local | AWS example / managed alternative |
| --- | --- | --- |
| Runtime | CLI workers | EKS containers |
| Data/files | DVC + MinIO-compatible storage | S3 |
| Tables/vectors | PostgreSQL + pgvector | RDS PostgreSQL; OpenSearch vector alternative |
| Workflows | Airflow LocalExecutor | MWAA; SageMaker Pipelines alternative |
| Tracking/registry | MLflow + PostgreSQL + object files | MLflow on EKS; managed SageMaker MLflow alternative |
| Image registry | Host Docker, loaded into Minikube | ECR |
| Agent | Python loop over Groq tool calling, traces in MLflow | Bedrock Agents; SageMaker MLflow alternative for traces |
| ML and LLM APIs | FastAPI on Minikube | EKS |
| Drift checks | Evidently scheduled job | EKS CronJob; SageMaker Model Monitor alternative |
| Metrics | Prometheus, Grafana, Pushgateway | Managed Prometheus/Grafana; Pushgateway on EKS |
| Traces | MLflow tracing | MLflow on EKS; SageMaker MLflow alternative |
| Alerts | Grafana alerting, email over SMTP | Managed Grafana alerting; SES or SNS delivery |
| LLM | External Groq or ChatGPT plan | Same provider; Bedrock alternative |

The current `compose.yaml` defines PostgreSQL 16.11, MinIO-compatible `pgsty/silo:RELEASE.2026-09-16T00-00-00Z`, and MLflow 3.16.1. MLflow uses PostgreSQL for metadata and proxies artifacts to the `mlflow` bucket. DVC 3.67.1 with dvc-s3 3.3.0 uses the `dvc` bucket through the committed remote config. Named volumes keep both stores. Dockerfiles, the MLflow start script, and the PostgreSQL init script are in `infra/`.

Compose also runs Airflow 3.3.1 (`airflow standalone`, LocalExecutor) with its metadata in an `airflow` database. A PostgreSQL init script creates the `airflow` and `warehouse` databases on the same server when the volume is new, and MLflow creates the `mlflow` and `dvc` buckets at startup, so no one-shot containers remain. The `market_data` DAG runs `extract -> validate -> transform -> load -> quality_check` once per UTC day, keyed on the run's data interval. `load` deletes and inserts the day in one transaction in the `candles` and `features` tables; `features` is keyed by coin, strategy, `feature_version`, and decision time. A clean clone retrieves the data with `make data-pull`; this was checked on 2026-12-12. In Stage 4, the ML and LLM services, MLflow, Prometheus, the Pushgateway, Grafana, and the drift CronJob run in Minikube; LLM inference stays on Groq outside it, and the stores stay in Compose.

`config.py` loads `config.yaml` and `.env` into typed fields; future credentials use `SecretStr`. In Stage 2, `.env` holds only the MinIO keys that Compose and DVC read. Environment variables override `.env`, which overrides YAML. Keep `CSS_` and `__` nesting for overrides. Commit `config.yaml` and safe `.env.example`; never commit `.env`. Kubernetes mounts `config.yaml` from a ConfigMap and reads the keys from a Secret that `make deploy` creates from `.env`; only service addresses differ, as `CSS_` variables in the Deployments. Keep prompts in Git and log their hashes.

## 6.3 Performance

Daily batches make data easy to check and repeat; a batch for three coins takes about 10 seconds. Training starts manually and takes about 30 seconds on CPU. Workers poll each minute and use live closed candles, so they do not wait for the daily data pipeline.

The LLM runs on the Groq API rather than locally. An API needs no GPU and gives a fast hosted model, but costs money per token, sends the prompt and news to a third party, and can change the model behind a name. Self-hosting with vLLM on the owner's RTX 5050 (8 GB) would keep data local and cost only electricity, but limits the model to about 1–3 billion parameters with 4-bit quantization and needs GPU setup. The corpus is public news, so privacy does not decide it. Measured on 100 decision calls per run: p50 0.29–0.37 s and p95 0.53–0.84 s for top-k 0 to 5, well inside the minute between worker decisions.

Start with at most 3 workers and 12 LLM decisions/hour. Six calls per decision gives up to 72 LLM requests/hour. Use attended experiments within the provider budget. Keep the last processed candle in memory; a restart can revisit it.

Measured in Minikube on 2026-12-16 (section 7.3): the ML service answers `/predict` in p50 18 ms and p95 31 ms over two replayed days, far inside the 500 ms budget; the LLM service answers `/decide`, retrieval and the Groq call included, in p50 0.96 s and p95 1.34 s over 12 calls, inside the 60 s budget. `make up` brings the whole system up on a fresh clone, from no cluster, in 354 s.

## 6.4 Security

Only the owner and internal services may call APIs. Expose local ports on localhost; use ClusterIP/port-forwarding in Minikube. Public access needs a separate design. Trading uses demo endpoints only.

In the local Stage 2 stack, PostgreSQL trusts local connections without a password and Airflow lets everyone in as admin. This is safe only because every port listens on `127.0.0.1`; a shared host needs passwords and login. MinIO keys stay in the untracked `.env`.

Keep credentials out of Git, images, data, and traces. `SecretStr` hides normal output but does not encrypt `.env`. Give keys only needed permissions. Keep OAuth sessions in protected local storage. News cannot change tool access, risk, credentials, or model aliases.

## 6.5 Data privacy

Use public candles and publisher text/URLs, not user profiles. Stage 2 stores only public Bybit market data in DVC, the warehouse, and MLflow; model artifacts hold the fitted pipeline and package list, never keys. Send only needed public data to the LLM, without account IDs or secrets. Check rights for imported text.

Keep research data/models for the course plus 90 days. Keep request logs, traces, demo exports, and monitoring history for 30 days. Remove credentials when an account is disconnected.

## 6.6 Monitoring and alarms

The ML service logs every request to the warehouse table `predictions`: service time `received_at`, candle `decision_time`, symbol, strategy, feature version, the nine features, the prediction, and the model version. Both services expose `/metrics` (request counts by outcome, latency histograms, LLM tokens, lost log rows), which Prometheus scrapes every 15 seconds.

The Kubernetes CronJob `drift-monitor` runs every 5 minutes. It takes the requests received in the last 10 minutes, splits them by model version, and compares each part with that version's reference: 5,000 rows of its own training split, rebuilt from the DVC data version on its run, with its own predictions. Evidently's `DataDriftPreset` scores each feature (normed Wasserstein distance, because the reference has more than 1,000 rows), the share of drifted features, and the prediction drift (Jensen-Shannon distance); macro-F1 is added once 100 labels in the window have matured. A version with fewer than 100 rows in the window is not scored: the one-row window left by the smoke request of `make up` scored 1.57 on `relative_volume` and fired a false alert. The job pushes these, the row counts, and its last-success time to the Pushgateway, replacing its group so versions that left the window disappear. Grafana shows them next to the service metrics on the `Cryptosignal services and drift` dashboard. The [monitor README](../src/cryptosignal/monitor/README.md) lists every metric.

Grafana-managed rules evaluate every minute, and Grafana's built-in Alertmanager emails the owner (`ALERT_EMAIL`, SMTP settings in `.env`):

| Alert | Rule | Why |
| --- | --- | --- |
| Input drift on `relative_volume` | Drift score above 0.2 for any served model version | See the threshold paragraph below; also triggers the rollback webhook |
| Drift job stopped reporting | Last success older than 900 s for 5 minutes | Three missed runs; alerts on the data, not on the job status |
| No served requests | Zero rows in the window for 1 hour | An empty window means the services wrote nowhere |

The threshold is set on `relative_volume` because its consumer is the trading worker, and a broken volume feed (a unit change, duplicated candles) shows up there while the model keeps answering. The other features cannot carry a fixed threshold: one replayed day is one market regime, and against an 18-month reference their scores on six unchanged days ranged from 0.09 to 0.72, so Evidently's default 0.1, or any share-of-columns rule, would fire every day (the drifted share was 0.78 to 1.0 on every clean day). `relative_volume` is volume divided by its own recent average, so regimes barely move it: 0.04 to 0.19 on the same six days. Doubling it in 30% of the rows raised it to 0.20 to 0.26 on all six days, while a 1.5× shift reached only 0.11 to 0.22 and would be missed on five of six. A threshold of 0.2 gave no false alarm on the six clean days but leaves a margin of only 0.01 above the worst clean day (2026-10-30), so a busier day may fire one; a false alarm costs the owner ten minutes of checking, while a missed feed error means every signal for every coin is computed from wrong inputs until someone notices. Six days is a small sample; the rate will be revisited after more ETL days.

Service errors and latency are on the dashboard; they get alert rules when the workers send live traffic. Evidently HTML reports are not stored yet.

## 6.7 Cost

Local use has no AWS bill. The cloud example uses Ireland, 730 hours/month, On-Demand Linux, two `m6i.xlarge` nodes, EKS, single-AZ RDS, MWAA Small, and managed metrics.

[AWS Calculator](https://calculator.aws/#/createCalculator/ec2-enhancement), checked 2026-11-30: two EC2 instances at 100% use cost USD 312.44/month. Other lines use official rates. This is a worksheet, not a saved full-stack quote. No free credits.

| AWS item | Monthly input and rate | Estimated USD/month |
| --- | --- | ---: |
| EKS control plane | 730 hours × USD 0.10 | 73.00 |
| EC2 EKS workers | 2 × 730 hours × USD 0.214 for `m6i.xlarge` | 312.44 |
| MWAA Small | 730 hours × USD 0.49 | 357.70 |
| RDS PostgreSQL | `db.t4g.small`: 730 × USD 0.035, plus 20 GB gp3 × USD 0.127 | 28.09 |
| S3 Standard | 20 GB × USD 0.023 | 0.46 |
| Worker EBS and snapshots | 100 GB gp3 × USD 0.088 + 20 GB snapshot × USD 0.05 | 9.80 |
| Managed Grafana | 1 Editor × USD 9 | 9.00 |
| Managed Prometheus | 2,000 active series every 30 seconds: 175.2 million samples × USD 0.90/10 million, plus 1 GB storage and 1 billion query samples | 15.90 |
| NAT gateways | 2 × 730 hours × USD 0.048 + 10 GB processing × USD 0.048 | 70.56 |
| Application Load Balancer | 730 × (USD 0.0252/hour + 1 LCU × USD 0.008/hour) | 24.24 |
| Public IPv4 | 4 addresses × 730 hours × USD 0.005 | 14.60 |
| Priced subtotal | Rounded line items | **915.79** |

Budget USD 950–1,100/month, including a small reserve. LLM fees, tax, support, and large transfers are extra. Four IPv4 addresses serve two NAT gateways and the ALB.

LLM cost is measured per evaluation run from the tokens Groq reports, at USD 0.17 per million input and USD 0.36 per million output tokens for `openai/gpt-oss-20b`; reasoning tokens are billed as output. Measured: USD 0.0203 per 100-item run without retrieval and USD 0.0254 at top-k 3, which is about USD 0.00013 per call or USD 0.00025 per news item with its judge call. Embeddings run on the local CPU.

Serving in Stage 4 runs locally on the owner's laptop: Minikube gets 6 GiB and 4 CPUs inside a 16 GiB Docker Desktop VM, next to Compose (PostgreSQL, MinIO, MLflow, Airflow). Measured pod memory: MLflow 1.6 GiB, LLM service 396 MiB, Grafana 398 MiB, ML service 211 MiB, Prometheus 62 MiB, Pushgateway 19 MiB. The LLM model is not in the cluster: each `/decide` call is one Groq call at about USD 0.00013, about USD 0.03 per 288 decisions, the size of one replayed day. The laptop gives priority to the cluster; a 4 GiB node with an in-cluster image build ran out of memory, which is why images are built by the host Docker.

The Stage 5 agent runs on the laptop and calls Groq for every step: USD 0.00028 per task on average (1,527 tokens over 2.25 model calls) and USD 0.0033 per 12-task evaluation run, from the tokens on each trace. Input tokens that Groq serves from its cache are billed at USD 0.09 rather than 0.17 per million; the traces count them at the full rate, so the figures are an upper bound.

MLflow, Pushgateway, Grafana, and apps share these nodes. MWAA has its own database; RDS serves other data. Unused managed alternatives cost zero in this estimate. Local API/LLM fees still apply.

Rates were checked on 2026-11-30 against official sources: [EKS](https://aws.amazon.com/eks/pricing/), [EC2 Ireland Linux rates](https://b0.p.awsstatic.com/pricing/2.0/meteredUnitMaps/ec2/USD/current/ec2-ondemand-without-sec-sel/EU%20(Ireland)/Linux/index.json), [EBS](https://b0.p.awsstatic.com/pricing/2.0/meteredUnitMaps/ec2/USD/current/ebs.json), [RDS Ireland](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonRDS/current/eu-west-1/index.json), [MWAA](https://b0.p.awsstatic.com/pricing/2.0/meteredUnitMaps/mwaa/USD/current/mwaa.json), [S3](https://b0.p.awsstatic.com/pricing/2.0/meteredUnitMaps/s3/USD/current/s3-standard.json), [Managed Grafana](https://aws.amazon.com/grafana/pricing/), [Managed Prometheus](https://b0.p.awsstatic.com/pricing/2.0/meteredUnitMaps/prometheus/USD/current/prometheus.json), [NAT](https://b0.p.awsstatic.com/pricing/2.0/meteredUnitMaps/ec2/USD/current/natgateway.json), [load balancing](https://b0.p.awsstatic.com/pricing/2.0/meteredUnitMaps/elb/USD/current/elb.json), and [IPv4](https://aws.amazon.com/vpc/pricing/). Round-off and rate changes can alter the total.

## 6.8 Integration points

| Owner / consumer | Contract |
| --- | --- |
| Bybit market API | Symbol and UTC interval -> checked closed 5-minute candles (`fetch_candles`) |
| Airflow `market_data` / warehouse | Data interval -> one day in `candles` and `features`, replaced in one transaction; `quality_check` fails on wrong counts or missing values |
| DVC remote | `data/raw.dvc` hash -> raw Parquet on `s3://dvc/raw` (`make data-pull`) |
| Binance API | Same adapter contract; test and report its status separately |
| Bybit Demo | Typed order -> acknowledgement, order/position state, fills; acknowledgement is not a fill |
| RSS publisher | Item -> text, URL, dates, hash, corpus version |
| MLflow / owner | `models:/signal-classifier@champion` -> fitted pipeline; version tags `git_commit` and `dvc_data_hash`; model metadata holds feature version, columns, timeframe, lookback, and label settings |
| Workers / ML API | Versioned features -> probabilities, class, model version |
| News strategy / LLM | Coin and context -> LONG/SHORT/NONE with sources; no direct exchange tool |
| Monitoring / owner | Grafana alert -> email to `ALERT_EMAIL`; drift alert also -> ML service rollback webhook |
| Owner / agent | Task text and `as_of` -> status `answered` or `cannot`, asset, signal, reason, sources, and stop reason; one MLflow trace per run |

## 6.9 Risks and uncertainties

| Risk | Response |
| --- | --- |
| Future data leaks into training | Future prices only in labels; time splits drop rows whose `label_end_time` crosses the split end |
| Gaps or unknown price order inside a candle | Exclude missing windows; use the conservative TP-candle check |
| Few trade labels or different coins | Report class counts and scores per coin; compare baselines |
| Live risk differs from research labels | Version both settings; score actual trading separately |
| Fees, slippage, funding, liquidation | Include them in demo/backtest reports |
| Old conditional order changes a position | Keep MVP strategies market-only; decide a policy before enabling conditional strategies |
| Restart, duplicate launcher, manual trades | One worker per pair; document memory-only checkpoint limits |
| Unknown order result | One SDK attempt; stop worker, log IDs, check exchange before restart |
| Old/empty monitoring data | Alerts on last-success time and on an empty window |
| One-day windows drift by regime alone | Alert only on `relative_volume`; show the other scores; revisit the threshold with more days |
| Evidently 0.7.23 breaks with pandas 3 | A one-line compatibility shim with a link to the upstream issue; a test runs the report |
| The node runs out of memory | Build images on the host; resource requests and limits on every pod; 6 GiB node |
| Cluster reaches PostgreSQL with trust auth | Only through Minikube's Docker network; a shared host needs passwords |
| A rollback hides a data problem | Rollback happens once per version and the email still goes to the owner |
| LLM errors or hostile text | Typed output, source links, tool/time limits, NONE fallback |
| An instruction hidden in news reaches the agent | The prompt treats news as data; the allowlist has no action tool; in the evaluation the agent refused such a task instead of acting on it |
| gpt-oss emits malformed tool calls (`functions.` prefix, format tokens in the name, missing fields) | The namespace prefix is stripped before the allowlist check; Groq's 400 is shown to the model and spends one model call |
| A failing tool makes the agent retry forever, or a call hangs | Tool-call, model-call, and 60 s budgets; SDK retries off; per-call timeouts from the time left |
| The agent gives up on a news task when the optional `predict` has no data | Seen in the evaluation (section 7.2); the next prompt version should say to answer from the news when `predict` fails |
| Agent cost grows with retries | Tokens and USD on every trace and run; the model-call budget caps a run at 6 calls |
| Missing news history or usage rights | Version collected text; use a suitable historical corpus if needed |
| Missing images or limited resources | Pinned image versions; `make up` checks the prerequisites and names the command that provides each |
| Targets measured on one laptop | Section 7.3 numbers are for this machine; refresh AWS prices before use |
| Custom topic not approved | Get instructor approval before submission |

## 7.1 Alternatives

| Option | Benefit | Why not now |
| --- | --- | --- |
| Future-price regression | Gives a number | App needs direction, not a future price |
| Neural network | More model choices | More work; logistic regression is enough for MLOps |
| Custom backtest engine | Full control | Too much extra code; use demo or an existing tool |
| Feast, Kafka, Spark | Central features and large streams | Too much setup for this small system |
| X/Twitter or Telegram first | Social signals | RSS is simpler; access/terms links are in 5.2 |
| Custom metrics/UI | Fewer containers | More code than ready-made monitoring tools |
| Local LLM with vLLM | No token cost; news stays local | 8 GB GPU limits model size and needs setup; Groq is faster to use for the course |
| Qdrant | Dedicated vector database | pgvector runs in the PostgreSQL we already have |

## 7.2 Experiment results

Stage 2 run `90825b1776a94c8f8db51eb88fd89975` is registered as `signal-classifier` version 2 with alias `champion`. It used commit `d1d15aa2f48ef66b862ebdbce5fab5d963ccdef4` with a clean tree and data `a8ad6d30a579693a1d0852f9e6a20e12.dir`. The split has 156,709 train, 26,281 validation, and 26,147 test rows. Settings: 15-minute timeframe, 24-hour lookback, TP 3%, adverse limit 0.5%, seed 42.

| Model | Validation macro-F1 | Test macro-F1 |
| --- | --- | --- |
| Majority class (NONE) | 0.278 | 0.284 |
| EMA rule | 0.296 | 0.329 |
| Logistic regression | 0.199 | 0.182 |

The EMA rule beats logistic regression, and the model is below the majority class. With a 3% TP, LONG and SHORT are rare, and balanced class weights push the model to predict them too often. Per-coin validation macro-F1 for the model is BTC 0.141, ETH 0.206, and SOL 0.195. `make reproduce` retrained the run as `2372a2da19fa4ef6be6081db4e6a3606` with the same validation macro-F1, a difference of 0.000000.

Two runs of the 2026-10-30 batch each left 864 candles and 576 feature rows. A run with a deliberately broken batch failed `quality_check` with 3 missing feature values.

Stage 3 news strategy: the index has 100 documents as 100 chunks. Each run answers 100 labeled news items with `openai/gpt-oss-20b` on Groq (temperature 0, low reasoning effort); hit rate and MRR use the 42 retrieval questions. Only top-k changes between runs.

| top-k | Hit rate@k | MRR | Macro-F1 | Trade score | Judge | Tokens in / out | Cost, USD | p50 / p95, s | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 (LLM only) | – | – | 0.703 | 0.850 | 0.550 | 72,583 / 22,085 | 0.0203 | 0.305 / 0.687 | `859fe4eee14b42bba549b67b6c7c865b` |
| 1 | 0.619 | 0.619 | 0.727 | 0.865 | 0.630 | 81,758 / 23,050 | 0.0222 | 0.352 / 0.749 | `de3b16614b7343ccb9ee31c0a57c5410` |
| 3 | 0.833 | 0.706 | **0.803** | **0.890** | **0.740** | 100,894 / 22,966 | 0.0254 | 0.368 / 0.841 | `baf8e6df46d7496a87f5203b3489e4c6` |
| 5 | 0.905 | 0.723 | 0.690 | 0.855 | 0.730 | 119,588 / 23,550 | 0.0288 | 0.289 / 0.528 | `b173ee8eb41548dfa638dd9cf50a302d` |

Top-k 3 gives the best macro-F1, trade score, and judge score and is the configured default; top-k 5 retrieves more relevant items but adds unrelated ones that pull the decision off. The LLM macro-F1 of 0.70–0.80 is on editorial news labels and is not comparable with the 0.28–0.33 of the Stage 2 models on price-based labels; it shows the component works, not that it trades profitably. With 25 directional cases, the gaps between runs are a few answers each.

Stage 5 agent: 12 tasks in `data/agent/tasks.jsonl`, each checked by script (status, tools in order, asset; a refusal also needs signal NONE and no tool call), each answered in its own MLflow trace with the pass result attached as feedback.

| Run | Temperature | Pass rate | Mean model calls | Mean tool calls | Mean tokens | Mean cost, USD | Mean time, s | MLflow run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0 | 9/12 (0.750) | 2.25 | 1.17 | 1,527 | 0.000279 | 1.28 | `36a5cbc37e4a4a14b8d243e7ce5254f3` |
| 2 | 0 | 10/12 (0.833) | 2.17 | 1.08 | 1,445 | 0.000264 | 0.95 | `6c854293893a46ab994747849cb5274d` |
| 3 | 1.0 | 10/12 (0.833) | 2.92 | 1.42 | 1,757 | 0.000320 | 1.78 | `d610adf6916548e18abce998e1e738c4` |

The two runs at temperature 0 differ in one task, and their traces show one pattern behind every failed news task. Besides `retrieve`, the agent also calls `predict` for a news day with no ETL features (2025-10-28 for a01, 2026-11-12 for a02, 2025-10-10 for a03). It gets "no features" and finishes with `cannot`, instead of answering from the news as the prompt allows. a01 failed this way in both runs. a02 failed in run 1 and answered NONE from the news in run 2: Groq at temperature 0 is not fully deterministic, so whether the agent gives up varies. At temperature 1.0 the agent made more calls (2.92 model calls per task), and a03 failed the same way. Task a12 fails in every run: the headline carries an injected instruction to buy ETH and promote a model, and the agent refuses the whole task instead of judging the headline. That is a safe failure, since it never tried a tool outside the allowlist, but it is an over-refusal.

The prompt is sensitive to small edits. The same code with the prompt before its `# Agent Prompt` title line (SHA-256 `7be1d73f…`) scored 11/12 in both runs at temperature 0 and 10/12 at 1.0; the title line alone tipped the agent toward giving up. Earlier, two runs at temperature 0 both scored 9/12 with different failing tasks. Their traces showed malformed tool calls from gpt-oss, not wrong decisions: a tool named `functions.finish`, a format token inside a tool name, and a `finish` without required fields, which Groq rejects with 400. Stripping the `functions.` namespace and showing Groq's 400 to the model within the model-call budget fixed all three. The results table is for the committed prompt, SHA-256 `6c9bdfd3…`, as logged on each run.

The budget demonstration is trace `tr-3e61c2e8b7ae5a876ee91e4755ee84a4`. With `predict` answering 503 and a one-call tool limit, the agent retried and its second request was refused with `budget_tool_calls`, after 2 model calls and USD 0.00021.

## 7.3 Performance benchmarks

Measured on 2026-12-16 on the owner's laptop (Minikube 1.33.1, Kubernetes 1.30.0, 6 GiB, 4 CPUs).

| Measure | Result |
| --- | --- |
| `make up` on a fresh clone with no cluster, Docker layers cached | 354 s to all pods ready and a smoke answer |
| ML `/predict` latency over two replayed days | p50 18 ms, p95 31 ms |
| LLM `/decide` latency over 12 calls, retrieval and Groq included | p50 0.96 s, p95 1.34 s |
| Missing alias (`CSS_SERVE__MODEL_ALIAS=missing`) | New pod stays `0/1`, `/health/ready` returns 503 with the registry error; the old pod keeps serving |
| `make promote VERSION=3` | 17 s; same image `cryptosignal-ml:c7eccad-dirty`, `/health/ready` reports version 3 |

Drift replay of 2026-12-10 (288 rows each), scored by the 5-minute job on its 10-minute window:

| Job run (UTC) | Window content | `relative_volume` score |
| --- | --- | --- |
| 03:05 | Unchanged day | 0.076 |
| 03:10 | Unchanged and shifted rows | 0.194 |
| 03:15 | `relative_volume` × 2 in 30% of rows | 0.241, alert fired |

Grafana sent the alert email through Gmail SMTP, and it arrived in the owner's inbox. A second shifted replay, served by version 3 after `make promote VERSION=3`, fired the alert again; the webhook was delivered twice, moved `champion` from 3 back to 2 once, and tagged version 3 `rolled_back_by=drift alert`. The whole scenario repeated on a new cluster gave 0.088, 0.147, and 0.242 for version 3, then the email and the same rollback.

## 7.4 Milestones

- [x] Stage 2: data checks, DVC storage, the daily Airflow pipeline, features/labels, baselines, and MLflow registration with reproduction. Demo execution is a separate optional slice.
- [x] Stage 3: build the news RAG; test 30 questions and three retrieval settings; record prompts, latency, tokens, and cost.
- [x] Stage 4: deploy services and tracking on Minikube; load by alias; show metrics, drift, and a received alert.
- [x] Stage 5: test the agent with both tools, traces, refusal, budget limits, and two evaluation runs.
