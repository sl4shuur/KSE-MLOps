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
| No labels yet | Check drift hourly; check quality only on rows whose `label_end_time` has passed |
| Alerts | Deliver within 2 minutes after detection while the browser subscription is active |
| Resources | Training under 30 minutes on CPU; Minikube 4 CPUs/8 GiB; other containers up to 8 GiB; files up to 20 GiB |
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

For Stage 3, compare LLM-only (`top_k=0`) and RAG. Chunks are word windows (120 words, 20 overlap) embedded with `sentence-transformers/all-MiniLM-L6-v2` on CPU (384 dimensions) into a pgvector table in the `warehouse` database; search uses cosine distance and only news published by the decision time. The LLM is `openai/gpt-oss-20b` on Groq through its OpenAI-compatible API, temperature 0, JSON replies, low reasoning effort. All of these live in the `news` and `llm` sections of `config.yaml`; the key is in `.env`; prompts are files whose SHA-256 is logged on every run. Every evaluation case is an MLflow trace linked to its run, with retrieval, model, and judge spans and token counts; the reference label, trade credit, and judge score are attached to it as assessments. Phoenix stays planned for the Stage 5 agent.

For Stage 5, allow `retrieve(query)` and deployed `predict(features)`. A news signal does not need ML agreement or an ML call every time. Limit each decision to 6 LLM requests, 6 tool calls, and 60 seconds. On weak evidence or budget limits, return NONE with a reason. The agent cannot send orders, change risk, or promote models. Treat news as data, not instructions.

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

The owner starts training, reviews results, changes the model alias, and restarts the service. After an alert, the owner checks the report within 10 minutes during an attended demo and decides what to do.

Orders are automatic after the owner starts the runner. Ctrl+C stops workers, not exchange orders or positions. Close those in the demo UI. Log a failed worker; keep others running. Retraining, model promotion, and rollback stay manual.

## 6.1 High-level design

These diagrams show planned components. External APIs belong to their providers. RAG and agents arrive in later stages.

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
    System -->|"ntfy desktop alert"| Browser["Owner browser subscription"]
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
        Traces["Phoenix: LLM / retrieval / agent traces"]
        Alerts["Notifier -> ntfy -> owner review"]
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

### Deployment draft

```mermaid
flowchart TB
    subgraph Local["Local laptop: Docker Compose; Minikube for Stage 4"]
        Runtime["CLI launcher / TradingRunner\nAWS: EKS-hosted containers"]
        Airflow["Airflow: market_data DAG\nAWS: MWAA / SageMaker Pipelines alternative"]
        DB["PostgreSQL + pgvector\nAWS: RDS PostgreSQL; OpenSearch vector alternative"]
        Objects["MinIO-compatible storage / DVC remote\nAWS: S3"]
        Tracker["MLflow tracking + registry\nAWS: EKS-hosted MLflow; SageMaker with MLflow alternative"]
        Services["FastAPI ML + thin LLM services\nAWS: EKS + ECR"]
        Monitor["Evidently monitoring job\nAWS: EKS CronJob; SageMaker Model Monitor alternative"]
        Metrics["Prometheus + Grafana + Pushgateway\nAWS: Managed Prometheus + Managed Grafana; Pushgateway on EKS"]
        Phoenix["Phoenix trace collector\nAWS: EKS-hosted Phoenix"]
        Ntfy["ntfy notification service\nAWS: EKS-hosted ntfy; SNS delivery alternative"]
        Runtime --> Services
        Airflow --> Objects
        Airflow --> DB
        Airflow --> Tracker
        Tracker --> Objects
        Services --> Tracker
        Services --> DB
        Services --> Phoenix
        Monitor --> DB
        Monitor --> Metrics
        Monitor --> Ntfy
    end
    External["Bybit / Binance APIs, RSS, external LLM provider"] --> Runtime
    External --> Airflow
    Services --> External
    Ntfy --> Browser["Owner browser"]
```

## 6.2 Infra

| Component | Local | AWS example / managed alternative |
| --- | --- | --- |
| Runtime | CLI workers | EKS containers |
| Data/files | DVC + MinIO-compatible storage | S3 |
| Tables/vectors | PostgreSQL + pgvector | RDS PostgreSQL; OpenSearch vector alternative |
| Workflows | Airflow LocalExecutor | MWAA; SageMaker Pipelines alternative |
| Tracking/registry | MLflow + PostgreSQL + object files | MLflow on EKS; managed SageMaker MLflow alternative |
| Image registry | Local / Minikube | ECR |
| ML and LLM APIs | FastAPI on Minikube | EKS |
| Drift checks | Evidently scheduled job | EKS CronJob; SageMaker Model Monitor alternative |
| Metrics | Prometheus, Grafana, Pushgateway | Managed Prometheus/Grafana; Pushgateway on EKS |
| Traces | Phoenix | Phoenix on EKS |
| Alerts | ntfy through `Notifier` | ntfy on EKS; SNS alternative |
| LLM | External Groq or ChatGPT plan | Same provider; Bedrock alternative |

The current `compose.yaml` defines PostgreSQL 16.11, MinIO-compatible `pgsty/silo:RELEASE.2026-09-16T00-00-00Z`, and MLflow 3.16.1. MLflow uses PostgreSQL for metadata and proxies artifacts to the `mlflow` bucket. DVC 3.67.1 with dvc-s3 3.3.0 uses the `dvc` bucket through the committed remote config. Named volumes keep both stores. Dockerfiles, the MLflow start script, and the PostgreSQL init script are in `infra/`.

Compose also runs Airflow 3.3.1 (`airflow standalone`, LocalExecutor) with its metadata in an `airflow` database. A PostgreSQL init script creates the `airflow` and `warehouse` databases on the same server when the volume is new, and MLflow creates the `mlflow` and `dvc` buckets at startup, so no one-shot containers remain. The `market_data` DAG runs `extract -> validate -> transform -> load -> quality_check` once per UTC day, keyed on the run's data interval. `load` deletes and inserts the day in one transaction in the `candles` and `features` tables; `features` is keyed by coin, strategy, `feature_version`, and decision time. A clean clone retrieves the data with `make data-pull`; this was checked on 2026-12-12. In Stage 4, ML, thin LLM, and MLflow services run in Minikube; LLM inference stays outside it.

`Notifier.send(Notification)` will send typed data through `NtfyNotifier`. `config.py` loads `config.yaml` and `.env` into typed fields; future credentials use `SecretStr`. In Stage 2, `.env` holds only the MinIO keys that Compose and DVC read. Environment variables override `.env`, which overrides YAML. Keep `CSS_` and `__` nesting for overrides. Commit `config.yaml` and safe `.env.example`; never commit `.env`. Kubernetes uses ConfigMap/Secret. Keep prompts in Git and log their hashes.

## 6.3 Performance

Daily batches make data easy to check and repeat; a batch for three coins takes about 10 seconds. Training starts manually and takes about 30 seconds on CPU. Workers poll each minute and use live closed candles, so they do not wait for the daily data pipeline.

The LLM runs on the Groq API rather than locally. An API needs no GPU and gives a fast hosted model, but costs money per token, sends the prompt and news to a third party, and can change the model behind a name. Self-hosting with vLLM on the owner's RTX 5050 (8 GB) would keep data local and cost only electricity, but limits the model to about 1–3 billion parameters with 4-bit quantization and needs GPU setup. The corpus is public news, so privacy does not decide it. Measured on 100 decision calls per run: p50 0.31–0.35 s and p95 0.69–0.82 s for top-k 0 to 5, well inside the minute between worker decisions.

Start with at most 3 workers and 12 LLM decisions/hour. Six calls per decision gives up to 72 LLM requests/hour. Use attended experiments within the provider budget. Check section 4 speed targets in Stage 4. Keep the last processed candle in memory; a restart can revisit it.

## 6.4 Security

Only the owner and internal services may call APIs. Expose local ports on localhost; use ClusterIP/port-forwarding in Minikube. Public access needs a separate design. Trading uses demo endpoints only.

In the local Stage 2 stack, PostgreSQL trusts local connections without a password and Airflow lets everyone in as admin. This is safe only because every port listens on `127.0.0.1`; a shared host needs passwords and login. MinIO keys stay in the untracked `.env`.

Keep credentials out of Git, images, data, and traces. `SecretStr` hides normal output but does not encrypt `.env`. Give keys only needed permissions. Keep OAuth sessions in protected local storage. News cannot change tool access, risk, credentials, or model aliases.

## 6.5 Data privacy

Use public candles and publisher text/URLs, not user profiles. Stage 2 stores only public Bybit market data in DVC, the warehouse, and MLflow; model artifacts hold the fitted pipeline and package list, never keys. Send only needed public data to the LLM, without account IDs or secrets. Check rights for imported text.

Keep research data/models for the course plus 90 days. Keep request logs, traces, demo exports, and monitoring history for 30 days. Remove credentials when an account is disconnected.

## 6.6 Monitoring and alarms

Log request time, input features, prediction, status, latency, and model/feature versions. Prometheus reads API `/metrics`. An hourly Evidently job compares training data with the last complete 24-hour serving window. Check drift before labels arrive; check quality only after labels are ready.

| Alert | Starting threshold |
| --- | --- |
| Input drift | At least 30% of numeric features have KS distance above 0.2 |
| Prediction drift | Class-frequency total variation above 0.2; at least 100 predictions |
| Quality drop | Macro-F1 falls by over 0.10 from validation; at least 100 mature labels |
| Service | Over 5% errors or ML p95 over 500 ms in 5 minutes; at least 20 requests |
| Freshness | Candles over 2 minutes late, RSS over 30 minutes late, or monitoring over 2 hours late |

These limits are assumptions. Test normal data and a known shift in Stage 4. Replay requests if traffic is low. An empty window is a failure.

Push scores, row count, and last-success time to Pushgateway. Reuse groups and remove old metrics. Grafana shows service/drift metrics over two windows. Save Evidently HTML/JSON reports and Phoenix LLM/tool traces.

Send alerts through `Notifier` to ntfy: issue, window, versions, report link. Keep the browser subscribed and show a received alert in Stage 4. Log delivery failures. Worker crashes stay log-only.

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

LLM cost is measured per evaluation run from the tokens Groq reports, at USD 0.17 per million input and USD 0.36 per million output tokens for `openai/gpt-oss-20b`; reasoning tokens are billed as output. Measured: USD 0.0204 per 100-item run without retrieval and USD 0.0254 at top-k 3, which is about USD 0.00013 per call or USD 0.00025 per news item with its judge call. Embeddings run on the local CPU.

MLflow, Phoenix, Pushgateway, ntfy, and apps share these nodes. MWAA has its own database; RDS serves other data. Unused managed alternatives cost zero in this estimate. Local API/LLM fees still apply.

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
| Monitoring / owner | Typed alert -> ntfy -> received browser notification |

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
| Old/empty monitoring data | Check row count and last-success time |
| LLM errors or hostile text | Typed output, source links, tool/time limits, NONE fallback |
| Missing news history or usage rights | Version collected text; use a suitable historical corpus if needed |
| Missing images or limited resources | Pin versions and verify clean setup in later stages |
| Unmeasured targets/prices | Measure in Stage 4; refresh AWS prices before use |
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
| 0 (LLM only) | – | – | 0.703 | 0.855 | 0.530 | 72,628 / 22,502 | 0.0204 | 0.310 / 0.761 | `be34d9da2c554e7581e041e8c0468f07` |
| 1 | 0.595 | 0.595 | 0.736 | 0.865 | 0.670 | 81,804 / 23,370 | 0.0223 | 0.337 / 0.692 | `65fc7e43677b49fc81d076e913a73ff7` |
| 3 | 0.833 | 0.694 | **0.803** | **0.890** | **0.770** | 100,910 / 22,832 | 0.0254 | 0.346 / 0.821 | `6245b5f1755a4d0e95a31afe709368d0` |
| 5 | 0.905 | 0.711 | 0.697 | 0.855 | 0.720 | 119,593 / 23,246 | 0.0287 | 0.329 / 0.725 | `3effc26b92154fa7a83c6cbdf6b62d83` |

Top-k 3 gives the best macro-F1, trade score, and judge score and is the configured default; top-k 5 retrieves more relevant items but adds unrelated ones that pull the decision off. The LLM macro-F1 of 0.70–0.80 is on editorial news labels and is not comparable with the 0.28–0.33 of the Stage 2 models on price-based labels; it shows the component works, not that it trades profitably. With 25 directional cases, the gaps between runs are a few answers each.

## 7.3 Performance benchmarks

Stage 4 will add measured latency, resources, startup time, drift replay, and a received alert. Current numbers are targets only.

## 7.4 Milestones

- [x] Stage 2: data checks, DVC storage, the daily Airflow pipeline, features/labels, baselines, and MLflow registration with reproduction. Demo execution is a separate optional slice.
- [x] Stage 3: build the news RAG; test 30 questions and three retrieval settings; record prompts, latency, tokens, and cost.
- [ ] Stage 4: deploy services and tracking on Minikube; load by alias; show metrics, drift, and a received alert.
- [ ] Stage 5: test the agent with both tools, traces, refusal, budget limits, and two evaluation runs.
