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

### Historical labels

Three durations are separate. The **timeframe** is the candle size a strategy decides on. The **lookback** is how much past history its features read. The **position lifetime** lasts until the exchange closes the position at SL or TP. The timeframe and the batch never close a position, and no fixed time after the signal does either.

Each strategy sets its own timeframe and lookback in `config.yaml` as durations, for example `PT15M` and `PT24H`. A decision happens at the close of a timeframe bar and uses only bars closed by then, from `decision_time - lookback` to `decision_time`. Timeframe bars are built from the 5-minute base candles, so a timeframe must be a multiple of 5 minutes. Smaller candles need their own download; they are never invented.

The entry price `e` is the open of the first 5-minute candle after the decision. Research SL is 1%, TP is 3%, and the allowed move against the trade is 0.5%. These label settings are defined once in `config.yaml`.

> [!NOTE]
> The 1% SL is the trade's research stop level. The stricter 0.5% rule selects smoother entries for training. A trade can reach TP without hitting SL and still receive NONE if it fails this extra filter.

Labels check the following 5-minute candles until each side is resolved or the history ends. There is no fixed label horizon.

1. LONG: price reaches `e * 1.02`, and the lowest price up to that first TP candle stays at or above `e * 0.995`.
2. SHORT: price reaches `e * 0.98`, and the highest price up to that first TP candle stays at or below `e * 1.005`.
3. NONE: both sides are already rejected, because each crossed its 0.5% limit before its TP.

Check the whole TP candle. We cannot know which price came first inside one 5-minute candle. Reject the label if that candle also crosses the 0.5% limit. This may reject some good trades, but avoids guessing. Both directions cannot pass these rules.

> [!IMPORTANT]
> A missing base candle or the end of history before a side resolves means an unknown label. Exclude these rows; do not mark them NONE. Future prices are only for labels, never features.

Each labeled row stores `label_end_time`: the close of the last candle needed to decide its class. On the Stage 2 BTC history with 15-minute decisions, labels resolve in a median of about 10 hours, with a maximum near 6 days.

The 1% research SL never changes a label: the 0.5% limit rejects an entry before the SL is reached. It is kept as the research stop level, matching 10% margin risk at 10x leverage. Keep research labels fixed when users change live risk settings.

## 5.2 Data

Use [Bybit OHLCV](https://bybit-exchange.github.io/docs/v5/market/kline) for BTCUSDT, ETHUSDT, and SOLUSDT perpetual futures. Fields: exchange, coin, UTC candle-open time, open, high, low, close, volume, turnover. Check product type with [instrument metadata](https://bybit-exchange.github.io/docs/v5/market/instrument). Do not mix Binance into the first training dataset.

| Data check | Plan |
| --- | --- |
| Time axis | Real 5-minute base timestamps; fixed daily batch intervals, not the current wall clock. 5-minute candles need 5x fewer Bybit requests than 1-minute ones and build any timeframe that is a multiple of 5 minutes |
| History | `[2024-11-01, 2026-11-01)` UTC; two years, up to 630,720 rows across three coins |
| Missing history | Retry the interval or use a verified official archive. If gaps remain, agree a smaller complete period and report the change |
| Label delay | No fixed delay: a row gets its label once both sides resolve; the daily batch reads later history for labels and keeps unresolved rows out |
| Text corpus | [CoinDesk RSS](https://www.coindesk.com/arc/outboundfeeds/rss/); store text, URL, publication/collection time, hash, and version |

Save raw data and training datasets as Parquet. Track them with DVC in MinIO-compatible storage. Load features into PostgreSQL with `feature_version`. Use coin, time, and version as keys. Repeat intervals update the same rows. Save bounds, row counts, gaps, and label settings with each dataset version. Keep the full two-year dataset

Check timestamps, duplicates, missing bars, positive finite prices, nonnegative volume, and valid OHLC bounds. A bad batch fails. Keep the last good dataset/model and rerun the failed interval. Do not invent missing prices. Save a raw version after validation and a training version after processing.

RSS has recent items, not two years of news. Start with 100 real items and 30 evaluation questions with document IDs and answers. If needed, import a historical corpus with clear sources and suitable usage rights. Only retrieve text published and available by the decision time. A text collected today does not prove it was available in the past.

X/Twitter and Telegram are useful alternatives. X has [search](https://docs.x.com/x-api/posts/search/introduction) and [paid API access](https://docs.x.com/x-api/getting-started/pricing). Telegram history can use [Telethon](https://docs.telethon.dev/en/stable/) and [iter_messages](https://docs.telethon.dev/en/stable/modules/client.html#telethon.client.messages.MessageMethods.iter_messages). Check [Telegram API terms](https://core.telegram.org/api/terms) and [content-use terms](https://telegram.org/tos/content-licensing): public posts are not automatically allowed for AI indexing/use. These collectors are outside the RSS MVP.

## 5.3 Techniques

Compare always NONE, a simple rule, and one [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html) model for all coins. Rule assumption: LONG if EMA(12) is above EMA(26) by over 0.1% of close; SHORT if below by over 0.1%; otherwise NONE. A neural network is optional future work.

| Feature | Calculation | Live source |
| --- | --- | --- |
| Returns | Price changes over 1, 4, 16 bars | Closed exchange candles |
| Candle shape | `(close-open)/open`, `(high-low)/close` | Latest closed candle |
| Trend | EMA(12)/close - 1, EMA(26)/close - 1 | Closed candle history |
| Volatility | Standard deviation of 16 returns | Closed candle history |
| Relative volume | Volume / 16-bar mean - 1; reject zero mean | Closed candle volume |
| Coin ID | Fixed coin encoding | Worker settings |

Use one shared feature function in ETL, training, and serving, with the strategy settings as parameters. EMAs start at the first bar of the lookback window, so a batch row equals the same window computed alone at serving time. Exclude rows whose lookback window has a gap or too few bars. Fit scaling on train data only. Save preprocessing with the model, feature order, feature version, timeframe, lookback, and label settings, and log them in MLflow. A model never runs on another feature configuration: a mismatch makes the service unready. No separate feature-store service is needed.

For Stage 3, compare LLM-only and RAG strategies. Start with CPU embeddings, 384 dimensions, 512-token chunks, 64-token overlap, and top-k 3 in pgvector. Short RSS items can stay whole. Public settings are in `config.yaml`, credentials in `.env`, and prompts in versioned files. Groq is the first provider assumption; ChatGPT-plan OAuth is an alternative. Use OpenInference/Phoenix for calls, retrieval, and tool traces.

For Stage 5, allow `retrieve(query)` and deployed `predict(features)`. A news signal does not need ML agreement or an ML call every time. Limit each decision to 6 LLM requests, 6 tool calls, and 60 seconds. On weak evidence or budget limits, return NONE with a reason. The agent cannot send orders, change risk, or promote models. Treat news as data, not instructions.

## 5.4 Experimentation and validation

Use the same UTC split for all coins:

| Split | Interval | Use |
| --- | --- | --- |
| Train | `[2024-11-01, 2026-05-01)` | Fit model and preprocessing |
| Validation | `[2026-05-01, 2026-08-01)` | Choose settings and compare models |
| Test | `[2026-08-01, 2026-11-01)` | Final test only |

Keep a row in a split only if its decision time and its `label_end_time` both fall inside that split. This removes training rows whose labels use validation data, without a fixed margin. Features may use earlier history, never future data. Do not randomly split or change validation/test class ratios. Class weights may use train data only.

Log scores from section 3, seed, settings, commit, package lock, DVC version, and feature/label versions in MLflow. Compare candidates on validation, then test once. Keep poor results too. The owner chooses the serving alias manually.

Stage 3: at least 30 questions, hit@k, MRR, answer/source correctness, three top-k settings, and p50/p95 over at least 10 calls. Record tokens and cost. Judge trading direction only when matching market labels exist. Stage 5: at least 10 tasks, refusal and budget-exhaustion cases, two evaluation runs, and traces using both tools. Good retrieval does not prove trading profit.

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
        Ingest["Airflow: Bybit daily batches + RSS collector"]
    end
    subgraph L2["2. Preprocessing and transformation"]
        Gate["QUALITY GATE: schema, intervals, OHLC / text, duplicates"]
        Version["DVC VERSION POINT: accepted raw Parquet and corpus / MinIO"]
        Transform["Causal market features + historical labels; normalized RSS"]
        Gate --> Version --> Transform
    end
    subgraph L3["3. Feature store layer: offline and online paths"]
        Offline["OFFLINE: PostgreSQL feature table + DVC training Parquet"]
        Online["ONLINE: shared feature function on closed exchange candles"]
        StoreNote["Separate online feature store: not needed for one source/model"]
        Corpus["RSS corpus -> pgvector index"]
    end
    subgraph L4["4. Training pipeline"]
        Train["Manual Airflow trigger: rule baseline + LogisticRegression"]
        Evaluate["Temporal validation, macro-F1 and lineage"]
        Train --> Evaluate
    end
    subgraph L5["5. Registry and deployment"]
        Registry["MLflow tracking + registry alias / MinIO artifacts"]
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

### Deployment draft

```mermaid
flowchart TB
    subgraph Local["Local laptop: Docker Compose; Minikube for Stage 4"]
        Runtime["CLI launcher / TradingRunner\nAWS: EKS-hosted containers"]
        Airflow["Airflow: ingestion and manual training DAGs\nAWS: MWAA / SageMaker Pipelines alternative"]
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

The current `compose.yaml` defines PostgreSQL 16.11, MinIO-compatible `pgsty/silo:RELEASE.2026-09-16T00-00-00Z`, and MLflow 3.16.1. MLflow uses PostgreSQL for metadata and proxies artifacts to the `mlflow` bucket. DVC 3.67.1 with dvc-s3 3.3.0 uses the `dvc` bucket through the committed remote config. Named volumes keep both stores.

Compose also runs Airflow 3.3.1 (`airflow standalone`, LocalExecutor) with its metadata in an `airflow` database. A PostgreSQL init script creates the `airflow` and `warehouse` databases on the same server when the volume is new, and MLflow creates the `mlflow` and `dvc` buckets at startup, so no one-shot containers remain. The `market_data` DAG runs `extract -> validate -> transform -> load -> quality_check` once per UTC day, keyed on the run's data interval. `load` deletes and inserts the day in one transaction in the `candles` and `features` tables; `features` is keyed by coin, strategy, `feature_version`, and decision time. A remote data round trip still needs verification. In Stage 4, ML, thin LLM, and MLflow services run in Minikube; LLM inference stays outside it.

Bootstrap passes adapters to consumers. `Notifier.send(Notification)` sends typed data through `NtfyNotifier`. `config.py` loads public `config.yaml` and secret `.env` settings into typed fields; credentials use `SecretStr`. Environment variables override `.env`, which overrides YAML. Keep `CSS_` and `__` nesting for overrides. Commit `config.yaml` and safe `.env.example`; never commit `.env`. Kubernetes uses ConfigMap/Secret. Keep prompts in Git and log their hashes.

## 6.3 Performance

Hourly batches make data easy to check and repeat. Training starts manually. Workers poll each minute and use live closed candles, so they do not wait for the hourly data pipeline.

Start with at most 3 workers and 12 LLM decisions/hour. Six calls per decision gives up to 72 LLM requests/hour. Use attended experiments within the provider budget. Check section 4 speed targets in Stage 4. Keep the last processed candle in memory; a restart can revisit it.

## 6.4 Security

Only the owner and internal services may call APIs. Expose local ports on localhost; use ClusterIP/port-forwarding in Minikube. Public access needs a separate design. Trading uses demo endpoints only.

Keep credentials out of Git, images, data, and traces. `SecretStr` hides normal output but does not encrypt `.env`. Give keys only needed permissions. Keep OAuth sessions in protected local storage. News cannot change tool access, risk, credentials, or model aliases.

## 6.5 Data privacy

Use public candles and publisher text/URLs, not user profiles. Send only needed public data to the LLM, without account IDs or secrets. Check rights for imported text.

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

MLflow, Phoenix, Pushgateway, ntfy, and apps share these nodes. MWAA has its own database; RDS serves other data. Unused managed alternatives cost zero in this estimate. Local API/LLM fees still apply.

Rates were checked on 2026-11-30 against official sources: [EKS](https://aws.amazon.com/eks/pricing/), [EC2 Ireland Linux rates](https://b0.p.awsstatic.com/pricing/2.0/meteredUnitMaps/ec2/USD/current/ec2-ondemand-without-sec-sel/EU%20(Ireland)/Linux/index.json), [EBS](https://b0.p.awsstatic.com/pricing/2.0/meteredUnitMaps/ec2/USD/current/ebs.json), [RDS Ireland](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonRDS/current/eu-west-1/index.json), [MWAA](https://b0.p.awsstatic.com/pricing/2.0/meteredUnitMaps/mwaa/USD/current/mwaa.json), [S3](https://b0.p.awsstatic.com/pricing/2.0/meteredUnitMaps/s3/USD/current/s3-standard.json), [Managed Grafana](https://aws.amazon.com/grafana/pricing/), [Managed Prometheus](https://b0.p.awsstatic.com/pricing/2.0/meteredUnitMaps/prometheus/USD/current/prometheus.json), [NAT](https://b0.p.awsstatic.com/pricing/2.0/meteredUnitMaps/ec2/USD/current/natgateway.json), [load balancing](https://b0.p.awsstatic.com/pricing/2.0/meteredUnitMaps/elb/USD/current/elb.json), and [IPv4](https://aws.amazon.com/vpc/pricing/). Round-off and rate changes can alter the total.

## 6.8 Integration points

| Owner / consumer | Contract |
| --- | --- |
| Bybit market API | Symbol and UTC interval -> checked closed candles |
| Binance API | Same adapter contract; test and report its status separately |
| Bybit Demo | Typed order -> acknowledgement, order/position state, fills; acknowledgement is not a fill |
| RSS publisher | Item -> text, URL, dates, hash, corpus version |
| MLflow / owner | Alias -> model with code/data/feature/label versions |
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

## 7.2 Experiment results

Stage 2 will add run IDs, baseline scores, versions, and repeat-run evidence. Stage 3 adds RAG results. No results exist yet.

## 7.3 Performance benchmarks

Stage 4 will add measured latency, resources, startup time, drift replay, and a received alert. Current numbers are targets only.

## 7.4 Milestones

- Stage 2: build data checks, DVC storage, features/labels, baselines, and MLflow registration. Demo execution is a separate optional slice.
- Stage 3: build RSS RAG; test 30 questions and three retrieval settings; record prompts, latency, tokens, and cost.
- Stage 4: deploy services and tracking on Minikube; load by alias; show metrics, drift, and a received alert.
- Stage 5: test the agent with both tools, traces, refusal, budget limits, and two evaluation runs.
