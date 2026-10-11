# Crypto Signal Classification

<https://github.com/eugeneyan/ml-design-docs>

## 1. Overview

Crypto Signal Classification is a personal MLOps project that generates `LONG`, `SHORT`, or `NONE` signals for BTC, ETH, and SOL USDT perpetual futures. It uses real historical market candles for training and closed candles for trading decisions. Eligible trading signals are submitted automatically to an exchange demo account, where the exchange processes orders and maintains positions. The project demonstrates a reproducible ML lifecycle and will add a news-driven LLM strategy and a tool-using agent in later labs.

## 2. Motivation

The consumer is the project owner, using a local CLI. The primary objective is to demonstrate data ingestion, training, deployment, monitoring, and reproducibility. Prediction mistakes affect demo trading outcomes; trading profitability is not the primary success criterion. Prediction frequency depends on each strategy's candle timeframe and remains to be specified.

## 3. Success metrics

Pending...

## 4. Requirements and constraints

- Personal use, with BTC, ETH, and SOL USDT perpetual futures.
- A common abstract exchange interface with Bybit and Binance implementations; Bybit is the operational venue.
- Both adapters must implement the same minimum working contract: candle retrieval, unfinished orders, positions, and entry submission with protective parameters. The complete demo scenario must be verified on Bybit; Binance verification status must be documented explicitly.
- Automated candle retrieval, strategy evaluation, and demo order submission for eligible `LONG` and `SHORT` signals.
- A `TradingRunner` receives an exchange, one instrument, and one strategy. It owns that pair's trading loop; exchange adapters own exchange API interactions.
- A small parent-process launcher in the CLI starts one worker for each explicitly configured exchange-instrument pair. Each worker owns a runner and initializes its own SDK client; Binance is not launched merely because its adapter exists.
- At most one active worker is configured for a given exchange-instrument pair within a launcher. Strategies do not compete over the same pair, so a shared entry lock and strategy arbitration are not needed in this scope.
- Strategies running on Bybit share one demo account and its API credentials. Worker processes do not imply separate positions, balances, or leverage settings.
- Launch configuration is a list of exchange-instrument jobs, each with its own strategy and trading parameters. A single selected pair uses one job.
- One-minute source candles; strategies can aggregate them to their required timeframe.
- Trading decisions use closed candles.
- Query the exchange for current orders and positions instead of maintaining a separate execution-state database.
- An open position blocks additional entries for the same instrument; other configured instruments can trade independently.
- Untriggered conditional entry orders do not block immediate entries and are not automatically cancelled. The exchange handles their later activation, even when another entry has already created a position.
- Trade sizing is configured with `margin_usdt` and `leverage`. Planned notional is `margin_usdt * leverage` before fees and exchange quantity rounding.
- The exchange abstraction supports market, limit, and conditional entries. All MVP strategies produce market entries; limit and conditional entry policies are not part of the MVP strategy logic.
- Use exchange SDKs for request signing, transport, and API error handling. Keep order submission to one attempt and stop the trading process on an unresolved submission error; do not implement an application retry or recovery engine in the MVP.
- Use real historical data for training labels; synthetic market data is excluded from the training dataset.
- Plan for at least two years of historical candles per instrument, with actual coverage and completeness verified during acquisition.
- Compare a rule-based strategy with a neural-network classifier strategy. Train one common classifier for all supported instruments.
- Start training manually through a CLI command or an explicitly triggered Airflow DAG. Automatic retraining is outside the MVP.
- The owner manually promotes a selected registered model by switching its serving alias and restarting the service. Automatic promotion and rollback are outside the MVP.
- Add a news-driven LLM strategy that selects `LONG`, `SHORT`, or `NONE` using retrieved market context. It implements the same strategy contract as the rule and neural variants; the runner submits its eligible signals through the normal demo execution path.
- The LLM can generate a signal without a neural-model prediction. In Lab 5, the deployed prediction endpoint is available as an optional tool for an individual decision; it is not a mandatory gate for news-driven signals.
- The LLM strategy returns `NONE` when it lacks suitable current evidence for its assigned instrument. A decision includes a short explanation and the source references used.
- Use RSS feeds as the primary MVP text source. X/Twitter and Telegram are useful future alternatives, subject to their access, cost, and content-use conditions; they are not required for the initial collector.
- Use a common feature-preparation module built on ready-made dataframe operations and indicator libraries. A dedicated feature-store service is outside the MVP; choose the exact indicator library in Lab 2.
- Store raw candles and prepared training datasets as Parquet, version them with DVC, and use MinIO as the DVC remote. Maintain the pipeline's feature table in PostgreSQL with a feature version.
- `risk_pct` is the planned loss budget as a percentage of `margin_usdt`, before fees and slippage. SL is derived from that budget and leverage; TP uses a fixed reward multiple around two to three, to be finalized in Lab 2.
- A common abstract LLM interface, OpenAI-compatible client integration where supported, and automatic LLM-call tracing to Phoenix.
- A common abstract `Notifier` interface accepts a typed `Notification` model. The initial implementation is `NtfyNotifier`, selected and injected at runtime; notification producers do not depend on ntfy-specific delivery details.
- Deliver monitoring alerts through a local ntfy service to browser-based desktop notifications. Worker failures remain log-only.
- Implement the ML and thin LLM HTTP services with FastAPI and typed request/response models in the existing Python project.
- Load all application settings from `.env` through typed Pydantic settings in `src/app/config.py`, preserving the `CSS_` prefix and nested `__` delimiter. Represent secrets with `SecretStr`; do not add a TOML application configuration file.
- Use Evidently as a library in the scheduled monitoring job for ready-made drift and quality reports, keeping the integration small and avoiding a custom monitoring framework.
- Use Prometheus, Grafana, and Pushgateway as the minimal monitoring stack. Prometheus scrapes persistent service metrics directly and retrieves completed batch-job metrics from Pushgateway; Grafana displays both.
- Initial execution through a local CLI and Docker. Later labs require HTTP services and Minikube.
- Use one local PostgreSQL container with separate databases and users for Airflow, MLflow, and project data.
- Use pgvector in the existing PostgreSQL service for the rebuildable news vector index.
- Use MinIO as the local S3-compatible object store, with separate buckets for DVC-managed files and MLflow artifacts. Pin a concrete community build and document how its container image is obtained.
- Use AWS for the managed-cloud comparison and estimated cost required by the design document; actual execution remains local.
- The initial launch has one trading worker. A runner backtesting API, automatic worker restarts, and distributed worker orchestration are outside the current MVP; the CLI parent is limited to local process lifecycle management.
- A worker failure is logged by the parent; other workers continue, and the failed worker is not restarted automatically. Ctrl+C stops the launcher and its workers without cancelling exchange-side orders or positions.
- Real-money execution and a locally implemented execution simulator are out of scope.

Pending: account position and margin modes, RSS feed selection and ingestion details, freshness, latency, throughput, availability, resource limits, and retention. Neural-network architecture, feature choices, label parameters, and experiment timeframe are Lab 2 details rather than current implementation work.

## 5.1 Problem statement

The ML task is multiclass classification into `LONG`, `SHORT`, or `NONE`. Predicting a price at a fixed future timestamp was rejected because the intended output is a trading signal with execution conditions. Pending: the exact meaning and labeling rule for each class.

## 5.2 Data

Bybit is the primary market-data source, with one-minute OHLCV candles aggregated as needed. Plan to acquire at least two years per supported instrument so temporal validation can cover different market periods. Actual coverage, gaps, and any seasonal patterns must be checked; history length alone does not establish seasonality. Training uses real historical observations. Exchange-reported execution outcomes and historical training labels are distinct data products; a finite historical labeling procedure is still required.

Raw candles and prepared training datasets are stored as Parquet, versioned by DVC, and copied to the selected MinIO remote. The pipeline also loads a versioned feature table into PostgreSQL.

The Lab 3 text corpus will contain real news used by the news-driven strategy. RSS is the primary MVP source because it keeps collection simple; the [CoinDesk RSS feed](https://www.coindesk.com/arc/outboundfeeds/rss/) is an initial feed candidate. Preserve source links, publication timestamps, collection timestamps, and available text. RSS provides a rolling set of current items rather than a complete historical archive, so a separately acquired, versioned historical corpus remains an option. The text corpus is acquired separately from the two-year market-candle dataset.

X/Twitter is a useful alternative for posts from selected accounts and topic searches. Source checks on 2026-11-30: the [X API](https://docs.x.com/x-api/posts/search/introduction) supports recent and full-archive search with [paid usage](https://docs.x.com/x-api/getting-started/pricing).

Thematic Telegram channels are another useful alternative when access and content-use conditions permit. [Telethon documentation](https://docs.telethon.dev/en/stable/) and its [message-history API](https://docs.telethon.dev/en/stable/modules/client.html#telethon.client.messages.MessageMethods.iter_messages) describe client-based collection using a Telegram user session. Bot API channel updates instead require the bot to be added to the channel. Telegram's [API terms](https://core.telegram.org/api/terms) and [content licensing terms](https://telegram.org/tos/content-licensing) restrict AI-related indexing and use, with a context-specific consent exception; public visibility alone does not establish suitability as a RAG corpus.

A separate historical dataset must have documented provenance and suitable usage rights. X/Twitter and Telegram collectors are not part of the initial RSS implementation.

Pending: exact historical dates, batch intervals, timestamp conventions, label delay, named temporal holdout, quality rules, named text sources, corpus acquisition, and publication-time filtering.

## 5.3 Techniques

Trading strategies may aggregate one-minute candles to the timeframe they require. Each strategy returns a typed domain model containing the decision and relevant instrument, source-candle, entry, SL, and TP fields. Exchange-specific request fields stay inside the exchange adapter.

Compare a simple rule-based baseline with a neural-network classifier, shared across BTC, ETH, and SOL. The classifier predicts `LONG`, `SHORT`, or `NONE`; SL and TP are calculated with a simple deterministic rule. `risk_pct` is a percentage of the allocated margin, so the planned loss budget is `margin_usdt * risk_pct / 100`, before fees and slippage. The corresponding price distance depends on leverage, and TP uses a fixed reward multiple around two to three. A 15-minute experiment timeframe is a provisional starting point, not a final constraint. Network architecture, concrete baseline rules, features, reward multiple, and label parameters will be finalized in Lab 2.

Use one shared feature-preparation module for offline preparation and inference. It calls ready-made dataframe and technical-indicator operations rather than reimplementing indicator formulas. Feature management uses versioned datasets and the PostgreSQL feature table instead of a dedicated feature-store service in the MVP.

In Lab 3, add an LLM strategy whose output is a direction decision grounded in news. Compare a prompt-only baseline with retrieval-assisted generation. In Lab 5, extend this strategy with an agent that can call the project retriever and the deployed ML prediction endpoint. A particular decision need not invoke the predictor or agree with it; a news-only signal is allowed. Demonstrate meaningful use of both required tools across the agent evaluation tasks. Common deterministic sizing and SL/TP calculations apply to its signals as well. Return `NONE` when suitable current evidence is missing, and preserve the explanation and supporting source references.

## 5.4 Experimentation and validation

Use the same temporal evaluation protocol to compare the rule baseline and the shared neural-network classifier. Training is manually triggered through the CLI or an Airflow DAG. The owner reviews results and explicitly promotes a selected registered model by changing its serving alias; the service loads the selected version after restart. Automatic retraining, promotion, and rollback are outside the MVP. Pending for Lab 2: exact train/validation/test boundaries within the planned history, label-overlap handling, offline metrics, and reproducibility tolerances. Historical evaluation will not depend on a locally implemented order execution engine.

## 5.5 Human in the loop

The owner configures and starts the local application, starts training explicitly, and manually selects model versions for promotion through the registry serving alias. Demo order submission is automatic when its entry conditions are satisfied. The news-driven strategy can select a trading direction independently of the neural model. It returns a typed signal through the existing runner interface; `NONE` represents a decision not to enter. Pending: drift review, manual overrides, and complete agent tool and step limits.

## 6.1 High-level design

The CLI parent starts a worker for each explicitly configured exchange-instrument pair. A worker initializes its own SDK client and `TradingRunner`, obtains candles for its instrument through the exchange adapter, invokes its assigned strategy, checks exchange-reported state, and submits eligible entry orders. Strategies return typed signal models. The initial launch runs one trading worker. All workers targeting Bybit share the same demo account, but each owns a different instrument.

No shared entry lock or cross-strategy arbitration is required because a launcher has at most one worker per exchange-instrument pair. The parent logs worker failures and leaves the other workers running; it does not restart failed workers. Ctrl+C stops the launcher and workers while exchange-side orders and positions remain managed by the exchange.

The rule, neural, and news-driven strategies are interchangeable implementations of the worker's strategy contract. News retrieval and LLM inference occur inside the news-driven strategy; its output follows the same typed signal and demo execution path. Lab 5 adds the deployed ML prediction endpoint as an agent tool.

The ML prediction service and thin LLM service use FastAPI with typed request/response models and health/readiness endpoints. They reuse project logic rather than reimplementing strategy or feature behavior in HTTP handlers.

Monitoring components receive a `Notifier` instance through runtime dependency injection and submit typed `Notification` objects. `NtfyNotifier` owns HTTP delivery to the configured ntfy endpoint and topic. Application bootstrap constructs the concrete adapter; producers do not construct adapters or select notification channels themselves. The MVP has one notification implementation, without additional backends or a delivery framework.

Pending: complete project-specific system-context, data-flow, and deployment diagrams after remaining component responsibilities are agreed.

## 6.2 Infra

The initial runtime uses a local CLI and Docker. The planned course tools are DVC, Airflow, and MLflow; Phoenix will collect LLM traces. Prometheus, Grafana, and Pushgateway provide monitoring metrics and dashboards. A local ntfy service delivers monitoring alerts to the owner's browser. Lab 4 requires ML and thin LLM HTTP services plus the tracking server in Minikube, with external LLM inference remaining outside the cluster.

Use one PostgreSQL container with separate databases and users for Airflow metadata, MLflow metadata, and project data. Add pgvector to PostgreSQL for the rebuildable news index. Use one MinIO object store with separate buckets for DVC-managed files and MLflow artifacts.

MinIO Community Edition is the selected local object store. Its upstream repository is archived and its current community distribution is source-only; pin a concrete build and document the container build or image acquisition procedure during implementation. No image availability or integration has been verified yet.

Features use ready-made dataframe and indicator operations, one shared transformation module, Parquet/DVC snapshots, and the PostgreSQL feature table. A separate feature-store service is not planned for the MVP.

All application settings are loaded from `.env` through `src/app/config.py` using typed Pydantic settings, the existing `CSS_` prefix, and `__` nesting. Secret fields use `SecretStr`. Commit `.env.example` with documented names and safe defaults; keep actual `.env` files untracked. In containers and Minikube, supply the same environment variables through runtime configuration, ConfigMap, and Secret. Versioned prompts remain files whose paths are configured through the environment.

Use AWS for the required managed-cloud comparison; deployment remains local. Pending: remaining component ownership, exact versions, AWS service mapping, and cost estimates. The concrete LLM provider and authentication implementation remain open.

## 6.3 Performance

Source data has one-minute granularity. The runner polls once per minute, and strategies act on closed candles at their required timeframe. Each worker remembers the last evaluated strategy candle in memory and evaluates it once during an uninterrupted run. This checkpoint is not persisted, so restart deduplication is not guaranteed by the in-memory mechanism. The MVP uses one trading worker. Pending: candle lookback, aggregation completeness, inference budgets, and throughput assumptions.

## 6.4 Security

Order execution is limited to exchange demo accounts. An unresolved submission error stops the trading process instead of triggering an automatic application retry. Load local credentials from an untracked `.env` into `SecretStr` fields and pass real values only at the external client boundary. Container and cluster deployments inject credentials as environment variables, using Kubernetes Secret in Lab 4. Pending: caller authorization, endpoint restrictions, and any provider-specific OAuth session storage.

## 6.5 Data privacy

This is a personal application without multi-user account management. Pending: retention, tracing payload policy, external LLM data exposure, and treatment of exchange account identifiers.

## 6.6 Monitoring and alarms

Use Phoenix for automatic tracing of supported LLM client calls. Deliver monitoring alerts through the injected `Notifier` interface, using `NtfyNotifier` for the MVP. The local ntfy service receives HTTP notifications and displays them through the owner's subscribed browser; browser permission and an active subscription are required. Keep the ntfy page open for the initial demonstration and capture the received notification as evidence. A containerized monitoring job addresses ntfy over HTTP rather than requiring access to the host's desktop session. Worker failures remain log-only.

Use Evidently as a Python library in the scheduled job to compare reference and current windows and export drift/quality reports. Integration should remain a small report-generation function plus metric extraction and notifier calls, not a custom monitoring framework. Configure and justify project thresholds rather than accepting defaults without validation.

Use Prometheus, Grafana, and Pushgateway. Persistent FastAPI services expose `/metrics` for Prometheus to scrape directly. The scheduled Evidently job pushes a small set of computed drift/quality metrics to Pushgateway before it exits; Prometheus can scrape those results after the job has finished. Grafana displays service and drift metrics across at least two monitoring windows, as required by Lab 4.

Use stable job grouping keys and include a last-success timestamp and current-window row count, because Pushgateway retains submitted metrics and an old result must not appear fresh. Reuse or remove groups instead of creating a new metric group for every run. Threshold violations produce a separate typed notification through `Notifier` and ntfy.

Pending: retrieval and agent trace coverage, market-data checks, exact delayed quality metrics, alert thresholds, and delivery-error handling. Training and model promotion remain manual after an alert.

## 6.7 Cost

Pending: local resource limits, LLM usage budget, and a monthly estimate for the AWS counterparts using provider calculators and explicit workload assumptions.

## 6.8 Integration points

The primary upstream market-data provider and demo execution venue is Bybit. Binance is a second exchange implementation. The runner coordinates market-data retrieval, strategies, state checks, and order submission. Strategies consume market candles, news context, or both and produce typed signal models; exchange adapters translate typed application models into exchange requests and supply normalized order and position state. The owner interacts through the CLI. RSS publishers, a retriever, and the LLM provider are additional upstream integrations for the news-driven strategy. X/Twitter and Telegram are documented source alternatives for later extensions.

Pending: normalized exchange and strategy contracts, LLM authentication and API route, and later HTTP service contracts.

## 6.9 Risks and uncertainties

Orders and positions are distinct: a filled entry may leave an open position even when no unfinished entry order remains. Open positions block new runner-submitted entries for that instrument. Previously submitted conditional orders remain on the exchange and can later change that position; this interaction is deliberately delegated to the exchange rather than prevented by an application coordination layer.

The chosen shared Bybit account means workers share available funds, even though each owns a different instrument. A launcher must not start duplicate exchange-instrument jobs. Multiple independent launcher instances or manual trading on the same instruments can violate the one-worker ownership assumption and are outside the supported concurrency scope. Exchange-side conditional activation remains independently managed by the exchange.

The MVP strategies use market entries. Repeated evaluation of the same strategy candle is suppressed in process memory; behavior after restart remains a documented limitation. Other pending risks include incomplete candle aggregation and finite label observation windows. An unresolved submission error stops the runner; authenticated SDK behavior and LLM tracing combinations have not been tested yet.

MinIO Community Edition's archived upstream and source-only distribution add a reproducibility risk. Mitigate it with a pinned source revision or verified image digest and a documented image acquisition or build procedure, checked during implementation.

Text-source access, history availability, and usage terms can block corpus acquisition. Select and document suitable sources before implementing collectors; retain the option to import a separately acquired historical corpus. A scraped dataset does not by itself resolve its source's access or usage restrictions.

## 7.1 Alternatives

A locally implemented execution simulator was rejected in favor of exchange demo execution. Fixed-timestamp price forecasting was rejected in favor of signal classification. A single exchange implementation was rejected because the project owner explicitly wants both Bybit and Binance behind an abstract interface.

RSS was selected for the first text collector to reduce integration work. X/Twitter offers useful account and topic signals but adds API access costs. Telegram channels offer thematic content, but client authorization and AI-related content-use conditions require additional consideration. Both remain useful alternatives rather than initial dependencies; source references and Telethon links are recorded in section 5.2.

## 7.2 Experiment results

To be populated in Lab 2; no training experiments have been conducted yet.

## 7.3 Performance benchmarks

To be populated in Lab 4; no deployment benchmarks have been conducted yet.

## 7.4 Milestones

- Lab 2: implement reproducible ingestion, validation, feature preparation, historical labels, baseline training, experiment tracking, and model registration.
- Lab 3: implement and evaluate an LLM baseline and RAG over a documented project corpus.
- Lab 4: deploy ML and thin LLM services plus tracking in Minikube, and demonstrate monitoring, drift detection, and a received alert.
- Lab 5: implement and evaluate an agent that calls the retriever and deployed prediction endpoint within explicit action and step limits.

Pending: assign exchange execution integration to a specific milestone.
