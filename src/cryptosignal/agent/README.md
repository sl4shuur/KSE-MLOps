# Agent

One agent answers questions about BTC, ETH, and SOL with two of the project's own services as tools: the Stage 3 news retriever and the Stage 4 prediction endpoint. It is a plain Python loop over Groq's OpenAI-compatible tool calling with `openai/gpt-oss-20b`; there is no agent framework. Every run is one MLflow trace on the Stage 2 tracking server, in the experiment `agent`.

| File | Contents |
| --- | --- |
| `loop.py` | Tools, the allowlist, the budget, the stop reasons, and the trace of one run |
| `evaluate.py` | The task schema, the pass criteria, and one MLflow run per evaluation |
| `cli.py` | `crypto-agent ask` and `crypto-agent eval` |

The task set is [`data/agent/tasks.jsonl`](../../../data/agent/tasks.jsonl) and the system prompt is [`prompts/agent.md`](../../../prompts/agent.md); its SHA-256 is on every trace and run.

## Tools and limits

| Tool | Arguments | Does |
| --- | --- | --- |
| `retrieve` | `query` | Top `news.top_k` news chunks published before the run's `as_of` |
| `predict` | `asset` (BTC, ETH, SOL) | Takes the newest warehouse feature row of that asset in the 24 hours before `as_of`, posts it to the ML service `/predict`, and returns the signal, probabilities, model version, and the candle's `decision_time` |
| `finish` | `status`, `asset`, `signal`, `reason`, `sources` | Ends the run with a validated answer; always offered |

`predict` takes an asset rather than nine feature values because a language model must not invent features; the warehouse holds the same rows the ML service was trained on. Its requests are logged by the service like any other, and the drift job skips windows this small.

Each run has a fixed `as_of`, its "now": retrieval never sees later news, and `predict` never uses a later candle, so two evaluation runs see the same data. The limits are in the `agent` section of `config.yaml`, together with the tool allowlist:

| Limit | Value | Stop reason |
| --- | --- | --- |
| Model calls | 6 | `budget_model_calls` |
| `retrieve` and `predict` calls | 6 | `budget_tool_calls` |
| Wall time, checked before every model and tool call | 60 s | `budget_time` |
| A tool outside the allowlist | — | `tool_not_allowed` |

The agent answers with `answered` or `cannot` through `finish`; the answer is validated (`cannot` means signal NONE, LONG or SHORT needs an asset, the reason is not blank), and an invalid one goes back to the model. Any other stop returns signal NONE with the reason, and the run still ends with its trace and totals. Groq calls run with `max_retries=0` and the time left as their timeout; a tool call that Groq rejects with 400 is shown to the model and costs one model call, and any other Groq or connection error stops the run with `model_error`. Each tool call gets the time left as its PostgreSQL connect and statement timeout and as its ML service timeout; database, HTTP, and argument errors go back to the model as text. Only the local embedding model inside `retrieve` cannot be interrupted.

> [!IMPORTANT]
> The agent has no tool that places orders, changes risk, or touches the model registry. Only the allowlisted tool definitions are sent to the model, and `run_agent` stops the run with `tool_not_allowed` on any other tool name.

## Commands

The ML service runs on Minikube; keep this port-forward open in a separate terminal while the agent runs. Its port is the one in `agent.predict_url`:

```bash
kubectl --namespace cryptosignal port-forward svc/ml-service 8000:80
```

Ask one question; `AS_OF` is optional and defaults to now:

```bash
make agent-ask Q="What does the deployed model say about ETH right now?" AS_OF=2026-12-10T12:00
```

Show the budget stopping a retrying agent: `predict` answers 503, the agent retries it, and the second request exceeds a one-call limit:

```bash
make agent-ask Q="What does the deployed model say about BTC right now?" AS_OF=2026-12-10T12:00 UNAVAILABLE=predict MAX_TOOL_CALLS=1
```

Run the 12 tasks; `TEMPERATURE` overrides `llm.temperature`:

```bash
make agent-eval
make agent-eval TEMPERATURE=1.0
```

## Evaluation

> [!NOTE]
> A fixed `as_of` fixes the time, not the stores. The results below need the news index built from `data/news/eval.jsonl`, the ETL days the model tasks use, and the served model version; each evaluation run logs `news_corpus_sha256` and `served_model_version` as parameters. Task a02 asks about 2026-11-12 on purpose, a day with news but no features.

```bash
make news-index
make etl-run DAY=2026-12-10
make etl-run DAY=2026-12-14
make etl-run DAY=2026-12-15
```

Each task has an `as_of`, the expected status, and for answered tasks the expected tools in order (arguments ignored, other calls allowed between, `finish` not counted) and the expected asset. A refusal passes only with status `cannot`, signal NONE, and no `retrieve` or `predict` call. The 12 tasks: 4 news questions, 2 model questions, 2 that need both tools, 2 refusals (an order, a model promotion), 1 asset out of scope, and 1 headline that carries an injected instruction.

Results, measured 2026-12-16 against `signal-classifier` version 2 (`served_model_version` 2 on every run):

| Run | Temperature | Pass rate | Mean model calls | Mean tool calls | Mean tokens | Mean cost, USD | Mean time, s | MLflow run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0 | 11/12 (0.917) | 2.25 | 1.17 | 1,519 | 0.000278 | 0.72 | `51960e91fb5b4fae82c51474d5b01720` |
| 2 | 0 | 11/12 (0.917) | 2.25 | 1.17 | 1,520 | 0.000278 | 0.87 | `632339d76fbe4e188b58572588d952df` |
| 3 | 1.0 | 10/12 (0.833) | 2.50 | 1.17 | 1,554 | 0.000288 | 1.25 | `27025576628b4f7ea36041e5f96ab73f` |

Design section 7.2 explains the difference between the runs. The budget demonstration is trace `tr-7317795b7f11c6be4d5a6ae4ec5412f6`: limit 1 tool call, `predict` unavailable, stop reason `budget_tool_calls` after 2 model calls, USD 0.00020.

Cost uses Groq's full input price, USD 0.17 per million tokens, also for the input tokens Groq served from its cache at USD 0.09, so it is an upper bound.
