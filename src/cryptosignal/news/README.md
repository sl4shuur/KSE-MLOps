# News strategy: LLM baseline and retrieval

An LLM reads a news item at its publication time, with earlier news retrieved as context, and returns the affected coin (BTC, ETH, SOL, or none), `LONG`, `SHORT`, or `NONE`, and a one-sentence reason. It is a separate strategy, independent of the Lab 2 models; its task metric is macro-F1, the same metric as Lab 2.

| File | Contents |
| --- | --- |
| `sources.py` | `NewsSource` with `RssNewsSource` (CoinDesk RSS) and `FileNewsSource` (JSON lines) |
| `index.py` | Word chunks, `all-MiniLM-L6-v2` embeddings on CPU, the `news_chunks` pgvector table, nearest-chunk search |
| `llm.py` | Versioned prompt files with SHA-256, Groq calls in JSON mode, the LLM judge |
| `evaluate.py` | Hit rate, MRR, macro-F1, trade score, judge score, tokens, cost, p50/p95 latency; one MLflow run per evaluation |

Chunk size, overlap, the embedding model, and top-k are in the `news` section of `config.yaml`; the model, prices, and prompt paths are in `llm`. The Groq key is `GROQ_API_KEY` in `.env`; the `make` targets load it into the environment. Prompts are [prompts/news_signal.md](../../../prompts/news_signal.md) and [prompts/judge.md](../../../prompts/judge.md).

## Data

| Data | Path | Use |
| --- | --- | --- |
| Labeled news | `data/news/eval.jsonl` (in Git) | Corpus and evaluation set: 100 real news items from January 2024 to December 2026 |
| CoinDesk RSS snapshots | `data/news/rss/*.jsonl` (DVC) | Title and summary only, saved by `make news-collect` |

Each labeled line has the news fields `id`, `title`, `text`, `url`, `published_at`, and `collected_at`, and the reference `asset`, `signal`, and `event_group`. The model sees only the title, the text, and the publication time; the labels and the URL never reach it. Titles and texts are short paraphrases of real publications, mostly CoinDesk and The Block, with the source URL kept.

The labels are editorial: 13 `LONG`, 12 `SHORT`, and 75 `NONE`, with BTC, ETH, or SOL as the asset of every directional case. They describe the likely direction of the news, not a measured price move. A model that always answers `NONE` already gets 75% accuracy, so runs report macro-F1 of the direction and a trade score: 1 for the right direction on the right coin, 0.5 for the right direction on another coin, 0 for a wrong direction; for a `NONE` label only the direction counts.

Retrieval searches the same file for items published strictly before the current one. Its relevant documents are earlier items with the same `event_group` (for example, the SEC denial after the fake ETF post), so hit rate and MRR use only the cases that have one.

> [!WARNING]
> `collected_at` equals `published_at` by convention, and some articles appeared after the market had moved. The set is curated for smoke tests, not sampled at random, so its scores do not predict trading results.

## Commands

Rebuild the index from the labeled news; the command prints the document and chunk counts:

```bash
make news-index
```

Evaluate with the configured top-k, or set it; `TOP_K=0` sends no news (LLM-only baseline):

```bash
make news-eval TOP_K=3
```

Save the current RSS feed as a snapshot:

```bash
make news-collect
```

Each run logs the model, temperature, token limit, reasoning effort, top-k, chunk settings, and embedding model as parameters; the SHA-256 of both prompts, the labeled news file, and the Git commit as tags; and macro-F1, trade score, judge score, hit rate, MRR, tokens, cost, and p50/p95 latency as metrics.

Every case is also an MLflow trace linked to the run (experiment `news-signal`, tab Traces): a span per case with the item as input and the reply as output, a retriever span with the found chunks, one LLM span per Groq call with prompt, reply, and tokens, and a judge span. The reference label (`expected`), `trade_credit`, and `judge` are attached to each trace as assessments, so wrong answers can be filtered and read in the UI.

## Results

> [!NOTE]
> Pending: the index count and the top-k sweep (0, 1, 3, 5) will be added after the runs are logged.
