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

Each labeled line has the news fields `id`, `title`, `text`, `url`, `published_at`, and `collected_at`, the reference `asset`, `signal`, and `event_group`, and an optional retrieval `question`. The model sees only the title, the text, and the publication time; the labels, the question, and the URL never reach it. Titles and texts are short paraphrases of real publications, mostly CoinDesk and The Block, with the source URL kept.

The labels are editorial: 13 `LONG`, 12 `SHORT`, and 75 `NONE`, with BTC, ETH, or SOL as the asset of every directional case. They describe the likely direction of the news, not a measured price move. A model that always answers `NONE` already gets 75% accuracy, so runs report macro-F1 of the direction and a trade score: 1 for the right direction on the right coin, 0.5 for the right direction on another coin, 0 for a wrong direction; for a `NONE` label only the direction counts.

For the decision, retrieval adds context: the items published strictly before the current one that are nearest to it. Hit rate and MRR are measured separately on 42 retrieval questions: each asks for one item by its properties, not its name or title, searches the whole corpus, and has that item as its only relevant document. Claude drafted the questions (I had reviewed them); a test checks that no question repeats three consecutive words of its title.

Hit rate and MRR stay below 1.0 (see Results), so the questions do not saturate the metrics.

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

`make news-index` indexed 100 documents as 100 chunks: every item is shorter than one 120-word chunk. Each run below has 100 cases and 200 Groq calls (decision and judge), with everything except top-k fixed; latency is over the 100 decision calls.

| top-k | Hit rate@k | MRR | Macro-F1 | Trade score | Judge | Tokens in / out | Cost, USD | p50 / p95, s | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 (LLM only) | – | – | 0.703 | 0.850 | 0.550 | 72,583 / 22,085 | 0.0203 | 0.305 / 0.687 | `859fe4eee14b42bba549b67b6c7c865b` |
| 1 | 0.619 | 0.619 | 0.727 | 0.865 | 0.630 | 81,758 / 23,050 | 0.0222 | 0.352 / 0.749 | `de3b16614b7343ccb9ee31c0a57c5410` |
| 3 | 0.833 | 0.706 | **0.803** | **0.890** | **0.740** | 100,894 / 22,966 | 0.0254 | 0.368 / 0.841 | `baf8e6df46d7496a87f5203b3489e4c6` |
| 5 | 0.905 | 0.723 | 0.690 | 0.855 | 0.730 | 119,588 / 23,550 | 0.0288 | 0.289 / 0.528 | `b173ee8eb41548dfa638dd9cf50a302d` |

Retrieval improves with k as expected. The decision is best at top-k 3, which is the configured default: one or three earlier items help the model see corrections and follow-ups, while five add unrelated items that pull it off (n062 flips to LONG). Each extra chunk adds about 9,000 input tokens per run, so cost grows with k while latency barely changes. With 25 directional cases, one changed answer moves macro-F1 by a few hundredths, so the gaps between runs are small evidence, not a ranking. An earlier sweep with the same prompt, before six questions were reworded, gave macro-F1 within 0.009 and judge scores within 0.04 of these runs, which is the run-to-run noise at temperature 0. Some catalysts are missed at every k (n013, n014, n092–n094), and n022 is always LONG against a SHORT label.

> [!NOTE]
> The LLM-only judge score is lower: without retrieved news the judge has less text to check the reason against, so more reasons count as unsupported. The judge has not been checked against hand labels; its spans in the MLflow traces show each verdict.
