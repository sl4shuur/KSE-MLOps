from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from cryptosignal.config import get_config
from cryptosignal.core.models import Signal
from cryptosignal.news.evaluate import (
    WRONG_ASSET_CREDIT,
    EvalCase,
    hit_rate,
    latency_quantiles,
    load_cases,
    mean_reciprocal_rank,
    trade_credit,
)
from cryptosignal.news.index import chunk_item
from cryptosignal.news.llm import Coin, SignalReply, load_prompt
from cryptosignal.news.sources import FileNewsSource, NewsItem, parse_rss, save_items

NOW = datetime(2026, 10, 21, tzinfo=UTC)

# Lab 3 asks for at least thirty retrieval questions.
MIN_QUESTIONS = 30
RSS = """<?xml version="1.0"?>
<rss version="2.0"><channel><title>Feed</title>
<item><title>Bitcoin &amp; markets</title><link>https://example.com/a</link>
<guid isPermaLink="false">a-1</guid><pubDate>Tue, 20 Oct 2026 14:00:00 +0000</pubDate>
<description>&lt;p&gt;Funds bought &lt;b&gt;BTC&lt;/b&gt; again.&lt;/p&gt;</description></item>
</channel></rss>"""


def test_rss_items_become_plain_text_news() -> None:
    (item,) = parse_rss(RSS, collected_at=NOW)
    assert item.id == "a-1"
    assert item.title == "Bitcoin & markets"
    assert item.text == "Funds bought BTC again."
    assert item.published_at == datetime(2026, 10, 20, 14, tzinfo=UTC)


def test_saved_items_read_back_through_the_file_source(tmp_path: Path) -> None:
    items = parse_rss(RSS, collected_at=NOW)
    save_items(items, tmp_path / "snapshot.jsonl")
    assert FileNewsSource(tmp_path / "snapshot.jsonl").fetch() == items


def test_labeled_set_loads_with_unique_ids() -> None:
    cases = load_cases(get_config().news.eval_set)
    assert len({case.id for case in cases}) == len(cases)


def test_questions_do_not_quote_their_titles() -> None:
    questions = [c for c in load_cases(get_config().news.eval_set) if c.question]
    assert len(questions) >= MIN_QUESTIONS
    for case in questions:
        title = case.title.lower().split()
        trigrams = {" ".join(title[i : i + 3]) for i in range(len(title) - 2)}
        assert not any(t in (case.question or "").lower() for t in trigrams), case.id


def test_chunks_share_the_overlap() -> None:
    item = NewsItem(
        id="n",
        title="t",
        text=" ".join(f"w{i}" for i in range(10)),
        url="",
        published_at=NOW,
        collected_at=NOW,
    )
    first, second, third = chunk_item(item, size=5, overlap=2)
    assert first.text.split()[-2:] == second.text.split()[:2]
    assert third.text.split()[-1] == "w9"


def test_retrieval_metrics() -> None:
    rankings = [["a", "b"], ["c", "a"], ["c", "d"]]
    relevant = [["a"], ["a"], ["a"]]
    assert hit_rate(rankings, relevant) == pytest.approx(2 / 3)
    assert mean_reciprocal_rank(rankings, relevant) == pytest.approx((1 + 1 / 2 + 0) / 3)


def test_prompt_hash_follows_the_file(tmp_path: Path) -> None:
    path = tmp_path / "prompt.md"
    path.write_text("one", encoding="utf-8")
    first = load_prompt(path).sha256
    path.write_text("two", encoding="utf-8")
    assert load_prompt(path).sha256 != first


def test_unknown_signal_is_rejected() -> None:
    assert (
        SignalReply.model_validate_json('{"signal": "LONG", "reason": "r"}').signal is Signal.LONG
    )
    with pytest.raises(ValidationError):
        SignalReply.model_validate_json('{"signal": "BUY", "reason": "r"}')


def test_latency_quantiles() -> None:
    p50, p95 = latency_quantiles([float(second) for second in range(1, 21)])
    assert p50 == 10.5
    assert 19 <= p95 <= 20


def test_trade_credit() -> None:
    case = EvalCase(
        id="n",
        title="t",
        text="x",
        url="",
        published_at=NOW,
        collected_at=NOW,
        asset=Coin.ETH,
        signal=Signal.LONG,
        event_group=None,
    )
    assert trade_credit(case, Signal.LONG, Coin.ETH) == 1
    assert trade_credit(case, Signal.LONG, Coin.BTC) == WRONG_ASSET_CREDIT
    assert trade_credit(case, Signal.SHORT, Coin.ETH) == 0
    neutral = case.model_copy(update={"signal": Signal.NONE})
    assert trade_credit(neutral, Signal.NONE, None) == 1
