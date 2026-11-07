"""News sources behind one interface: the CoinDesk RSS feed and JSONL files."""

import html
import re
import xml.etree.ElementTree as ElementTree
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path

import requests
from pydantic import AwareDatetime, BaseModel

TAG = re.compile(r"<[^>]+>")


class NewsItem(BaseModel):
    id: str
    title: str
    text: str
    url: str
    published_at: AwareDatetime
    collected_at: AwareDatetime


class NewsSource(ABC):
    @abstractmethod
    def fetch(self) -> list[NewsItem]:
        """Return every item the source currently offers."""


class RssNewsSource(NewsSource):
    def __init__(self, url: str, timeout_seconds: float = 10) -> None:
        self.url = url
        self.timeout_seconds = timeout_seconds

    def fetch(self) -> list[NewsItem]:
        response = requests.get(self.url, timeout=self.timeout_seconds)
        response.raise_for_status()
        return parse_rss(response.text, collected_at=datetime.now(UTC))


class FileNewsSource(NewsSource):
    """Items stored as JSON lines, such as the hand-written set or a saved RSS snapshot."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def fetch(self) -> list[NewsItem]:
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [NewsItem.model_validate_json(line) for line in lines if line.strip()]


def parse_rss(document: str, collected_at: datetime) -> list[NewsItem]:
    """Read RSS 2.0 `<item>` elements: guid, title, link, description, and pubDate."""

    # https://docs.python.org/3/library/xml.etree.elementtree.html#parsing-xml
    channel = ElementTree.fromstring(document).find("channel")
    items = []
    for element in channel.findall("item") if channel is not None else []:
        link = element.findtext("link", "")
        description = html.unescape(TAG.sub(" ", element.findtext("description", "")))

        # RSS dates use RFC 2822: https://docs.python.org/3/library/email.utils.html#email.utils.parsedate_to_datetime
        published_at = parsedate_to_datetime(element.findtext("pubDate", ""))
        items.append(
            NewsItem(
                id=element.findtext("guid") or link,
                title=element.findtext("title", "").strip(),
                text=" ".join(description.split()),
                url=link,
                published_at=published_at,
                collected_at=collected_at,
            )
        )
    return items


def save_items(items: list[NewsItem], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{item.model_dump_json()}\n" for item in items), encoding="utf-8")
