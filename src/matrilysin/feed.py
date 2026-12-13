"""Podcast feeds: the episodes in one, and a file name for each."""

import dataclasses
import datetime
import email.utils
import os
import re
import urllib.parse
from xml.etree import ElementTree


@dataclasses.dataclass(frozen=True)
class Episode:
    guid: str
    title: str
    published: str  # ISO 8601
    url: str


def parse_feed(xml_bytes: bytes) -> list[Episode]:
    """Episodes with an audio enclosure, newest first."""
    root = ElementTree.fromstring(xml_bytes)
    eps: list[Episode] = []
    for item in root.iter("item"):
        enc = item.find("enclosure")
        url = enc.get("url") if enc is not None else None
        if not url:
            continue
        title = (item.findtext("title") or "").strip()
        guid = (item.findtext("guid") or url).strip()
        pub = item.findtext("pubDate")
        published = email.utils.parsedate_to_datetime(pub) if pub else datetime.datetime.min
        if published.tzinfo is None:
            published = published.replace(tzinfo=datetime.UTC)
        eps.append(Episode(guid=guid, title=title, published=published.isoformat(), url=url))
    if not eps:
        raise ValueError("feed has no items with an enclosure")
    eps.sort(key=lambda e: datetime.datetime.fromisoformat(e.published), reverse=True)
    return eps


def episode_filename(ep: Episode) -> str:
    date = ep.published[:10]
    slug = re.sub(r"[^a-z0-9]+", "-", ep.title.lower()).strip("-")[:60].rstrip("-")
    ext = os.path.splitext(urllib.parse.urlparse(ep.url).path)[1].lower() or ".mp3"
    return f"{date}-{slug}{ext}"
