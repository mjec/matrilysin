"""A show's episodes from a directory on disk, in place of a feed: config.toml's
dir. Each audio file directly in it is an episode, named by its file name (its
guid), titled by that name without the extension, and dated by when the file
last changed. Hidden files, other files and subdirectories are ignored, as is
a file whose name XML can't hold, since its guid goes in the served feed.

A file that changed in the last SETTLE may still be being written, and waits
for a later run: a truncated MP3 still decodes, so it would be served short.

The directory is config.toml's, so trusted, and its files are only read: fetch
copies each in before it looks at it, and never moves or deletes one.

feed_xml makes the upstream feed for the episodes, for fetch to rewrite as it
would a remote one: it points at the files, so it is never served as it is.
"""

import datetime
import email.utils
import os
import pathlib
import re
import shutil
from collections.abc import Sequence
from xml.etree import ElementTree

from matrilysin.feed import AUDIO_EXTENSIONS, Episode
from matrilysin.net import DownloadError, TooLargeError

SETTLE = datetime.timedelta(minutes=5)

# What an enclosure says each of AUDIO_EXTENSIONS is: podcast apps go by it.
TYPES = {
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".mp4": "audio/mp4",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".oga": "audio/ogg",
    ".opus": "audio/ogg",
}

# XML 1.0's characters: no control characters but tab and newlines, and no
# lone surrogates, which is how os.fsdecode keeps bytes it can't decode.
XML_CHARS = re.compile("[\t\n\r\x20-퟿-�\U00010000-\U0010ffff]*")


def xml_safe(name: str) -> bool:
    return XML_CHARS.fullmatch(name) is not None


def episodes(directory: str, now: datetime.datetime) -> list[Episode]:
    """The audio files directly in directory that last changed before now less
    SETTLE, newest first. Raises OSError if it can't be read."""
    eps: list[Episode] = []
    with os.scandir(directory) as entries:
        for entry in entries:
            stem, ext = os.path.splitext(entry.name)
            if entry.name.startswith(".") or ext.lower() not in AUDIO_EXTENSIONS or not xml_safe(entry.name):
                continue
            if not entry.is_file():
                continue
            changed = datetime.datetime.fromtimestamp(entry.stat().st_mtime, datetime.UTC)
            if now - changed < SETTLE:
                continue
            url = pathlib.Path(os.path.abspath(entry.path)).as_uri()
            eps.append(Episode(guid=entry.name, title=stem, published=changed.isoformat(), url=url))
    eps.sort(key=lambda e: (datetime.datetime.fromisoformat(e.published), e.guid), reverse=True)
    return eps


def path_of(directory: str, ep: Episode) -> str:
    """Where ep's file is: its guid is its name in directory."""
    return os.path.join(directory, ep.guid)


def copy_in(directory: str, ep: Episode, dest: str, *, max_bytes: int) -> None:
    """Copy ep's file to dest, or raise DownloadError and leave nothing, as
    net.download does: TooLargeError past max_bytes, or DownloadError, to try
    again, if it can't be read (gone since it was listed, say)."""
    src = path_of(directory, ep)
    part = dest + ".part"
    try:
        size = os.path.getsize(src)
        if size > max_bytes:
            raise TooLargeError(f"{size} bytes, over the {max_bytes} allowed")
        shutil.copyfile(src, part)
        os.replace(part, dest)
    except OSError as err:
        if os.path.exists(part):
            os.remove(part)
        raise DownloadError(f"{type(err).__name__}: {err}") from err


def feed_xml(title: str, eps: Sequence[Episode]) -> bytes:
    """An RSS feed titled title, with an item for each of eps."""
    rss = ElementTree.Element("rss", version="2.0")
    channel = ElementTree.SubElement(rss, "channel")
    ElementTree.SubElement(channel, "title").text = title
    ElementTree.SubElement(channel, "description").text = title
    for e in eps:
        item = ElementTree.SubElement(channel, "item")
        ElementTree.SubElement(item, "title").text = e.title
        ElementTree.SubElement(item, "guid", isPermaLink="false").text = e.guid
        published = datetime.datetime.fromisoformat(e.published)
        ElementTree.SubElement(item, "pubDate").text = email.utils.format_datetime(published)
        ext = os.path.splitext(e.guid)[1].lower()
        ElementTree.SubElement(item, "enclosure", url=e.url, length="0", type=TYPES[ext])
    return ElementTree.tostring(rss, encoding="utf-8", xml_declaration=True)
