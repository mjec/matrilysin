"""Podcast feeds: the episodes in one, a file name for each, and the feed we
serve in place of the upstream one.

rewrite_feed's rules: a podcast app must only ever reach our cut audio.

- Only the items we serve stay, in upstream order: filtered, unprocessed and
  pruned episodes are gone. An episode is an item that's the channel's child;
  an item anywhere else goes too. A served episode upstream no longer lists comes
  back from its saved item (items_by_guid), after the rest, newest first.
- Each item's enclosure points at our file, with its length; extra enclosures
  go. itunes:duration is the cut file's, when known. An item with no guid gets
  its upstream enclosure URL as one, since that was its identity.
- Other routes to the uncut audio (media:content, media:group,
  podcast:alternateEnclosure) go, and so does metadata timed against it
  (chapters, transcripts, soundbites), which no longer lines up.
- The channel gets itunes:block Yes, so directories don't list it, and loses its
  links back upstream: itunes:new-feed-url (apps would move subscribers back)
  and atom:link (self, hub and paging links).
- The channel's title and author are reworded, if asked (Relabel), so it's
  clear in an app which podcasts are ours. Its episodes keep their own.
- Its cover is ours, if given one: in itunes:image, and image if it has that.
  Other copies of upstream's (podcast:images, media:thumbnail) go.
- Namespace prefixes stay as upstream wrote them: some apps match them literally.
"""

import dataclasses
import datetime
import email.utils
import hashlib
import io
import os
import re
import urllib.parse
from collections.abc import Mapping
from xml.etree import ElementTree
from xml.parsers import expat

# A feed with thousands of episodes runs to a few MB.
MAX_FEED_BYTES = 32 * 1024 * 1024

# Enclosures are downloaded with urlopen, which also reads file:// (a local file)
# and ftp:// (hosts http can't reach).
ENCLOSURE_SCHEMES = {"http", "https"}
# The extension picks ffmpeg's output muxer and the web server's content type,
# so it comes from this list: anything else (.html, say) is named .mp3.
AUDIO_EXTENSIONS = {".mp3", ".m4a", ".mp4", ".aac", ".ogg", ".oga", ".opus"}

ITUNES = "http://www.itunes.com/dtds/podcast-1.0.dtd"
ATOM = "http://www.w3.org/2005/Atom"
MEDIA = "http://search.yahoo.com/mrss/"
PODCAST = "https://podcastindex.org/namespace/1.0"
GOOGLEPLAY = "http://www.google.com/schemas/play-podcasts/1.0"
PSC = "http://podlove.org/simple-chapters"

# RSS's episodes: items that are the channel's children, from the root <rss>.
CHANNEL_ITEMS = "channel/item"

DROP_FROM_ITEM = {
    f"{{{MEDIA}}}content",
    f"{{{MEDIA}}}group",
    f"{{{PODCAST}}}alternateEnclosure",
    f"{{{PODCAST}}}chapters",
    f"{{{PODCAST}}}transcript",
    f"{{{PODCAST}}}soundbite",
    f"{{{PSC}}}chapters",
}
# itunes:block goes too, and comes back as Yes.
DROP_FROM_CHANNEL = {f"{{{ITUNES}}}new-feed-url", f"{{{ATOM}}}link", f"{{{ITUNES}}}block"}


# XML 1.0's characters: no control characters but tab and newlines, and no
# lone surrogates, which is how os.fsdecode keeps bytes it can't decode.
XML_CHARS = re.compile("[\t\n\r\x20-퟿-�\U00010000-\U0010ffff]*")


def xml_safe(text: str) -> bool:
    return XML_CHARS.fullmatch(text) is not None


# Copies of the channel's cover, which go when we serve our own.
OTHER_COVERS = {
    f"{{{PODCAST}}}images",
    f"{{{PODCAST}}}image",
    f"{{{GOOGLEPLAY}}}image",
    f"{{{MEDIA}}}thumbnail",
}

EARLIEST = datetime.datetime.min.replace(tzinfo=datetime.UTC)


@dataclasses.dataclass(frozen=True)
class Episode:
    guid: str
    title: str
    published: str  # ISO 8601
    url: str


@dataclasses.dataclass(frozen=True)
class Served:
    """An episode as we serve it."""

    url: str
    length: int  # bytes
    duration: float | None  # seconds; None keeps upstream's, if any
    # Its item as items_by_guid saved it: served if upstream no longer lists it.
    item: bytes | None = None


# In a Relabel's text, where upstream's own goes. Replaced as it is, not by
# % formatting: a title may well hold a % of its own.
ORIGINAL = "%s"


@dataclasses.dataclass(frozen=True)
class Relabel:
    """What the channel says it is, in place of what upstream says. None leaves
    upstream's; ORIGINAL in a text stands for it."""

    title: str | None = None
    author: str | None = None
    cover: str | None = None  # the URL of ours


def published(item: ElementTree.Element) -> datetime.datetime | None:
    """An item's pubDate, or None if it has none we can read. RSS dates are RFC
    822; ISO 8601 is a common slip, so that's read too. A date with no time
    zone is taken as UTC."""
    pub = (item.findtext("pubDate") or "").strip()
    for parse in (email.utils.parsedate_to_datetime, datetime.datetime.fromisoformat):
        try:
            when = parse(pub)
        except ValueError:
            continue
        return when if when.tzinfo else when.replace(tzinfo=datetime.UTC)
    return None


def item_guid(item: ElementTree.Element, url: str) -> str:
    """An item's guid, or its enclosure URL if it has none, or a blank one."""
    return (item.findtext("guid") or "").strip() or url.strip()


class RootReached(Exception):  # noqa: N818 -- control flow, not an error
    pass


def check_untrusted(xml_bytes: bytes) -> None:
    """Refuse a feed too large to parse, or one that declares entities.

    The Python docs warn that Expat before 2.7.2 may be open to entity
    expansion ("billion laughs", "quadratic blowup") and large-token attacks,
    and which Expat Python uses depends on how it was built. Feeds need no
    entities, so refuse any internal DTD subset, where they would be declared.
    A bare DOCTYPE, as in RSS 0.91, is fine: Expat doesn't fetch external DTDs.

    It reads up to the root element, since a DTD comes before it, and refuses
    a prolog it can't read rather than trust ElementTree to refuse it too.
    """
    if len(xml_bytes) > MAX_FEED_BYTES:
        raise ValueError(f"feed is {len(xml_bytes)} bytes, larger than the {MAX_FEED_BYTES} allowed")

    def doctype(_name: str, _sysid: str | None, _pubid: str | None, has_internal_subset: bool) -> None:
        if has_internal_subset:
            raise ValueError("feed declares an internal DTD subset, which could hold entities; refused")

    def root(_name: str, _attrs: object) -> None:
        raise RootReached  # a DTD comes before the root element, so stop here

    parser = expat.ParserCreate()
    parser.StartDoctypeDeclHandler = doctype
    parser.StartElementHandler = root
    try:
        parser.Parse(xml_bytes, True)
    except RootReached:
        pass
    except (expat.ExpatError, LookupError) as err:  # LookupError: an encoding Python doesn't know
        raise ValueError(f"feed is not well-formed XML before its root element: {err}") from None


def parse_feed(xml_bytes: bytes, now: datetime.datetime | None = None) -> list[Episode]:
    """Episodes with an http or https enclosure, newest first.

    An episode whose date can't be read (see published) is dated now (or now
    if given). fetch keeps each episode's date from when it first saw it, so
    that's when it first saw it: not the earliest date, which would have it
    pruned as soon as it's cut.
    """
    now = now or datetime.datetime.now(datetime.UTC)
    check_untrusted(xml_bytes)
    root = ElementTree.fromstring(xml_bytes)
    eps: list[Episode] = []
    for item in root.iterfind(CHANNEL_ITEMS):
        enc = item.find("enclosure")
        url = enc.get("url") if enc is not None else None
        if not url or urllib.parse.urlparse(url).scheme not in ENCLOSURE_SCHEMES:
            continue
        title = (item.findtext("title") or "").strip()
        when = published(item) or now
        eps.append(Episode(guid=item_guid(item, url), title=title, published=when.isoformat(), url=url))
    if not eps:
        raise ValueError("feed has no items with an enclosure")
    eps.sort(key=lambda e: datetime.datetime.fromisoformat(e.published), reverse=True)
    return eps


def episode_filename(ep: Episode) -> str:
    """Date and title, to read, then a hash of the guid: two episodes with the
    same date and title mustn't overwrite each other. The extension is the
    URL's if it's an audio one, as ffmpeg picks its muxer by it."""
    date = ep.published[:10]
    slug = re.sub(r"[^a-z0-9]+", "-", ep.title.lower()).strip("-")[:60].rstrip("-")
    tag = hashlib.sha256(ep.guid.encode()).hexdigest()[:8]
    ext = os.path.splitext(urllib.parse.urlparse(ep.url).path)[1].lower()
    return f"{date}-{slug}-{tag}{ext if ext in AUDIO_EXTENSIONS else '.mp3'}"


def rewrite_feed(xml_bytes: bytes, served: Mapping[str, Served], relabel: Relabel = Relabel()) -> bytes:
    """The feed to serve in place of xml_bytes, with only the items served names
    (by item_guid), and the channel relabelled. See this module's docstring for
    the rules."""
    check_untrusted(xml_bytes)
    root = ElementTree.fromstring(xml_bytes)
    channel = root.find("channel")
    if channel is None:
        raise ValueError("feed has no channel")
    upstream: set[str] = set()
    for el in list(channel):
        if el.tag in DROP_FROM_CHANNEL:
            channel.remove(el)
        elif el.tag == "item":
            enc = el.find("enclosure")
            url = enc.get("url") if enc is not None else None
            guid = item_guid(el, url) if url else None
            s = served.get(guid) if guid else None
            if guid is None or s is None:
                channel.remove(el)
            else:
                upstream.add(guid)
                serve_item(el, s)
    kept: list[ElementTree.Element] = []
    saved: list[bytes] = []
    for guid, s in served.items():
        if guid not in upstream and s.item is not None:
            check_untrusted(s.item)
            saved.append(s.item)
            el = ElementTree.fromstring(s.item)
            serve_item(el, s)
            kept.append(el)
    drop_stray_items(root, channel)
    # Upstream lists newest first, and what it dropped is older still.
    channel.extend(sorted(kept, key=lambda el: published(el) or EARLIEST, reverse=True))
    add_to_channel(channel, f"{{{ITUNES}}}block").text = "Yes"
    relabel_channel(channel, relabel)
    ElementTree.indent(root)  # added and removed elements leave ragged whitespace
    # The registry is global, and the last prefix registered for a URI wins:
    # itunes for our itunes:block, then saved items', then upstream's.
    ElementTree.register_namespace("itunes", ITUNES)
    for item in saved:
        register_prefixes(item)
    register_prefixes(xml_bytes)
    return ElementTree.tostring(root, encoding="utf-8", xml_declaration=True)


def relabel_channel(channel: ElementTree.Element, relabel: Relabel) -> None:
    if relabel.title is not None:
        reword(channel, "title", relabel.title)
        for path in (f"{{{ITUNES}}}title", "image/title"):  # copies, if it has them
            for el in channel.iterfind(path):
                if (text := with_original(relabel.title, el.text)) is not None:
                    el.text = text
    if relabel.author is not None:
        reword(channel, f"{{{ITUNES}}}author", relabel.author)
    if relabel.cover is not None:
        replace_cover(channel, relabel.cover)


def cover_url(xml_bytes: bytes) -> str | None:
    """The URL of the channel's cover, if it has one: itunes:image, the larger, or
    else image."""
    check_untrusted(xml_bytes)
    channel = ElementTree.fromstring(xml_bytes).find("channel")
    if channel is None:
        return None
    image = channel.find(f"{{{ITUNES}}}image")
    href = image.get("href", "") if image is not None else ""
    return href.strip() or (channel.findtext("image/url") or "").strip() or None


def replace_cover(channel: ElementTree.Element, url: str) -> None:
    for el in list(channel):
        if el.tag in OTHER_COVERS or el.tag == f"{{{ITUNES}}}image":
            channel.remove(el)
    add_to_channel(channel, f"{{{ITUNES}}}image").set("href", url)
    image = channel.find("image")
    if image is None:
        return
    for el in [el for el in image if el.tag in ("url", "width", "height")]:  # upstream's size, and optional
        image.remove(el)
    ElementTree.SubElement(image, "url").text = url


def add_to_channel(channel: ElementTree.Element, tag: str) -> ElementTree.Element:
    """A new element in channel, before its items."""
    first_item = next((i for i, el in enumerate(channel) if el.tag == "item"), len(channel))
    el = ElementTree.Element(tag)
    channel.insert(first_item, el)
    return el


def with_original(text: str, original: str | None) -> str | None:
    """text with original in place of ORIGINAL, or None if it needs original
    and that's missing or blank: "%s via us" would read " via us"."""
    if ORIGINAL in text and not (original or "").strip():
        return None
    return text.replace(ORIGINAL, (original or "").strip())


def reword(channel: ElementTree.Element, tag: str, text: str) -> None:
    """Set channel's tag to text (see with_original), adding it if it's missing."""
    el = channel.find(tag)
    reworded = with_original(text, el.text if el is not None else None)
    if reworded is None:
        return
    if el is None:
        el = add_to_channel(channel, tag)
    el.text = reworded


def drop_stray_items(root: ElementTree.Element, channel: ElementTree.Element) -> None:
    """Remove every item that isn't the channel's child: not an episode to us,
    but an app that looks for items anywhere would find upstream's audio."""
    for parent in root.iter():
        if parent is not channel:
            for el in [el for el in parent if el.tag == "item"]:
                parent.remove(el)


def serve_item(item: ElementTree.Element, served: Served) -> None:
    enclosures = item.findall("enclosure")
    for el in [*enclosures[1:], *(el for el in item if el.tag in DROP_FROM_ITEM)]:
        item.remove(el)
    guid = item.find("guid")
    if guid is None or not (guid.text or "").strip():
        # Its identity was its enclosure URL, about to change: keep it as a guid.
        if guid is None:
            guid = ElementTree.SubElement(item, "guid")
        guid.set("isPermaLink", "false")
        guid.text = item_guid(item, enclosures[0].get("url", ""))
    enclosures[0].set("url", served.url)
    enclosures[0].set("length", str(served.length))
    if served.duration is not None:
        duration = item.find(f"{{{ITUNES}}}duration")
        if duration is None:
            duration = ElementTree.SubElement(item, f"{{{ITUNES}}}duration")
        duration.text = hms(served.duration)


def hms(seconds: float) -> str:
    s = round(seconds)
    return f"{s // 3600:02}:{s // 60 % 60:02}:{s % 60:02}"


def items_by_guid(xml_bytes: bytes) -> dict[str, bytes]:
    """Each item with an enclosure, serialized on its own with its namespace
    declarations, by item_guid: kept to serve once upstream stops listing it."""
    check_untrusted(xml_bytes)
    register_prefixes(xml_bytes)
    items: dict[str, bytes] = {}
    for item in ElementTree.fromstring(xml_bytes).iterfind(CHANNEL_ITEMS):
        enc = item.find("enclosure")
        url = enc.get("url") if enc is not None else None
        if url:
            item.tail = None
            items[item_guid(item, url)] = ElementTree.tostring(item, encoding="utf-8")
    return items


def register_prefixes(xml_bytes: bytes) -> None:
    """ElementTree names namespaces ns0, ns1... unless they are registered, and
    the registry is global: register the document's own prefixes before writing."""
    for prefix, uri in namespaces(xml_bytes):
        if prefix and not re.fullmatch(r"ns\d+", prefix):
            ElementTree.register_namespace(prefix, uri)


def namespaces(xml_bytes: bytes) -> list[tuple[str, str]]:
    """Each (prefix, uri) the document declares."""
    return [ns for _, ns in ElementTree.iterparse(io.BytesIO(xml_bytes), events=("start-ns",))]
