"""Tests for feed parsing, rewriting and episode file names.

Run from the repository root:
    uv run python -m unittest discover -s tests -v
"""

import dataclasses
import datetime
import unittest
from typing import ClassVar
from unittest import mock
from xml.etree import ElementTree

from matrilysin import feed

FEED = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">
<channel>
  <title>Show</title>
  <item>
    <title>Older one</title>
    <guid isPermaLink="false">abc-1</guid>
    <pubDate>Mon, 01 Dec 2026 10:00:00 +0000</pubDate>
    <enclosure url="https://cdn.example/a.mp3?tracking=1" length="1" type="audio/mpeg"/>
  </item>
  <item>
    <title>Newer one</title>
    <guid>abc-2</guid>
    <pubDate>Mon, 08 Dec 2026 10:00:00 -0500</pubDate>
    <enclosure url="https://cdn.example/b.m4a" length="1" type="audio/mp4"/>
  </item>
  <item>
    <title>Trailer, no audio</title>
    <guid>abc-3</guid>
    <pubDate>Tue, 09 Dec 2026 10:00:00 +0000</pubDate>
  </item>
</channel>
</rss>
"""


class ParseFeedTest(unittest.TestCase):
    def test_returns_episodes_newest_first_and_skips_items_without_audio(self) -> None:
        eps = feed.parse_feed(FEED)
        self.assertEqual([e.guid for e in eps], ["abc-2", "abc-1"])
        self.assertEqual(eps[0].title, "Newer one")
        self.assertEqual(eps[0].url, "https://cdn.example/b.m4a")
        self.assertEqual(eps[0].published, "2026-12-08T10:00:00-05:00")

    def test_skips_enclosures_that_are_not_http(self) -> None:
        # urlopen reads file:// too, and ftp:// reaches hosts http can't.
        items = "".join(
            f"<item><guid>{scheme}</guid><enclosure url='{scheme}://cdn.example/a.mp3'/></item>"
            for scheme in ("https", "http", "HTTPS", "file", "ftp", "data")
        )
        eps = feed.parse_feed(f"<rss><channel>{items}</channel></rss>".encode())
        self.assertEqual(sorted(e.guid for e in eps), ["HTTPS", "http", "https"])

    def test_a_date_it_cannot_read_is_now(self) -> None:
        # One bad pubDate used to fail the whole feed, every run. Not the
        # earliest date either: with keep set, fetch would cut the episode and
        # prune it in the same run. fetch keeps the date it first saw.
        now = datetime.datetime(2026, 12, 13, 12, 0, tzinfo=datetime.UTC)
        dates = {
            "rfc": "<pubDate>Mon, 01 Dec 2026 10:00:00 +0000</pubDate>",
            "iso": "<pubDate>2026-12-05T10:00:00Z</pubDate>",
            "iso-naive": "<pubDate>2026-12-06</pubDate>",
            "garbage": "<pubDate>yesterday-ish</pubDate>",
            "feb-31": "<pubDate>Tue, 31 Feb 2026 00:00:00 GMT</pubDate>",
            "year-99999": "<pubDate>Mon, 01 Jan 99999 00:00:00 GMT</pubDate>",
            "missing": "",
        }
        items = "".join(
            f"<item><guid>{g}</guid>{d}<enclosure url='https://cdn.example/{g}.mp3'/></item>" for g, d in dates.items()
        )
        eps = {e.guid: e.published for e in feed.parse_feed(f"<rss><channel>{items}</channel></rss>".encode(), now)}
        self.assertEqual(
            eps,
            {
                "rfc": "2026-12-01T10:00:00+00:00",
                "iso": "2026-12-05T10:00:00+00:00",
                "iso-naive": "2026-12-06T00:00:00+00:00",
                **{g: now.isoformat() for g in ("garbage", "feb-31", "year-99999", "missing")},
            },
        )

    def test_a_blank_guid_is_no_guid(self) -> None:
        # All such items would share the guid "", and only one ever be served.
        items = "".join(
            f"<item><guid>{g}</guid><enclosure url='https://cdn.example/{n}.mp3'/></item>"
            for n, g in enumerate(["  ", "", "\n", " x "])
        )
        eps = feed.parse_feed(f"<rss><channel>{items}</channel></rss>".encode())
        self.assertEqual(sorted(e.guid for e in eps), [*(f"https://cdn.example/{n}.mp3" for n in range(3)), "x"])

    def test_rejects_a_feed_with_no_episodes(self) -> None:
        with self.assertRaisesRegex(ValueError, "no items with an enclosure"):
            feed.parse_feed(b"<rss><channel><title>x</title></channel></rss>")


LAUGHS = b"""<?xml version="1.0"?>
<!DOCTYPE rss [
  <!ENTITY lol "lol">
  <!ENTITY lol2 "&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;">
]>
<rss><channel><item><title>&lol2;</title><enclosure url="https://cdn.example/a.mp3"/></item></channel></rss>
"""

NETSCAPE = b"""<?xml version="1.0"?>
<!DOCTYPE rss PUBLIC "-//Netscape Communications//DTD RSS 0.91//EN"
  "http://my.netscape.com/publish/formats/rss-0.91.dtd">
<rss version="0.91"><channel><item><title>Old</title><enclosure url="https://cdn.example/a.mp3"/></item></channel></rss>
"""


class KeptItemsTest(unittest.TestCase):
    """An episode upstream no longer lists stays in our feed, from its saved item."""

    def setUp(self) -> None:
        self.items = feed.items_by_guid(UPSTREAM)

    def test_each_item_by_guid_with_its_namespaces(self) -> None:
        self.assertEqual(set(self.items), {"abc-1", "abc-2", "https://cdn.example/c.mp3"})
        item = ElementTree.fromstring(self.items["abc-1"])
        self.assertEqual(item.findtext("itunes:duration", namespaces=NS), "47:00")

    def test_a_served_item_upstream_dropped_comes_back_rewritten_after_the_rest(self) -> None:
        upstream_now = UPSTREAM.replace(b'<guid isPermaLink="false">abc-1</guid>', b"<guid>abc-9</guid>")
        served = {
            "abc-9": feed.Served(url="https://ours.example/9.mp3", length=9, duration=9),
            "abc-1": feed.Served(url="https://ours.example/1.mp3", length=1, duration=1, item=self.items["abc-1"]),
        }
        channel = ElementTree.fromstring(feed.rewrite_feed(upstream_now, served)).find("channel")
        assert channel is not None
        items = channel.findall("item")
        self.assertEqual([i.findtext("guid") for i in items], ["abc-9", "abc-1"])
        kept = items[1]
        enclosure = kept.find("enclosure")
        assert enclosure is not None
        self.assertEqual((enclosure.get("url"), enclosure.get("length")), ("https://ours.example/1.mp3", "1"))
        self.assertEqual(kept.findtext("itunes:duration", namespaces=NS), "00:00:01")
        self.assertEqual(kept.findall("media:content", namespaces=NS), [])

    def test_a_saved_item_with_an_unreadable_date_comes_back_last(self) -> None:
        saved = self.items["abc-1"].replace(b"Mon, 01 Dec 2026 10:00:00 +0000", b"whenever")
        served = {
            "abc-2": feed.Served(url="https://ours.example/2.mp3", length=2, duration=2),
            "gone": feed.Served(
                url="https://ours.example/g.mp3", length=1, duration=1, item=saved.replace(b"abc-1", b"gone")
            ),
            "old": feed.Served(
                url="https://ours.example/o.mp3",
                length=1,
                duration=1,
                item=self.items["abc-1"].replace(b"abc-1", b"old"),
            ),
        }
        channel = ElementTree.fromstring(feed.rewrite_feed(UPSTREAM, served)).find("channel")
        assert channel is not None
        self.assertEqual([i.findtext("guid") for i in channel.findall("item")], ["abc-2", "old", "gone"])

    def test_upstreams_item_wins_over_a_saved_one(self) -> None:
        saved = self.items["abc-1"].replace(b"Served, with everything", b"Old title")
        served = {"abc-1": feed.Served(url="https://ours.example/1.mp3", length=1, duration=1, item=saved)}
        channel = ElementTree.fromstring(feed.rewrite_feed(UPSTREAM, served)).find("channel")
        assert channel is not None
        self.assertEqual([i.findtext("title") for i in channel.findall("item")], ["Served, with everything"])


class UntrustedXmlTest(unittest.TestCase):
    """Feeds are untrusted, and the Expat behind ElementTree may predate the fixes
    for entity expansion attacks: refuse what needs them."""

    def test_entity_declarations_are_refused(self) -> None:
        def rewrite(xml: bytes) -> bytes:
            return feed.rewrite_feed(xml, {})

        for parse in (feed.parse_feed, rewrite):
            with self.subTest(parse), self.assertRaisesRegex(ValueError, "internal DTD subset"):
                parse(LAUGHS)

    def test_a_prolog_it_cannot_read_is_refused(self) -> None:
        # Fail closed: the check reads up to the root element, where a DTD
        # would be, and mustn't wave through a prolog it couldn't read, trusting
        # ElementTree to refuse it too. Past the root, ElementTree reports.
        for xml in (b"not xml", b"<!DOCTYPE rss", b"<?xml version='1.0' encoding='bogus'?><rss/>"):
            with self.subTest(xml), self.assertRaisesRegex(ValueError, "not well-formed XML before its root"):
                feed.check_untrusted(xml)

    def test_a_doctype_without_an_internal_subset_is_fine(self) -> None:
        self.assertEqual([e.title for e in feed.parse_feed(NETSCAPE)], ["Old"])

    def test_an_oversized_feed_is_refused(self) -> None:
        with (
            mock.patch.object(feed, "MAX_FEED_BYTES", len(FEED) - 1),
            self.assertRaisesRegex(ValueError, "larger than"),
        ):
            feed.parse_feed(FEED)


class EpisodeFilenameTest(unittest.TestCase):
    def test_date_and_slug_and_extension_from_url_path(self) -> None:
        e = feed.Episode(
            guid="x",
            title="Ep. 12: Money & Stuff!",
            published="2026-12-08T10:00:00-05:00",
            url="https://cdn.example/path/file.M4A?x=1",
        )
        self.assertRegex(feed.episode_filename(e), r"^2026-12-08-ep-12-money-stuff-[0-9a-f]{8}\.m4a$")

    def test_defaults_to_mp3_and_truncates_long_titles(self) -> None:
        e = feed.Episode(
            guid="x", title="a" * 200, published="2026-12-08T10:00:00+00:00", url="https://cdn.example/stream"
        )
        name = feed.episode_filename(e)
        self.assertTrue(name.endswith(".mp3"))
        self.assertLessEqual(len(name), 90)

    def test_same_date_and_title_differ_by_guid(self) -> None:
        # Or the second would overwrite the first.
        a = feed.Episode(guid="one", title="Same", published="2026-12-08T10:00:00+00:00", url="https://c.example/x.m4a")
        b = dataclasses.replace(a, guid="two")
        self.assertNotEqual(feed.episode_filename(a), feed.episode_filename(b))
        self.assertEqual(
            feed.episode_filename(a), feed.episode_filename(dataclasses.replace(a, url="https://d.example/x.m4a"))
        )

    def test_an_extension_that_is_not_audio_becomes_mp3(self) -> None:
        # ffmpeg picks its output muxer by extension, and the web server a
        # content type: .html would be served as a page from our domain.
        for path in ("x.html", "x.svg", "x.m3u8", "x.mp3.exe", "x.mp3 "):
            e = feed.Episode(
                guid="x", title="t", published="2026-12-08T10:00:00+00:00", url=f"https://c.example/{path}"
            )
            self.assertRegex(feed.episode_filename(e), r"^2026-12-08-t-[0-9a-f]{8}\.mp3$", path)


UPSTREAM = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"
     xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd"
     xmlns:atom="http://www.w3.org/2005/Atom"
     xmlns:media="http://search.yahoo.com/mrss/"
     xmlns:podcast="https://podcastindex.org/namespace/1.0"
     xmlns:psc="http://podlove.org/simple-chapters">
<channel>
  <title>Show</title>
  <atom:link href="https://upstream.example/rss" rel="self" type="application/rss+xml"/>
  <atom:link href="https://pubsubhubbub.example/" rel="hub"/>
  <itunes:new-feed-url>https://upstream.example/new-rss</itunes:new-feed-url>
  <itunes:block>no</itunes:block>
  <itunes:author>Host</itunes:author>
  <item>
    <title>Served, with everything</title>
    <guid isPermaLink="false">abc-1</guid>
    <pubDate>Mon, 01 Dec 2026 10:00:00 +0000</pubDate>
    <enclosure url="https://cdn.example/a.mp3?tracking=1" length="111" type="audio/mpeg"/>
    <enclosure url="https://cdn.example/a-again.mp3" length="112" type="audio/mpeg"/>
    <itunes:duration>47:00</itunes:duration>
    <itunes:episode>12</itunes:episode>
    <media:content url="https://cdn.example/a.mp3" type="audio/mpeg"/>
    <media:group><media:content url="https://cdn.example/a-hi.mp3"/></media:group>
    <podcast:alternateEnclosure type="audio/opus"><podcast:source uri="https://cdn.example/a.opus"/></podcast:alternateEnclosure>
    <podcast:chapters url="https://cdn.example/a.json" type="application/json+chapters"/>
    <podcast:transcript url="https://cdn.example/a.vtt" type="text/vtt"/>
    <podcast:soundbite startTime="60" duration="30"/>
    <psc:chapters version="1.2"><psc:chapter start="00:10:00" title="Two"/></psc:chapters>
  </item>
  <item>
    <title>Not served</title>
    <guid>abc-2</guid>
    <pubDate>Mon, 08 Dec 2026 10:00:00 +0000</pubDate>
    <enclosure url="https://cdn.example/b.mp3" length="222" type="audio/mpeg"/>
  </item>
  <item>
    <title>Served, no guid, no duration</title>
    <pubDate>Tue, 09 Dec 2026 10:00:00 +0000</pubDate>
    <enclosure url="https://cdn.example/c.mp3" length="333" type="audio/mpeg"/>
  </item>
</channel>
</rss>
"""

NS = {
    "itunes": "http://www.itunes.com/dtds/podcast-1.0.dtd",
    "atom": "http://www.w3.org/2005/Atom",
    "media": "http://search.yahoo.com/mrss/",
    "podcast": "https://podcastindex.org/namespace/1.0",
    "psc": "http://podlove.org/simple-chapters",
}


class RewriteFeedTest(unittest.TestCase):
    SERVED: ClassVar[dict[str, feed.Served]] = {
        "abc-1": feed.Served(url="https://ours.example/show/a.mp3", length=100, duration=2400.4),
        # parse_feed's guid for an item with none is its enclosure URL.
        "https://cdn.example/c.mp3": feed.Served(url="https://ours.example/show/c.mp3", length=300, duration=3725),
    }

    def setUp(self) -> None:
        self.xml = feed.rewrite_feed(UPSTREAM, self.SERVED)
        channel = ElementTree.fromstring(self.xml).find("channel")
        assert channel is not None
        self.channel = channel
        self.items = channel.findall("item")

    def test_keeps_only_served_items_in_upstream_order(self) -> None:
        self.assertEqual(
            [i.findtext("title") for i in self.items], ["Served, with everything", "Served, no guid, no duration"]
        )

    def test_enclosures_point_at_our_files(self) -> None:
        self.assertEqual(
            [
                (e.get("url"), e.get("length"), e.get("type"))
                for i in self.items
                if (e := i.find("enclosure")) is not None
            ],
            [
                ("https://ours.example/show/a.mp3", "100", "audio/mpeg"),
                ("https://ours.example/show/c.mp3", "300", "audio/mpeg"),
            ],
        )

    def test_only_one_enclosure_per_item(self) -> None:
        self.assertEqual([len(i.findall("enclosure")) for i in self.items], [1, 1])

    def test_duration_is_the_cut_files_set_or_added(self) -> None:
        self.assertEqual([i.findtext("itunes:duration", namespaces=NS) for i in self.items], ["00:40:00", "01:02:05"])

    def test_an_unknown_duration_keeps_upstreams(self) -> None:
        served = {
            "abc-1": feed.Served(url="https://ours.example/a.mp3", length=100, duration=None),
            "https://cdn.example/c.mp3": feed.Served(url="https://ours.example/c.mp3", length=300, duration=None),
        }
        channel = ElementTree.fromstring(feed.rewrite_feed(UPSTREAM, served)).find("channel")
        assert channel is not None
        self.assertEqual(
            [i.findtext("itunes:duration", namespaces=NS) for i in channel.findall("item")], ["47:00", None]
        )

    def test_item_metadata_that_is_not_about_timing_or_audio_stays(self) -> None:
        self.assertEqual(self.items[0].findtext("itunes:episode", namespaces=NS), "12")
        self.assertEqual(self.items[0].findtext("guid"), "abc-1")

    def test_other_routes_to_the_audio_and_timed_metadata_are_dropped(self) -> None:
        for tag in (
            "media:content",
            "media:group",
            "podcast:alternateEnclosure",
            "podcast:chapters",
            "podcast:transcript",
            "podcast:soundbite",
            "psc:chapters",
        ):
            with self.subTest(tag):
                self.assertEqual(self.items[0].findall(tag, namespaces=NS), [])

    def test_channel_is_blocked_and_loses_links_back_upstream(self) -> None:
        self.assertEqual([b.text for b in self.channel.findall("itunes:block", namespaces=NS)], ["Yes"])
        self.assertIsNone(self.channel.find("itunes:new-feed-url", namespaces=NS))
        self.assertEqual(self.channel.findall("atom:link", namespaces=NS), [])
        self.assertEqual(self.channel.findtext("itunes:author", namespaces=NS), "Host")

    def test_keeps_the_feeds_namespace_prefixes(self) -> None:
        self.assertIn(b"<itunes:block>Yes</itunes:block>", self.xml)
        self.assertNotIn(b"ns0:", self.xml)

    def test_parse_feed_reads_it_back(self) -> None:
        self.assertEqual(
            {e.guid: e.url for e in feed.parse_feed(self.xml)},
            {k: s.url for k, s in self.SERVED.items()},
        )

    def test_a_blank_guid_gets_the_upstream_url_like_a_missing_one(self) -> None:
        xml = b"<rss><channel><item><guid> </guid><enclosure url='https://cdn.example/c.mp3'/></item></channel></rss>"
        served = {"https://cdn.example/c.mp3": feed.Served(url="https://ours.example/c.mp3", length=1, duration=1)}
        channel = ElementTree.fromstring(feed.rewrite_feed(xml, served)).find("channel")
        assert channel is not None
        self.assertEqual([g.text for g in channel.findall("item/guid")], ["https://cdn.example/c.mp3"])

    def test_upstreams_prefixes_win_over_a_saved_items(self) -> None:
        # ElementTree's prefix registry is global: the last registered wins.
        saved = (
            b'<item xmlns:it="http://www.itunes.com/dtds/podcast-1.0.dtd"><guid>gone</guid>'
            b'<enclosure url="https://cdn.example/g.mp3"/><it:episode>3</it:episode></item>'
        )
        served = {"gone": feed.Served(url="https://ours.example/g.mp3", length=1, duration=1, item=saved)}
        xml = feed.rewrite_feed(UPSTREAM, served)
        self.assertIn(b"<itunes:episode>3</itunes:episode>", xml)
        self.assertNotIn(b"it:", xml.replace(b"itunes:", b""))

    def test_itunes_block_is_itunes_whatever_an_earlier_feed_registered(self) -> None:
        # fetch rewrites every show's feed in one process; this one doesn't
        # declare the itunes namespace, so it would get the last show's prefix.
        ElementTree.register_namespace("elsewhere", NS["itunes"])
        self.addCleanup(ElementTree.register_namespace, "itunes", NS["itunes"])
        xml = feed.rewrite_feed(b"<rss><channel><title>T</title></channel></rss>", {})
        self.assertIn(b"<itunes:block", xml)

    def test_serving_nothing_leaves_an_empty_channel(self) -> None:
        channel = ElementTree.fromstring(feed.rewrite_feed(UPSTREAM, {})).find("channel")
        assert channel is not None
        self.assertEqual(channel.findall("item"), [])
        self.assertEqual(channel.findtext("title"), "Show")


class RelabelTest(unittest.TestCase):
    """The channel's title and author, reworded so the feed says it's ours."""

    def channel(self, xml: bytes, relabel: feed.Relabel) -> ElementTree.Element:
        channel = ElementTree.fromstring(feed.rewrite_feed(xml, {}, relabel)).find("channel")
        assert channel is not None
        return channel

    def test_the_original_goes_where_the_placeholder_is(self) -> None:
        channel = self.channel(UPSTREAM, feed.Relabel(title="%s via matrilysin", author="%s, 100% cut"))
        self.assertEqual(channel.findtext("title"), "Show via matrilysin")
        self.assertEqual(channel.findtext("itunes:author", namespaces=NS), "Host, 100% cut")

    def test_text_without_the_placeholder_replaces_the_original(self) -> None:
        channel = self.channel(UPSTREAM, feed.Relabel(title="Mine", author="Me"))
        self.assertEqual(channel.findtext("title"), "Mine")
        self.assertEqual(channel.findtext("itunes:author", namespaces=NS), "Me")

    def test_by_default_both_stay(self) -> None:
        channel = self.channel(UPSTREAM, feed.Relabel())
        self.assertEqual(channel.findtext("title"), "Show")
        self.assertEqual(channel.findtext("itunes:author", namespaces=NS), "Host")

    def test_every_copy_of_the_title_is_reworded(self) -> None:
        # Apps differ in which they show; RSS says image's matches the channel's.
        xml = (
            f'<rss xmlns:itunes="{NS["itunes"]}"><channel><title>Show</title><itunes:title>Show</itunes:title>'
            "<image><title> Show </title></image></channel></rss>"
        ).encode()
        channel = self.channel(xml, feed.Relabel(title="%s!"))
        for path in ("title", "itunes:title", "image/title"):
            with self.subTest(path):
                self.assertEqual(channel.findtext(path, namespaces=NS), "Show!")

    def test_a_blank_copy_of_the_title_is_left_alone(self) -> None:
        # "%s via matrilysin" of nothing would be " via matrilysin".
        xml = (
            f'<rss xmlns:itunes="{NS["itunes"]}"><channel><title>Show</title><itunes:title/>'
            "<image><title> </title></image></channel></rss>"
        ).encode()
        channel = self.channel(xml, feed.Relabel(title="%s!"))
        self.assertEqual(channel.findtext("title"), "Show!")
        self.assertEqual(channel.findtext("itunes:title", namespaces=NS), "")
        self.assertEqual(channel.findtext("image/title"), " ")
        channel = self.channel(xml, feed.Relabel(title="Mine"))
        self.assertEqual(channel.findtext("itunes:title", namespaces=NS), "Mine")

    def test_episodes_keep_their_own(self) -> None:
        xml = (
            f'<rss xmlns:itunes="{NS["itunes"]}"><channel><title>Show</title><item><title>Ep</title><guid>g</guid>'
            '<itunes:author>Guest</itunes:author><enclosure url="https://cdn.example/a.mp3"/></item></channel></rss>'
        ).encode()
        served = {"g": feed.Served(url="https://ours.example/a.mp3", length=1, duration=1)}
        xml = feed.rewrite_feed(xml, served, feed.Relabel(title="%s!", author="Me"))
        channel = ElementTree.fromstring(xml).find("channel")
        assert channel is not None
        self.assertEqual(channel.findtext("item/title"), "Ep")
        self.assertEqual(channel.findtext("item/itunes:author", namespaces=NS), "Guest")

    def test_a_missing_or_blank_author_is_added_only_if_the_text_stands_alone(self) -> None:
        # "%s via matrilysin" of nothing would be " via matrilysin".
        for author in ("", "<itunes:author> </itunes:author>"):
            xml = f'<rss xmlns:itunes="{NS["itunes"]}"><channel>{author}<item/></channel></rss>'.encode()
            with self.subTest(author):
                channel = self.channel(xml, feed.Relabel(author="%s via matrilysin"))
                self.assertEqual((channel.findtext("itunes:author", namespaces=NS) or "").strip(), "")
                channel = self.channel(xml, feed.Relabel(author="Me"))
                self.assertEqual([a.text for a in channel.findall("itunes:author", namespaces=NS)], ["Me"])


ART = b"""<?xml version="1.0"?>
<rss xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd" xmlns:podcast="https://podcastindex.org/namespace/1.0"
     xmlns:media="http://search.yahoo.com/mrss/" xmlns:googleplay="http://www.google.com/schemas/play-podcasts/1.0">
<channel>
  <title>Show</title>
  <itunes:image href=" https://cdn.example/big.jpg "/>
  <image><url>https://cdn.example/small.jpg</url><title>Show</title><width>144</width><height>144</height></image>
  <podcast:images srcset="https://cdn.example/huge.jpg 3000w"/>
  <podcast:image href="https://cdn.example/huge.jpg"/>
  <googleplay:image href="https://cdn.example/big.jpg"/>
  <media:thumbnail url="https://cdn.example/thumb.jpg"/>
  <item><guid>g</guid><enclosure url="https://cdn.example/a.mp3"/><itunes:image href="https://cdn.example/ep.jpg"/></item>
</channel></rss>
"""


class CoverTest(unittest.TestCase):
    OURS = "https://ours.example/bb/cover-1.jpg"

    def test_the_upstream_cover_is_itunes_image_then_image(self) -> None:
        self.assertEqual(feed.cover_url(ART), "https://cdn.example/big.jpg")
        self.assertEqual(
            feed.cover_url(b"<rss><channel><image><url>https://cdn.example/s.jpg</url></image></channel></rss>"),
            "https://cdn.example/s.jpg",
        )
        self.assertIsNone(feed.cover_url(b"<rss><channel><title>T</title></channel></rss>"))

    def test_ours_replaces_every_copy_but_the_episodes(self) -> None:
        served = {"g": feed.Served(url="https://ours.example/a.mp3", length=1, duration=1)}
        xml = feed.rewrite_feed(ART, served, feed.Relabel(cover=self.OURS))
        channel = ElementTree.fromstring(xml).find("channel")
        assert channel is not None
        self.assertEqual([i.get("href") for i in channel.findall("itunes:image", namespaces=NS)], [self.OURS])
        self.assertEqual(channel.findtext("image/url"), self.OURS)
        self.assertIsNone(channel.find("image/width"))  # upstream's, and optional
        self.assertIsNone(channel.find("image/height"))
        image = channel.find("item/itunes:image", namespaces=NS)
        assert image is not None
        self.assertEqual(image.get("href"), "https://cdn.example/ep.jpg")
        for gone in (b"big.jpg", b"small.jpg", b"huge.jpg", b"thumb.jpg"):
            self.assertNotIn(gone, xml)

    def test_a_feed_without_a_cover_gets_ours(self) -> None:
        xml = feed.rewrite_feed(b"<rss><channel><title>T</title></channel></rss>", {}, feed.Relabel(cover=self.OURS))
        self.assertEqual(feed.cover_url(xml), self.OURS)

    def test_by_default_upstreams_stays(self) -> None:
        self.assertEqual(feed.cover_url(feed.rewrite_feed(ART, {})), "https://cdn.example/big.jpg")


STRAY = b"""<?xml version="1.0"?>
<rss version="2.0" xmlns:x="urn:x">
<channel>
  <title>Show</title>
  <item><guid>direct</guid><enclosure url="https://cdn.example/direct.mp3"/></item>
  <x:wrap><item><guid>nested</guid><enclosure url="https://cdn.example/nested.mp3"/></item></x:wrap>
</channel>
<item><guid>outside</guid><enclosure url="https://cdn.example/outside.mp3"/></item>
</rss>
"""


class StrayItemsTest(unittest.TestCase):
    """RSS items are the channel's children. Items anywhere else are not
    episodes, and must not survive the rewrite with upstream's audio."""

    def test_parse_feed_reads_only_the_channels_items(self) -> None:
        self.assertEqual([e.guid for e in feed.parse_feed(STRAY)], ["direct"])

    def test_items_by_guid_keeps_only_the_channels_items(self) -> None:
        self.assertEqual(set(feed.items_by_guid(STRAY)), {"direct"})

    def test_rewrite_feed_drops_items_anywhere_else(self) -> None:
        ours = feed.Served(url="https://ours.example/x.mp3", length=1, duration=1)
        xml = feed.rewrite_feed(STRAY, {"direct": ours, "nested": ours, "outside": ours})
        self.assertNotIn(b"cdn.example", xml)
        root = ElementTree.fromstring(xml)
        self.assertEqual([i.findtext("guid") for i in root.iter("item")], ["direct"])
        self.assertIsNotNone(root.find("channel/{urn:x}wrap"))  # unknown elements stay, as ever


if __name__ == "__main__":
    unittest.main()
