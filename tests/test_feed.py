"""Tests for feed parsing and episode file names.

Run from the repository root:
    uv run python -m unittest discover -s tests -v
"""

import unittest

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

    def test_rejects_a_feed_with_no_episodes(self) -> None:
        with self.assertRaisesRegex(ValueError, "no items with an enclosure"):
            feed.parse_feed(b"<rss><channel><title>x</title></channel></rss>")


class EpisodeFilenameTest(unittest.TestCase):
    def test_date_and_slug_and_extension_from_url_path(self) -> None:
        e = feed.Episode(
            guid="x",
            title="Ep. 12: Money & Stuff!",
            published="2026-12-08T10:00:00-05:00",
            url="https://cdn.example/path/file.M4A?x=1",
        )
        self.assertEqual(feed.episode_filename(e), "2026-12-08-ep-12-money-stuff.m4a")

    def test_defaults_to_mp3_and_truncates_long_titles(self) -> None:
        e = feed.Episode(
            guid="x", title="a" * 200, published="2026-12-08T10:00:00+00:00", url="https://cdn.example/stream"
        )
        name = feed.episode_filename(e)
        self.assertTrue(name.endswith(".mp3"))
        self.assertLessEqual(len(name), 80)


if __name__ == "__main__":
    unittest.main()
