"""Tests for a show's episodes from a directory on disk, and the feed made for them.

Run from the repository root:
    uv run python -m unittest discover -s tests -v
"""

import datetime
import os
import tempfile
import unittest
from xml.etree import ElementTree

from matrilysin import feed, local, net

UTC = datetime.UTC
NOW = datetime.datetime(2026, 6, 1, 12, tzinfo=UTC)


class EpisodesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.mkdtemp()

    def put(self, name: str, age: datetime.timedelta = datetime.timedelta(days=1), data: bytes = b"audio") -> str:
        path = os.path.join(self.dir, name)
        with open(path, "wb") as f:
            f.write(data)
        t = (NOW - age).timestamp()
        os.utime(path, (t, t))
        return path

    def test_each_audio_file_is_an_episode_named_by_its_file_and_dated_by_its_mtime(self) -> None:
        path = self.put("Episode 12.m4a", datetime.timedelta(hours=2))
        [e] = local.episodes(self.dir, NOW)
        self.assertEqual(e.guid, "Episode 12.m4a")
        self.assertEqual(e.title, "Episode 12")
        self.assertEqual(datetime.datetime.fromisoformat(e.published), NOW - datetime.timedelta(hours=2))
        # The file's own extension, for ffmpeg's muxer, as a feed's URL gives it.
        self.assertTrue(feed.episode_filename(e).endswith(".m4a"))
        self.assertEqual(os.path.normcase(local.path_of(self.dir, e)), os.path.normcase(path))

    def test_newest_first(self) -> None:
        for day in (2, 5, 1):
            self.put(f"{day}.mp3", datetime.timedelta(days=day))
        self.assertEqual([e.guid for e in local.episodes(self.dir, NOW)], ["1.mp3", "2.mp3", "5.mp3"])

    def test_only_audio_files_at_the_top_level_that_are_not_hidden(self) -> None:
        self.put("a.mp3")
        self.put("b.MP3")
        self.put("notes.txt")
        self.put(".c.mp3")
        os.mkdir(os.path.join(self.dir, "d.mp3"))
        os.mkdir(os.path.join(self.dir, "sub"))
        with open(os.path.join(self.dir, "sub", "e.mp3"), "wb"):
            pass
        self.assertEqual(sorted(e.guid for e in local.episodes(self.dir, NOW)), ["a.mp3", "b.MP3"])

    def test_a_file_changed_recently_waits_as_it_may_still_be_being_written(self) -> None:
        # A truncated MP3 still decodes: served, it would be short for good.
        self.put("settled.mp3", local.SETTLE + datetime.timedelta(seconds=1))
        self.put("writing.mp3", local.SETTLE - datetime.timedelta(seconds=1))
        self.put("future.mp3", -datetime.timedelta(hours=1))
        self.assertEqual([e.guid for e in local.episodes(self.dir, NOW)], ["settled.mp3"])

    def test_an_empty_directory_has_no_episodes(self) -> None:
        self.assertEqual(local.episodes(self.dir, NOW), [])

    def test_a_missing_directory_is_an_os_error(self) -> None:
        with self.assertRaises(FileNotFoundError):
            local.episodes(os.path.join(self.dir, "nope"), NOW)

    def test_a_name_xml_cannot_hold_is_left_out(self) -> None:
        # Its guid goes in the served feed, which would no longer parse.
        self.assertFalse(local.xml_safe("bell\x07.mp3"))
        self.assertFalse(local.xml_safe("undecodable-\udcff.mp3"))  # os.fsdecode's surrogateescape
        self.assertTrue(local.xml_safe("café & <friends>.mp3"))


class CopyInTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.mkdtemp()
        self.dest = os.path.join(tempfile.mkdtemp(), "copy.mp3")
        with open(os.path.join(self.dir, "a.mp3"), "wb") as f:
            f.write(b"0123456789")
        os.utime(os.path.join(self.dir, "a.mp3"), (0, 0))
        [self.ep] = local.episodes(self.dir, NOW)

    def test_copies_the_file_and_leaves_it_in_place(self) -> None:
        local.copy_in(self.dir, self.ep, self.dest, max_bytes=10)
        with open(self.dest, "rb") as f:
            self.assertEqual(f.read(), b"0123456789")
        self.assertTrue(os.path.exists(os.path.join(self.dir, "a.mp3")))

    def test_a_file_past_the_cap_is_too_large(self) -> None:
        with self.assertRaises(net.TooLargeError):
            local.copy_in(self.dir, self.ep, self.dest, max_bytes=9)
        self.assertFalse(os.path.exists(self.dest))

    def test_a_file_gone_since_it_was_listed_is_a_download_error_to_try_again(self) -> None:
        os.remove(os.path.join(self.dir, "a.mp3"))
        with self.assertRaises(net.DownloadError) as caught:
            local.copy_in(self.dir, self.ep, self.dest, max_bytes=10)
        self.assertNotIsInstance(caught.exception, net.UnfetchableError)
        self.assertFalse(os.path.exists(self.dest))
        self.assertFalse(os.path.exists(self.dest + ".part"))


class FeedXmlTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.mkdtemp()
        for day, name in ((1, "One & Only.mp3"), (2, "two.ogg")):
            path = os.path.join(self.dir, name)
            with open(path, "wb"):
                pass
            t = (NOW - datetime.timedelta(days=day)).timestamp()
            os.utime(path, (t, t))
        self.eps = local.episodes(self.dir, NOW)
        self.xml = local.feed_xml("bb", self.eps)

    def test_it_lists_each_episode_with_its_title_guid_date_and_type(self) -> None:
        channel = ElementTree.fromstring(self.xml).find("channel")
        assert channel is not None
        self.assertEqual(channel.findtext("title"), "bb")
        items = channel.findall("item")
        self.assertEqual([i.findtext("guid") for i in items], ["One & Only.mp3", "two.ogg"])
        self.assertEqual([i.findtext("title") for i in items], ["One & Only", "two"])
        self.assertEqual([feed.published(i) for i in items], [NOW - datetime.timedelta(days=d) for d in (1, 2)])
        types = [e.get("type") for i in items if (e := i.find("enclosure")) is not None]
        self.assertEqual(types, ["audio/mpeg", "audio/ogg"])

    def test_served_its_items_point_only_at_our_files(self) -> None:
        served = {"One & Only.mp3": feed.Served(url="https://ours.example/bb/1.mp3", length=3, duration=60)}
        out = feed.rewrite_feed(self.xml, served)
        channel = ElementTree.fromstring(out).find("channel")
        assert channel is not None
        items = channel.findall("item")
        self.assertEqual(
            [(i.findtext("guid"), e.get("url")) for i in items if (e := i.find("enclosure")) is not None],
            [("One & Only.mp3", "https://ours.example/bb/1.mp3")],
        )
        # Where the files are on this machine is nobody else's business.
        self.assertNotIn(b"file:", out)
        self.assertNotIn(os.path.basename(self.dir).encode(), out)

    def test_every_audio_extension_has_a_type(self) -> None:
        self.assertEqual(set(local.TYPES), feed.AUDIO_EXTENSIONS)

    def test_items_by_guid_keeps_each_to_serve_once_its_file_is_gone(self) -> None:
        self.assertEqual(sorted(feed.items_by_guid(self.xml)), ["One & Only.mp3", "two.ogg"])


if __name__ == "__main__":
    unittest.main()
