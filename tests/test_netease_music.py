import base64
from io import BytesIO
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

from carbin_agent.adapters.netease_music import NetEaseMusic, PlayerError
from carbin_agent.mcp import media


class NetEaseOrpheusTests(unittest.TestCase):
    def test_submits_typed_play_commands_from_ids_and_share_links(self):
        cases = (
            ("song", "https://music.163.com/song?id=287319&userid=1", "287319"),
            ("song", "https://music.163.com/#/song?id=287319", "287319"),
            ("playlist", "https://y.music.163.com/m/playlist?id=12345", "12345"),
            ("playlist", "https://music.163.com/playlist/12345", "12345"),
            ("playlist", " 9007199254740993 ", "9007199254740993"),
        )
        with (patch.object(media.sys, "platform", "win32"),
              patch.object(media.os, "startfile", create=True) as launch):
            for kind, reference, media_id in cases:
                with self.subTest(reference=reference):
                    launch.reset_mock()
                    self.assertEqual(media._submit_playback(kind, reference),
                                     {"status": "submitted", "type": kind, "id": media_id})
                    launch.assert_called_once()
                    uri, = launch.call_args.args
                    self.assertTrue(uri.startswith("orpheus://"))
                    command = json.loads(base64.b64decode(uri.removeprefix("orpheus://"), validate=True))
                    self.assertEqual(command, {"type": kind, "id": media_id, "cmd": "play"})

    def test_invalid_references_do_not_launch_client(self):
        with (patch.object(media.sys, "platform", "win32"),
              patch.object(media.os, "startfile", create=True) as launch):
            for reference in (
                "遇见", "0", "12.3", "orpheus://123",
                "https://example.com/song?id=123",
                "https://music.163.com@other.example/song?id=123",
                "https://music.163.com/playlist?id=123",
                "https://music.163.com/song?id=123&id=456",
                "https://music.163.com/song/123?id=456",
                "https://music.163.com/#//example.com/song?id=123",
            ):
                with self.subTest(reference=reference):
                    self.assertEqual(media._submit_playback("song", reference)["status"], "invalid_request")
            launch.assert_not_called()

    def test_reports_unavailable_protocol_handler(self):
        with (patch.object(media.sys, "platform", "win32"),
              patch.object(media.os, "startfile", create=True, side_effect=OSError)):
            self.assertEqual(media._submit_playback("song", "287319")["status"], "client_unavailable")


class NetEaseMusicTests(unittest.TestCase):
    def test_volume_reads_percentage_from_normalized_slider_value(self):
        player = NetEaseMusic()
        slider = Mock()
        slider.min_value.return_value = 0
        slider.max_value.return_value = 1
        with patch.object(player, "_volume_slider", return_value=slider):
            for value, expected in ((0, 0), (0.5400000214576721, 54), (1, 100)):
                with self.subTest(value=value):
                    slider.value.return_value = value
                    self.assertEqual(player._volume_reading(object()), expected)


class NetEaseSongSearchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        songs = [
            {"id": 1, "name": "遇见", "artists": [{"name": "另一个歌手"}], "album": {"name": "翻唱"}},
            {"id": 287175, "name": "遇见", "artists": [{"name": "孙燕姿"}], "album": {"name": "经典全记录"}},
            {"id": 287319, "name": "遇见", "artists": [{"name": "孙燕姿"}], "album": {"name": "The Moment"}},
        ]
        self.response = json.dumps({"code": 200, "result": {"songs": songs}}).encode()

    async def test_name_search_requires_selection_when_multiple_versions_match(self):
        with (patch.object(media, "urlopen", return_value=BytesIO(self.response)) as request,
              patch.object(media, "_submit_playback") as submit):
            result = await media._play_song(None, " 遇见 ", "孙燕姿", None)
            submit.assert_not_called()
        url = urlsplit(request.call_args.args[0].full_url)
        self.assertEqual(url.netloc, "music.163.com")
        self.assertEqual(parse_qs(url.query)["s"], ["遇见 孙燕姿"])
        self.assertEqual(result["status"], "ambiguous")
        self.assertEqual([candidate["id"] for candidate in result["candidates"]], ["287175", "287319"])

    async def test_title_artist_and_album_submit_matching_id(self):
        with (patch.object(media, "urlopen", return_value=BytesIO(self.response)),
              patch.object(media.sys, "platform", "win32"),
              patch.object(media.os, "startfile", create=True) as launch):
            result = await media._play_song(None, "遇见", "孙燕姿", "the moment")
            launch.assert_called_once()
        self.assertEqual(result["status"], "submitted")
        self.assertEqual(result["id"], "287319")
        self.assertEqual(result["album"], "The Moment")

    async def test_direct_reference_skips_search(self):
        with (patch.object(media, "urlopen") as request,
              patch.object(media.sys, "platform", "win32"),
              patch.object(media.os, "startfile", create=True) as launch):
            result = await media._play_song("287319", None, None, None)
            request.assert_not_called()
            launch.assert_called_once()
        self.assertEqual(result["status"], "submitted")

    async def test_search_failure_never_submits_playback(self):
        with (patch.object(media, "urlopen", side_effect=TimeoutError),
              patch.object(media, "_submit_playback") as submit):
            result = await media._play_song(None, "遇见", "孙燕姿", None)
            submit.assert_not_called()
        self.assertEqual(result["status"], "search_unavailable")


class NetEasePlaybackTests(unittest.IsolatedAsyncioTestCase):
    async def test_pause_and_resume_are_idempotent(self):
        player = NetEaseMusic()
        document = object()
        play = SimpleNamespace(element_info=SimpleNamespace(name="pause"))

        def state(_):
            return {"status": player._playback_status(play), "title": "测试歌曲", "artist": "测试歌手"}

        def toggle(*_):
            play.element_info.name = "play" if play.element_info.name == "pause" else "pause"

        with (patch.object(player, "_window", return_value=(object(), document)),
              patch.object(player, "_by_id", return_value=play),
              patch.object(player, "_state", side_effect=state),
              patch.object(player, "_click", side_effect=toggle) as click):
            self.assertEqual((await player.set_playing(False))["status"], "paused")
            self.assertEqual((await player.set_playing(False))["status"], "paused")
            click.assert_called_once()
            self.assertEqual((await player.set_playing(True))["status"], "playing")
            self.assertEqual((await player.set_playing(True))["status"], "playing")
            self.assertEqual(click.call_count, 2)

    async def test_invalid_volume_does_not_touch_client(self):
        player = NetEaseMusic()
        with patch.object(player, "_window") as window:
            for value in (True, 30.5, "30", -1, 101):
                with self.subTest(value=value), self.assertRaises(PlayerError) as error:
                    await player.set_volume(value)
                self.assertEqual(error.exception.status, "invalid_request")
            window.assert_not_called()
