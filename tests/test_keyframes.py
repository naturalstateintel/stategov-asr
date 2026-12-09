"""Per-moment keyframes (keyframes.py): which recordings qualify and the URL."""

from __future__ import annotations

import uuid

from legtrack_media import keyframes


def test_only_cdn_mp4_recordings_that_are_not_provisional_have_keyframes():
    cdn = "https://arkleg-state.b-cdn.net/2026/12/03/x.mp4"
    assert keyframes.playable(cdn, {})
    assert keyframes.playable(f"{cdn}?token=abc", {})
    assert not keyframes.playable(cdn, {"live_provisional": {"clock": "live_capture"}})
    assert not keyframes.playable(None, {})
    assert not keyframes.playable("https://example.org/x.mp4", {})
    assert not keyframes.playable("https://arkleg-state.b-cdn.net/x.mp3", {})
    assert not keyframes.playable("http://arkleg-state.b-cdn.net/x.mp4", {})
    # Hostname parsing: reject spoofed path/query/userinfo/empty-label CDN tricks.
    assert not keyframes.playable("https://evil.example/.b-cdn.net/x.mp4", {})
    assert not keyframes.playable("https://evil.example/x.mp4?q=.b-cdn.net/", {})
    assert not keyframes.playable("https://.b-cdn.net/x.mp4", {})
    assert not keyframes.playable("https://evil-b-cdn.net/x.mp4", {})
    assert not keyframes.playable("https://user:pass@arkleg-state.b-cdn.net/x.mp4", {})


def test_the_frame_is_inside_the_clip_and_the_path_is_stable():
    assert keyframes.frame_at(10_000, 40_000) == 11_500
    assert keyframes.frame_at(10_000, 11_000) == 10_500
    hid = uuid.UUID(int=7)
    assert keyframes.path_for(hid, 3) == f"/api/modules/media/hearings/{hid}/moments/3/keyframe.jpg"
    assert keyframes.path_for(hid, 3) == keyframes.path_for(hid, 3)
