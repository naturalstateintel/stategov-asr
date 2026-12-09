"""Per-moment keyframe stills, served from the media API at a stable URL.

The app's clip feed used to point each moment at a still the feed builder
wrote to a local, gitignored folder (app/media/frames/present/*.jpg). Nothing
served those files in production, so every moment card showed a black box.

Each moment of a hearing with a playable recording now carries `thumbnail_url`,
`/api/modules/media/hearings/<hearing>/moments/<idx>/keyframe.jpg`. The route
grabs one frame from the hearing's CDN recording a moment into the clip with
ffmpeg (a ranged read, not a download), scales it to 640 wide and answers with
a long immutable cache, so a CDN or browser keeps it. A copy is kept on local
disk too, so a repeat costs nothing while the process lives. The URL never
changes for a moment, so the app can store it.

Only recordings on our Bunny CDN are read (never a URL from a request), and a
provisional hearing (live transcript, no recording yet) has no keyframe.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from .live_provisional import is_provisional

CACHE_DIR = Path(os.environ.get("KEYFRAME_CACHE_DIR") or Path(tempfile.gettempdir()) / "stategov-keyframes")
WIDTH = 640
TIMEOUT_S = 25.0
# Into the clip, so the frame is the moment and not the cut before it.
LEAD_MS = 1500
_GATE = asyncio.Semaphore(2)


def path_for(hearing_id: object, idx: int) -> str:
    return f"/api/modules/media/hearings/{hearing_id}/moments/{idx}/keyframe.jpg"


def url_for(hearing_id: object, idx: int) -> str:
    """`path_for`, prefixed with the media API's public base when one is set."""
    from .config import get_settings

    base = (get_settings().media_public_base_url or "").strip().rstrip("/")
    path = path_for(hearing_id, idx)
    return f"{base}{path}" if base.startswith("https://") else path


def playable(video_url: str | None, flags: dict | None) -> bool:
    """A recording a keyframe can be cut from: an mp4 on our CDN, not a provisional row."""
    if not video_url or is_provisional(flags):
        return False
    try:
        u = urlsplit(video_url)
    except ValueError:
        return False
    host = (u.hostname or "").lower()
    return (
        u.scheme == "https"
        and host.endswith(".b-cdn.net")
        and len(host) > len(".b-cdn.net")
        and not u.username
        and not u.password
        and u.path.lower().endswith(".mp4")
    )


def frame_at(start_ms: int, end_ms: int) -> int:
    span = max(0, end_ms - start_ms)
    return start_ms + min(LEAD_MS, span // 2)


def _cache_file(video_url: str, at_ms: int) -> Path:
    h = hashlib.sha256(f"{video_url}|{at_ms}|{WIDTH}".encode()).hexdigest()[:40]
    return CACHE_DIR / f"{h}.jpg"


async def grab(video_url: str, at_ms: int) -> bytes | None:
    """One JPEG frame at `at_ms`, or None when ffmpeg could not make one."""
    cached = _cache_file(video_url, at_ms)
    if cached.exists():
        return cached.read_bytes()
    async with _GATE:
        proc = await asyncio.create_subprocess_exec(
            "ffmpeg", "-nostdin", "-loglevel", "error",
            "-ss", f"{at_ms / 1000:.3f}", "-i", video_url,
            "-frames:v", "1", "-vf", f"scale={WIDTH}:-2", "-q:v", "4",
            "-f", "image2", "-c:v", "mjpeg", "pipe:1",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            out, _ = await asyncio.wait_for(proc.communicate(), timeout=TIMEOUT_S)
        except TimeoutError:
            proc.kill()
            return None
    if proc.returncode != 0 or not out or not out.startswith(b"\xff\xd8"):
        return None
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cached.write_bytes(out)
    except OSError:
        pass
    return out
