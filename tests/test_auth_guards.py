"""Auth guards — verify endpoints reject unauthenticated calls before any
DB work happens. Doesn't need a real Postgres because guards fire first.
"""

from fastapi.testclient import TestClient

from legtrack_media.main import app

client = TestClient(app)


def test_internal_hearings_ready_rejects_without_token() -> None:
    resp = client.post(
        "/internal/hearings/ready",
        json={
            "arkleg_hearing_id": "test-123",
            "video_url": "https://example.com/v.mp4",
            "audio_url": "https://example.com/a.mp3",
        },
    )
    # Server returns 503 when MEDIA_API_INTERNAL_TOKEN is unset in test env,
    # 401 when set but client didn't provide it. Either is "reject unauth".
    assert resp.status_code in (401, 503)


def test_internal_hearings_by_arkleg_id_rejects_without_token() -> None:
    resp = client.get("/internal/hearings/by-arkleg-id/test-123")
    assert resp.status_code in (401, 503)


def test_admin_endpoints_require_bearer_token() -> None:
    resp = client.get("/api/modules/media/admin/review-queue")
    assert resp.status_code == 401
