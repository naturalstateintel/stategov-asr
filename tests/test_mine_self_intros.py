import csv
import json
import runpy
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

miner = runpy.run_path(str(Path(__file__).parents[1] / "scripts/mine_self_intros.py"))


def test_miner_deduplicates_per_hearing_and_preserves_receipts():
    seen = set()
    row = SimpleNamespace(text="I'm Cameron Christie. I'm here with WorkEd Consulting.",
                          evidence=None, hearing_id="00000000-0000-0000-0000-000000000001",
                          platform_scheduled_meeting_id="00000000-0000-0000-0000-000000000099",
                          idx=3, start_ms=400)
    record = miner["extract"](row, seen)
    assert record == dict(stated_name="Cameron Christie", stated_title=None, stated_org="WorkEd Consulting",
                          hearing_id="00000000-0000-0000-0000-000000000001",
                          scheduled_meeting_id="00000000-0000-0000-0000-000000000099",
                          segment_idx=3, start_ms=400, quote=row.text)
    assert not miner["extract"](row, seen)
    row.hearing_id = "00000000-0000-0000-0000-000000000002"
    assert miner["extract"](row, seen)
    row.text = "My name is Paula Stone, Director of Arkansas Health."
    second = miner["extract"](row, seen)
    assert second["stated_title"] == "Director"
    row.text = "I'm here with Dr. Patel."
    assert not miner["extract"](row, seen)
    row.text = "This is Infrastructure Investment Jobs Act appropriation request."
    assert not miner["extract"](row, seen)
    row.text = "This is Arkansas Motor Vehicle Commission."
    assert not miner["extract"](row, seen)
    row.text = "This is Wichita County 2024."
    assert not miner["extract"](row, seen)
    row.text = "I'm Bill Barnes with the Volunteer Fire Department."
    row.evidence = ["legacy_list_row"]
    assert miner["extract"](row, seen)["stated_name"] == "Bill Barnes"
    row.evidence = None
    for fmt in ("json", "csv"):
        stream = StringIO()
        miner["output"]([record], fmt, stream)
        stream.seek(0)
        records = json.load(stream) if fmt == "json" else list(csv.DictReader(stream))
        assert records[0]["quote"] == record["quote"]
    payloads = miner["build_upsert_payloads"]([record, second])
    assert len(payloads) == 2
    assert payloads[0]["hearing_id"] == "00000000-0000-0000-0000-000000000001"
    assert payloads[0]["scheduled_meeting_id"] == "00000000-0000-0000-0000-000000000099"
    assert payloads[0]["witnesses"][0]["first_seg_idx"] == 3
    assert payloads[0]["witnesses"][0]["attribution_status"] == "self_identified"
    assert payloads[0]["witnesses"][0]["receipts"][0]["quote"] == record["quote"]


async def test_live_upsert_hearing_people_contract_and_guards(monkeypatch):
    from unittest.mock import AsyncMock

    import httpx

    from legtrack_media import platform

    hearing = SimpleNamespace(
        id="11ce7dc3-458e-4e83-a675-6e434c222f79",
        platform_scheduled_meeting_id="a4ef0cfd-9e76-4f2e-b3ab-566a0e0b17ed",
        jurisdiction="AR",
    )
    intros = {
        2: {
            "stated_name": "Craig Smith",
            "stated_title": "Attorney",
            "stated_org": "Arkansas Department of Health",
            "segment_idx": 2,
            "start_ms": 160000,
            "quote": "Craig Smith, Attorney for the Arkansas Department of Health.",
        },
        9: {  # duplicate of seg 2: must be deduped
            "stated_name": "craig smith",
            "stated_title": "attorney",
            "stated_org": "arkansas department of health",
            "segment_idx": 9,
            "start_ms": 283000,
            "quote": "Craig Smith, Attorney for the Arkansas Department of Health.",
        },
        25: {
            "stated_name": "Bill Pascal",
            "stated_title": "executive director",
            "stated_org": "Arkansas Cannabis Industry Association",
            "segment_idx": 25,
            "start_ms": 528000,
            "quote": "I'm Bill Pascal.",
        },
    }

    # Skips cleanly without token (never touches network).
    monkeypatch.setattr(
        platform, "get_settings",
        lambda: SimpleNamespace(platform_api_base="https://api.stategov.io", platform_service_token=""),
    )
    res_skip = await platform.upsert_hearing_people(hearing, intros)
    assert res_skip["status"] == "skipped" and res_skip["reason"] == "no_token"

    # Sends deduplicated HearingUpsertIn payload with service token.
    captured = {}

    async def fake_post(self, url, json=None, **kw):
        captured["url"] = url
        captured["json"] = json
        captured["headers"] = dict(self.headers)
        return httpx.Response(200, json={"people_created": 1, "appearances_created": 2})

    monkeypatch.setattr(
        platform, "get_settings",
        lambda: SimpleNamespace(platform_api_base="https://api.stategov.io", platform_service_token="tok-123"),
    )
    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    res_ok = await platform.upsert_hearing_people(hearing, intros)
    assert res_ok == {"status": "ok", "witnesses": 2, "people_created": 1, "appearances_created": 2}
    assert captured["url"] == "https://api.stategov.io/api/internal/people/upsert-from-hearing"
    assert captured["headers"].get("x-stategov-service-token") == "tok-123"
    assert [w["stated_name"] for w in captured["json"]["witnesses"]] == ["Craig Smith", "Bill Pascal"]

    # Non-200 never raises out of speaker_v2.
    monkeypatch.setattr(httpx.AsyncClient, "post", AsyncMock(return_value=httpx.Response(503)))
    res_err = await platform.upsert_hearing_people(hearing, intros)
    assert res_err["status"] == "error" and res_err["http_status"] == 503
