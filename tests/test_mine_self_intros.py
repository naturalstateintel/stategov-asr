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
