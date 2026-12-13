"""A re-run appends a column and never rewrites an earlier one."""

from __future__ import annotations

import json

from tryon_studio.sheet import append_run, build_run, load_history, provenance, render_history


class FakeCriterion:
    def __init__(self, name: str, measure: str, ok: bool, reason: str = "") -> None:
        self.name = name
        self.measure = measure
        self.ok = ok
        self.reason = reason


class FakeScore:
    def __init__(self, pair: str, category: str, ok: bool, criteria: list) -> None:
        self.pair = pair
        self.category = category
        self.ok = ok
        self.criteria = criteria


def score(colour_measure: str, colour_ok: bool) -> FakeScore:
    return FakeScore(
        "t-shirt",
        "tops",
        colour_ok,
        [
            FakeCriterion("colour accuracy", colour_measure, colour_ok, "colour"),
            FakeCriterion("face integrity", "face SSIM 0.99 (min 0.85)", True, "face"),
        ],
    )


def test_second_run_appends_a_column_and_leaves_the_first_alone(tmp_path):
    history = tmp_path / "history.json"
    first = build_run(
        [score("LAB delta 9.7 (max 15)", True)],
        "bench",
        {"commit": "aaaaaaa", "dirty": False, "measured_at": "2026-12-06T07:17:00+00:00"},
    )
    append_run(history, first)
    before = json.loads(history.read_text())

    second = build_run(
        [score("LAB delta 22.0 (max 15)", False)],
        "bench",
        {"commit": "bbbbbbb", "dirty": False, "measured_at": "2026-12-13T11:00:00+00:00"},
    )
    runs = append_run(history, second)

    assert json.loads(history.read_text())[0] == before[0]
    assert len(runs) == 2
    assert load_history(history)[0]["pairs"][0]["criteria"][0]["measure"].startswith(
        "LAB delta 9.7"
    )

    sheet = render_history(runs, "bench")
    assert "aaaaaaa 2026-12-06" in sheet
    assert "bbbbbbb 2026-12-13" in sheet
    assert sheet.count("| pair | criterion |") == 1
    row = next(
        line for line in sheet.splitlines() if line.startswith("| t-shirt | colour accuracy |")
    )
    assert row.endswith("| yes | **NO** |")
    assert "9.7" in sheet and "22.0" in sheet


def test_a_dirty_tree_is_marked_in_the_label(tmp_path):
    run = build_run(
        [score("LAB delta 1.0 (max 15)", True)],
        "bench",
        {"commit": "ccccccc", "dirty": True, "measured_at": "2026-12-13T12:00:00+00:00"},
    )
    sheet = render_history([run], "bench")
    assert "ccccccc+dirty" in sheet


def test_provenance_reports_a_commit_and_a_clean_flag():
    prov = provenance(".")
    assert set(prov) == {"commit", "dirty", "measured_at"}
    assert isinstance(prov["commit"], str) and prov["commit"]
    assert isinstance(prov["dirty"], bool)


def test_empty_history_renders_without_crashing():
    assert "No runs recorded yet" in render_history([], "bench")


def test_a_failed_rename_leaves_the_earlier_history_intact(tmp_path, monkeypatch):
    # append_run used to write the history in place, so a crash or a full disk between the
    # write and the close truncated the file the append-only rule exists to protect. The
    # write now goes to a sibling temp file and is renamed over the original; this kills the
    # rename and checks the earlier column is still there.
    import pytest

    from tryon_studio import sheet

    path = tmp_path / "history.json"
    append_run(path, {"engine": "composite", "commit": "aaa", "pairs": []})
    before = path.read_text()

    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(sheet.os, "replace", boom)
    with pytest.raises(OSError):
        append_run(path, {"engine": "fashn", "commit": "bbb", "pairs": []})

    assert path.read_text() == before
    assert [run["commit"] for run in json.loads(path.read_text())] == ["aaa"]
    assert not (tmp_path / "history.json.tmp").exists()
