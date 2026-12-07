"""Every number in the page's prose must come from the render table under it."""

from __future__ import annotations

import re
from pathlib import Path

from tryon_studio.api import counts_sentence, gallery_rows, render_index

APP = Path(__file__).resolve().parents[1] / "app"


def test_no_placeholder_survives() -> None:
    html = render_index()
    assert "<!--" not in html, "an unfilled placeholder reached the page"


def test_counts_match_the_rows() -> None:
    rows = gallery_rows()
    others = [r for r in rows if not r.get("hero")]
    sentence = counts_sentence(rows, others)
    assert len(rows) == 10
    assert f"{len(rows)} renders in all".replace("10", "Ten") in sentence
    # garment types are counted by name, so a second body shape is not a new type
    assert len({r["garment"] for r in rows}) == 7
    assert "Seven garment types" in sentence
    assert len({r["body"] for r in rows}) == 3
    assert "three body shapes" in sentence
    assert "both input styles" in sentence
    assert "outerwear" in sentence


def test_table_has_one_row_per_render_and_no_more() -> None:
    html = render_index()
    body = html.split("<tbody>")[1].split("</tbody>")[0]
    assert body.count("<tr>") == len(gallery_rows())


def test_gallery_shows_every_non_hero_render() -> None:
    html = render_index()
    grid = html.split('<div class="gallery">')[1].split("</div>")[0]
    rows = gallery_rows()
    assert grid.count("<figure>") == len(rows) - 1
    for row in rows:
        if not row.get("hero"):
            assert row["file"] in grid


def test_every_image_the_page_references_exists() -> None:
    html = render_index()
    for src in re.findall(r'src="(/gallery-real/[^"]+)"', html):
        assert (APP / src.lstrip("/")).is_file(), src


def test_every_time_in_the_table_is_the_measured_one() -> None:
    html = render_index()
    body = html.split("<tbody>")[1].split("</tbody>")[0]
    for row in gallery_rows():
        assert f"<td>{row['seconds']} s</td>" in body


def test_data_file_keeps_its_shape() -> None:
    rows = gallery_rows()
    assert len([r for r in rows if r.get("hero")]) == 1
    for row in rows:
        for key in (
            "file",
            "alt",
            "caption",
            "label",
            "garment",
            "category",
            "input",
            "body",
            "seconds",
        ):
            assert key in row, (row.get("name"), key)
        assert row["category"] in {"tops", "bottoms", "outerwear", "one-pieces"}
        assert row["input"] in {"flat-lay", "on model"}


def test_the_speed_claim_comes_from_the_fastest_rows() -> None:
    from tryon_studio.api import fast_sentence

    rows = gallery_rows()
    sentence = fast_sentence(rows)
    fastest = sorted(r["seconds"] for r in rows)[:3]
    assert f"{fastest[0]}-{fastest[-1]} s" in sentence
