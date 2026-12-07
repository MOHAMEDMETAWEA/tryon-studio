"""Re-score the committed gallery renders with the old and the refined colour mask.

The six images in app/gallery are the only renders whose pictures survived, so
they are what the colour column should be judged on. This prints both numbers per
pair: the median over the whole changed region (what the tables used to report)
and the median over the pixels that actually look like the garment.

    python scripts/rescore_gallery.py
"""

from __future__ import annotations

import json
from pathlib import Path

from tryon_studio import metrics as m

ROOT = Path(__file__).resolve().parents[1]
GALLERY = {
    "t-shirt": "tee.png",
    "formal-shirt": "shirt.png",
    "trousers": "trousers.png",
    "dress": "dress.png",
    "jacket": "jacket.png",
    "sweatshirt-onmodel": "sweatshirt.png",
}


def main() -> int:
    pairs = json.loads((ROOT / "examples" / "pairs.json").read_text())
    pairs = pairs if isinstance(pairs, list) else pairs["pairs"]
    print(
        "| pair | changed region frac | dE over changed region "
        "| garment frac | dE over garment pixels |"
    )
    print("| --- | --- | --- | --- | --- |")
    for pair in pairs:
        name = pair["name"]
        image = GALLERY.get(name)
        if image is None:
            continue
        person = m.load_rgb(ROOT / pair["person"])
        garment = m.load_rgb(ROOT / pair["garment"])
        output = m.load_rgb(ROOT / "app" / "gallery" / image)
        base = m.changed_mask(person, output)
        refined = m.garment_colour_mask(person, output, garment, base)
        old = m.color_metrics(garment, output, base)
        new = m.color_metrics(garment, output, refined) if refined.sum() >= 50 else {}
        old_de = old.get("delta_e00")
        new_de = new.get("delta_e00")
        print(
            f"| {name} | {base.mean():.3f} | "
            f"{'n/a' if old_de is None else f'{old_de:.1f}'} | {refined.mean():.3f} | "
            f"{'n/a' if new_de is None else f'{new_de:.1f}'} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
