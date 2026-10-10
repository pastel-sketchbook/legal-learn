#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["pillow"]
# ///
"""Render the Legal Chat app icon: a dark rounded tile with a gold 법 glyph.

Outputs icon-base.png (1024x1024). The Taskfile's gui:icon task then derives
the .iconset sizes with sips and compiles LegalChat.icns with iconutil.

Font: AppleSDGothicNeo (ships with macOS, Hangul-capable). The TTC holds
several faces; --list-fonts probes them, --font-index picks one.
"""

import argparse
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SIZE = 1024
FONT = "/System/Library/Fonts/AppleSDGothicNeo.ttc"
BG_TOP = (46, 52, 66)
BG_BOTTOM = (24, 27, 34)
GLYPH = (216, 180, 90)
RING = (216, 180, 90, 110)


def list_fonts() -> None:
    for i in range(12):
        try:
            f = ImageFont.truetype(FONT, 200, index=i)
            box = f.getbbox("법")
            w = box[2] - box[0] if box else 0
            print(f"index {i}: bbox-width {w}")
        except Exception as e:  # noqa: BLE001
            print(f"index {i}: {e}")
            break


def rounded_tile(size: int) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    radius = int(size * 0.225)
    # Vertical gradient.
    for y in range(size):
        t = y / (size - 1)
        c = tuple(int(a + (b - a) * t) for a, b in zip(BG_TOP, BG_BOTTOM))
        d.line([(0, y), (size, y)], fill=c + (255,))
    # Clip to rounded rect via mask.
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, size, size], radius, fill=255)
    # Subtle top light.
    sheen = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ImageDraw.Draw(sheen).rounded_rectangle(
        [0, 0, size, size], radius, outline=(255, 255, 255, 26), width=max(2, size // 256)
    )
    out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    out.paste(img, (0, 0), mask)
    out = Image.alpha_composite(out, sheen)
    # Gold ring.
    ring = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    inset = max(6, size // 90)
    ImageDraw.Draw(ring).rounded_rectangle(
        [inset, inset, size - inset, size - inset],
        max(0, radius - inset),
        outline=RING,
        width=max(3, size // 200),
    )
    ring_mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(ring_mask).rounded_rectangle([0, 0, size, size], radius, fill=255)
    out = Image.alpha_composite(out, ring)
    return out


def render(out: Path, font_index: int) -> None:
    img = rounded_tile(SIZE)
    d = ImageDraw.Draw(img)
    font = ImageFont.truetype(FONT, int(SIZE * 0.52), index=font_index)
    box = d.textbbox((0, 0), "법", font=font)
    w, h = box[2] - box[0], box[3] - box[1]
    # Optical nudge: CJK glyphs sit high; pull down slightly.
    d.text(
        ((SIZE - w) / 2 - box[0], (SIZE - h) / 2 - box[1] + SIZE * 0.015),
        "법",
        font=font,
        fill=GLYPH + (255,),
    )
    img.save(out)
    print(f"wrote {out}")


def build_icns(base: Path, dest_dir: Path) -> None:
    iconset = dest_dir / "LegalChat.iconset"
    iconset.mkdir(parents=True, exist_ok=True)
    sizes = [16, 32, 64, 128, 256, 512]
    for s in sizes:
        for scale, suffix in ((1, ""), (2, "@2x")):
            if s == 512 and scale == 2:
                continue  # 1024 covered by base
            px = s * scale
            target = iconset / f"icon_{s}x{s}{suffix}.png"
            subprocess.run(
                ["sips", "-z", str(px), str(px), str(base), "--out", str(target)],
                check=True,
                capture_output=True,
            )
    subprocess.run(
        ["cp", str(base), str(iconset / "icon_512x512@2x.png")], check=True
    )
    subprocess.run(
        ["iconutil", "-c", "icns", str(iconset), "-o", str(dest_dir / "LegalChat.icns")],
        check=True,
    )
    print(f"wrote {dest_dir / 'LegalChat.icns'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list-fonts", action="store_true")
    ap.add_argument("--font-index", type=int, default=1)
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).parent)
    args = ap.parse_args()

    if args.list_fonts:
        list_fonts()
        return
    args.out_dir.mkdir(parents=True, exist_ok=True)
    base = args.out_dir / "icon-base.png"
    render(base, args.font_index)
    build_icns(base, args.out_dir)


if __name__ == "__main__":
    sys.exit(main())
