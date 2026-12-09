"""Animated GIF of the Voronoi map of one game stored by voronoi_maps.py.

    python tools/voronoi_view.py maps/2026-12-05_01.npz --team por-definir-ia --step 10 --output game.gif

Each colour is the territory of one rider (its head is the white dot; the highlighted team's head is
red). Dark grey = trail, black = unreachable free cells, light grey = cells two riders reach together.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PALETTE = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180),
           (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212), (0, 128, 128), (220, 190, 255),
           (170, 110, 40), (255, 250, 200), (128, 0, 0), (170, 255, 195)]
WALL, TIE, FREE = (50, 50, 50), (190, 190, 190), (0, 0, 0)


def frame(data, k, scale, team):
    owner = data["maps"][k]
    names, alive, heads = list(data["names"]), data["alive"][k], data["heads"][k]
    image = np.zeros((128, 128, 3), np.uint8)
    image[owner == 255] = WALL
    image[owner == 250] = TIE
    image[owner == 251] = FREE
    for rider in range(len(names)):
        image[owner == rider] = PALETTE[rider % 16]
    big = Image.fromarray(image).resize((128 * scale, 128 * scale), Image.NEAREST)
    canvas = Image.new("RGB", (128 * scale + 230, 128 * scale), (20, 20, 20))
    canvas.paste(big, (0, 0))
    draw = ImageDraw.Draw(canvas)
    for rider in range(len(names)):
        if alive[rider]:
            row, column = heads[rider]
            colour = (255, 0, 0) if names[rider] == team else (255, 255, 255)
            draw.rectangle([column * scale - 1, row * scale - 1, column * scale + scale + 1, row * scale + scale + 1], outline=colour)
    total = (owner < 250).sum()
    draw.text((128 * scale + 8, 6), f"turn {data['turns'][k]}", fill=(255, 255, 255))
    for place, rider in enumerate(sorted(range(len(names)), key=lambda r: -(owner == r).sum())):
        share = (owner == rider).sum() / max(total, 1) * 100
        mark = "" if alive[rider] else " (dead)"
        y = 28 + place * 16
        draw.rectangle([128 * scale + 8, y + 2, 128 * scale + 18, y + 12], fill=PALETTE[rider % 16])
        draw.text((128 * scale + 24, y), f"{names[rider][:20]:<20} {share:4.1f}%{mark}", fill=(255, 0, 0) if names[rider] == team else (230, 230, 230))
    return canvas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file")
    parser.add_argument("--team", default="")
    parser.add_argument("--step", type=int, default=10, help="use every step-th stored snapshot")
    parser.add_argument("--scale", type=int, default=3)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--output")
    args = parser.parse_args()
    data = np.load(args.file)
    frames = [frame(data, k, args.scale, args.team) for k in range(0, len(data["turns"]), args.step)]
    out = args.output or str(Path(args.file).with_suffix(".gif"))
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(1000 / args.fps), loop=0)
    print(f"{len(frames)} frames written to {out}")


if __name__ == "__main__":
    main()
