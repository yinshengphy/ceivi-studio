"""Exploration helper: render raw HaldCLUT candidates on a few golden photos."""
import glob
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(__file__))
from lutlib import load_hald, resample_cube, apply_cube  # noqa: E402

HALD = "/tmp/hald/HaldCLUT"
GOLD = os.path.join(os.path.dirname(__file__), "golden")
OUT = sys.argv[1]
names = sys.argv[2:]

photos = sorted(glob.glob(os.path.join(GOLD, "*.jpg")))
pick = [p for p in photos if any(k in p for k in ("g01", "g03", "g05", "g09", "g13", "g16"))]
thumbs = []
for p in pick:
    im = Image.open(p).convert("RGB")
    im.thumbnail((200, 200))
    thumbs.append(np.asarray(im, dtype=np.float64) / 255)

cols = ["(original)"] + names
cw, ch = 200, 220
sheet = Image.new("RGB", (cw * len(cols), ch * len(thumbs) + 20), (30, 30, 30))
d = ImageDraw.Draw(sheet)
for ci, name in enumerate(cols):
    d.text((ci * cw + 4, 4), name[:32], fill=(255, 255, 255))
    cube = None
    if name != "(original)":
        f = glob.glob(os.path.join(HALD, "**", name + ".png"), recursive=True)[0]
        cube = resample_cube(load_hald(f))
    for ri, t in enumerate(thumbs):
        out = t if cube is None else apply_cube(t, cube)
        sheet.paste(Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8)), (ci * cw, 20 + ri * ch))
sheet.save(OUT, quality=88)
print(OUT)
