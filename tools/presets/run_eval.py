"""Golden-set evaluation harness for built-in presets.

    python3 tools/presets/run_eval.py [--out DIR] [--intensity 100] [--cell 300]

1. Loads tools/presets/golden/*.jpg, writes 256px RGBA thumbnails.
2. Runs dump_recipes.ts via vite-node -> real TS computeImageStats / computeAdaptiveBase /
   applyPresetToColor output for every photo x preset.
3. Renders every combination with the CPU port of the engine colour pass (render_engine.py)
   and the shipped LUT strips.
4. Writes contact sheets (rows = photos, cols = original / adaptive-only / presets of a
   category) and metrics.csv + metrics_summary.json:
     - face skin hue shift (OKLCh deg) and chroma ratio inside detected faces (OpenCV Haar),
     - highlight / shadow clipping %, mean OKLab deltaE (x100) vs the original.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lutlib import hue_diff, lab_to_lch, load_strip, skin_weight_lch, srgb_to_oklab  # noqa: E402
from render_engine import render  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
FRONTEND = os.path.join(ROOT, "frontend")
LUT_DIR = os.path.join(FRONTEND, "src", "presets", "luts")
DEFAULT_OUT = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/63f1a063-f00a-4ede-bce6-5bd44c67b2ba/scratch/presets"


def load_font(size):
    for f in [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]:
        if os.path.exists(f):
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def detect_faces(img_u8: np.ndarray):
    casc = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))
    gray = cv2.cvtColor(img_u8, cv2.COLOR_RGB2GRAY)
    faces = casc.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=6, minSize=(40, 40))
    return [tuple(map(int, f)) for f in faces]


def face_mask(shape, faces, scale, src_float):
    """Inner face ellipse ∩ skin-like colours of the ORIGINAL."""
    h, w = shape[:2]
    m = np.zeros((h, w), np.uint8)
    for x, y, fw, fh in faces:
        cx, cy = (x + fw / 2) * scale, (y + fh * 0.55) * scale
        cv2.ellipse(m, (int(cx), int(cy)), (max(1, int(fw * 0.32 * scale)), max(1, int(fh * 0.38 * scale))), 0, 0, 360, 1, -1)
    lch = lab_to_lch(srgb_to_oklab(src_float))
    sk = skin_weight_lch(lch) > 0.3
    return (m > 0) & sk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--intensity", type=float, default=100)
    ap.add_argument("--cell", type=int, default=300)
    ap.add_argument("--grain", action="store_true", help="render grain (overstated at thumbnail size)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tmp = os.path.join(args.out, "_tmp")
    os.makedirs(tmp, exist_ok=True)

    photos = sorted(glob.glob(os.path.join(HERE, "golden", "*.jpg")))
    manifest = []
    srcs = {}
    for p in photos:
        name = os.path.splitext(os.path.basename(p))[0]
        im = Image.open(p).convert("RGB")
        th = im.copy()
        th.thumbnail((256, 256), Image.LANCZOS)
        rgba = np.asarray(th.convert("RGBA"), np.uint8)
        raw = os.path.join(tmp, name + ".rgba")
        rgba.tofile(raw)
        manifest.append(dict(name=name, width=th.width, height=th.height, rgba=raw))
        srcs[name] = im
    man_path = os.path.join(tmp, "manifest.json")
    json.dump(manifest, open(man_path, "w"))
    out_json = os.path.join(tmp, "recipes.json")
    subprocess.run(
        ["npx", "vite-node", "--root", ROOT, os.path.join(HERE, "dump_recipes.ts"), man_path, out_json, str(args.intensity)],
        cwd=FRONTEND,
        check=True,
    )
    data = json.load(open(out_json))
    presets = data["presets"]
    luts = {p["lutStyleId"]: load_strip(os.path.join(LUT_DIR, p["lutStyleId"] + ".png")) for p in presets if p["lutStyleId"]}

    rows = []
    renders: dict[str, dict[str, np.ndarray]] = {}
    for name, im in srcs.items():
        cell = im.copy()
        cell.thumbnail((args.cell, args.cell), Image.LANCZOS)
        src = np.asarray(cell, np.float64) / 255
        faces = detect_faces(np.asarray(im))
        fmask = face_mask(src.shape, faces, cell.width / im.width, src)
        lab0 = srgb_to_oklab(src)
        lch0 = lab_to_lch(lab0)
        renders[name] = {"__original": src}
        for pid in ["__adaptive"] + [p["id"] for p in presets]:
            color = dict(data["photos"][name]["colors"][pid])
            if not args.grain:
                color["grain"] = 0
            lut_id = color.get("lutId")
            out = render(src, color, luts.get(lut_id) if lut_id else None)
            renders[name][pid] = out
            lab1 = srgb_to_oklab(out)
            lch1 = lab_to_lch(lab1)
            de = float(np.mean(np.linalg.norm(lab1 - lab0, axis=-1)) * 100)
            y = out @ np.array([0.2126, 0.7152, 0.0722])
            hi = float(np.mean(np.any(out >= 254 / 255, axis=-1)) * 100)
            sh = float(np.mean(y <= 2 / 255) * 100)
            row = dict(photo=name, preset=pid, deltaE=round(de, 2), hiClip=round(hi, 2), shClip=round(sh, 2), faces=len(faces))
            if fmask.sum() > 30 and not color.get("bw"):
                a0 = lab0[fmask][:, 1:].mean(0)
                a1 = lab1[fmask][:, 1:].mean(0)
                h0 = np.degrees(np.arctan2(a0[1], a0[0])) % 360
                h1 = np.degrees(np.arctan2(a1[1], a1[0])) % 360
                row["skinHue0"] = round(float(h0), 1)
                row["skinHueShift"] = round(float(hue_diff(h1, h0)), 2)
                row["skinChromaRatio"] = round(float(np.hypot(*a1) / max(np.hypot(*a0), 1e-6)), 3)
                row["skinDL"] = round(float(lab1[fmask][:, 0].mean() - lab0[fmask][:, 0].mean()), 3)
            rows.append(row)

    # ---- metrics
    keys = ["photo", "preset", "faces", "deltaE", "hiClip", "shClip", "skinHue0", "skinHueShift", "skinChromaRatio", "skinDL"]
    with open(os.path.join(args.out, "metrics.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: r.get(k, "") for k in keys})
    summary = {}
    for pid in ["__adaptive"] + [p["id"] for p in presets]:
        rr = [r for r in rows if r["preset"] == pid]
        sk = [r for r in rr if "skinHueShift" in r]
        summary[pid] = dict(
            meanDeltaE=round(float(np.mean([r["deltaE"] for r in rr])), 2),
            maxHiClip=round(float(np.max([r["hiClip"] for r in rr])), 2),
            meanHiClip=round(float(np.mean([r["hiClip"] for r in rr])), 2),
            meanShClip=round(float(np.mean([r["shClip"] for r in rr])), 2),
            skinHueShiftMeanAbs=round(float(np.mean([abs(r["skinHueShift"]) for r in sk])), 2) if sk else None,
            skinHueShiftMaxAbs=round(float(np.max([abs(r["skinHueShift"]) for r in sk])), 2) if sk else None,
            skinChromaRatioRange=[round(float(np.min([r["skinChromaRatio"] for r in sk])), 3), round(float(np.max([r["skinChromaRatio"] for r in sk])), 3)] if sk else None,
            facesMeasured=len(sk),
        )
    orig_rows = {r["photo"]: r for r in rows if r["preset"] == "__adaptive"}
    json.dump(dict(intensity=args.intensity, summary=summary, adaptive={n: data["photos"][n]["adaptive"] for n in srcs}), open(os.path.join(args.out, "metrics_summary.json"), "w"), indent=1, ensure_ascii=False)

    # ---- contact sheets
    font = load_font(18)
    small = load_font(14)
    names = list(srcs)
    pmeta = {p["id"]: p for p in presets}
    for cat in data["categories"]:
        cols = ["__original", "__adaptive"] + [p["id"] for p in presets if p["category"] == cat["id"]]
        for half, sub in enumerate([names[: (len(names) + 1) // 2], names[(len(names) + 1) // 2 :]]):
            cw = args.cell
            ch = args.cell
            pad = 4
            head = 30
            W = len(cols) * (cw + pad)
            H = head + len(sub) * (ch + pad)
            sheet = Image.new("RGB", (W, H), (24, 24, 24))
            d = ImageDraw.Draw(sheet)
            for ci, pid in enumerate(cols):
                label = {"__original": "原图", "__adaptive": "自适应基础"}.get(pid, pmeta.get(pid, {}).get("name", pid))
                d.text((ci * (cw + pad) + 6, 5), label, font=font, fill=(240, 240, 240))
            for ri, n in enumerate(sub):
                for ci, pid in enumerate(cols):
                    arr = (np.clip(renders[n][pid], 0, 1) * 255 + 0.5).astype(np.uint8)
                    im = Image.fromarray(arr)
                    x0 = ci * (cw + pad) + (cw - im.width) // 2
                    y0 = head + ri * (ch + pad) + (ch - im.height) // 2
                    sheet.paste(im, (x0, y0))
                    if ci == 0:
                        d.text((x0 + 4, y0 + 4), n, font=small, fill=(255, 255, 0))
            path = os.path.join(args.out, f"sheet_{cat['id']}_{half + 1}_i{int(args.intensity)}.jpg")
            sheet.save(path, quality=87)
            print(path)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
