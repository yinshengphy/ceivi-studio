"""RAW & Standard Image Decoder with EXIF Extraction and 2048px Proxy Generation.

Supports camera RAW formats (.dng, .cr2, .cr3, .nef, .arw, .raf, .orf, .rw2, .pef, .srw)
via `rawpy` (LibRaw LGPL/CDDL open-source) and seamlessly handles standard JPG/PNG/WebP/TIFF.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from PIL import ExifTags, Image, ImageOps

from app.config import MAX_RAW_PROXY_LONG_EDGE
from app.image_utils import resize_long_edge

logger = logging.getLogger("pixcake.raw")

RAW_EXTENSIONS = {
    ".dng", ".cr2", ".cr3", ".nef", ".arw", ".raf",
    ".orf", ".rw2", ".pef", ".srw", ".raw", ".rwl", ".iiq", ".3fr",
}


def _ratio_to_float(val: Any) -> float | None:
    try:
        if hasattr(val, "numerator") and hasattr(val, "denominator"):
            return float(val.numerator) / float(val.denominator) if val.denominator else None
        if isinstance(val, tuple) and len(val) == 2:
            return float(val[0]) / float(val[1]) if val[1] else None
        return float(val)
    except Exception:
        return None


def _extract_pillow_exif(pil_img: Image.Image, ext: str) -> Dict[str, Any]:
    exif_out: Dict[str, Any] = {
        "fileFormat": ext.lstrip(".").upper() or (pil_img.format or "IMAGE"),
    }
    try:
        raw_exif = pil_img.getexif()
        if not raw_exif:
            return exif_out

        tag_map: Dict[str, Any] = {}
        for k, v in raw_exif.items():
            name = ExifTags.TAGS.get(k, str(k))
            tag_map[name] = v

        # Also read Exif SubIFD (0x8769) where exposure/lens/ISO live
        try:
            sub_ifd = raw_exif.get_ifd(0x8769)
            for k, v in sub_ifd.items():
                name = ExifTags.TAGS.get(k, str(k))
                tag_map[name] = v
        except Exception:
            pass

        make = str(tag_map.get("Make", "")).strip()
        model = str(tag_map.get("Model", "")).strip()
        if model:
            camera = model if make and model.lower().startswith(make.lower()) else f"{make} {model}".strip()
            exif_out["camera"] = camera

        lens = str(tag_map.get("LensModel", "")).strip()
        if lens:
            exif_out["lens"] = lens

        fl = _ratio_to_float(tag_map.get("FocalLength"))
        if fl and fl > 0:
            exif_out["focalLength"] = f"{int(round(fl))}mm"

        fnum = _ratio_to_float(tag_map.get("FNumber"))
        if fnum and fnum > 0:
            exif_out["aperture"] = f"f/{fnum:.1f}"

        exp_t = _ratio_to_float(tag_map.get("ExposureTime"))
        if exp_t and exp_t > 0:
            if exp_t < 1.0:
                exif_out["shutterSpeed"] = f"1/{int(round(1.0 / exp_t))}s"
            else:
                exif_out["shutterSpeed"] = f"{exp_t:.1f}s"

        iso = tag_map.get("ISOSpeedRatings") or tag_map.get("PhotographicSensitivity")
        if isinstance(iso, (tuple, list)) and iso:
            iso = iso[0]
        if iso is not None:
            try:
                exif_out["iso"] = int(iso)
            except Exception:
                pass

        dt = tag_map.get("DateTimeOriginal") or tag_map.get("DateTime")
        if dt:
            exif_out["dateTaken"] = str(dt).strip()
    except Exception as exc:
        logger.debug("EXIF extraction note: %s", exc)

    return exif_out


def decode_raw_or_image(
    data: bytes, filename: str = "upload.jpg"
) -> Tuple[np.ndarray, int, int, Dict[str, Any]]:
    """Decode RAW (via rawpy) or standard image (via Pillow) into a <=2048px RGB proxy + EXIF.

    Returns (proxy_rgb_u8, orig_width, orig_height, exif_dict).
    """
    ext = Path(filename or "").suffix.lower()
    is_raw = ext in RAW_EXTENSIONS

    if is_raw:
        try:
            import rawpy

            with rawpy.imread(io.BytesIO(data)) as raw:
                rgb_full = raw.postprocess(
                    use_camera_wb=True,
                    no_auto_bright=False,
                    output_bps=8,
                    bright=1.0,
                )
                orig_h, orig_w = rgb_full.shape[:2]
                exif: Dict[str, Any] = {
                    "fileFormat": ext.lstrip(".").upper(),
                    "camera": "RAW Camera",
                }
                # Try reading embedded TIFF/EXIF tags via Pillow as well
                try:
                    with Image.open(io.BytesIO(data)) as pil_meta:
                        exif.update(_extract_pillow_exif(pil_meta, ext))
                except Exception:
                    pass
                proxy_rgb, _ = resize_long_edge(rgb_full, MAX_RAW_PROXY_LONG_EDGE)
                return np.ascontiguousarray(proxy_rgb), orig_w, orig_h, exif
        except Exception as exc:
            logger.warning("rawpy decode failed for %s (%s); attempting Pillow fallback.", filename, exc)

    # Standard Pillow decode (handles JPEG, PNG, WebP, TIFF, BMP, GIF, and fallback)
    with Image.open(io.BytesIO(data)) as pil_img:
        exif = _extract_pillow_exif(pil_img, ext)
        pil_img = ImageOps.exif_transpose(pil_img)
        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")
        rgb_full = np.asarray(pil_img, dtype=np.uint8)
        orig_h, orig_w = rgb_full.shape[:2]

    proxy_rgb, _ = resize_long_edge(rgb_full, MAX_RAW_PROXY_LONG_EDGE)
    return np.ascontiguousarray(proxy_rgb), orig_w, orig_h, exif
