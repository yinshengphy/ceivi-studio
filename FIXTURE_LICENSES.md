# Test & Demo Fixtures — Provenance & License Notes

## Demo Image Assets (`frontend/public/demo/`, excluded from source-only archives)
All 11 JPEG demo assets listed in `frontend/src/data/demoManifest.ts` are excluded from source-only release archives:
- Portraits (5): `portrait_studio.jpg` (896×1200), `portrait_wedding.jpg` (896×1200), `portrait_business.jpg` (896×1200), `portrait_fullbody.jpg` (896×1200), `portrait_couple.jpg` (1200×896)
- Color Match References (3): `ref_film_nc.jpg` (896×1200), `ref_warm_sunset.jpg` (896×1200), `ref_cool_editorial.jpg` (896×1200)
- Scenic Backgrounds (3): `bg_studio_grey.jpg` (896×1200), `bg_paris_bokeh.jpg` (896×1200), `bg_seaside_sunset.jpg` (896×1200)

## Provenance & Commercial Redistribution Notes
- Origin: Synthetic demo images generated via built-in AI image generation (`generate_image`) during prototype development; verified `0` embedded camera EXIF tags. Camera/lens strings shown in `demoManifest.ts` are display mock metadata.
- For production or public-facing K3s deployments built from the source-only archive, supply your own CC0 / Unsplash / internally owned studio photographs under `frontend/public/demo/` matching the filenames in `demoManifest.ts` (or users can upload their own JPG/PNG/WebP/RAW photos via the top-bar Import button).
- Backend tests (`backend/tests/test_api.py`) automatically fall back to programmatic OpenCV/NumPy synthetic portraits when `frontend/public/demo/*.jpg` is absent.
- Frontend unit tests (`engine.test.ts`, `presets.test.ts`) use 100% programmatic fixtures with zero external image dependencies.
