import { describe, expect, it } from 'vitest';
import {
  ALL_DEMO_BACKGROUNDS,
  ALL_DEMO_COLOR_REFERENCES,
  ALL_DEMO_PHOTO_MANIFEST,
  filterDemoEntriesByFiles,
} from '../demoManifest';

describe('demoManifest build-time asset filtering', () => {
  it('returns empty arrays when no demo files are packaged (sanitized no-demo deployment)', () => {
    expect(filterDemoEntriesByFiles(ALL_DEMO_PHOTO_MANIFEST, [])).toEqual([]);
    expect(filterDemoEntriesByFiles(ALL_DEMO_COLOR_REFERENCES, [])).toEqual([]);
    expect(filterDemoEntriesByFiles(ALL_DEMO_BACKGROUNDS, [])).toEqual([]);
  });

  it('includes only demo entries whose exact filenames are packaged', () => {
    const partial = ['portrait_studio.jpg', 'ref_film_nc.jpg', 'bg_studio_grey.jpg'];
    const photos = filterDemoEntriesByFiles(ALL_DEMO_PHOTO_MANIFEST, partial);
    const refs = filterDemoEntriesByFiles(ALL_DEMO_COLOR_REFERENCES, partial);
    const bgs = filterDemoEntriesByFiles(ALL_DEMO_BACKGROUNDS, partial);

    expect(photos.map((p) => p.id)).toEqual(['demo_portrait_studio']);
    expect(refs.map((r) => r.id)).toEqual(['ref_film_nc']);
    expect(bgs.map((b) => b.id)).toEqual(['bg_studio_grey']);
  });

  it('keeps all 5 photos, 3 color references, and 3 scenic backgrounds in full demo builds', () => {
    const allFiles = [
      ...ALL_DEMO_PHOTO_MANIFEST,
      ...ALL_DEMO_COLOR_REFERENCES,
      ...ALL_DEMO_BACKGROUNDS,
    ].map((x) => x.url.replace(/^\/demo\//, ''));

    expect(filterDemoEntriesByFiles(ALL_DEMO_PHOTO_MANIFEST, allFiles)).toHaveLength(5);
    expect(filterDemoEntriesByFiles(ALL_DEMO_COLOR_REFERENCES, allFiles)).toHaveLength(3);
    expect(filterDemoEntriesByFiles(ALL_DEMO_BACKGROUNDS, allFiles)).toHaveLength(3);
  });
});
