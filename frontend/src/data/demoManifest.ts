import type {
  DemoBackgroundItem,
  DemoReferenceItem,
  PhotoExif,
} from '../types/recipe';

export interface DemoPhotoEntry {
  id: string;
  name: string;
  url: string;
  width: number;
  height: number;
  fileFormat: string;
  description: string;
  exif: PhotoExif;
}

export const ALL_DEMO_PHOTO_MANIFEST: DemoPhotoEntry[] = [
  {
    id: 'demo_portrait_studio',
    name: '影棚肖像 · 质感特写.jpg',
    url: '/demo/portrait_studio.jpg',
    width: 896,
    height: 1200,
    fileFormat: 'JPEG',
    description: '商业影棚东亚女性特写，适合体验中性灰磨皮、祛瑕与立体修容',
    exif: {
      camera: 'Sony A7R V',
      lens: 'FE 85mm F1.4 GM II',
      focalLength: '85mm',
      aperture: 'f/2.2',
      shutterSpeed: '1/200s',
      iso: 100,
      dateTaken: '2026-03-18 14:22',
      fileFormat: 'JPEG',
    },
  },
  {
    id: 'demo_portrait_wedding',
    name: '逆光婚纱 · 新娘半身.jpg',
    url: '/demo/portrait_wedding.jpg',
    width: 896,
    height: 1200,
    fileFormat: 'JPEG',
    description: '户外微逆光婚纱人像，适合体验发丝抠图、婚纱高定预设与AI镜头虚化',
    exif: {
      camera: 'Canon EOS R5',
      lens: 'RF 85mm F1.2L USM',
      focalLength: '85mm',
      aperture: 'f/1.4',
      shutterSpeed: '1/1000s',
      iso: 160,
      dateTaken: '2026-03-22 16:45',
      fileFormat: 'JPEG',
    },
  },
  {
    id: 'demo_portrait_business',
    name: '精英职场 · 西装形象照.jpg',
    url: '/demo/portrait_business.jpg',
    width: 896,
    height: 1200,
    fileFormat: 'JPEG',
    description: '深蓝西装正面棚拍形象照，适合体验服装祛褶皱、祛油光与证件照换底',
    exif: {
      camera: 'Hasselblad X2D 100C',
      lens: 'XCD 90V F2.5',
      focalLength: '90mm',
      aperture: 'f/4.0',
      shutterSpeed: '1/160s',
      iso: 64,
      dateTaken: '2026-03-25 10:15',
      fileFormat: 'JPEG',
    },
  },
  {
    id: 'demo_portrait_fullbody',
    name: '建筑门框 · 全身立像.jpg',
    url: '/demo/portrait_fullbody.jpg',
    width: 896,
    height: 1200,
    fileFormat: 'JPEG',
    description: '垂直建筑线条前全身立像，专用于验证全身美型+AI背景防畸变保护',
    exif: {
      camera: 'Nikon Z8',
      lens: 'NIKKOR Z 50mm f/1.2 S',
      focalLength: '50mm',
      aperture: 'f/2.8',
      shutterSpeed: '1/640s',
      iso: 100,
      dateTaken: '2026-03-29 15:10',
      fileFormat: 'JPEG',
    },
  },
  {
    id: 'demo_portrait_couple',
    name: '暖光室内 · 情侣合影.jpg',
    url: '/demo/portrait_couple.jpg',
    width: 1200,
    height: 896,
    fileFormat: 'JPEG',
    description: '双人正面清晰合影，专用于验证多人脸识别与单人独立调参覆写',
    exif: {
      camera: 'Leica SL3',
      lens: 'APO-Summicron-SL 50mm f/2',
      focalLength: '50mm',
      aperture: 'f/2.0',
      shutterSpeed: '1/125s',
      iso: 400,
      dateTaken: '2026-04-01 19:30',
      fileFormat: 'JPEG',
    },
  },
];

export const ALL_DEMO_COLOR_REFERENCES: DemoReferenceItem[] = [
  {
    id: 'ref_film_nc',
    name: '复古胶片 NC',
    subtitle: '青绿暗部 · 柔润胶片肤色',
    url: '/demo/ref_film_nc.jpg',
    tag: '胶片青橙',
  },
  {
    id: 'ref_warm_sunset',
    name: '暖金落日',
    subtitle: '焦糖暖光 · 柔和落日氛围',
    url: '/demo/ref_warm_sunset.jpg',
    tag: '落日逆光',
  },
  {
    id: 'ref_cool_editorial',
    name: '清冷高定',
    subtitle: '冷灰杂志 · 高级清冷质感',
    url: '/demo/ref_cool_editorial.jpg',
    tag: '冷调时尚',
  },
];

export const ALL_DEMO_BACKGROUNDS: DemoBackgroundItem[] = [
  {
    id: 'bg_studio_grey',
    name: '复古纹理灰棚',
    subtitle: '高级手工晕染影棚背景布',
    url: '/demo/bg_studio_grey.jpg',
    tag: '高定影棚',
  },
  {
    id: 'bg_paris_bokeh',
    name: '法式暖调街景',
    subtitle: '奶油光斑柔和巴黎街头',
    url: '/demo/bg_paris_bokeh.jpg',
    tag: '奶油虚化',
  },
  {
    id: 'bg_seaside_sunset',
    name: '浪漫海岸日落',
    subtitle: '金粉海平线微光旅拍',
    url: '/demo/bg_seaside_sunset.jpg',
    tag: '浪漫海景',
  },
];

export function filterDemoEntriesByFiles<T extends { url: string }>(
  entries: T[],
  availableFiles: ReadonlyArray<string>
): T[] {
  if (!availableFiles.length) return [];
  const fileSet = new Set(availableFiles);
  return entries.filter((item) => {
    const filename = item.url.replace(/^\/demo\//, '');
    return fileSet.has(filename);
  });
}

const BUILD_DEMO_FILES: string[] =
  typeof __AVAILABLE_DEMO_FILES__ !== 'undefined' && Array.isArray(__AVAILABLE_DEMO_FILES__)
    ? __AVAILABLE_DEMO_FILES__
    : [];

export const DEMO_PHOTO_MANIFEST: DemoPhotoEntry[] = filterDemoEntriesByFiles(
  ALL_DEMO_PHOTO_MANIFEST,
  BUILD_DEMO_FILES
);

export const DEMO_COLOR_REFERENCES: DemoReferenceItem[] = filterDemoEntriesByFiles(
  ALL_DEMO_COLOR_REFERENCES,
  BUILD_DEMO_FILES
);

export const DEMO_BACKGROUNDS: DemoBackgroundItem[] = filterDemoEntriesByFiles(
  ALL_DEMO_BACKGROUNDS,
  BUILD_DEMO_FILES
);

export const HAS_DEMO_PHOTOS = DEMO_PHOTO_MANIFEST.length > 0;
