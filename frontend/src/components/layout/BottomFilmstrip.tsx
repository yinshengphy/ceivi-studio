import React, { useRef } from 'react';
import {
  ChevronDown,
  ChevronUp,
  ClipboardCopy,
  ClipboardPaste,
  CopyPlus,
  Plus,
  Sparkles,
  Star,
} from 'lucide-react';
import type { EditRecipe, PhotoItem } from '../../types/recipe';

export interface BottomFilmstripProps {
  photos: PhotoItem[];
  activePhotoId: string | null;
  selectedPhotoIds: string[];
  hasCopiedRecipe: boolean;
  collapsed: boolean;
  onToggleCollapse: () => void;
  onSelectPhoto: (photoId: string, multiToggle?: boolean) => void;
  onSetRating: (photoId: string, rating: number) => void;
  onCopyRecipe: () => void;
  onPasteRecipe: () => void;
  onCreateVirtualCopy: (photoId: string) => void;
  onImportFiles: (files: FileList) => void;
}

export function isRecipeEdited(recipe: EditRecipe): boolean {
  if (recipe.preset.id) return true;
  if (recipe.localMasks.length > 0) return true;
  if (recipe.manual.liquifyStrokes.length > 0 || recipe.manual.inpaintResultUrl) return true;
  if (recipe.geometry.crop || recipe.geometry.rotation !== 0 || recipe.geometry.flipH || recipe.geometry.flipV) {
    return true;
  }
  const c = recipe.color;
  if (
    c.temp !== 0 ||
    c.tint !== 0 ||
    c.exposure !== 0 ||
    c.brightness !== 0 ||
    c.contrast !== 0 ||
    c.highlights !== 0 ||
    c.shadows !== 0 ||
    c.whites !== 0 ||
    c.blacks !== 0 ||
    c.clarity !== 0 ||
    c.dehaze !== 0 ||
    c.vibrance !== 0 ||
    c.saturation !== 0 ||
    c.bw ||
    c.sharpen !== 0 ||
    c.grain !== 0 ||
    c.vignette !== 0 ||
    Boolean(c.lutDataUrl) ||
    Boolean(c.colorMatch.lutDataUrl)
  ) {
    return true;
  }
  const p = recipe.portrait.global;
  const anyPortrait =
    Object.values(p.blemish).some((v) => v !== 0) ||
    p.skin.neutralGray !== 0 ||
    p.skin.smooth !== 0 ||
    p.skin.skin3D !== 0 ||
    p.skin.toneUnify !== 0 ||
    p.skin.whiten !== 0 ||
    p.skin.clarity !== 0 ||
    p.skin.rosy !== 0 ||
    p.skin.warmth !== 0 ||
    Object.values(p.liquify).some((v) => v !== 0) ||
    Object.values(p.eyesTeeth).some((v) => v !== 0) ||
    p.makeup.lipstick !== 0 ||
    p.makeup.blush !== 0 ||
    p.makeup.contour !== 0 ||
    p.makeup.highlight !== 0 ||
    p.makeup.eyeshadow !== 0 ||
    p.makeup.eyeliner !== 0 ||
    p.makeup.eyebrow !== 0 ||
    Object.values(p.hair).some((v) => v !== 0);
  if (anyPortrait) return true;

  const b = recipe.bodyBg;
  if (
    b.body.autoShape !== 0 ||
    b.body.slimBody !== 0 ||
    b.body.longLegs !== 0 ||
    b.body.slimWaist !== 0 ||
    b.body.slimArms !== 0 ||
    b.body.smallHead !== 0 ||
    b.body.swanNeck !== 0 ||
    b.clothing.dewrinkle !== 0 ||
    b.background.mode !== 'original' ||
    b.background.pureBgClean !== 0 ||
    b.background.bokehBlur !== 0 ||
    b.relight.intensity !== 0 ||
    b.enhance.denoise !== 0 ||
    b.enhance.detail !== 0
  ) {
    return true;
  }
  return false;
}

export const BottomFilmstrip: React.FC<BottomFilmstripProps> = ({
  photos,
  activePhotoId,
  selectedPhotoIds,
  hasCopiedRecipe,
  collapsed,
  onToggleCollapse,
  onSelectPhoto,
  onSetRating,
  onCopyRecipe,
  onPasteRecipe,
  onCreateVirtualCopy,
  onImportFiles,
}) => {
  const fileRef = useRef<HTMLInputElement | null>(null);
  const activeIdx = photos.findIndex((p) => p.id === activePhotoId);
  const activePhoto = activeIdx >= 0 ? photos[activeIdx] : null;

  return (
    <footer
      data-testid="bottom-filmstrip"
      className={`shrink-0 bg-[#181A1F] border-t border-white/[0.07] flex flex-col select-none transition-[height] duration-150 ${
        collapsed ? 'h-[28px]' : 'h-[98px]'
      }`}
    >
      {/* Compact Header Strip */}
      <div className="h-[26px] shrink-0 px-3 border-b border-white/[0.05] flex items-center justify-between gap-2 bg-[#16181C]">
        <div className="flex items-center gap-2 min-w-0">
          <button
            type="button"
            onClick={onToggleCollapse}
            className="inline-flex items-center gap-1 text-[11px] font-medium text-[#9BA1AE] hover:text-white cursor-pointer"
          >
            {collapsed ? (
              <ChevronUp className="w-3.5 h-3.5" />
            ) : (
              <ChevronDown className="w-3.5 h-3.5" />
            )}
            <span>底片库</span>
            <span className="text-[#68707E] tabular-nums">
              ({activeIdx >= 0 ? activeIdx + 1 : 0}/{photos.length})
            </span>
          </button>

          {activePhoto && (
            <div className="hidden md:flex items-center gap-2 text-[10.5px] text-[#7D8594] truncate">
              <span className="text-white/15">|</span>
              <span className="text-[#C9CED8] truncate max-w-[180px]">{activePhoto.name}</span>
              <span className="tabular-nums">
                {activePhoto.width}×{activePhoto.height}
              </span>
              {activePhoto.exif.camera && <span>{activePhoto.exif.camera}</span>}
              {activePhoto.exif.focalLength && (
                <span className="tabular-nums">
                  {activePhoto.exif.focalLength} {activePhoto.exif.aperture}{' '}
                  {activePhoto.exif.shutterSpeed} ISO {activePhoto.exif.iso}
                </span>
              )}
            </div>
          )}
        </div>

        {/* Quick recipe actions */}
        <div className="flex items-center gap-1 shrink-0">
          <button
            type="button"
            data-testid="filmstrip-copy-recipe"
            disabled={!activePhoto}
            onClick={onCopyRecipe}
            title="复制当前照片参数"
            className="inline-flex items-center gap-1 h-[20px] px-2 rounded bg-[#22252B] hover:bg-[#2C3039] disabled:opacity-35 text-[10.5px] text-[#C9CED8] hover:text-white transition-colors cursor-pointer whitespace-nowrap"
          >
            <ClipboardCopy className="w-3 h-3" />
            <span>复制参数</span>
          </button>
          <button
            type="button"
            data-testid="filmstrip-paste-recipe"
            disabled={!activePhoto || !hasCopiedRecipe}
            onClick={onPasteRecipe}
            title="将已复制参数粘贴到当前照片"
            className="inline-flex items-center gap-1 h-[20px] px-2 rounded bg-[#22252B] hover:bg-[#2C3039] disabled:opacity-35 text-[10.5px] text-[#C9CED8] hover:text-white transition-colors cursor-pointer whitespace-nowrap"
          >
            <ClipboardPaste className="w-3 h-3" />
            <span>粘贴参数</span>
          </button>
          <button
            type="button"
            data-testid="filmstrip-virtual-copy"
            disabled={!activePhoto}
            onClick={() => activePhoto && onCreateVirtualCopy(activePhoto.id)}
            title="为当前照片创建非破坏性虚拟副本"
            className="inline-flex items-center gap-1 h-[20px] px-2 rounded bg-[#22252B] hover:bg-[#2C3039] disabled:opacity-35 text-[10.5px] text-[#C9CED8] hover:text-white transition-colors cursor-pointer whitespace-nowrap"
          >
            <CopyPlus className="w-3 h-3" />
            <span>创建副本</span>
          </button>
        </div>
      </div>

      {/* Horizontal Thumbnails Strip */}
      {!collapsed && (
        <div className="flex-1 flex items-center gap-2 px-3 py-1.5 overflow-x-auto overflow-y-hidden">
          {photos.map((photo, index) => {
            const isActive = photo.id === activePhotoId;
            const isSelected = selectedPhotoIds.includes(photo.id);
            const edited = isRecipeEdited(photo.recipe);
            const aiReady = photo.aiAssets.status === 'ready';
            const aiAnalyzing = photo.aiAssets.status === 'analyzing';

            return (
              <div
                key={photo.id}
                role="button"
                tabIndex={0}
                data-testid={`filmstrip-item-${photo.id}`}
                onClick={(e) => onSelectPhoto(photo.id, e.metaKey || e.ctrlKey)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    onSelectPhoto(photo.id);
                  }
                }}
                className={`group relative shrink-0 w-[94px] h-[60px] rounded-md overflow-hidden border transition-all cursor-pointer ${
                  isActive
                    ? 'border-[#F5A623] ring-1 ring-[#F5A623]/45 shadow-[0_0_12px_rgba(245,166,35,0.22)]'
                    : isSelected
                    ? 'border-[#F5A623]/50'
                    : 'border-white/[0.09] hover:border-white/25'
                } bg-[#111214]`}
              >
                <img
                  src={photo.thumbnailUrl || photo.originalUrl}
                  alt={photo.name}
                  draggable={false}
                  className="w-full h-full object-cover"
                />

                {/* Top gradient for badges */}
                <div className="pointer-events-none absolute inset-x-0 top-0 h-5 bg-gradient-to-b from-black/70 to-transparent" />
                {/* Bottom gradient for name + stars */}
                <div className="pointer-events-none absolute inset-x-0 bottom-0 h-6 bg-gradient-to-t from-black/85 via-black/45 to-transparent" />

                {/* Top-left index + virtual copy / RAW badge */}
                <div className="absolute top-1 left-1 flex items-center gap-1">
                  <span className="px-1 rounded bg-black/55 text-[9px] font-mono text-[#D1D6E0] tabular-nums leading-tight">
                    {index + 1}
                  </span>
                  {photo.isVirtualCopy && (
                    <span className="px-1 rounded bg-sky-500/80 text-[8.5px] font-medium text-white leading-tight">
                      副本
                    </span>
                  )}
                  {photo.isRaw && (
                    <span className="px-1 rounded bg-purple-500/80 text-[8.5px] font-medium text-white leading-tight">
                      RAW
                    </span>
                  )}
                </div>

                {/* Top-right status indicators (edited amber dot + AI badge) */}
                <div className="absolute top-1 right-1 flex items-center gap-1">
                  {edited && (
                    <span
                      title="已包含修图调整"
                      className="w-2 h-2 rounded-full bg-[#F5A623] shadow-[0_0_5px_rgba(245,166,35,0.9)]"
                    />
                  )}
                  {aiReady && (
                    <span
                      title={`AI 人像已解析 (${photo.aiAssets.faces.length} 张人脸)`}
                      className="inline-flex items-center px-1 py-[0.5px] rounded bg-emerald-500/85 text-[8px] font-bold text-[#0E1013] leading-tight"
                    >
                      AI
                    </span>
                  )}
                  {aiAnalyzing && (
                    <span
                      title="AI 解析中…"
                      className="inline-flex items-center px-1 py-[0.5px] rounded bg-[#F5A623]/90 text-[8px] font-bold text-[#111214] leading-tight animate-pulse"
                    >
                      <Sparkles className="w-2 h-2" />
                    </span>
                  )}
                </div>

                {/* Bottom stars + filename */}
                <div className="absolute inset-x-1 bottom-0.5 flex items-center justify-between gap-1">
                  <div
                    className="flex items-center gap-[1px]"
                    onClick={(e) => e.stopPropagation()}
                  >
                    {[1, 2, 3, 4, 5].map((star) => {
                      const filled = star <= photo.rating;
                      return (
                        <button
                          key={star}
                          type="button"
                          aria-label={`${star}星评分`}
                          onClick={() =>
                            onSetRating(photo.id, photo.rating === star ? 0 : star)
                          }
                          className={`p-0 leading-none cursor-pointer transition-opacity ${
                            filled
                              ? 'text-[#F5A623] opacity-100'
                              : 'text-white/35 opacity-0 group-hover:opacity-100 hover:text-[#FFB84D]'
                          }`}
                        >
                          <Star
                            className="w-2.5 h-2.5"
                            fill={filled ? 'currentColor' : 'none'}
                          />
                        </button>
                      );
                    })}
                  </div>
                </div>
              </div>
            );
          })}

          {/* Import Card at end of filmstrip */}
          <input
            ref={fileRef}
            type="file"
            multiple
            accept="image/jpeg,image/png,image/webp,.dng,.cr2,.cr3,.nef,.arw,.raf,.rw2,.orf"
            className="hidden"
            onChange={(e) => {
              if (e.target.files && e.target.files.length > 0) {
                onImportFiles(e.target.files);
                e.target.value = '';
              }
            }}
          />
          <button
            type="button"
            onClick={() => fileRef.current?.click()}
            className="shrink-0 w-[82px] h-[60px] rounded-md border border-dashed border-white/15 hover:border-[#F5A623]/60 bg-[#14161A] hover:bg-[#1E2128] flex flex-col items-center justify-center gap-1 text-[#8D94A2] hover:text-[#F5A623] transition-colors cursor-pointer"
          >
            <Plus className="w-4 h-4" />
            <span className="text-[10.5px] font-medium whitespace-nowrap">导入照片</span>
          </button>
        </div>
      )}
    </footer>
  );
};

export default BottomFilmstrip;
