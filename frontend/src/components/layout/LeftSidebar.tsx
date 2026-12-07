import React, { useMemo, useRef, useState } from 'react';
import {
  CopyPlus,
  FolderUp,
  Images,
  PanelLeftClose,
  PanelLeftOpen,
  Search,
  Sparkles,
  Star,
  Trash2,
} from 'lucide-react';
import type { PhotoItem } from '../../types/recipe';
import { isRecipeEdited } from './BottomFilmstrip';

export interface LeftSidebarProps {
  open: boolean;
  onToggleOpen: () => void;
  activeTab: 'presets' | 'library';
  onChangeTab: (tab: 'presets' | 'library') => void;
  presetPanel: React.ReactNode;
  // Library props
  photos: PhotoItem[];
  activePhotoId: string;
  onSelectPhoto: (photoId: string) => void;
  onSetRating: (photoId: string, rating: number) => void;
  onCreateVirtualCopy: (photoId: string) => void;
  onDeletePhoto: (photoId: string) => void;
  onImportFiles: (files: FileList) => void;
}

type LibraryFilter = 'all' | 'edited' | 'star3' | 'star5';

export const LeftSidebar: React.FC<LeftSidebarProps> = ({
  open,
  onToggleOpen,
  activeTab,
  onChangeTab,
  presetPanel,
  photos,
  activePhotoId,
  onSelectPhoto,
  onSetRating,
  onCreateVirtualCopy,
  onDeletePhoto,
  onImportFiles,
}) => {
  const [libraryQuery, setLibraryQuery] = useState('');
  const [libraryFilter, setLibraryFilter] = useState<LibraryFilter>('all');
  const fileRef = useRef<HTMLInputElement | null>(null);

  const filteredPhotos = useMemo(() => {
    const q = libraryQuery.trim().toLowerCase();
    return photos.filter((p) => {
      if (q && !p.name.toLowerCase().includes(q)) return false;
      if (libraryFilter === 'edited' && !isRecipeEdited(p.recipe)) return false;
      if (libraryFilter === 'star3' && p.rating < 3) return false;
      if (libraryFilter === 'star5' && p.rating < 5) return false;
      return true;
    });
  }, [photos, libraryQuery, libraryFilter]);

  if (!open) {
    return (
      <aside
        data-testid="left-sidebar-collapsed"
        className="w-[40px] shrink-0 h-full bg-[#181A1F] border-r border-white/[0.07] flex flex-col items-center py-2.5 gap-2 select-none"
      >
        <button
          type="button"
          onClick={onToggleOpen}
          title="展开左侧栏"
          className="w-7 h-7 rounded-md text-[#9BA1AE] hover:text-white hover:bg-white/[0.08] flex items-center justify-center cursor-pointer"
        >
          <PanelLeftOpen className="w-4 h-4" />
        </button>
        <div className="w-5 h-px bg-white/[0.07]" />
        <button
          type="button"
          onClick={() => {
            onChangeTab('presets');
            onToggleOpen();
          }}
          title="精选预设"
          className={`w-7 h-7 rounded-md flex items-center justify-center cursor-pointer transition-colors ${
            activeTab === 'presets'
              ? 'bg-[#F5A623]/15 text-[#F5A623]'
              : 'text-[#8D94A2] hover:text-white hover:bg-white/[0.06]'
          }`}
        >
          <Sparkles className="w-4 h-4" />
        </button>
        <button
          type="button"
          onClick={() => {
            onChangeTab('library');
            onToggleOpen();
          }}
          title="项目图库"
          className={`w-7 h-7 rounded-md flex items-center justify-center cursor-pointer transition-colors ${
            activeTab === 'library'
              ? 'bg-[#F5A623]/15 text-[#F5A623]'
              : 'text-[#8D94A2] hover:text-white hover:bg-white/[0.06]'
          }`}
        >
          <Images className="w-4 h-4" />
        </button>
      </aside>
    );
  }

  return (
    <aside
      data-testid="left-sidebar"
      className="w-[296px] shrink-0 h-full bg-[#181A1F] border-r border-white/[0.07] flex flex-col overflow-hidden select-none"
    >
      {/* Top Dual Tabs + Collapse */}
      <div className="h-[40px] shrink-0 px-2.5 border-b border-white/[0.07] flex items-center justify-between gap-1.5 bg-[#16181C]">
        <div className="flex items-center gap-1 flex-1 min-w-0" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'presets'}
            data-testid="left-tab-presets"
            onClick={() => onChangeTab('presets')}
            className={`relative flex-1 inline-flex items-center justify-center gap-1.5 h-[30px] px-2 rounded-md text-[12px] font-medium whitespace-nowrap transition-colors cursor-pointer ${
              activeTab === 'presets'
                ? 'text-[#F5A623] bg-[#F5A623]/10'
                : 'text-[#9096A2] hover:text-[#ECEEF2] hover:bg-white/[0.04]'
            }`}
          >
            <Sparkles className="w-3.5 h-3.5 shrink-0" />
            <span>精选预设</span>
          </button>

          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'library'}
            data-testid="left-tab-library"
            onClick={() => onChangeTab('library')}
            className={`relative flex-1 inline-flex items-center justify-center gap-1.5 h-[30px] px-2 rounded-md text-[12px] font-medium whitespace-nowrap transition-colors cursor-pointer ${
              activeTab === 'library'
                ? 'text-[#F5A623] bg-[#F5A623]/10'
                : 'text-[#9096A2] hover:text-[#ECEEF2] hover:bg-white/[0.04]'
            }`}
          >
            <Images className="w-3.5 h-3.5 shrink-0" />
            <span>项目图库</span>
            <span className="text-[10px] tabular-nums opacity-75">({photos.length})</span>
          </button>
        </div>

        <button
          type="button"
          onClick={onToggleOpen}
          title="收起左侧栏"
          className="w-7 h-7 shrink-0 rounded-md text-[#7D8594] hover:text-white hover:bg-white/[0.07] flex items-center justify-center transition-colors cursor-pointer"
        >
          <PanelLeftClose className="w-3.5 h-3.5" />
        </button>
      </div>

      {/* Tab Content */}
      {activeTab === 'presets' ? (
        <div className="flex-1 min-h-0 flex flex-col overflow-hidden">
          {presetPanel}
        </div>
      ) : (
        <div className="flex-1 min-h-0 flex flex-col overflow-hidden" data-testid="library-panel">
          {/* Search & Filter */}
          <div className="p-2.5 border-b border-white/[0.06] flex flex-col gap-2 shrink-0">
            <div className="relative">
              <Search className="w-3.5 h-3.5 text-[#68707E] absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                type="text"
                value={libraryQuery}
                onChange={(e) => setLibraryQuery(e.target.value)}
                placeholder="搜索照片文件名…"
                className="w-full h-[28px] pl-8 pr-2.5 rounded-md bg-[#121417] border border-white/[0.08] focus:border-[#F5A623]/60 text-[11.5px] text-[#ECEEF2] placeholder:text-[#636A78] outline-none select-text"
              />
            </div>

            <div className="flex items-center gap-1">
              {(
                [
                  { id: 'all', label: '全部' },
                  { id: 'edited', label: '已修' },
                  { id: 'star3', label: '3星+' },
                  { id: 'star5', label: '5星' },
                ] as const
              ).map((f) => (
                <button
                  key={f.id}
                  type="button"
                  onClick={() => setLibraryFilter(f.id)}
                  className={`flex-1 py-1 rounded text-[10.5px] font-medium whitespace-nowrap transition-colors cursor-pointer ${
                    libraryFilter === f.id
                      ? 'bg-[#F5A623] text-[#111214]'
                      : 'bg-[#22252B] text-[#9BA1AE] hover:text-white'
                  }`}
                >
                  {f.label}
                </button>
              ))}
            </div>
          </div>

          {/* Photo list */}
          <div className="flex-1 min-h-0 overflow-y-auto p-2.5 flex flex-col gap-1.5">
            {filteredPhotos.length === 0 ? (
              <div className="py-10 text-center text-[11.5px] text-[#68707E]">
                没有符合条件的照片
              </div>
            ) : (
              filteredPhotos.map((photo) => {
                const active = photo.id === activePhotoId;
                const edited = isRecipeEdited(photo.recipe);
                return (
                  <div
                    key={photo.id}
                    role="button"
                    tabIndex={0}
                    onClick={() => onSelectPhoto(photo.id)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' || e.key === ' ') {
                        e.preventDefault();
                        onSelectPhoto(photo.id);
                      }
                    }}
                    className={`group flex items-center gap-2.5 p-1.5 rounded-lg border transition-colors cursor-pointer ${
                      active
                        ? 'bg-[#252932] border-[#F5A623]/60'
                        : 'bg-[#1D2026] border-white/[0.06] hover:border-white/15 hover:bg-[#22262E]'
                    }`}
                  >
                    <div className="relative w-12 h-14 rounded overflow-hidden shrink-0 bg-[#111214]">
                      <img
                        src={photo.thumbnailUrl || photo.originalUrl}
                        alt={photo.name}
                        className="w-full h-full object-cover"
                      />
                      {edited && (
                        <span className="absolute top-1 right-1 w-2 h-2 rounded-full bg-[#F5A623] shadow" />
                      )}
                    </div>

                    <div className="flex-1 min-w-0 flex flex-col gap-1">
                      <div className="flex items-center gap-1 min-w-0">
                        <span
                          className={`text-[11.5px] font-medium truncate ${
                            active ? 'text-[#FFB84D]' : 'text-[#ECEEF2]'
                          }`}
                        >
                          {photo.name}
                        </span>
                        {photo.isVirtualCopy && (
                          <span className="shrink-0 px-1 rounded bg-sky-500/20 text-sky-300 text-[9px]">
                            副本
                          </span>
                        )}
                      </div>

                      <div className="flex items-center gap-1.5 text-[10px] text-[#7D8594] tabular-nums">
                        <span>
                          {photo.width}×{photo.height}
                        </span>
                        {photo.exif.camera && (
                          <span className="truncate">· {photo.exif.camera}</span>
                        )}
                      </div>

                      <div className="flex items-center justify-between">
                        <div
                          className="flex items-center gap-0.5"
                          onClick={(e) => e.stopPropagation()}
                        >
                          {[1, 2, 3, 4, 5].map((star) => (
                            <button
                              key={star}
                              type="button"
                              onClick={() =>
                                onSetRating(photo.id, photo.rating === star ? 0 : star)
                              }
                              className={`cursor-pointer ${
                                star <= photo.rating
                                  ? 'text-[#F5A623]'
                                  : 'text-[#4B515E] hover:text-[#FFB84D]'
                              }`}
                            >
                              <Star
                                className="w-2.5 h-2.5"
                                fill={star <= photo.rating ? 'currentColor' : 'none'}
                              />
                            </button>
                          ))}
                        </div>

                        <div
                          className="flex items-center gap-0.5 opacity-0 group-hover:opacity-100 transition-opacity"
                          onClick={(e) => e.stopPropagation()}
                        >
                          <button
                            type="button"
                            title="创建虚拟副本"
                            onClick={() => onCreateVirtualCopy(photo.id)}
                            className="p-1 rounded text-[#9BA1AE] hover:text-white hover:bg-white/10 cursor-pointer"
                          >
                            <CopyPlus className="w-3 h-3" />
                          </button>
                          <button
                            type="button"
                            title="移除照片"
                            onClick={() => onDeletePhoto(photo.id)}
                            className="p-1 rounded text-[#9BA1AE] hover:text-rose-400 hover:bg-rose-500/15 cursor-pointer"
                          >
                            <Trash2 className="w-3 h-3" />
                          </button>
                        </div>
                      </div>
                    </div>
                  </div>
                );
              })
            )}
          </div>

          {/* Library bottom import action */}
          <div className="p-2.5 border-t border-white/[0.07] bg-[#16181C] shrink-0">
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
              className="w-full h-[32px] rounded-md bg-[#22252B] hover:bg-[#2C3039] border border-white/[0.08] flex items-center justify-center gap-1.5 text-[11.5px] font-medium text-[#ECEEF2] transition-colors cursor-pointer"
            >
              <FolderUp className="w-3.5 h-3.5 text-[#F5A623]" />
              <span>导入照片 / RAW 到图库</span>
            </button>
          </div>
        </div>
      )}
    </aside>
  );
};

export default LeftSidebar;
