import React, { useEffect, useState } from 'react';
import {
  AlertTriangle,
  Camera,
  Clock,
  FolderOpen,
  FolderPlus,
  ImagePlus,
  Loader2,
  MoreHorizontal,
  Pencil,
  Settings,
  Shield,
  Trash2,
} from 'lucide-react';
import type { ProjectItem } from '../../api/accountClient';
import { platform } from '../../platform';
import { useAuthStore } from '../../store/useAuthStore';
import { useEditorStore } from '../../store/useEditorStore';
import { BottomSheet, BrandLogo } from '../../ui';

function formatDate(ts: number): string {
  const d = new Date(ts);
  const y = d.getFullYear();
  const m = String(d.getMonth() + 1).padStart(2, '0');
  const day = String(d.getDate()).padStart(2, '0');
  return `${y}-${m}-${day}`;
}

function formatIsoDate(iso: string | null): string {
  if (!iso) return '';
  const ts = Date.parse(iso);
  if (!Number.isFinite(ts)) return '';
  return formatDate(ts);
}

const AccountProjectsHome: React.FC = () => {
  const user = useAuthStore((s) => s.user);
  const projects = useEditorStore((s) => s.projects);
  const projectsLoaded = useEditorStore((s) => s.projectsLoaded);
  const projectsLoading = useEditorStore((s) => s.projectsLoading);
  const sheets = useEditorStore((s) => s.sheets);
  const photoActionTargetId = useEditorStore((s) => s.photoActionTargetId);

  const loadProjects = useEditorStore((s) => s.loadProjects);
  const createProject = useEditorStore((s) => s.createProject);
  const renameProject = useEditorStore((s) => s.renameProject);
  const deleteProject = useEditorStore((s) => s.deleteProject);
  const openProject = useEditorStore((s) => s.openProject);
  const openSettings = useEditorStore((s) => s.openSettings);
  const openSheet = useEditorStore((s) => s.openSheet);
  const closeSheet = useEditorStore((s) => s.closeSheet);

  const [newName, setNewName] = useState('');
  const [newDesc, setNewDesc] = useState('');
  const [creating, setCreating] = useState(false);

  const [editName, setEditName] = useState('');
  const [editDesc, setEditDesc] = useState('');
  const [savingEdit, setSavingEdit] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);

  useEffect(() => {
    if (!projectsLoaded && !projectsLoading) {
      void loadProjects();
    }
  }, [projectsLoaded, projectsLoading, loadProjects]);

  const targetProject: ProjectItem | null = photoActionTargetId
    ? projects.find((p) => p.id === photoActionTargetId) ?? null
    : null;

  const totalTasks = projects.reduce((sum, p) => sum + p.taskCount, 0);

  const handleOpenCreate = () => {
    platform.haptic('light');
    setNewName('');
    setNewDesc('');
    openSheet('createProject');
  };

  const handleCreateSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newName.trim() || creating) return;
    setCreating(true);
    const created = await createProject(newName, newDesc);
    setCreating(false);
    if (created) {
      closeSheet('createProject');
      await openProject(created.id);
    }
  };

  const handleOpenProjectActions = (proj: ProjectItem) => {
    platform.haptic('light');
    setEditName(proj.name);
    setEditDesc(proj.description || '');
    setConfirmDelete(false);
    openSheet('projectActions', proj.id);
  };

  const handleSaveEdit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!targetProject || !editName.trim() || savingEdit) return;
    setSavingEdit(true);
    const ok = await renameProject(targetProject.id, editName, editDesc);
    setSavingEdit(false);
    if (ok) closeSheet('projectActions');
  };

  return (
    <div
      data-testid="home-screen"
      className="h-[100dvh] w-full bg-[#0E0F12] text-[#F4F5F7] flex flex-col overflow-hidden"
    >
      <div className="flex-1 overflow-y-auto pt-[env(safe-area-inset-top)] pb-[max(28px,env(safe-area-inset-bottom))]">
        <div className="mx-auto w-full max-w-[760px] px-5">
          {/* Header */}
          <header className="h-[60px] flex items-center justify-between gap-3">
            <div className="flex items-center gap-2.5">
              <BrandLogo size={32} interactive />
              <span className="text-[16px] font-light tracking-[0.14em] text-[#F4F5F7]">
                曦微
              </span>
            </div>

            <button
              type="button"
              data-testid="home-settings-btn"
              onClick={() => {
                platform.haptic('light');
                openSettings();
              }}
              className="h-[38px] pl-3 pr-2.5 rounded-full bg-[#191B21] border border-white/[0.08] flex items-center gap-2 text-[13px] text-[#E4E7EE] active:bg-white/10"
            >
              {user?.role === 'admin' && <Shield className="w-3.5 h-3.5 text-[#FF8A65]" />}
              <span className="max-w-[130px] truncate">{user?.displayName || user?.username || '账号'}</span>
              <Settings className="w-4 h-4 text-[#9DA3B0]" strokeWidth={1.8} />
            </button>
          </header>

          {/* Initial password warning banner */}
          {user?.mustChangePassword && (
            <button
              type="button"
              onClick={() => openSettings()}
              className="w-full mb-4 rounded-2xl bg-[#FBBF24]/12 border border-[#FBBF24]/30 px-4 py-2.5 flex items-center gap-2.5 text-left text-[12px] text-[#FDE68A]"
            >
              <AlertTriangle className="w-4 h-4 shrink-0" />
              <span className="flex-1">当前仍为系统初始密码，点此前往设置页修改密码</span>
            </button>
          )}

          {/* Hero */}
          <section className="pt-2 pb-5">
            <h1 className="text-[24px] leading-[1.25] font-semibold tracking-tight text-white mb-1.5">
              让每张人像更好看
            </h1>
            <p className="text-[13px] text-[#8E94A3] mb-5">
              按项目归档与批量处理人像，导入后自动排队完成 GPU 人像分析
            </p>

            <button
              type="button"
              data-testid="home-create-project-btn"
              onClick={handleOpenCreate}
              className="w-full h-[54px] rounded-full bg-[#FF8A65] text-[#0E0F12] text-[16px] font-semibold flex items-center justify-center gap-2.5 shadow-[0_6px_20px_rgba(255,138,101,0.25)] active:scale-[0.99] transition-transform"
            >
              <FolderPlus className="w-5 h-5" strokeWidth={2} />
              <span>新建项目</span>
            </button>
          </section>

          {/* Projects list */}
          <section className="pt-1 pb-6">
            <div className="flex items-center justify-between mb-3.5">
              <h2 className="text-[16px] font-semibold text-white">我的项目</h2>
              <span className="text-[12px] text-[#7E8594] tabular-nums">
                {projects.length} 个项目 · {totalTasks} 张任务
              </span>
            </div>

            {projectsLoading && projects.length === 0 ? (
              <div className="py-14 flex flex-col items-center gap-3 text-[#7E8594]">
                <BrandLogo size={48} loading />
                <span className="text-[13px]">正在加载您的项目…</span>
              </div>
            ) : projects.length === 0 ? (
              <div
                data-testid="home-projects-empty"
                className="rounded-2xl bg-[#16181D] border border-white/[0.06] px-6 py-12 flex flex-col items-center text-center gap-2.5"
              >
                <div className="w-12 h-12 rounded-full bg-[#22252D] flex items-center justify-center text-[#FF8A65]">
                  <FolderOpen className="w-5 h-5" />
                </div>
                <p className="text-[14px] text-[#D2D6E0] font-medium">还没有创建项目</p>
                <p className="text-[12px] text-[#7E8594] max-w-[260px]">
                  点击上方「新建项目」，即可批量导入人像照片并自动排队修图，数据与您的账号绑定并云端持久化
                </p>
              </div>
            ) : (
              <div
                data-testid="home-projects-grid"
                className="grid grid-cols-1 sm:grid-cols-2 gap-3.5"
              >
                {projects.map((proj) => (
                  <div
                    key={proj.id}
                    className="group relative rounded-[20px] bg-[#16181D] border border-white/[0.07] overflow-hidden hover:border-white/[0.15] transition-colors"
                  >
                    <button
                      type="button"
                      data-testid={`project-card-${proj.id}`}
                      onClick={() => {
                        platform.haptic('light');
                        void openProject(proj.id);
                      }}
                      className="w-full text-left flex items-center gap-3.5 p-3.5 active:bg-white/[0.03]"
                    >
                      <div className="w-[72px] h-[72px] rounded-2xl overflow-hidden bg-[#1F222A] border border-white/[0.06] shrink-0 flex items-center justify-center text-[#686E7D]">
                        {proj.coverThumbUrl ? (
                          <img
                            src={proj.coverThumbUrl}
                            alt={proj.name}
                            loading="lazy"
                            className="w-full h-full object-cover"
                          />
                        ) : (
                          <FolderOpen className="w-6 h-6" />
                        )}
                      </div>

                      <div className="min-w-0 flex-1 pr-7">
                        <h3 className="text-[15px] font-semibold text-white truncate">{proj.name}</h3>
                        {proj.description && (
                          <p className="text-[12px] text-[#8E94A3] truncate mt-0.5">{proj.description}</p>
                        )}
                        <div className="mt-2 flex items-center gap-2 flex-wrap text-[11px] text-[#7E8594] tabular-nums">
                          <span>{proj.taskCount} 张照片</span>
                          {proj.pendingCount > 0 && (
                            <span className="px-1.5 py-0.5 rounded-full bg-[#FF8A65]/15 text-[#FF8A65] font-medium">
                              {proj.pendingCount} 分析中
                            </span>
                          )}
                          {proj.pendingCount === 0 && proj.completedCount > 0 && (
                            <span className="text-[#34D399]">{proj.completedCount} 已就绪</span>
                          )}
                          {proj.updatedAt && <span>· {formatIsoDate(proj.updatedAt)}</span>}
                        </div>
                      </div>
                    </button>

                    <button
                      type="button"
                      aria-label="项目操作"
                      data-testid={`project-menu-${proj.id}`}
                      onClick={(e) => {
                        e.stopPropagation();
                        handleOpenProjectActions(proj);
                      }}
                      className="absolute top-2.5 right-2.5 w-[34px] h-[34px] rounded-full text-[#9DA3B0] hover:text-white hover:bg-white/10 flex items-center justify-center"
                    >
                      <MoreHorizontal className="w-4 h-4" />
                    </button>
                  </div>
                ))}
              </div>
            )}
          </section>
        </div>
      </div>

      {/* Create Project Sheet */}
      <BottomSheet
        open={sheets.includes('createProject')}
        title="新建项目"
        onClose={() => closeSheet('createProject')}
        testId="create-project-sheet"
      >
        <form onSubmit={(e) => void handleCreateSubmit(e)} className="space-y-3.5 pb-2">
          <div>
            <label className="block text-[12px] text-[#A1A6B3] mb-1">项目名称</label>
            <input
              type="text"
              required
              autoFocus
              maxLength={120}
              data-testid="create-project-name"
              placeholder="例如：春季外景人像、证件照精修"
              value={newName}
              onChange={(e) => setNewName(e.target.value)}
              className="w-full h-[46px] px-3.5 rounded-xl bg-[#0E0F12] border border-white/[0.08] text-[15px] text-white placeholder-[#5B606E] focus:outline-none focus:border-[#FF8A65]/70"
            />
          </div>
          <div>
            <label className="block text-[12px] text-[#A1A6B3] mb-1">项目备注（可选）</label>
            <input
              type="text"
              maxLength={500}
              data-testid="create-project-desc"
              placeholder="记录拍摄主题、客户或调色风格"
              value={newDesc}
              onChange={(e) => setNewDesc(e.target.value)}
              className="w-full h-[46px] px-3.5 rounded-xl bg-[#0E0F12] border border-white/[0.08] text-[14px] text-white placeholder-[#5B606E] focus:outline-none focus:border-[#FF8A65]/70"
            />
          </div>
          <button
            type="submit"
            data-testid="create-project-submit"
            disabled={creating || !newName.trim()}
            className="w-full h-[50px] mt-1 rounded-full bg-[#FF8A65] text-[#0E0F12] text-[15px] font-semibold flex items-center justify-center gap-2 disabled:opacity-50"
          >
            {creating && <Loader2 className="w-4 h-4 animate-spin" />}
            <span>{creating ? '创建中…' : '创建并进入项目'}</span>
          </button>
        </form>
      </BottomSheet>

      {/* Project Actions Sheet */}
      <BottomSheet
        open={sheets.includes('projectActions') && Boolean(targetProject)}
        title="管理项目"
        onClose={() => closeSheet('projectActions')}
        testId="project-actions-sheet"
      >
        {targetProject && (
          <div className="space-y-4 pb-2">
            <form onSubmit={(e) => void handleSaveEdit(e)} className="space-y-3">
              <div>
                <label className="block text-[12px] text-[#A1A6B3] mb-1">项目名称</label>
                <input
                  type="text"
                  maxLength={120}
                  value={editName}
                  onChange={(e) => setEditName(e.target.value)}
                  className="w-full h-[44px] px-3.5 rounded-xl bg-[#0E0F12] border border-white/[0.08] text-[14px] text-white focus:outline-none focus:border-[#FF8A65]/70"
                />
              </div>
              <div>
                <label className="block text-[12px] text-[#A1A6B3] mb-1">项目备注（可选）</label>
                <input
                  type="text"
                  maxLength={500}
                  value={editDesc}
                  onChange={(e) => setEditDesc(e.target.value)}
                  className="w-full h-[44px] px-3.5 rounded-xl bg-[#0E0F12] border border-white/[0.08] text-[14px] text-white focus:outline-none focus:border-[#FF8A65]/70"
                />
              </div>
              <button
                type="submit"
                disabled={savingEdit || !editName.trim()}
                className="w-full min-h-[46px] rounded-full bg-[#FF8A65] text-[#0E0F12] text-[14px] font-semibold flex items-center justify-center gap-2 disabled:opacity-50"
              >
                <Pencil className="w-4 h-4" />
                <span>{savingEdit ? '保存中…' : '保存修改'}</span>
              </button>
            </form>

            <div className="pt-2 border-t border-white/[0.08]">
              {!confirmDelete ? (
                <button
                  type="button"
                  data-testid="project-action-delete"
                  onClick={() => setConfirmDelete(true)}
                  className="w-full min-h-[46px] rounded-full bg-[#262930] text-[#F87171] text-[14px] font-medium flex items-center justify-center gap-2"
                >
                  <Trash2 className="w-4 h-4" />
                  <span>删除此项目</span>
                </button>
              ) : (
                <div className="rounded-2xl bg-[#F87171]/10 border border-[#F87171]/30 p-3.5 space-y-2.5">
                  <p className="text-[12px] text-[#FCA5A5]">
                    确定永久删除「{targetProject.name}」吗？其下全部 {targetProject.taskCount}{' '}
                    张照片及编辑记录将一并清除。
                  </p>
                  <div className="grid grid-cols-2 gap-2">
                    <button
                      type="button"
                      onClick={() => setConfirmDelete(false)}
                      className="h-[40px] rounded-full bg-[#262930] text-[#ECEEF2] text-[13px]"
                    >
                      取消
                    </button>
                    <button
                      type="button"
                      data-testid="project-action-delete-confirm"
                      onClick={() => {
                        closeSheet('projectActions');
                        void deleteProject(targetProject.id);
                      }}
                      className="h-[40px] rounded-full bg-[#EF4444] text-white text-[13px] font-semibold"
                    >
                      确认删除
                    </button>
                  </div>
                </div>
              )}
            </div>
          </div>
        )}
      </BottomSheet>
    </div>
  );
};

const LocalLibraryHome: React.FC = () => {
  const library = useEditorStore((s) => s.library);
  const libraryLoaded = useEditorStore((s) => s.libraryLoaded);
  const importing = useEditorStore((s) => s.importing);
  const loadLibrary = useEditorStore((s) => s.loadLibrary);
  const importPhotos = useEditorStore((s) => s.importPhotos);
  const openPhoto = useEditorStore((s) => s.openPhoto);
  const deletePhoto = useEditorStore((s) => s.deletePhoto);
  const openSheet = useEditorStore((s) => s.openSheet);
  const closeSheet = useEditorStore((s) => s.closeSheet);
  const sheets = useEditorStore((s) => s.sheets);
  const photoActionTargetId = useEditorStore((s) => s.photoActionTargetId);
  const addToast = useEditorStore((s) => s.addToast);

  useEffect(() => {
    if (!libraryLoaded) {
      void loadLibrary();
    }
  }, [libraryLoaded, loadLibrary]);

  useEffect(() => {
    return platform.onDirectPickedImages?.((picked) => {
      if (picked.length > 0) {
        void importPhotos(picked);
      }
    });
  }, [importPhotos]);

  const handleImportGallery = async () => {
    platform.haptic('light');
    const picked = await platform.pickImages({ multiple: true, source: 'gallery' });
    if (picked.length > 0) {
      await importPhotos(picked);
    }
  };

  const handleOpenCamera = async () => {
    platform.haptic('light');
    const picked = await platform.pickImages({ multiple: false, source: 'camera' });
    if (picked.length > 0) {
      await importPhotos(picked);
    }
  };

  const handleOpenRecent = () => {
    platform.haptic('light');
    if (library.length > 0) {
      void openPhoto(library[0].record.id);
    } else {
      addToast('info', '还没有最近编辑的照片，先导入一张吧');
    }
  };

  const targetPhoto = photoActionTargetId
    ? library.find((item) => item.record.id === photoActionTargetId)
    : null;

  return (
    <div
      data-testid="home-screen"
      className="h-[100dvh] w-full bg-[#0E0F12] text-[#F4F5F7] flex flex-col overflow-hidden"
    >
      <div className="flex-1 overflow-y-auto pt-[env(safe-area-inset-top)] pb-[max(24px,env(safe-area-inset-bottom))]">
        <div className="mx-auto w-full max-w-[720px] px-5">
          <header className="h-[56px] flex items-center gap-2.5">
            <BrandLogo size={32} interactive />
            <span className="text-[16px] font-light tracking-[0.14em] text-[#F4F5F7]">
              曦微
            </span>
          </header>

          <section className="pt-3 pb-5">
            <h1 className="text-[24px] leading-[1.25] font-semibold tracking-tight text-white mb-5">
              让每张人像更好看
            </h1>

            <button
              type="button"
              disabled={importing}
              data-testid="home-import-btn"
              onClick={() => void handleImportGallery()}
              className="w-full h-[54px] rounded-full bg-[#FF8A65] text-[#0E0F12] text-[16px] font-semibold flex items-center justify-center gap-2.5 shadow-[0_6px_20px_rgba(255,138,101,0.25)] active:scale-[0.99] transition-transform disabled:opacity-60"
            >
              {importing ? (
                <Loader2 className="w-5 h-5 animate-spin" />
              ) : (
                <ImagePlus className="w-5 h-5" strokeWidth={2} />
              )}
              <span>{importing ? '正在导入…' : '导入照片'}</span>
            </button>

            <div className="mt-3 grid grid-cols-2 gap-3">
              <button
                type="button"
                disabled={importing}
                data-testid="home-camera-btn"
                onClick={() => void handleOpenCamera()}
                className="h-[44px] rounded-full bg-[#1C1E24] border border-white/[0.06] text-[#ECEEF2] text-[14px] font-medium flex items-center justify-center gap-2 active:bg-white/10"
              >
                <Camera className="w-4 h-4 text-[#A1A6B3]" strokeWidth={1.8} />
                <span>相机</span>
              </button>
              <button
                type="button"
                data-testid="home-recent-btn"
                onClick={handleOpenRecent}
                className="h-[44px] rounded-full bg-[#24272F] border border-white/[0.08] text-[#ECEEF2] text-[14px] font-medium flex items-center justify-center gap-2 active:bg-white/10"
              >
                <Clock className="w-4 h-4 text-[#A1A6B3]" strokeWidth={1.8} />
                <span>最近</span>
              </button>
            </div>
          </section>

          <section className="pt-2 pb-6">
            <div className="flex items-center justify-between mb-3.5">
              <h2 className="text-[16px] font-semibold text-white">最近编辑</h2>
              {library.length > 0 && (
                <span className="text-[12px] text-[#7E8594] tabular-nums">
                  {library.length} 张
                </span>
              )}
            </div>

            {library.length === 0 ? (
              <div
                data-testid="home-empty-state"
                className="rounded-2xl bg-[#16181D] border border-white/[0.06] px-6 py-10 flex flex-col items-center text-center gap-2.5"
              >
                <div className="w-12 h-12 rounded-full bg-[#22252D] flex items-center justify-center text-[#FF8A65]">
                  <ImagePlus className="w-5 h-5" />
                </div>
                <p className="text-[14px] text-[#D2D6E0] font-medium">暂无最近编辑</p>
                <p className="text-[12px] text-[#7E8594] max-w-[240px]">
                  导入一张人像照片开始调色与美颜，进度会自动保存在本地
                </p>
              </div>
            ) : (
              <div
                data-testid="home-recent-grid"
                className="grid grid-cols-2 sm:grid-cols-3 gap-3.5"
              >
                {library.map(({ record, thumbUrl }) => (
                  <div key={record.id} className="flex flex-col gap-1.5">
                    <div className="relative aspect-square rounded-[18px] overflow-hidden bg-[#1A1C20] border border-white/[0.06]">
                      <button
                        type="button"
                        data-testid={`recent-card-${record.id}`}
                        onClick={() => {
                          platform.haptic('light');
                          void openPhoto(record.id);
                        }}
                        className="w-full h-full block active:opacity-85"
                      >
                        {thumbUrl ? (
                          <img
                            src={thumbUrl}
                            alt={record.name}
                            loading="lazy"
                            className="w-full h-full object-cover"
                          />
                        ) : (
                          <div className="w-full h-full bg-[#1F2229]" />
                        )}
                      </button>

                      <button
                        type="button"
                        aria-label="更多操作"
                        data-testid={`recent-menu-${record.id}`}
                        onClick={(e) => {
                          e.stopPropagation();
                          platform.haptic('light');
                          openSheet('photoActions', record.id);
                        }}
                        className="absolute top-1.5 right-1.5 w-[36px] h-[36px] rounded-full bg-black/50 backdrop-blur-sm text-white/90 flex items-center justify-center active:bg-black/75"
                      >
                        <MoreHorizontal className="w-4 h-4" />
                      </button>
                    </div>
                    <span className="text-[12px] text-[#7E8594] tabular-nums px-0.5 truncate">
                      {formatDate(record.updatedAt)}
                    </span>
                  </div>
                ))}
              </div>
            )}
          </section>
        </div>
      </div>

      <BottomSheet
        open={sheets.includes('photoActions') && Boolean(targetPhoto)}
        title={targetPhoto?.record.name ?? '照片操作'}
        onClose={() => closeSheet('photoActions')}
        testId="photo-actions-sheet"
      >
        {targetPhoto && (
          <div className="space-y-3 pb-2">
            <div className="text-[12px] text-[#8E94A3] tabular-nums">
              {targetPhoto.record.width} × {targetPhoto.record.height} · 更新于{' '}
              {formatDate(targetPhoto.record.updatedAt)}
            </div>
            <button
              type="button"
              data-testid="photo-action-open"
              onClick={() => {
                closeSheet('photoActions');
                void openPhoto(targetPhoto.record.id);
              }}
              className="w-full min-h-[48px] rounded-full bg-[#FF8A65] text-[#0E0F12] text-[14px] font-semibold active:opacity-90"
            >
              继续编辑
            </button>
            <button
              type="button"
              data-testid="photo-action-delete"
              onClick={() => {
                closeSheet('photoActions');
                void deletePhoto(targetPhoto.record.id);
              }}
              className="w-full min-h-[48px] rounded-full bg-[#262930] text-[#F87171] text-[14px] font-medium flex items-center justify-center gap-2 active:bg-white/10"
            >
              <Trash2 className="w-4 h-4" />
              <span>从最近编辑中删除</span>
            </button>
          </div>
        )}
      </BottomSheet>
    </div>
  );
};

export const HomeScreen: React.FC = () => {
  const authMode = useAuthStore((s) => s.authMode);
  return authMode === 'account' ? <AccountProjectsHome /> : <LocalLibraryHome />;
};
