import React, { useEffect, useMemo, useState } from 'react';
import {
  AlertCircle,
  Camera,
  CheckCircle2,
  ChevronLeft,
  Clock,
  ImagePlus,
  Loader2,
  MoreHorizontal,
  Pencil,
  RefreshCw,
  Settings,
  Sparkles,
  Trash2,
} from 'lucide-react';
import type { TaskSummary } from '../../api/accountClient';
import { platform } from '../../platform';
import { useEditorStore } from '../../store/useEditorStore';
import { BottomSheet } from '../../ui';

function formatShortTime(iso: string | null): string {
  if (!iso) return '';
  const ts = Date.parse(iso);
  if (!Number.isFinite(ts)) return '';
  const d = new Date(ts);
  const m = String(d.getMonth() + 1).padStart(2, '0');
  const day = String(d.getDate()).padStart(2, '0');
  const hh = String(d.getHours()).padStart(2, '0');
  const mm = String(d.getMinutes()).padStart(2, '0');
  return `${m}-${day} ${hh}:${mm}`;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export const ProjectScreen: React.FC = () => {
  const activeProjectId = useEditorStore((s) => s.activeProjectId);
  const projects = useEditorStore((s) => s.projects);
  const projectTasks = useEditorStore((s) => s.projectTasks);
  const tasksLoading = useEditorStore((s) => s.tasksLoading);
  const importing = useEditorStore((s) => s.importing);
  const serverFeatures = useEditorStore((s) => s.serverFeatures);
  const sheets = useEditorStore((s) => s.sheets);
  const photoActionTargetId = useEditorStore((s) => s.photoActionTargetId);

  const goProjectsHome = useEditorStore((s) => s.goProjectsHome);
  const openSettings = useEditorStore((s) => s.openSettings);
  const refreshProjectTasks = useEditorStore((s) => s.refreshProjectTasks);
  const importProjectPhotos = useEditorStore((s) => s.importProjectPhotos);
  const openTask = useEditorStore((s) => s.openTask);
  const deleteTask = useEditorStore((s) => s.deleteTask);
  const requeueTask = useEditorStore((s) => s.requeueTask);
  const renameProject = useEditorStore((s) => s.renameProject);
  const deleteProject = useEditorStore((s) => s.deleteProject);
  const openSheet = useEditorStore((s) => s.openSheet);
  const closeSheet = useEditorStore((s) => s.closeSheet);

  const project = useMemo(
    () => projects.find((p) => p.id === activeProjectId) ?? null,
    [projects, activeProjectId]
  );

  const [importDeepRetouch, setImportDeepRetouch] = useState(false);
  const [openingTaskId, setOpeningTaskId] = useState<string | null>(null);
  const [editName, setEditName] = useState('');
  const [editDesc, setEditDesc] = useState('');
  const [confirmDeleteProject, setConfirmDeleteProject] = useState(false);
  const [savingProject, setSavingProject] = useState(false);

  const pendingTasks = useMemo(
    () => projectTasks.filter((t) => t.status === 'queued' || t.status === 'running'),
    [projectTasks]
  );
  const completedCount = useMemo(
    () => projectTasks.filter((t) => t.status === 'completed').length,
    [projectTasks]
  );

  // Auto-poll every 2s while any task in this project is queued or running
  useEffect(() => {
    if (!activeProjectId || pendingTasks.length === 0) return;
    const timer = setInterval(() => {
      void refreshProjectTasks(activeProjectId);
    }, 2000);
    return () => clearInterval(timer);
  }, [activeProjectId, pendingTasks.length, refreshProjectTasks]);

  // Direct image pick integration (e.g. Capacitor native intent)
  useEffect(() => {
    if (!activeProjectId) return undefined;
    return platform.onDirectPickedImages?.((picked) => {
      if (picked.length > 0) {
        void importProjectPhotos(activeProjectId, picked, { deepRetouch: importDeepRetouch });
      }
    });
  }, [activeProjectId, importDeepRetouch, importProjectPhotos]);

  const handleImportGallery = async () => {
    if (!activeProjectId) return;
    platform.haptic('light');
    const picked = await platform.pickImages({ multiple: true, source: 'gallery' });
    if (picked.length > 0) {
      await importProjectPhotos(activeProjectId, picked, { deepRetouch: importDeepRetouch });
    }
  };

  const handleOpenCamera = async () => {
    if (!activeProjectId) return;
    platform.haptic('light');
    const picked = await platform.pickImages({ multiple: false, source: 'camera' });
    if (picked.length > 0) {
      await importProjectPhotos(activeProjectId, picked, { deepRetouch: importDeepRetouch });
    }
  };

  const handleOpenTask = async (taskId: string) => {
    if (openingTaskId) return;
    platform.haptic('light');
    setOpeningTaskId(taskId);
    try {
      await openTask(taskId);
    } finally {
      setOpeningTaskId(null);
    }
  };

  const handleOpenProjectSheet = () => {
    if (!project) return;
    setEditName(project.name);
    setEditDesc(project.description || '');
    setConfirmDeleteProject(false);
    openSheet('projectActions', project.id);
  };

  const handleSaveProject = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!project || savingProject) return;
    setSavingProject(true);
    const ok = await renameProject(project.id, editName, editDesc);
    setSavingProject(false);
    if (ok) closeSheet('projectActions');
  };

  const targetTask: TaskSummary | null = photoActionTargetId
    ? projectTasks.find((t) => t.id === photoActionTargetId) ?? null
    : null;

  return (
    <div
      data-testid="project-screen"
      className="h-[100dvh] w-full bg-[#0E0F12] text-[#F4F5F7] flex flex-col overflow-hidden"
    >
      {/* Top Bar */}
      <header className="w-full shrink-0 pt-[env(safe-area-inset-top)] bg-[#0E0F12] border-b border-white/[0.05]">
        <div className="mx-auto w-full max-w-[780px] h-[56px] px-3 flex items-center justify-between gap-2">
          <button
            type="button"
            aria-label="返回项目列表"
            data-testid="project-back-btn"
            onClick={() => {
              platform.haptic('light');
              goProjectsHome();
            }}
            className="w-[42px] h-[42px] shrink-0 flex items-center justify-center rounded-full text-white active:bg-white/10"
          >
            <ChevronLeft className="w-6 h-6" strokeWidth={1.8} />
          </button>

          <div className="min-w-0 flex-1">
            <h1 className="text-[16px] font-semibold text-white truncate">
              {project?.name ?? '项目详情'}
            </h1>
            {project?.description && (
              <p className="text-[11px] text-[#7E8594] truncate">{project.description}</p>
            )}
          </div>

          <div className="flex items-center gap-1 shrink-0">
            <button
              type="button"
              aria-label="项目操作"
              data-testid="project-more-btn"
              onClick={handleOpenProjectSheet}
              className="w-[40px] h-[40px] flex items-center justify-center rounded-full text-[#C4C8D4] active:bg-white/10"
            >
              <MoreHorizontal className="w-5 h-5" />
            </button>
            <button
              type="button"
              aria-label="设置"
              data-testid="project-settings-btn"
              onClick={() => {
                platform.haptic('light');
                openSettings();
              }}
              className="w-[40px] h-[40px] flex items-center justify-center rounded-full text-[#C4C8D4] active:bg-white/10"
            >
              <Settings className="w-[19px] h-[19px]" strokeWidth={1.8} />
            </button>
          </div>
        </div>
      </header>

      {/* Scrollable Body */}
      <div className="flex-1 overflow-y-auto pb-[max(24px,env(safe-area-inset-bottom))]">
        <div className="mx-auto w-full max-w-[780px] px-4 pt-4">
          {/* Import actions */}
          <section className="space-y-3 mb-5">
            <div className="flex flex-col sm:flex-row gap-2.5">
              <button
                type="button"
                disabled={importing || !activeProjectId}
                data-testid="project-import-btn"
                onClick={() => void handleImportGallery()}
                className="flex-1 h-[50px] rounded-full bg-[#FF8A65] text-[#0E0F12] text-[15px] font-semibold flex items-center justify-center gap-2 shadow-[0_6px_18px_rgba(255,138,101,0.24)] active:scale-[0.99] transition-transform disabled:opacity-60"
              >
                {importing ? (
                  <Loader2 className="w-5 h-5 animate-spin" />
                ) : (
                  <ImagePlus className="w-5 h-5" strokeWidth={2} />
                )}
                <span>{importing ? '正在上传并加入队列…' : '导入照片（支持批量多选）'}</span>
              </button>

              <button
                type="button"
                disabled={importing || !activeProjectId}
                data-testid="project-camera-btn"
                onClick={() => void handleOpenCamera()}
                className="h-[50px] sm:w-[120px] rounded-full bg-[#1C1E24] border border-white/[0.08] text-[#ECEEF2] text-[14px] font-medium flex items-center justify-center gap-2 active:bg-white/10 disabled:opacity-60"
              >
                <Camera className="w-4 h-4 text-[#A1A6B3]" strokeWidth={1.8} />
                <span>拍照</span>
              </button>
            </div>

            {serverFeatures.deepRetouch && (
              <div className="flex items-center justify-between px-3.5 py-2.5 rounded-2xl bg-[#16181D] border border-white/[0.06]">
                <div className="flex items-center gap-2 text-[13px] text-[#D2D6E0]">
                  <Sparkles className="w-4 h-4 text-[#FF8A65]" />
                  <span>导入时默认开启深度祛瑕（RetouchFormer）</span>
                </div>
                <button
                  type="button"
                  role="switch"
                  aria-checked={importDeepRetouch}
                  data-testid="project-deep-toggle"
                  onClick={() => setImportDeepRetouch((v) => !v)}
                  className={`relative w-11 h-6 rounded-full transition-colors ${
                    importDeepRetouch ? 'bg-[#FF8A65]' : 'bg-[#2A2D36]'
                  }`}
                >
                  <span
                    className={`absolute top-0.5 left-0.5 w-5 h-5 rounded-full bg-white shadow transition-transform ${
                      importDeepRetouch ? 'translate-x-5' : 'translate-x-0'
                    }`}
                  />
                </button>
              </div>
            )}
          </section>

          {/* Auto-analysis Queue Banner */}
          {pendingTasks.length > 0 && (
            <div
              data-testid="project-queue-banner"
              className="mb-4 rounded-2xl bg-[#1A1D24] border border-[#FF8A65]/25 px-4 py-3 flex items-center justify-between gap-3"
            >
              <div className="flex items-center gap-2.5 min-w-0">
                <Loader2 className="w-4 h-4 text-[#FF8A65] animate-spin shrink-0" />
                <div className="min-w-0">
                  <p className="text-[13px] font-medium text-white truncate">
                    正在自动排队分析 {pendingTasks.length} 张照片…
                  </p>
                  <p className="text-[11px] text-[#8E94A3]">
                    已完成 {completedCount} / {projectTasks.length} 张 · 点击任意照片可随时进入修图
                  </p>
                </div>
              </div>
              <button
                type="button"
                aria-label="刷新队列状态"
                onClick={() => activeProjectId && void refreshProjectTasks(activeProjectId)}
                className="w-8 h-8 rounded-full bg-white/[0.06] flex items-center justify-center text-[#C4C8D4] active:bg-white/15 shrink-0"
              >
                <RefreshCw className="w-3.5 h-3.5" />
              </button>
            </div>
          )}

          {/* Task list header */}
          <div className="flex items-center justify-between mb-3">
            <h2 className="text-[15px] font-semibold text-white">图片处理任务</h2>
            <span className="text-[12px] text-[#7E8594] tabular-nums">
              共 {projectTasks.length} 张
              {completedCount > 0 ? ` · ${completedCount} 已就绪` : ''}
            </span>
          </div>

          {/* Task grid */}
          {tasksLoading && projectTasks.length === 0 ? (
            <div className="py-16 flex flex-col items-center gap-2.5 text-[#7E8594]">
              <Loader2 className="w-6 h-6 animate-spin text-[#FF8A65]" />
              <span className="text-[13px]">正在加载项目任务…</span>
            </div>
          ) : projectTasks.length === 0 ? (
            <div
              data-testid="project-empty-state"
              className="rounded-2xl bg-[#16181D] border border-white/[0.06] px-6 py-12 flex flex-col items-center text-center gap-2.5"
            >
              <div className="w-12 h-12 rounded-full bg-[#22252D] flex items-center justify-center text-[#FF8A65]">
                <ImagePlus className="w-5 h-5" />
              </div>
              <p className="text-[14px] text-[#D2D6E0] font-medium">项目内还没有照片任务</p>
              <p className="text-[12px] text-[#7E8594] max-w-[260px]">
                支持一次选择多张人像导入，上传后将自动排队完成 GPU 人像分析
              </p>
            </div>
          ) : (
            <div
              data-testid="project-task-grid"
              className="grid grid-cols-2 sm:grid-cols-3 gap-3.5"
            >
              {projectTasks.map((task) => {
                const isOpening = openingTaskId === task.id;
                return (
                  <div key={task.id} className="flex flex-col gap-1.5">
                    <div className="relative aspect-square rounded-[18px] overflow-hidden bg-[#1A1C20] border border-white/[0.07]">
                      <button
                        type="button"
                        data-testid={`task-card-${task.id}`}
                        disabled={isOpening}
                        onClick={() => void handleOpenTask(task.id)}
                        className="w-full h-full block active:opacity-85"
                      >
                        <img
                          src={task.thumbUrl}
                          alt={task.name}
                          loading="lazy"
                          className="w-full h-full object-cover"
                        />
                        {isOpening && (
                          <div className="absolute inset-0 bg-black/55 flex items-center justify-center">
                            <Loader2 className="w-6 h-6 animate-spin text-[#FF8A65]" />
                          </div>
                        )}
                      </button>

                      {/* Status badge */}
                      <div className="absolute top-2 left-2 pointer-events-none">
                        {task.status === 'queued' && (
                          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-black/70 backdrop-blur-sm text-[11px] font-medium text-[#FBBF24]">
                            <Clock className="w-3 h-3" />
                            排队中
                          </span>
                        )}
                        {task.status === 'running' && (
                          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-black/75 backdrop-blur-sm text-[11px] font-medium text-[#FF8A65]">
                            <Loader2 className="w-3 h-3 animate-spin" />
                            {task.progress > 0 ? `${task.progress}%` : '分析中'}
                          </span>
                        )}
                        {task.status === 'completed' && (
                          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-black/65 backdrop-blur-sm text-[11px] font-medium text-[#34D399]">
                            <CheckCircle2 className="w-3 h-3" />
                            {task.deepRetouchApplied ? '深度就绪' : '已就绪'}
                          </span>
                        )}
                        {task.status === 'failed' && (
                          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#7F1D1D]/85 backdrop-blur-sm text-[11px] font-medium text-[#FECACA]">
                            <AlertCircle className="w-3 h-3" />
                            失败
                          </span>
                        )}
                      </div>

                      {/* More actions */}
                      <button
                        type="button"
                        aria-label="任务操作"
                        data-testid={`task-menu-${task.id}`}
                        onClick={(e) => {
                          e.stopPropagation();
                          platform.haptic('light');
                          openSheet('taskActions', task.id);
                        }}
                        className="absolute top-1.5 right-1.5 w-[34px] h-[34px] rounded-full bg-black/55 backdrop-blur-sm text-white/90 flex items-center justify-center active:bg-black/80"
                      >
                        <MoreHorizontal className="w-4 h-4" />
                      </button>

                      {/* Running progress bar */}
                      {(task.status === 'running' || task.status === 'queued') && (
                        <div className="absolute bottom-0 left-0 right-0 h-1 bg-black/50">
                          <div
                            className="h-full bg-[#FF8A65] transition-all duration-300"
                            style={{ width: `${Math.max(8, task.progress || 8)}%` }}
                          />
                        </div>
                      )}
                    </div>

                    <div className="px-0.5">
                      <p className="text-[13px] text-[#E4E7EE] font-medium truncate">{task.name}</p>
                      <p className="text-[11px] text-[#7E8594] truncate tabular-nums">
                        {task.status === 'running'
                          ? task.stageLabel || '正在分析…'
                          : task.status === 'failed'
                            ? task.errorMessage || '分析失败，可点击重试'
                            : `${task.width}×${task.height} · ${formatShortTime(task.updatedAt)}`}
                      </p>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>

      {/* Task actions sheet */}
      <BottomSheet
        open={sheets.includes('taskActions') && Boolean(targetTask)}
        title={targetTask?.name ?? '任务操作'}
        onClose={() => closeSheet('taskActions')}
        testId="task-actions-sheet"
      >
        {targetTask && (
          <div className="space-y-3 pb-2">
            <div className="text-[12px] text-[#8E94A3] tabular-nums">
              {targetTask.width} × {targetTask.height} · {formatBytes(targetTask.fileBytes)} ·{' '}
              {formatShortTime(targetTask.updatedAt)}
            </div>
            {targetTask.errorMessage && (
              <div className="rounded-xl bg-[#F87171]/12 border border-[#F87171]/30 px-3 py-2 text-[12px] text-[#FCA5A5]">
                {targetTask.errorMessage}
              </div>
            )}
            <button
              type="button"
              data-testid="task-action-open"
              onClick={() => {
                closeSheet('taskActions');
                void handleOpenTask(targetTask.id);
              }}
              className="w-full min-h-[48px] rounded-full bg-[#FF8A65] text-[#0E0F12] text-[14px] font-semibold active:opacity-90"
            >
              进入修图
            </button>
            <button
              type="button"
              data-testid="task-action-requeue"
              onClick={() => {
                closeSheet('taskActions');
                void requeueTask(targetTask.id, { deepRetouch: targetTask.deepRetouchRequested });
              }}
              className="w-full min-h-[46px] rounded-full bg-[#24272F] text-[#ECEEF2] text-[14px] font-medium flex items-center justify-center gap-2 active:bg-white/10"
            >
              <RefreshCw className="w-4 h-4" />
              <span>重新排队分析</span>
            </button>
            {serverFeatures.deepRetouch && !targetTask.deepRetouchApplied && (
              <button
                type="button"
                data-testid="task-action-deep"
                onClick={() => {
                  closeSheet('taskActions');
                  void requeueTask(targetTask.id, { deepRetouch: true });
                }}
                className="w-full min-h-[46px] rounded-full bg-[#24272F] text-[#FF8A65] text-[14px] font-medium flex items-center justify-center gap-2 active:bg-white/10"
              >
                <Sparkles className="w-4 h-4" />
                <span>使用深度祛瑕重新分析</span>
              </button>
            )}
            <button
              type="button"
              data-testid="task-action-delete"
              onClick={() => {
                closeSheet('taskActions');
                void deleteTask(targetTask.id);
              }}
              className="w-full min-h-[46px] rounded-full bg-[#262930] text-[#F87171] text-[14px] font-medium flex items-center justify-center gap-2 active:bg-white/10"
            >
              <Trash2 className="w-4 h-4" />
              <span>删除此图片任务</span>
            </button>
          </div>
        )}
      </BottomSheet>

      {/* Project actions sheet (Rename / Delete) */}
      <BottomSheet
        open={sheets.includes('projectActions') && Boolean(project)}
        title="管理项目"
        onClose={() => closeSheet('projectActions')}
        testId="project-edit-sheet"
      >
        {project && (
          <div className="space-y-4 pb-2">
            <form onSubmit={(e) => void handleSaveProject(e)} className="space-y-3">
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
                  placeholder="例如：春季外景人像精修"
                  className="w-full h-[44px] px-3.5 rounded-xl bg-[#0E0F12] border border-white/[0.08] text-[14px] text-white placeholder-[#5B606E] focus:outline-none focus:border-[#FF8A65]/70"
                />
              </div>
              <button
                type="submit"
                disabled={savingProject || !editName.trim()}
                className="w-full min-h-[46px] rounded-full bg-[#FF8A65] text-[#0E0F12] text-[14px] font-semibold flex items-center justify-center gap-2 disabled:opacity-50"
              >
                <Pencil className="w-4 h-4" />
                <span>{savingProject ? '保存中…' : '保存项目信息'}</span>
              </button>
            </form>

            <div className="pt-2 border-t border-white/[0.08]">
              {!confirmDeleteProject ? (
                <button
                  type="button"
                  onClick={() => setConfirmDeleteProject(true)}
                  className="w-full min-h-[46px] rounded-full bg-[#262930] text-[#F87171] text-[14px] font-medium flex items-center justify-center gap-2"
                >
                  <Trash2 className="w-4 h-4" />
                  <span>删除整个项目</span>
                </button>
              ) : (
                <div className="rounded-2xl bg-[#F87171]/10 border border-[#F87171]/30 p-3.5 space-y-2.5">
                  <p className="text-[12px] text-[#FCA5A5]">
                    确定删除「{project.name}」吗？项目内全部 {projectTasks.length}{' '}
                    张照片及编辑记录将被永久清除且无法恢复。
                  </p>
                  <div className="grid grid-cols-2 gap-2">
                    <button
                      type="button"
                      onClick={() => setConfirmDeleteProject(false)}
                      className="h-[40px] rounded-full bg-[#262930] text-[#ECEEF2] text-[13px]"
                    >
                      取消
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        closeSheet('projectActions');
                        void deleteProject(project.id);
                      }}
                      className="h-[40px] rounded-full bg-[#EF4444] text-white text-[13px] font-semibold"
                    >
                      确认永久删除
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
