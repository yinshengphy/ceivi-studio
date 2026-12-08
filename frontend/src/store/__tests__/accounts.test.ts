import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  accountClient,
  type AccountUser,
  type ProjectItem,
  type TaskDetail,
} from '../../api/accountClient';
import { aiClient } from '../../api/aiClient';
import { createDefaultRecipe } from '../../types/recipe';
import { useAuthStore } from '../useAuthStore';
import { resetStoreInternals, useEditorStore } from '../useEditorStore';

const ALICE_USER: AccountUser = {
  id: 'usr_alice',
  username: 'alice',
  displayName: 'Alice',
  role: 'user',
  isActive: true,
  mustChangePassword: false,
  storageQuotaBytes: 2 * 1024 * 1024 * 1024,
  usedBytes: 1024 * 1024,
  projectCount: 1,
  taskCount: 2,
  createdAt: '2026-12-08T00:00:00Z',
  updatedAt: '2026-12-08T00:00:00Z',
  lastLoginAt: '2026-12-08T01:00:00Z',
};

const SAMPLE_PROJECT: ProjectItem = {
  id: 'prj_1',
  userId: 'usr_alice',
  name: '春季外景',
  description: '户外人像',
  coverTaskId: 'tsk_1',
  coverThumbUrl: '/api/tasks/tsk_1/files/thumb',
  taskCount: 2,
  completedCount: 1,
  pendingCount: 1,
  failedCount: 0,
  createdAt: '2026-12-08T00:00:00Z',
  updatedAt: '2026-12-08T01:00:00Z',
};

const SAMPLE_TASK_DETAIL: TaskDetail = {
  id: 'tsk_1',
  projectId: 'prj_1',
  userId: 'usr_alice',
  name: 'portrait_01.jpg',
  status: 'completed',
  stage: 'done',
  stageLabel: '分析完成',
  progress: 100,
  width: 2400,
  height: 3600,
  proxyWidth: 1365,
  proxyHeight: 2048,
  mimeType: 'image/jpeg',
  fileBytes: 512000,
  thumbUrl: '/api/tasks/tsk_1/files/thumb',
  proxyUrl: '/api/tasks/tsk_1/files/proxy',
  originalUrl: '/api/tasks/tsk_1/files/original',
  deepRetouchRequested: false,
  deepRetouchStrength: 0.6,
  deepRetouchApplied: false,
  errorMessage: null,
  createdAt: '2026-12-08T00:00:00Z',
  updatedAt: '2026-12-08T01:00:00Z',
  recipe: {
    ...createDefaultRecipe(),
    color: {
      ...createDefaultRecipe().color,
      exposure: 0.35,
    },
  },
  aiAssets: {
    status: 'ready',
    faces: [],
    masks: { person: '/api/tasks/tsk_1/ai/mask_person.png' },
    neutralGrayDelta: '/api/tasks/tsk_1/ai/ng.png',
    blemishDelta: '/api/tasks/tsk_1/ai/blemish.jpg',
    wrinkleDelta: '/api/tasks/tsk_1/ai/wrinkle.jpg',
  },
};

describe('store/useAuthStore & server project/task workflow', () => {
  beforeEach(() => {
    resetStoreInternals();
    useEditorStore.getState().resetAccountWorkspace();
    useAuthStore.setState({
      authMode: 'checking',
      status: 'checking',
      user: null,
      submitting: false,
      error: null,
    });
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('bootstraps account mode, logs in, and resets editor workspace on logout', async () => {
    vi.spyOn(aiClient, 'checkHealth').mockResolvedValue({
      status: 'ok',
      version: '2.1.0',
      authMode: 'account',
      dbReady: true,
      device: 'cuda',
      cuda_ready: true,
      features: { deepRetouch: true },
    });
    vi.spyOn(accountClient, 'getMe').mockRejectedValueOnce(new Error('401'));
    vi.spyOn(accountClient, 'login').mockResolvedValue({
      user: ALICE_USER,
      token: 'tok_alice',
      expiresAt: '2026-12-22T00:00:00Z',
    });
    vi.spyOn(accountClient, 'logout').mockResolvedValue();

    await useAuthStore.getState().bootstrap();
    expect(useAuthStore.getState().authMode).toBe('account');
    expect(useAuthStore.getState().status).toBe('unauthenticated');

    const ok = await useAuthStore.getState().login('alice', 'StrongPass!123');
    expect(ok).toBe(true);
    expect(useAuthStore.getState().status).toBe('authenticated');
    expect(useAuthStore.getState().user?.username).toBe('alice');

    // Seed workspace state, then verify logout wipes it completely
    useEditorStore.setState({
      projects: [SAMPLE_PROJECT],
      activeProjectId: 'prj_1',
      route: 'project',
    });
    await useAuthStore.getState().logout();
    expect(useAuthStore.getState().status).toBe('unauthenticated');
    expect(useEditorStore.getState().projects).toEqual([]);
    expect(useEditorStore.getState().activeProjectId).toBeNull();
    expect(useEditorStore.getState().route).toBe('home');
  });

  it('creates project, batch-imports photos into queue, opens task, and returns to project on back', async () => {
    useAuthStore.setState({
      authMode: 'account',
      status: 'authenticated',
      user: ALICE_USER,
    });

    vi.spyOn(accountClient, 'createProject').mockResolvedValue(SAMPLE_PROJECT);
    vi.spyOn(accountClient, 'uploadProjectTasks').mockResolvedValue({
      tasks: [
        { ...SAMPLE_TASK_DETAIL, status: 'queued', progress: 0 },
        { ...SAMPLE_TASK_DETAIL, id: 'tsk_2', name: 'portrait_02.jpg', status: 'queued', progress: 0 },
      ],
      errors: [],
    });
    vi.spyOn(accountClient, 'listProjectTasks').mockResolvedValue([
      { ...SAMPLE_TASK_DETAIL, status: 'completed', progress: 100 },
      { ...SAMPLE_TASK_DETAIL, id: 'tsk_2', name: 'portrait_02.jpg', status: 'queued', progress: 0 },
    ]);
    vi.spyOn(accountClient, 'getTask').mockResolvedValue(SAMPLE_TASK_DETAIL);
    const updateTaskSpy = vi.spyOn(accountClient, 'updateTask').mockResolvedValue(SAMPLE_TASK_DETAIL);
    vi.spyOn(accountClient, 'getMe').mockResolvedValue(ALICE_USER);

    const origFetch = globalThis.fetch;
    const origCreateUrl = URL.createObjectURL;
    const origRevokeUrl = URL.revokeObjectURL;
    let urlSeq = 0;
    URL.createObjectURL = vi.fn(() => `blob:task-${++urlSeq}`);
    URL.revokeObjectURL = vi.fn();
    globalThis.fetch = vi.fn().mockResolvedValue(
      new Response(new Blob([new Uint8Array(64)], { type: 'image/jpeg' }), { status: 200 })
    ) as unknown as typeof fetch;

    try {
      const created = await useEditorStore.getState().createProject('春季外景', '户外人像');
      expect(created?.id).toBe('prj_1');

      await useEditorStore.getState().openProject('prj_1');
      expect(useEditorStore.getState().route).toBe('project');
      expect(useEditorStore.getState().projectTasks.length).toBe(2);

      // Batch import 2 photos
      const blob = new Blob([new Uint8Array(128)], { type: 'image/jpeg' });
      await useEditorStore.getState().importProjectPhotos('prj_1', [
        { name: 'a.jpg', blob },
        { name: 'b.jpg', blob },
      ]);
      expect(accountClient.uploadProjectTasks).toHaveBeenCalledTimes(1);

      // Open task into editor — hydrates saved recipe & AI assets
      await useEditorStore.getState().openTask('tsk_1');
      expect(useEditorStore.getState().route).toBe('editor');
      expect(useEditorStore.getState().activePhoto?.serverTaskId).toBe('tsk_1');
      expect(useEditorStore.getState().activePhoto?.aiAssets.status).toBe('ready');
      expect(useEditorStore.getState().history.present.color.exposure).toBe(0.35);

      // Back from editor returns to project (and flushes recipe to server), next back returns to home
      expect(useEditorStore.getState().handleBack()).toBe(true);
      expect(useEditorStore.getState().route).toBe('project');
      expect(updateTaskSpy).toHaveBeenCalledWith('tsk_1', expect.objectContaining({ recipe: expect.any(Object) }));

      expect(useEditorStore.getState().handleBack()).toBe(true);
      expect(useEditorStore.getState().route).toBe('home');
    } finally {
      globalThis.fetch = origFetch;
      URL.createObjectURL = origCreateUrl;
      URL.revokeObjectURL = origRevokeUrl;
    }
  });
});
