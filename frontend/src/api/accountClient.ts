import type { EditRecipe, PhotoAiAssets } from '../types/recipe';
import { apiUrl, resolveAssetUrl } from './config';

export interface AccountUser {
  id: string;
  username: string;
  displayName: string;
  role: 'admin' | 'user';
  isActive: boolean;
  mustChangePassword: boolean;
  storageQuotaBytes: number;
  usedBytes: number;
  projectCount: number;
  taskCount: number;
  createdAt: string | null;
  updatedAt: string | null;
  lastLoginAt: string | null;
}

export interface ProjectItem {
  id: string;
  userId: string;
  name: string;
  description: string;
  coverTaskId: string | null;
  coverThumbUrl: string | null;
  taskCount: number;
  completedCount: number;
  pendingCount: number;
  failedCount: number;
  createdAt: string | null;
  updatedAt: string | null;
}

export type TaskStatus = 'idle' | 'queued' | 'running' | 'completed' | 'failed';

export interface TaskSummary {
  id: string;
  projectId: string;
  userId: string;
  name: string;
  status: TaskStatus;
  stage: string;
  stageLabel: string;
  progress: number;
  width: number;
  height: number;
  proxyWidth: number;
  proxyHeight: number;
  mimeType: string;
  fileBytes: number;
  thumbUrl: string;
  proxyUrl: string;
  originalUrl: string;
  deepRetouchRequested: boolean;
  deepRetouchStrength: number;
  deepRetouchApplied: boolean;
  errorMessage: string | null;
  createdAt: string | null;
  updatedAt: string | null;
}

export interface TaskDetail extends TaskSummary {
  recipe: Partial<EditRecipe>;
  aiAssets: Partial<PhotoAiAssets> & {
    standardBlemishDelta?: string;
    deepRetouchDelta?: string;
    imperfectionMask?: string;
    inpaintResultUrl?: string;
    deepRetouch?: { applied?: boolean; available?: boolean; reason?: string | null } | null;
  };
}

export class AccountApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.name = 'AccountApiError';
    this.status = status;
  }
}

let unauthorizedListener: (() => void) | null = null;
let bearerToken: string | null = null;

export function setUnauthorizedHandler(fn: (() => void) | null): void {
  unauthorizedListener = fn;
}

export function setAuthToken(token: string | null): void {
  bearerToken = token;
}

export function getAuthHeaders(): Record<string, string> {
  return bearerToken ? { Authorization: `Bearer ${bearerToken}` } : {};
}

async function readErrorMessage(res: Response): Promise<string> {
  try {
    const text = await res.text();
    try {
      const json = JSON.parse(text) as { detail?: unknown; error?: unknown };
      if (typeof json.detail === 'string') return json.detail;
      if (typeof json.error === 'string') return json.error;
    } catch {
      if (text) return text.slice(0, 200);
    }
  } catch {
    /* ignore */
  }
  return res.statusText || `请求失败（${res.status}）`;
}

async function requestJson<T>(
  path: string,
  init: RequestInit = {},
  opts: { notifyUnauthorized?: boolean } = {}
): Promise<T> {
  const headers = new Headers(init.headers);
  if (bearerToken && !headers.has('Authorization')) {
    headers.set('Authorization', `Bearer ${bearerToken}`);
  }
  if (init.body && !(init.body instanceof FormData) && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }
  const res = await fetch(apiUrl(path), {
    ...init,
    headers,
    credentials: 'include',
  });
  if (res.status === 401 && opts.notifyUnauthorized !== false) {
    unauthorizedListener?.();
  }
  if (!res.ok) {
    const msg = await readErrorMessage(res);
    throw new AccountApiError(res.status, msg);
  }
  return (await res.json()) as T;
}

function normalizeProject(p: ProjectItem): ProjectItem {
  return {
    ...p,
    coverThumbUrl: resolveAssetUrl(p.coverThumbUrl) ?? null,
  };
}

function normalizeTaskSummary(t: TaskSummary): TaskSummary {
  return {
    ...t,
    thumbUrl: resolveAssetUrl(t.thumbUrl) ?? t.thumbUrl,
    proxyUrl: resolveAssetUrl(t.proxyUrl) ?? t.proxyUrl,
    originalUrl: resolveAssetUrl(t.originalUrl) ?? t.originalUrl,
  };
}

function normalizeTaskDetail(t: TaskDetail): TaskDetail {
  const base = normalizeTaskSummary(t);
  const ai = t.aiAssets || {};
  const masks: Record<string, string> = {};
  if (ai.masks && typeof ai.masks === 'object') {
    for (const [k, v] of Object.entries(ai.masks)) {
      const resolved = resolveAssetUrl(v);
      if (resolved) masks[k] = resolved;
    }
  }
  return {
    ...base,
    recipe: t.recipe || {},
    aiAssets: {
      ...ai,
      masks,
      neutralGrayDelta: resolveAssetUrl(ai.neutralGrayDelta),
      blemishDelta: resolveAssetUrl(ai.blemishDelta),
      standardBlemishDelta: resolveAssetUrl(ai.standardBlemishDelta),
      deepRetouchDelta: resolveAssetUrl(ai.deepRetouchDelta),
      imperfectionMask: resolveAssetUrl(ai.imperfectionMask),
      wrinkleDelta: resolveAssetUrl(ai.wrinkleDelta),
      alphaMatteUrl: resolveAssetUrl(ai.alphaMatteUrl),
      decontaminatedFgUrl: resolveAssetUrl(ai.decontaminatedFgUrl),
      inpaintResultUrl: resolveAssetUrl(ai.inpaintResultUrl),
    },
  };
}

export async function fetchAuthorizedBlob(url: string): Promise<Blob> {
  const res = await fetch(resolveAssetUrl(url) ?? url, {
    credentials: 'include',
    headers: getAuthHeaders(),
  });
  if (res.status === 401) {
    unauthorizedListener?.();
  }
  if (!res.ok) {
    throw new AccountApiError(res.status, `加载图片失败（${res.status}）`);
  }
  return await res.blob();
}

export const accountClient = {
  async login(username: string, password: string): Promise<{ user: AccountUser; token: string; expiresAt: string }> {
    return requestJson(
      '/api/auth/login',
      { method: 'POST', body: JSON.stringify({ username, password }) },
      { notifyUnauthorized: false }
    );
  },

  async logout(): Promise<void> {
    await requestJson('/api/auth/logout', { method: 'POST' }, { notifyUnauthorized: false });
  },

  async getMe(): Promise<AccountUser> {
    const res = await requestJson<{ user: AccountUser }>('/api/auth/me', { method: 'GET' }, { notifyUnauthorized: false });
    return res.user;
  },

  async changeOwnPassword(currentPassword: string, newPassword: string): Promise<void> {
    await requestJson('/api/auth/password', {
      method: 'PUT',
      body: JSON.stringify({ currentPassword, newPassword }),
    });
  },

  // Admin
  async adminListUsers(): Promise<AccountUser[]> {
    const res = await requestJson<{ users: AccountUser[] }>('/api/admin/users', { method: 'GET' });
    return res.users;
  },

  async adminCreateUser(payload: {
    username: string;
    password: string;
    displayName?: string;
    role?: 'admin' | 'user';
    storageQuotaMb?: number;
  }): Promise<AccountUser> {
    const res = await requestJson<{ user: AccountUser }>('/api/admin/users', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
    return res.user;
  },

  async adminUpdateUser(
    userId: string,
    payload: {
      displayName?: string;
      isActive?: boolean;
      role?: 'admin' | 'user';
      storageQuotaMb?: number;
    }
  ): Promise<AccountUser> {
    const res = await requestJson<{ user: AccountUser }>(`/api/admin/users/${encodeURIComponent(userId)}`, {
      method: 'PATCH',
      body: JSON.stringify(payload),
    });
    return res.user;
  },

  async adminResetPassword(userId: string, newPassword: string): Promise<void> {
    await requestJson(`/api/admin/users/${encodeURIComponent(userId)}/password`, {
      method: 'PUT',
      body: JSON.stringify({ newPassword }),
    });
  },

  async adminDeleteUser(userId: string): Promise<void> {
    await requestJson(`/api/admin/users/${encodeURIComponent(userId)}`, { method: 'DELETE' });
  },

  // Projects
  async listProjects(): Promise<ProjectItem[]> {
    const res = await requestJson<{ projects: ProjectItem[] }>('/api/projects', { method: 'GET' });
    return res.projects.map(normalizeProject);
  },

  async createProject(name: string, description = ''): Promise<ProjectItem> {
    const res = await requestJson<{ project: ProjectItem }>('/api/projects', {
      method: 'POST',
      body: JSON.stringify({ name, description }),
    });
    return normalizeProject(res.project);
  },

  async updateProject(projectId: string, payload: { name?: string; description?: string }): Promise<ProjectItem> {
    const res = await requestJson<{ project: ProjectItem }>(`/api/projects/${encodeURIComponent(projectId)}`, {
      method: 'PATCH',
      body: JSON.stringify(payload),
    });
    return normalizeProject(res.project);
  },

  async deleteProject(projectId: string): Promise<void> {
    await requestJson(`/api/projects/${encodeURIComponent(projectId)}`, { method: 'DELETE' });
  },

  // Tasks inside a project
  async listProjectTasks(projectId: string): Promise<TaskSummary[]> {
    const res = await requestJson<{ tasks: TaskSummary[] }>(
      `/api/projects/${encodeURIComponent(projectId)}/tasks`,
      { method: 'GET' }
    );
    return res.tasks.map(normalizeTaskSummary);
  },

  async uploadProjectTasks(
    projectId: string,
    files: Array<{ blob: Blob; name: string }>,
    opts: { deepRetouch?: boolean; deepStrength?: number } = {}
  ): Promise<{ tasks: TaskDetail[]; errors: Array<{ name: string; error: string }> }> {
    const fd = new FormData();
    for (const f of files) {
      fd.append('images', f.blob, f.name || 'photo.jpg');
    }
    if (opts.deepRetouch) {
      fd.append('deep_retouch', 'true');
      if (typeof opts.deepStrength === 'number') {
        fd.append('deep_strength', String(opts.deepStrength));
      }
    }
    const res = await requestJson<{ tasks: TaskDetail[]; errors: Array<{ name: string; error: string }> }>(
      `/api/projects/${encodeURIComponent(projectId)}/tasks`,
      { method: 'POST', body: fd }
    );
    return {
      tasks: res.tasks.map(normalizeTaskDetail),
      errors: res.errors || [],
    };
  },

  async getTask(taskId: string): Promise<TaskDetail> {
    const res = await requestJson<{ task: TaskDetail }>(`/api/tasks/${encodeURIComponent(taskId)}`, {
      method: 'GET',
    });
    return normalizeTaskDetail(res.task);
  },

  async updateTask(
    taskId: string,
    payload: {
      name?: string;
      recipe?: EditRecipe;
      aiAssets?: Record<string, unknown>;
      deepRetouchApplied?: boolean;
    }
  ): Promise<TaskDetail> {
    const res = await requestJson<{ task: TaskDetail }>(`/api/tasks/${encodeURIComponent(taskId)}`, {
      method: 'PATCH',
      body: JSON.stringify(payload),
    });
    return normalizeTaskDetail(res.task);
  },

  async deleteTask(taskId: string): Promise<void> {
    await requestJson(`/api/tasks/${encodeURIComponent(taskId)}`, { method: 'DELETE' });
  },

  async requeueTaskAnalysis(
    taskId: string,
    opts: { deepRetouch?: boolean; deepStrength?: number } = {}
  ): Promise<TaskDetail> {
    const res = await requestJson<{ task: TaskDetail }>(`/api/tasks/${encodeURIComponent(taskId)}/analyze`, {
      method: 'POST',
      body: JSON.stringify({
        deepRetouch: Boolean(opts.deepRetouch),
        deepStrength: typeof opts.deepStrength === 'number' ? opts.deepStrength : 0.6,
      }),
    });
    return normalizeTaskDetail(res.task);
  },
};
