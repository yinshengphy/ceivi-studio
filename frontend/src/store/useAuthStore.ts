import { create } from 'zustand';
import {
  AccountApiError,
  accountClient,
  setAuthToken,
  setUnauthorizedHandler,
  type AccountUser,
} from '../api/accountClient';
import { aiClient } from '../api/aiClient';
import { platform } from '../platform';

const TOKEN_SETTING_KEY = 'ceivi.authToken';

export interface AuthState {
  authMode: 'checking' | 'off' | 'account';
  status: 'checking' | 'authenticated' | 'unauthenticated';
  user: AccountUser | null;
  submitting: boolean;
  error: string | null;

  bootstrap: () => Promise<void>;
  login: (username: string, password: string) => Promise<boolean>;
  logout: () => Promise<void>;
  refreshMe: () => Promise<void>;
  handleUnauthorized: () => void;
  clearError: () => void;
}

let onAccountReset: (() => void) | null = null;

export function registerAccountResetHook(fn: (() => void) | null): void {
  onAccountReset = fn;
}

export const useAuthStore = create<AuthState>((set, get) => {
  setUnauthorizedHandler(() => {
    get().handleUnauthorized();
  });

  return {
    authMode: 'checking',
    status: 'checking',
    user: null,
    submitting: false,
    error: null,

    clearError() {
      set({ error: null });
    },

    handleUnauthorized() {
      if (get().authMode !== 'account') return;
      setAuthToken(null);
      if (platform.name === 'capacitor') {
        platform.setSetting(TOKEN_SETTING_KEY, null);
      }
      onAccountReset?.();
      set({ status: 'unauthenticated', user: null });
    },

    async bootstrap() {
      set({ status: 'checking', error: null });
      if (platform.name === 'capacitor') {
        const saved = platform.getSetting(TOKEN_SETTING_KEY);
        if (saved) setAuthToken(saved);
      }
      try {
        const health = await aiClient.checkHealth();
        if (health.authMode === 'account') {
          set({ authMode: 'account' });
          try {
            const user = await accountClient.getMe();
            set({ status: 'authenticated', user, error: null });
          } catch {
            setAuthToken(null);
            set({ status: 'unauthenticated', user: null });
          }
          return;
        }
        set({ authMode: 'off', status: 'authenticated', user: null });
      } catch {
        // Fallback: try /api/auth/me in case health check briefly failed
        try {
          const user = await accountClient.getMe();
          set({ authMode: 'account', status: 'authenticated', user });
        } catch (err) {
          if (err instanceof AccountApiError && err.status === 401) {
            set({ authMode: 'account', status: 'unauthenticated', user: null });
          } else {
            set({ authMode: 'off', status: 'authenticated', user: null });
          }
        }
      }
    },

    async login(username, password) {
      set({ submitting: true, error: null });
      try {
        const res = await accountClient.login(username.trim(), password);
        if (platform.name === 'capacitor') {
          setAuthToken(res.token);
          platform.setSetting(TOKEN_SETTING_KEY, res.token);
        }
        onAccountReset?.();
        set({
          authMode: 'account',
          status: 'authenticated',
          user: res.user,
          submitting: false,
          error: null,
        });
        return true;
      } catch (err) {
        const msg = err instanceof Error ? err.message : '登录失败，请检查用户名和密码';
        set({ submitting: false, error: msg });
        return false;
      }
    },

    async logout() {
      try {
        await accountClient.logout();
      } catch {
        /* ignore network errors on logout */
      }
      setAuthToken(null);
      if (platform.name === 'capacitor') {
        platform.setSetting(TOKEN_SETTING_KEY, null);
      }
      onAccountReset?.();
      set({ status: 'unauthenticated', user: null, error: null });
    },

    async refreshMe() {
      if (get().authMode !== 'account') return;
      try {
        const user = await accountClient.getMe();
        set({ user, status: 'authenticated' });
      } catch (err) {
        if (err instanceof AccountApiError && err.status === 401) {
          get().handleUnauthorized();
        }
      }
    },
  };
});
