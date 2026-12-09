import React, { useEffect } from 'react';
import { Loader2 } from 'lucide-react';
import { LoginScreen } from './features/auth/LoginScreen';
import { EditorScreen } from './features/editor/EditorScreen';
import { FreeTrialScreen } from './features/free/FreeTrialScreen';
import { HomeScreen } from './features/home/HomeScreen';
import { sharedPresetThumbRenderer } from './features/presets/thumbnailRenderer';
import { ProjectScreen } from './features/projects/ProjectScreen';
import { SettingsScreen } from './features/settings/SettingsScreen';
import { platform } from './platform';
import { useAuthStore } from './store/useAuthStore';
import { useEditorStore } from './store/useEditorStore';
import { ToastContainer } from './ui';

function isFreeTrialRoute(): boolean {
  return typeof window !== 'undefined' && /^\/free(?:\/|$)/.test(window.location.pathname);
}

export function App(): React.ReactElement {
  const freeMode = isFreeTrialRoute();
  const authMode = useAuthStore((s) => s.authMode);
  const authStatus = useAuthStore((s) => s.status);
  const userId = useAuthStore((s) => s.user?.id ?? null);
  const bootstrapAuth = useAuthStore((s) => s.bootstrap);

  const route = useEditorStore((s) => s.route);
  const activePhoto = useEditorStore((s) => s.activePhoto);
  const activeProjectId = useEditorStore((s) => s.activeProjectId);
  const checkBackendHealth = useEditorStore((s) => s.checkBackendHealth);
  const loadLibrary = useEditorStore((s) => s.loadLibrary);
  const loadProjects = useEditorStore((s) => s.loadProjects);

  useEffect(() => {
    // Clear the legacy address setting after upgrading to the built-in API.
    platform.setSetting('ceivi.apiBase', null);
    if (!freeMode) {
      void bootstrapAuth();
    }
    void checkBackendHealth();
    const unsubBack = platform.onBackButton(() => useEditorStore.getState().handleBack());
    return () => {
      unsubBack();
      sharedPresetThumbRenderer.dispose();
    };
  }, [freeMode, bootstrapAuth, checkBackendHealth]);

  useEffect(() => {
    if (freeMode) return;
    if (authStatus !== 'authenticated') return;
    if (authMode === 'account') {
      void loadProjects();
      void checkBackendHealth();
    } else if (authMode === 'off') {
      void loadLibrary();
    }
  }, [freeMode, authMode, authStatus, userId, loadProjects, loadLibrary, checkBackendHealth]);

  const renderScreen = () => {
    if (freeMode) {
      if (route === 'editor' && activePhoto?.freeTrial) {
        return <EditorScreen />;
      }
      return <FreeTrialScreen />;
    }

    if (authStatus === 'checking') {
      return (
        <div
          data-testid="auth-checking-screen"
          className="h-[100dvh] w-full bg-[#0E0F12] text-[#F4F5F7] flex flex-col items-center justify-center gap-3"
        >
          <span className="text-[18px] font-light tracking-[0.2em] text-white">曦微</span>
          <Loader2 className="w-5 h-5 animate-spin text-[#FF8A65]" />
        </div>
      );
    }

    if (authMode === 'account' && authStatus === 'unauthenticated') {
      return <LoginScreen />;
    }

    if (route === 'editor' && activePhoto) {
      return <EditorScreen />;
    }
    if (route === 'project' && activeProjectId) {
      return <ProjectScreen />;
    }
    if (route === 'settings' && authMode === 'account') {
      return <SettingsScreen />;
    }
    return <HomeScreen />;
  };

  return (
    <>
      {renderScreen()}
      <ToastContainer />
    </>
  );
}

export default App;
