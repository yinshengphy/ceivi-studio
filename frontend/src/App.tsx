import React, { useEffect } from 'react';
import { EditorScreen } from './features/editor/EditorScreen';
import { HomeScreen } from './features/home/HomeScreen';
import { sharedPresetThumbRenderer } from './features/presets/thumbnailRenderer';
import { platform } from './platform';
import { useEditorStore } from './store/useEditorStore';
import { ToastContainer } from './ui';

export function App(): React.ReactElement {
  const route = useEditorStore((s) => s.route);
  const activePhoto = useEditorStore((s) => s.activePhoto);
  const checkBackendHealth = useEditorStore((s) => s.checkBackendHealth);
  const loadLibrary = useEditorStore((s) => s.loadLibrary);

  useEffect(() => {
    // Clear the legacy address setting after upgrading to the built-in API.
    platform.setSetting('ceivi.apiBase', null);
    void loadLibrary();
    void checkBackendHealth();
    const unsubBack = platform.onBackButton(() => useEditorStore.getState().handleBack());
    return () => {
      unsubBack();
      sharedPresetThumbRenderer.dispose();
    };
  }, [checkBackendHealth, loadLibrary]);

  return (
    <>
      {route === 'editor' && activePhoto ? <EditorScreen /> : <HomeScreen />}
      <ToastContainer />
    </>
  );
}

export default App;
