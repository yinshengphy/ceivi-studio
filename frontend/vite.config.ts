import fs from 'node:fs';
import path from 'node:path';
import { defineConfig } from 'vitest/config';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

const DEMO_IMAGE_EXTS = new Set(['.jpg', '.jpeg', '.png', '.webp']);

function detectAvailableDemoFiles(): string[] {
  if (process.env.VITE_DISABLE_DEMO_ASSETS === '1') {
    return [];
  }
  const demoDir = path.resolve(__dirname, 'public/demo');
  if (!fs.existsSync(demoDir)) {
    return [];
  }
  try {
    return fs
      .readdirSync(demoDir)
      .filter((name) => DEMO_IMAGE_EXTS.has(path.extname(name).toLowerCase()))
      .sort();
  } catch {
    return [];
  }
}

const availableDemoFiles = detectAvailableDemoFiles();

export default defineConfig({
  plugins: [
    react(),
    tailwindcss(),
    {
      name: 'pixcake-strip-disabled-demos',
      closeBundle() {
        if (process.env.VITE_DISABLE_DEMO_ASSETS === '1') {
          const outDemoDir = path.resolve(__dirname, 'dist/demo');
          fs.rmSync(outDemoDir, { recursive: true, force: true });
        }
      },
    },
  ],
  define: {
    __AVAILABLE_DEMO_FILES__: JSON.stringify(availableDemoFiles),
  },
  server: {
    host: '0.0.0.0',
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
    },
  },
  test: {
    environment: 'jsdom',
    globals: true,
  },
});
