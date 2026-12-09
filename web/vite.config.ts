import react from '@vitejs/plugin-react';
import {defineConfig} from 'vite';

// Default local dev ports (matches DEFAULT_HTTP_PORT in web/src/types.ts and deploy/local_dev.py).
const DEFAULT_BACKEND_PORT = 5805;
const DEFAULT_VITE_PORT = 5173;

const backendTarget =
  process.env.VITE_VISION_SERVER ?? `http://127.0.0.1:${DEFAULT_BACKEND_PORT}`;
const wsTarget = backendTarget.replace(/^http/, 'ws');

export default defineConfig({
  plugins: [react()],
  server: {
    port: DEFAULT_VITE_PORT,
    proxy: {
      '/api': backendTarget,
      '/ws': {
        target: wsTarget,
        ws: true,
      },
    },
  },
});
