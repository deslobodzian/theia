import react from '@vitejs/plugin-react';
import {defineConfig} from 'vite';

const backendTarget = process.env.VITE_VISION_SERVER ?? 'http://127.0.0.1:5805';
const wsTarget = backendTarget.replace(/^http/, 'ws');

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': backendTarget,
      '/ws': {
        target: wsTarget,
        ws: true,
      },
    },
  },
});
