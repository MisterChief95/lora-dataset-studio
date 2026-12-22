import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

export default defineConfig({
  plugins: [react(), tailwindcss()],
  build: {
    rollupOptions: {
      output: {
        manualChunks: {
          konva: ['konva', 'react-konva'],
        },
      },
    },
  },
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        // Keep the page's Host header (the backend's same-origin check) and pass on the client's address
        changeOrigin: false,
        xfwd: true,
        ws: true,
      },
    },
  },
});
