import { build } from 'vite';
import react from '@vitejs/plugin-react';
import { copyFile, stat } from 'node:fs/promises';

// Keep a standalone stylesheet for both the offline and live entry points.
await build({
  plugins: [react()],
  publicDir: false,
  build: {
    outDir: '.build',
    cssCodeSplit: false,
    rollupOptions: {
      input: 'main.tsx',
      output: {
        format: 'iife',
        inlineDynamicImports: true,
        entryFileNames: 'app.min.js',
        assetFileNames: 'app.min.[ext]'
      }
    }
  }
});

const files = ['app.min.js', 'app.min.css'];
for (const file of files) {
  if (!(await stat('.build/' + file)).size) throw new Error('Empty asset ' + file);
}
for (const file of files) await copyFile('.build/' + file, file);
