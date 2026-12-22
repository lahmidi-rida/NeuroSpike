import {build} from 'vite';
import react from '@vitejs/plugin-react';
await build({
  plugins:[react()],publicDir:false,
  build:{outDir:'.build',rollupOptions:{
    input:'main.tsx', output:{format:'iife',inlineDynamicImports:true,entryFileNames:'app.min.js',assetFileNames:'app.min.[ext]'}
  }}
});
const {copyFile}=await import('node:fs/promises');
for(const file of ['app.min.js','app.min.css']) await copyFile('.build/'+file,file);
