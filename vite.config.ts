import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import path from "path";

export default defineConfig({
  plugins: [react()],
  // One dependency cache per checkout and per server. The default (node_modules/.vite) is shared by
  // every worktree that links node_modules, and two dev servers writing it at once leave the app blank.
  cacheDir: process.env.CHAOSENGINE_VITE_CACHE_DIR || path.resolve(__dirname, ".vite-cache"),
  // The tabs are files of their own (src/app/tabViews.ts), but the styles stay one sheet: a sheet that came with a tab
  // would land after all the others and win over them.
  build: { cssCodeSplit: false },
  resolve: {
    alias: {
      "@": path.resolve(__dirname, "./src"),
    },
  },
  server: {
    host: "127.0.0.1",
    port: 5174,
    strictPort: true,
    // The browser tests keep a throwaway app home in e2e/.run. On Windows a watched folder cannot be renamed or
    // replaced into, so watching it made the backend's project, skill and settings saves fail with "Access is denied".
    // The Python environment and the Rust build folder hold no page code, and on Linux their tens of thousands of
    // files use up the system's file-watch limit, which stops the server at start.
    watch: { ignored: ["**/e2e/.run/**", "**/.venv/**", "**/src-tauri/**"] },
  },
});
