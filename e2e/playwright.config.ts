import { existsSync } from "node:fs";
import path from "node:path";
import { defineConfig } from "@playwright/test";

// Local-only E2E: Vite dev server on 8909, backend on 8910, throwaway HOME so
// the run never touches ~/.chaosengine, dummy token, headless sandboxed Chromium.
// See ProjectHub research/playwright-security.md for the conditions this follows.
// E2E_WEB_PORT / E2E_API_PORT let a second run (another worktree) use other ports.
const WEB_PORT = Number(process.env.E2E_WEB_PORT ?? 8909);
const API_PORT = Number(process.env.E2E_API_PORT ?? 8910);
const TOKEN = "e2e-dummy-token";
const repoRoot = path.resolve(__dirname, "..");
const home = path.join(__dirname, ".run", "home");
const hfHome = path.join(home, ".cache", "huggingface");


export function pythonBin(): string {
  if (process.env.E2E_PYTHON) return process.env.E2E_PYTHON;
  // Walk up so a worktree under .claude/worktrees/ finds the main checkout's .venv.
  const rel = path.join(".venv", process.platform === "win32" ? "Scripts/python.exe" : "bin/python");
  for (let dir = repoRoot; ; dir = path.dirname(dir)) {
    if (existsSync(path.join(dir, rel))) return path.join(dir, rel);
    if (dir === path.dirname(dir)) return "python3";
  }
}

export default defineConfig({
  testDir: "./tests",
  outputDir: "./test-results",
  // One page load before the tests, so a slow first Vite compile (over 30 s on Windows) is not charged to a test.
  globalSetup: "./warmup.ts",
  reporter: [["list"], ["html", { outputFolder: "./playwright-report", open: "never" }]],
  fullyParallel: false,
  workers: 1,
  retries: 0,
  timeout: 30_000,
  use: {
    baseURL: `http://127.0.0.1:${WEB_PORT}`,
    headless: true,
    launchOptions: { chromiumSandbox: true },
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
  },
  projects: [{ name: "chromium", use: { browserName: "chromium" } }],
  webServer: [
    {
      // Fresh data dir on every run so the terms screen appears on a clean first run. The reset happens in
      // e2e/start-backend.py and the variables go through `env`, so the command also runs under cmd.exe
      // (Windows); the old POSIX one-liner failed there with "'HOME' is not recognized".
      command: `"${pythonBin()}" "${path.join(__dirname, "start-backend.py")}"`,
      cwd: repoRoot,
      env: {
        CHAOSENGINE_E2E_HOME: home,
        HOME: home,
        USERPROFILE: home,
        // Windows keeps the GPU runtime and pip extras under LOCALAPPDATA: without these the run's backend would
        // write into the real profile's ChaosEngineAI folder.
        LOCALAPPDATA: path.join(home, "AppData", "Local"),
        APPDATA: path.join(home, "AppData", "Roaming"),
        CHAOSENGINE_PORT: String(API_PORT),
        CHAOSENGINE_HOST: "127.0.0.1",
        CHAOSENGINE_API_TOKEN: TOKEN,
        CHAOSENGINE_ALLOWED_ORIGINS: `http://127.0.0.1:${WEB_PORT}`,
        // A shell that keeps its models elsewhere must not lend them to the run: a test of "no model installed" fails.
        HF_HOME: hfHome,
        HF_HUB_CACHE: path.join(hfHome, "hub"),
        HUGGINGFACE_HUB_CACHE: path.join(hfHome, "hub"),
        HF_TOKEN: "",
        HUGGING_FACE_HUB_TOKEN: "",
      },
      url: `http://127.0.0.1:${API_PORT}/api/health`,
      reuseExistingServer: false,
      timeout: 120_000,
    },
    {
      command: `npx vite --host 127.0.0.1 --port ${WEB_PORT} --strictPort`,
      cwd: repoRoot,
      env: {
        VITE_CHAOSENGINE_API_BASE: `http://127.0.0.1:${API_PORT}`,
        VITE_CHAOSENGINE_API_TOKEN: TOKEN,
        // Music and Storyboard stay hidden in a normal build; the run turns them on.
        VITE_CHAOSENGINE_HOME_STUDIO: "1",
        // Own dependency cache, so a test run never rewrites the one `npm run tauri:dev` is serving.
        CHAOSENGINE_VITE_CACHE_DIR: path.join(__dirname, ".run", "vite-cache"),
      },
      url: `http://127.0.0.1:${WEB_PORT}`,
      reuseExistingServer: false,
      timeout: 60_000,
    },
  ],
});
