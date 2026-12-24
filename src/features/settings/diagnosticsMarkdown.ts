/**
 * The Diagnostics snapshot as one Markdown block for a support thread. It stays in English on purpose: support reads
 * it, not the user.
 */
import type { DiagnosticsSnapshot } from "../../api";

// Turn the JSON snapshot into a paste-friendly Markdown document.
// Kept close to how the panel renders visually so users don't have to
// read two different formats.
export function formatSnapshotAsMarkdown(snapshot: DiagnosticsSnapshot): string {
  const lines: string[] = [];
  lines.push(`# ChaosEngineAI Diagnostics`);
  lines.push("");
  lines.push(`- App version: \`${snapshot.app.appVersion}\``);
  lines.push(`- Captured at: ${new Date(snapshot.generatedAt * 1000).toISOString()}`);
  lines.push("");

  lines.push(`## OS`);
  lines.push(renderKvTable({
    System: snapshot.os.system,
    Release: snapshot.os.release,
    Version: snapshot.os.version,
    Machine: snapshot.os.machine,
    Platform: snapshot.os.platform,
    Processor: snapshot.os.processor,
  }));

  lines.push(`## Hardware`);
  lines.push(renderKvTable({
    "CPU logical": snapshot.hardware.cpu?.logicalCount,
    "CPU physical": snapshot.hardware.cpu?.physicalCount,
    "Memory total (GB)": snapshot.hardware.memory.totalGb,
    "Memory available (GB)": snapshot.hardware.memory.availableGb,
    "Swap used (GB)": snapshot.hardware.swap.usedGb,
    "GPU name": snapshot.hardware.gpu.gpuName,
    "VRAM total (GB)": snapshot.hardware.gpu.vramTotalGb,
    "Driver version": snapshot.hardware.gpu.driverVersion,
    "System CUDA": snapshot.hardware.gpu.systemCudaVersion,
    "nvidia-smi on PATH": snapshot.hardware.gpu.nvidiaSmiOnPath,
  }));
  if (snapshot.hardware.disks?.length) {
    lines.push("### Disks");
    for (const disk of snapshot.hardware.disks) {
      lines.push(`- \`${disk.mount}\` (${disk.fstype}): ${disk.freeGb} GB free / ${disk.totalGb} GB total`);
    }
    lines.push("");
  }

  lines.push(`## Python`);
  lines.push(renderKvTable({
    Executable: snapshot.python.executable,
    Version: snapshot.python.version,
    Implementation: snapshot.python.implementation,
    Prefix: snapshot.python.prefix,
    "Base prefix": snapshot.python.basePrefix,
    cwd: snapshot.python.cwd,
  }));

  lines.push(`## Runtime`);
  lines.push(renderKvTable({
    Engine: snapshot.runtime.engineLabel,
    "Loaded model": snapshot.runtime.loadedModel?.name ?? "none",
    "Warm pool": snapshot.runtime.warmPoolCount,
    "llama-server": snapshot.runtime.llamaServerPath,
    "llama-server-turbo": snapshot.runtime.llamaServerTurboPath,
    "llama-cli": snapshot.runtime.llamaCliPath,
  }));

  lines.push(`## GPU packages (find_spec)`);
  lines.push(renderKvTable({
    torch: snapshot.gpu.torchFindSpec,
    diffusers: snapshot.gpu.diffusersFindSpec,
    accelerate: snapshot.gpu.accelerateFindSpec,
    transformers: snapshot.gpu.transformersFindSpec,
    imageio: snapshot.gpu.imageioFindSpec,
    "imageio-ffmpeg": snapshot.gpu.ffmpegFindSpec,
    sentencepiece: snapshot.gpu.sentencepieceFindSpec,
    tiktoken: snapshot.gpu.tiktokenFindSpec,
    protobuf: snapshot.gpu.protobufFindSpec,
    ftfy: snapshot.gpu.ftfyFindSpec,
  }));

  if (snapshot.gpu.torchSubprocess) {
    lines.push(`## torch runtime (subprocess probe)`);
    lines.push(renderKvTable(snapshot.gpu.torchSubprocess));
  }

  lines.push(`## Extras (GPU install target)`);
  lines.push(renderKvTable({
    Path: snapshot.extras.path,
    Exists: snapshot.extras.exists,
    "Size (bytes)": snapshot.extras.sizeBytes,
    "Free (bytes)": snapshot.extras.freeBytes,
    Entries: snapshot.extras.topLevelEntries.join(", "),
  }));

  lines.push(`## Environment`);
  lines.push(renderKvTable(snapshot.environment as Record<string, unknown>));

  lines.push(`## Backend log tail (${snapshot.logs.tailLines.length} lines)`);
  if (snapshot.logs.path) {
    lines.push(`Path: \`${snapshot.logs.path}\``);
    lines.push("");
  }
  lines.push("```");
  lines.push(snapshot.logs.tailLines.join("\n") || "(no log content)");
  lines.push("```");

  return withoutHome(lines.join("\n"), snapshot.app.homeFolders ?? []);
}

/** ``text`` with the home folder written as ~: people paste this where others read it, and the folder is named after
 * the account (MS-21). In every spelling a path has in it: \\, a doubled \\ and / on Windows, any capitals, /mnt/c from
 * inside WSL, an accented letter as one character or as two, and all of it as an address (%20). */
export function withoutHome(text: string, homes: string[]): string {
  const spellings = homes.flatMap((home) => [home.normalize("NFC"), home.normalize("NFD")]);
  return spellings.reduce((out, home) => {
    const drive = /^[a-z]:/i.exec(home)?.[0] ?? "";
    const parts = home.slice(drive.length).split(/[\\/]+/).filter(Boolean);
    if (parts.length === 0) return out;
    const start = drive ? `(?:${drive}|/mnt/${drive[0]})` : "";
    const path = parts.map((part) => `(?:${literal(part)}|${literal(encodeURI(part))})`).join("[\\\\/]+");
    return out.replace(new RegExp(`${start}[\\\\/]+${path}(?![\\p{L}\\p{M}\\p{N}_-]|\\.[\\p{L}\\p{N}])`, "giu"), "~");
  }, text);
}

const literal = (text: string) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

function renderKvTable(data: Record<string, unknown>): string {
  const rows: string[] = ["| Key | Value |", "|---|---|"];
  for (const [key, value] of Object.entries(data)) {
    const display = value == null || value === "" ? "—" : String(value);
    // Escape pipes so markdown tables don't break.
    const escaped = display.replace(/\|/g, "\\|");
    rows.push(`| ${key} | ${escaped} |`);
  }
  rows.push("");
  return rows.join("\n");
}
