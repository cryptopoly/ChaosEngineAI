export const CAPABILITY_META: Record<string, { shortLabel: string; title: string; color: string }> = {
  agents: { shortLabel: "Agents", title: "Agent workflows", color: "#c084fc" },
  chat: { shortLabel: "Chat", title: "General chat", color: "#8fb4ff" },
  coding: { shortLabel: "Code", title: "Coding support", color: "#34d399" },
  multilingual: { shortLabel: "Multi", title: "Multilingual support", color: "#fbbf24" },
  reasoning: { shortLabel: "Reason", title: "Reasoning-focused", color: "#f472b6" },
  thinking: { shortLabel: "Think", title: "Thinking / deliberate reasoning", color: "#facc15" },
  "tool-use": { shortLabel: "Tools", title: "Tool use / function calling", color: "#fb923c" },
  video: { shortLabel: "Video", title: "Video understanding", color: "#f87171" },
  vision: { shortLabel: "Vision", title: "Image / vision support", color: "#22d3ee" },
};
