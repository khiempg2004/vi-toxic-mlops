import type { Label } from "@/lib/types";

export const LABEL_META: Record<Label, { name: string; icon: string; color: string; ink: string }> = {
  CLEAN: { name: "Bình thường", icon: "✓", color: "var(--good)", ink: "#ffffff" },
  OFFENSIVE: { name: "Thô tục", icon: "!", color: "var(--warning)", ink: "#0b0b0b" },
  HATE: { name: "Thù ghét", icon: "⛔", color: "var(--critical)", ink: "#ffffff" },
};

/** Nhãn luôn có icon + chữ, không bao giờ chỉ dựa vào màu. */
export default function LabelBadge({ label, size = "sm" }: { label: Label; size?: "sm" | "md" }) {
  const m = LABEL_META[label];
  return (
    <span
      className={`inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-full font-semibold ${size === "sm" ? "px-2 py-0.5 text-[11px]" : "px-2.5 py-1 text-xs"}`}
      style={{ background: m.color, color: m.ink }}
      title={`AI gán nhãn: ${label}`}
    >
      <span aria-hidden>{m.icon}</span>
      {m.name}
    </span>
  );
}
