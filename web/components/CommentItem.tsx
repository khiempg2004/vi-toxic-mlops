"use client";

import { useState } from "react";

import LabelBadge, { LABEL_META } from "@/components/LabelBadge";
import { initials, shortModel, timeAgo } from "@/lib/format";
import { LABELS, type Comment, type Label } from "@/lib/types";

export default function CommentItem({ c }: { c: Comment }) {
  const [reveal, setReveal] = useState(false);
  const [reporting, setReporting] = useState(false);
  const [reported, setReported] = useState<Label | null>(c.reported);
  const [error, setError] = useState<string | null>(null);

  async function report(corrected: Label) {
    setError(null);
    const r = await fetch(`/api/comments/${c.id}/feedback`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ corrected }),
    });
    if (r.ok) {
      setReported(corrected);
      setReporting(false);
    } else {
      setError((await r.json()).error ?? "Lỗi gửi báo cáo");
    }
  }

  return (
    <div className="flex gap-2">
      <div className="grid h-8 w-8 shrink-0 place-items-center rounded-full bg-slate-200 text-[11px] font-semibold text-slate-700">
        {initials(c.author)}
      </div>
      <div className="min-w-0 flex-1">
        <div className="inline-block max-w-full rounded-2xl bg-[#f0f2f5] px-3 py-2">
          <div className="text-[13px] font-semibold">{c.author}</div>
          {c.label === "HATE" ? (
            <p className="text-sm italic text-[var(--muted)]">🚫 Bình luận đã bị ẩn vì có dấu hiệu công kích / thù ghét.</p>
          ) : c.label === "OFFENSIVE" && !reveal ? (
            <div>
              <p className="select-none text-sm blur-[5px]" aria-hidden>
                {c.text}
              </p>
              <button onClick={() => setReveal(true)} className="mt-0.5 text-xs font-semibold text-[#1659c7] hover:underline">
                Bình luận có từ ngữ thô tục · Hiện nội dung
              </button>
            </div>
          ) : (
            <p className="whitespace-pre-wrap break-words text-sm">{c.text}</p>
          )}
        </div>
        <div className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-1 pl-2 text-[11px] text-[var(--muted)]">
          <LabelBadge label={c.label} />
          <span title="Độ trễ kiểm duyệt">🤖 {Math.round(c.latency_ms)} ms</span>
          <span title={c.model_version}>{c.source === "llm" ? shortModel(c.model_version) : "TF-IDF dự phòng"}</span>
          <span>· {timeAgo(c.created_at)}</span>
          {reported ? (
            <span className="font-medium text-slate-700">· Đã báo: thực ra là {LABEL_META[reported].name} ✓</span>
          ) : (
            <button onClick={() => setReporting((v) => !v)} className="font-semibold hover:text-[var(--ink)] hover:underline">
              · ⚑ Báo nhãn sai
            </button>
          )}
        </div>
        {reporting && !reported && (
          <div className="mt-1.5 flex flex-wrap items-center gap-1.5 pl-2 text-xs">
            <span className="text-[var(--muted)]">Bình luận này thực ra là:</span>
            {LABELS.filter((l) => l !== c.label).map((l) => (
              <button
                key={l}
                onClick={() => report(l)}
                className="rounded-full border border-black/15 bg-white px-2.5 py-1 font-medium hover:bg-black/5"
              >
                {LABEL_META[l].icon} {LABEL_META[l].name}
              </button>
            ))}
            {error && <span className="text-[var(--critical)]">{error}</span>}
          </div>
        )}
      </div>
    </div>
  );
}
