"use client";

import { useCallback, useEffect, useState } from "react";

import CommentItem from "@/components/CommentItem";
import LabelBadge from "@/components/LabelBadge";
import { timeAgo } from "@/lib/format";
import type { Comment, Post } from "@/lib/types";

const NOTICE: Record<Comment["label"], string> = {
  CLEAN: "Bình luận đã được đăng.",
  OFFENSIVE: "Bình luận có từ ngữ thô tục nên được làm mờ.",
  HATE: "Bình luận bị ẩn vì có dấu hiệu công kích / thù ghét.",
};

export default function PostCard({ post, author }: { post: Post; author: string }) {
  const [comments, setComments] = useState<Comment[]>([]);
  const [expanded, setExpanded] = useState(false);
  const [text, setText] = useState("");
  const [sending, setSending] = useState(false);
  const [result, setResult] = useState<Comment | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    const r = await fetch(`/api/posts/${post.id}/comments`, { cache: "no-store" });
    if (r.ok) setComments(await r.json());
  }, [post.id]);

  useEffect(() => {
    load();
    const t = setInterval(load, 3000);
    return () => clearInterval(t);
  }, [load]);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (!text.trim() || sending) return;
    setSending(true);
    setError(null);
    setResult(null);
    try {
      const r = await fetch(`/api/posts/${post.id}/comments`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ author, text }),
      });
      const body = await r.json();
      if (!r.ok) throw new Error(body.error ?? "Lỗi đăng bình luận");
      setComments((prev) => (prev.some((c) => c.id === body.id) ? prev : [...prev, body]));
      setResult(body);
      setText("");
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setSending(false);
    }
  }

  const shown = expanded ? comments : comments.slice(-5);

  return (
    <article className="rounded-xl bg-white shadow-sm ring-1 ring-black/5">
      <div className="p-4">
        <div className="flex items-center gap-2">
          <div className="grid h-10 w-10 place-items-center rounded-full bg-[#fde8e8] text-xl">{post.emoji}</div>
          <div>
            <div className="text-sm font-semibold">{post.author}</div>
            <div className="text-xs text-[var(--muted)]">{timeAgo(post.created_at)} · 🌐 Công khai</div>
          </div>
        </div>
        <h2 className="mt-3 text-lg font-semibold leading-snug">{post.title}</h2>
        <p className="mt-1 whitespace-pre-wrap text-[15px] leading-relaxed text-slate-800">{post.body}</p>
        <div className="mt-3 flex justify-between border-b border-[var(--hairline)] pb-2 text-sm text-[var(--muted)]">
          <span>👍 ❤️ {12 + post.id * 7}</span>
          <span>{comments.length} bình luận</span>
        </div>
      </div>

      <div className="space-y-3 px-4 pb-3">
        {comments.length > shown.length && (
          <button onClick={() => setExpanded(true)} className="text-sm font-semibold text-[var(--muted)] hover:underline">
            Xem thêm {comments.length - shown.length} bình luận trước
          </button>
        )}
        {shown.map((c) => (
          <CommentItem key={c.id} c={c} />
        ))}
      </div>

      <form onSubmit={submit} className="border-t border-[var(--hairline)] px-4 py-3">
        <div className="flex gap-2">
          <input
            value={text}
            onChange={(e) => setText(e.target.value)}
            maxLength={1000}
            placeholder={`Bình luận với tên ${author}...`}
            className="flex-1 rounded-full bg-[#f0f2f5] px-4 py-2 text-sm outline-none focus:ring-2 focus:ring-[#1659c7]/30"
          />
          <button
            disabled={sending || !text.trim()}
            className="rounded-full bg-[#1659c7] px-4 text-sm font-semibold text-white disabled:opacity-40"
          >
            {sending ? "AI đang kiểm duyệt…" : "Gửi"}
          </button>
        </div>
        {result && (
          <div className="mt-2 flex flex-wrap items-center gap-2 text-xs text-[var(--muted)]" role="status">
            <span>🤖 AI kiểm duyệt trong {Math.round(result.latency_ms)} ms:</span>
            <LabelBadge label={result.label} />
            <span>{NOTICE[result.label]}</span>
          </div>
        )}
        {error && <div className="mt-2 text-xs font-medium text-[var(--critical)]">⚠ {error}</div>}
      </form>
    </article>
  );
}
