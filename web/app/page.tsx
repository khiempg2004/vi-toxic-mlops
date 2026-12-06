"use client";

import { useEffect, useState } from "react";

import PostCard from "@/components/PostCard";
import type { Post } from "@/lib/types";

function useAuthor(): [string, (v: string) => void] {
  const [author, setAuthor] = useState("Sinh viên");
  useEffect(() => {
    const saved = localStorage.getItem("bk-author");
    const name = saved || `Sinh viên #${Math.floor(1000 + Math.random() * 9000)}`;
    setAuthor(name);
    localStorage.setItem("bk-author", name);
  }, []);
  return [
    author,
    (v: string) => {
      setAuthor(v);
      localStorage.setItem("bk-author", v);
    },
  ];
}

export default function FeedPage() {
  const [posts, setPosts] = useState<Post[] | null>(null);
  const [author, setAuthor] = useAuthor();

  useEffect(() => {
    const load = () => fetch("/api/posts", { cache: "no-store" }).then((r) => r.json()).then(setPosts);
    load();
    const t = setInterval(load, 15000);
    return () => clearInterval(t);
  }, []);

  return (
    <main className="mx-auto grid max-w-6xl gap-6 px-4 py-6 lg:grid-cols-[1fr_300px]">
      <div className="mx-auto w-full max-w-2xl space-y-4">
        {posts === null && <div className="rounded-xl bg-white p-6 text-sm text-[var(--muted)]">Đang tải…</div>}
        {posts?.map((p) => <PostCard key={p.id} post={p} author={author} />)}
      </div>

      <aside className="space-y-4 lg:sticky lg:top-20 lg:self-start">
        <div className="rounded-xl bg-white p-4 shadow-sm ring-1 ring-black/5">
          <label className="text-xs font-semibold uppercase tracking-wide text-[var(--muted)]">Tên hiển thị</label>
          <input
            value={author}
            onChange={(e) => setAuthor(e.target.value.slice(0, 40))}
            className="mt-1 w-full rounded-lg border border-black/15 px-3 py-2 text-sm outline-none focus:ring-2 focus:ring-[#1659c7]/30"
          />
        </div>
        <div className="rounded-xl bg-white p-4 text-sm leading-relaxed shadow-sm ring-1 ring-black/5">
          <h3 className="font-semibold">🤖 Bình luận được AI kiểm duyệt</h3>
          <p className="mt-1 text-[var(--muted)]">
            Mỗi bình luận được mô hình Qwen2.5 + LoRA (tinh chỉnh trên ViHSD) phân loại trước khi hiển thị:
          </p>
          <ul className="mt-2 space-y-1.5">
            <li>✓ <b>Bình thường</b>: hiển thị</li>
            <li>! <b>Thô tục</b>: làm mờ, bấm để xem</li>
            <li>⛔ <b>Thù ghét</b>: ẩn nội dung</li>
          </ul>
          <p className="mt-2 text-[var(--muted)]">
            AI chấm sai? Bấm <b>⚑ Báo nhãn sai</b>. Nhãn bạn sửa sẽ được dùng để huấn luyện lại mô hình.
          </p>
        </div>
      </aside>
    </main>
  );
}
