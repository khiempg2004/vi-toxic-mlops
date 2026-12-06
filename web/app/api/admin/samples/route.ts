import { NextResponse } from "next/server";

import { getDb, insertComment } from "@/lib/db";
import { apiGet, moderate } from "@/lib/moderation";
import { pick, SAMPLE_COMMENTS, teencodify } from "@/lib/samples";

export const dynamic = "force-dynamic";

/**
 * Bơm bình luận qua đúng luồng kiểm duyệt thật (demo khi chưa có khán giả).
 * Ưu tiên bình luận THẬT từ tập test ViHSD (thường / teencode) để phân phối khớp dữ liệu tham chiếu
 * -> không gây báo động drift giả. Câu mẫu tự viết chỉ dùng khi không lấy được dữ liệu thật.
 */
export async function POST(req: Request) {
  const { count = 20, teencode = false } = (await req.json().catch(() => ({}))) as {
    count?: number;
    teencode?: boolean;
  };
  const n = Math.min(Math.max(1, count), 200);
  const postIds = (getDb().prepare("SELECT id FROM posts").all() as { id: number }[]).map((r) => r.id);
  if (!postIds.length) return NextResponse.json({ error: "Chưa có bài viết" }, { status: 400 });

  const real = await apiGet<{ texts: string[] }>(`/admin/samples?split=${teencode ? "test_teencode" : "test"}&n=${n}`);
  const texts =
    real?.texts.length
      ? real.texts.map((t) => t.slice(0, 1000))
      : Array.from({ length: n }, () => {
          const t = pick(SAMPLE_COMMENTS);
          return teencode ? teencodify(t, 0.8) : t;
        });
  const results = { ok: 0, failed: 0, labels: { CLEAN: 0, OFFENSIVE: 0, HATE: 0 } as Record<string, number> };
  const queue = [...texts];
  await Promise.all(
    Array.from({ length: 8 }, async () => {
      for (let t = queue.shift(); t !== undefined; t = queue.shift()) {
        try {
          const m = await moderate(t);
          insertComment({ post_id: pick(postIds), author: teencode ? "Bot teencode 🤖" : "Bot mô phỏng 🤖", text: t, ...m });
          results.ok++;
          results.labels[m.label]++;
        } catch {
          results.failed++;
        }
      }
    }),
  );
  return NextResponse.json({ ...results, source: real?.texts.length ? "vihsd" : "builtin" });
}
