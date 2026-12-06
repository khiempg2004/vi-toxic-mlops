import { NextResponse } from "next/server";

import { getDb, insertComment, sanitize } from "@/lib/db";
import { moderate, ModerationError } from "@/lib/moderation";
import type { Comment } from "@/lib/types";

export const dynamic = "force-dynamic";

type Ctx = { params: Promise<{ id: string }> };

export async function GET(_req: Request, { params }: Ctx) {
  const { id } = await params;
  const rows = getDb()
    .prepare("SELECT * FROM comments WHERE post_id = ? ORDER BY id ASC")
    .all(Number(id)) as Comment[];
  return NextResponse.json(rows.map(sanitize));
}

export async function POST(req: Request, { params }: Ctx) {
  const { id } = await params;
  const postId = Number(id);
  const { author, text } = (await req.json()) as { author?: string; text?: string };
  const clean = text?.trim() ?? "";
  if (!clean) return NextResponse.json({ error: "Bình luận trống" }, { status: 400 });
  if (clean.length > 1000) return NextResponse.json({ error: "Bình luận tối đa 1000 ký tự" }, { status: 400 });
  if (!getDb().prepare("SELECT 1 FROM posts WHERE id = ?").get(postId)) {
    return NextResponse.json({ error: "Không có bài viết" }, { status: 404 });
  }
  try {
    const m = await moderate(clean);
    const c = insertComment({
      post_id: postId,
      author: (author?.trim() || "Ẩn danh").slice(0, 40),
      text: clean,
      ...m,
    });
    return NextResponse.json(sanitize(c));
  } catch (e) {
    const msg = e instanceof ModerationError ? e.message : "Lỗi không xác định";
    return NextResponse.json({ error: msg }, { status: 503 });
  }
}
