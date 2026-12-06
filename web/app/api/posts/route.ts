import { NextResponse } from "next/server";

import { getDb } from "@/lib/db";
import type { Post } from "@/lib/types";

export const dynamic = "force-dynamic";

export function GET() {
  const posts = getDb()
    .prepare(
      `SELECT p.*, COUNT(c.id) AS comment_count FROM posts p
       LEFT JOIN comments c ON c.post_id = p.id GROUP BY p.id ORDER BY p.id DESC`,
    )
    .all() as Post[];
  return NextResponse.json(posts);
}

export async function POST(req: Request) {
  const { title, body, emoji } = (await req.json()) as { title?: string; body?: string; emoji?: string };
  if (!title?.trim() || !body?.trim()) {
    return NextResponse.json({ error: "Cần có tiêu đề và nội dung" }, { status: 400 });
  }
  const db = getDb();
  const info = db
    .prepare("INSERT INTO posts (title, body, author, emoji) VALUES (?, ?, ?, ?)")
    .run(title.trim().slice(0, 200), body.trim().slice(0, 5000), "BK Review", (emoji || "📝").slice(0, 4));
  return NextResponse.json(db.prepare("SELECT *, 0 AS comment_count FROM posts WHERE id = ?").get(info.lastInsertRowid));
}
