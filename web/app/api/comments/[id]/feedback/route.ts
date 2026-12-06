import { NextResponse } from "next/server";

import { getDb } from "@/lib/db";
import { sendFeedback } from "@/lib/moderation";
import { LABELS, type Comment, type Label } from "@/lib/types";

export const dynamic = "force-dynamic";

/** Người dùng báo nhãn sai -> lưu lại + chuyển cho dịch vụ ML (dữ liệu cho lần retrain sau). */
export async function POST(req: Request, { params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const { corrected } = (await req.json()) as { corrected?: Label };
  if (!corrected || !LABELS.includes(corrected)) {
    return NextResponse.json({ error: "Nhãn không hợp lệ" }, { status: 400 });
  }
  const db = getDb();
  const c = db.prepare("SELECT * FROM comments WHERE id = ?").get(Number(id)) as Comment | undefined;
  if (!c) return NextResponse.json({ error: "Không có bình luận" }, { status: 404 });
  if (corrected === c.label) return NextResponse.json({ error: "Nhãn giống nhãn AI" }, { status: 400 });

  db.prepare("INSERT INTO feedback (comment_id, predicted, corrected) VALUES (?, ?, ?)").run(c.id, c.label, corrected);
  db.prepare("UPDATE comments SET reported = ? WHERE id = ?").run(corrected, c.id);
  let forwarded = true;
  try {
    await sendFeedback({ text: c.text, predicted: c.label, corrected, model_version: c.model_version, source: c.source });
  } catch {
    forwarded = false;
  }
  return NextResponse.json({ ok: true, forwarded });
}
