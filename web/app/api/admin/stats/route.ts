import { NextResponse } from "next/server";

import { getDb } from "@/lib/db";
import { apiGet } from "@/lib/moderation";
import type { AdminStats, Comment, FeedbackRow, Label } from "@/lib/types";

export const dynamic = "force-dynamic";

function percentile(sorted: number[], q: number): number | null {
  if (!sorted.length) return null;
  return sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))];
}

export async function GET() {
  const db = getDb();
  const byLabel: Record<Label, number> = { CLEAN: 0, OFFENSIVE: 0, HATE: 0 };
  for (const r of db.prepare("SELECT label, COUNT(*) AS n FROM comments GROUP BY label").all() as { label: Label; n: number }[]) {
    byLabel[r.label] = r.n;
  }
  const lat = (db.prepare("SELECT latency_ms FROM comments ORDER BY id DESC LIMIT 500").all() as { latency_ms: number }[])
    .map((r) => r.latency_ms)
    .sort((a, b) => a - b);
  const [health, model, drift] = await Promise.all([
    apiGet<AdminStats["moderation"]["health"]>("/health"),
    apiGet<AdminStats["moderation"]["model"]>("/model"),
    apiGet<AdminStats["moderation"]["drift"]>("/drift"),
  ]);
  const stats: AdminStats = {
    totals: {
      comments: Object.values(byLabel).reduce((a, b) => a + b, 0),
      byLabel,
      feedback: (db.prepare("SELECT COUNT(*) AS n FROM feedback").get() as { n: number }).n,
      fallback: (db.prepare("SELECT COUNT(*) AS n FROM comments WHERE source != 'llm'").get() as { n: number }).n,
    },
    latency: { p50: percentile(lat, 0.5), p95: percentile(lat, 0.95), n: lat.length },
    byModel: db
      .prepare("SELECT model_version, COUNT(*) AS n FROM comments GROUP BY model_version ORDER BY MAX(id) DESC")
      .all() as AdminStats["byModel"],
    recent: db.prepare("SELECT * FROM comments ORDER BY id DESC LIMIT 50").all() as Comment[],
    feedback: db
      .prepare(
        `SELECT f.id, f.comment_id, c.text, f.predicted, f.corrected, f.created_at
         FROM feedback f JOIN comments c ON c.id = f.comment_id ORDER BY f.id DESC LIMIT 20`,
      )
      .all() as FeedbackRow[],
    moderation: { health, model, drift },
    links: {
      grafana: process.env.GRAFANA_URL ?? "http://gpu-lab:3000",
      prometheus: process.env.PROMETHEUS_URL ?? "http://gpu-lab:9090",
      apiDocs: process.env.API_DOCS_URL ?? "http://gpu-lab:8000/docs",
    },
  };
  return NextResponse.json(stats);
}
