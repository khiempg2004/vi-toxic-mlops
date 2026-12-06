import { NextResponse } from "next/server";

import { runDrift } from "@/lib/moderation";

export const dynamic = "force-dynamic";

export async function POST(req: Request) {
  const { window = 100, minSamples = 30 } = (await req.json().catch(() => ({}))) as {
    window?: number;
    minSamples?: number;
  };
  try {
    return NextResponse.json(await runDrift(Math.max(10, window), Math.max(10, minSamples)));
  } catch (e) {
    return NextResponse.json({ error: (e as Error).message }, { status: 502 });
  }
}
