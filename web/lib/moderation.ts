import "server-only";

import type { Label } from "./types";

/** Client gọi dịch vụ kiểm duyệt (FastAPI + vLLM). Ứng dụng mạng xã hội chỉ là "khách hàng" của nó. */
const API = process.env.MODERATION_API_URL ?? "http://localhost:8000";
const ADMIN_TOKEN = process.env.ADMIN_TOKEN ?? "";

export interface Moderation {
  label: Label;
  model_version: string;
  source: string;
  latency_ms: number;
}

export class ModerationError extends Error {}

export async function moderate(text: string): Promise<Moderation> {
  let res: Response;
  try {
    res = await fetch(`${API}/predict`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ text }),
      signal: AbortSignal.timeout(15_000),
      cache: "no-store",
    });
  } catch (e) {
    throw new ModerationError(`Không kết nối được dịch vụ kiểm duyệt: ${(e as Error).message}`);
  }
  if (!res.ok) throw new ModerationError(`Dịch vụ kiểm duyệt lỗi ${res.status}: ${await res.text()}`);
  return (await res.json()) as Moderation;
}

export async function sendFeedback(body: {
  text: string;
  predicted: Label;
  corrected: Label;
  model_version: string;
  source: string;
}): Promise<void> {
  const res = await fetch(`${API}/feedback`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(10_000),
  });
  if (!res.ok) throw new ModerationError(`Gửi feedback lỗi ${res.status}`);
}

export async function apiGet<T>(path: string): Promise<T | null> {
  try {
    const res = await fetch(`${API}${path}`, {
      cache: "no-store",
      headers: ADMIN_TOKEN ? { "x-admin-token": ADMIN_TOKEN } : {},
      signal: AbortSignal.timeout(10_000),
    });
    return res.ok ? ((await res.json()) as T) : null;
  } catch {
    return null;
  }
}

export async function runDrift(window: number, minSamples: number): Promise<unknown> {
  const res = await fetch(`${API}/admin/drift/run?window=${window}&min_samples=${minSamples}`, {
    method: "POST",
    headers: ADMIN_TOKEN ? { "x-admin-token": ADMIN_TOKEN } : {},
    signal: AbortSignal.timeout(120_000),
  });
  if (!res.ok) throw new ModerationError(`Chạy drift lỗi ${res.status}: ${await res.text()}`);
  return res.json();
}
