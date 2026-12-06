export type Label = "CLEAN" | "OFFENSIVE" | "HATE";
export const LABELS: Label[] = ["CLEAN", "OFFENSIVE", "HATE"];

export interface Post {
  id: number;
  title: string;
  body: string;
  author: string;
  emoji: string;
  created_at: string;
  comment_count: number;
}

export interface Comment {
  id: number;
  post_id: number;
  author: string;
  /** Rỗng với bình luận HATE ở API công khai (nội dung bị ẩn). */
  text: string;
  label: Label;
  model_version: string;
  source: string;
  latency_ms: number;
  created_at: string;
  reported: Label | null;
  hidden?: boolean;
}

export interface FeedbackRow {
  id: number;
  comment_id: number;
  text: string;
  predicted: Label;
  corrected: Label;
  created_at: string;
}

export interface DriftFeature {
  statistic: number;
  p_value: number;
  drifted: boolean;
  reference_mean: number;
  current_mean: number;
}

export interface DriftReport {
  drift_detected: boolean;
  drift_share?: number;
  skipped?: boolean;
  n_current?: number;
  n_reference?: number;
  timestamp?: string;
  source?: string;
  features?: Record<string, DriftFeature>;
  prediction_shift?: { reference_dist: Record<Label, number>; current_dist: Record<Label, number>; p_value: number };
}

export interface AdminStats {
  totals: { comments: number; byLabel: Record<Label, number>; feedback: number; fallback: number };
  latency: { p50: number | null; p95: number | null; n: number };
  byModel: { model_version: string; n: number }[];
  recent: Comment[];
  feedback: FeedbackRow[];
  moderation: {
    health: { status: string; vllm: boolean; fallback: boolean } | null;
    model: { production: { run_id: string; promoted_at: string; metrics: Record<string, number>; previous_run_id: string | null } | null; base_model: string } | null;
    drift: DriftReport | null;
  };
  links: { grafana: string; prometheus: string; apiDocs: string };
}
