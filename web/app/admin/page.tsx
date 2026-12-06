"use client";

import { useCallback, useEffect, useState } from "react";

import LabelBadge, { LABEL_META } from "@/components/LabelBadge";
import { shortModel, timeAgo } from "@/lib/format";
import { LABELS, type AdminStats, type DriftReport } from "@/lib/types";

const FEATURE_NAMES: Record<string, string> = {
  n_chars: "Độ dài (ký tự)",
  n_words: "Số từ",
  no_diacritic_ratio: "Tỉ lệ từ không dấu",
  teencode_ratio: "Tỉ lệ token teencode",
  oov_ratio: "Tỉ lệ từ lạ (OOV)",
};

function Card({ title, children, right }: { title: string; children: React.ReactNode; right?: React.ReactNode }) {
  return (
    <section className="rounded-xl bg-white p-4 shadow-sm ring-1 ring-black/5">
      <div className="mb-3 flex items-center justify-between gap-2">
        <h2 className="text-sm font-semibold">{title}</h2>
        {right}
      </div>
      {children}
    </section>
  );
}

function StatTile({ label, value, sub }: { label: string; value: React.ReactNode; sub?: React.ReactNode }) {
  return (
    <div className="rounded-xl bg-white p-4 shadow-sm ring-1 ring-black/5">
      <div className="text-xs text-[var(--muted)]">{label}</div>
      <div className="mt-1 truncate text-2xl font-semibold tabular-nums">{value}</div>
      {sub && <div className="mt-0.5 truncate text-xs text-[var(--muted)]">{sub}</div>}
    </div>
  );
}

/** Thanh phân đoạn cao 28px: một tổng thể chia theo nhãn; legend theo thứ tự khối, bảng số liệu bên dưới. */
function LabelDistribution({ byLabel }: { byLabel: AdminStats["totals"]["byLabel"] }) {
  const total = LABELS.reduce((a, l) => a + byLabel[l], 0);
  if (!total) return <p className="text-sm text-[var(--muted)]">Chưa có bình luận nào.</p>;
  const parts = LABELS.map((l) => ({ l, n: byLabel[l], share: byLabel[l] / total })).filter((p) => p.n > 0);
  return (
    <div>
      <div
        className="flex h-7 w-full gap-[2px]"
        role="img"
        aria-label={parts.map((p) => `${LABEL_META[p.l].name}: ${p.n} (${Math.round(p.share * 100)}%)`).join(", ")}
      >
        {parts.map((p) => (
          <div
            key={p.l}
            className="flex items-center rounded px-2 text-xs font-semibold"
            style={{ width: `${p.share * 100}%`, background: LABEL_META[p.l].color, color: LABEL_META[p.l].ink }}
            title={`${LABEL_META[p.l].name}: ${p.n} bình luận (${(p.share * 100).toFixed(1)}%)`}
          >
            {p.share >= 0.1 ? `${Math.round(p.share * 100)}%` : ""}
          </div>
        ))}
      </div>
      <div className="mt-2 flex flex-wrap gap-3 text-xs text-[var(--muted)]">
        {parts.map((p) => (
          <span key={p.l} className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-sm" style={{ background: LABEL_META[p.l].color }} />
            {LABEL_META[p.l].icon} {LABEL_META[p.l].name}
          </span>
        ))}
      </div>
      <table className="mt-3 w-full text-xs">
        <thead className="text-left text-[var(--muted)]">
          <tr>
            <th className="py-1 font-medium">Nhãn</th>
            <th className="py-1 text-right font-medium">Số bình luận</th>
            <th className="py-1 text-right font-medium">Tỉ lệ</th>
          </tr>
        </thead>
        <tbody className="tabular-nums">
          {LABELS.map((l) => (
            <tr key={l} className="border-t border-[var(--hairline)]">
              <td className="py-1">{LABEL_META[l].name}</td>
              <td className="py-1 text-right">{byLabel[l]}</td>
              <td className="py-1 text-right">{((byLabel[l] / total) * 100).toFixed(1)}%</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function DriftPanel({ drift, onRan }: { drift: DriftReport | null; onRan: () => void }) {
  const [window, setWindow] = useState(100);
  const [minSamples, setMinSamples] = useState(30);
  const [running, setRunning] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);

  async function run() {
    setRunning(true);
    setMsg(null);
    const r = await fetch("/api/admin/drift", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ window, minSamples }),
    });
    const body = await r.json();
    setRunning(false);
    if (!r.ok) setMsg(`Lỗi: ${body.error}`);
    else if (body.skipped) setMsg(`Chưa đủ dữ liệu: mới có ${body.n_current} bình luận (cần ≥ ${minSamples}).`);
    onRan();
  }

  const status = !drift
    ? { icon: "…", text: "Chưa có báo cáo", color: "var(--muted)" }
    : drift.drift_detected
      ? { icon: "⚠", text: "Phát hiện trôi dữ liệu", color: "var(--critical)" }
      : { icon: "✓", text: "Dữ liệu ổn định", color: "var(--good)" };

  return (
    <Card title="Giám sát trôi dữ liệu (data drift)">
      <div className="flex flex-wrap items-center gap-3">
        <span className="inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-sm font-semibold text-white" style={{ background: status.color }}>
          {status.icon} {status.text}
        </span>
        {drift?.drift_share !== undefined && (
          <span className="text-sm tabular-nums">
            {Math.round(drift.drift_share * 100)}% đặc trưng bị trôi · {drift.n_current} bình luận gần nhất
          </span>
        )}
        {drift?.timestamp && <span className="text-xs text-[var(--muted)]">{timeAgo(drift.timestamp)}</span>}
      </div>

      {drift?.features && (
        <table className="mt-3 w-full text-xs">
          <thead className="text-left text-[var(--muted)]">
            <tr>
              <th className="py-1 font-medium">Đặc trưng</th>
              <th className="py-1 text-right font-medium">Hiện tại</th>
              <th className="py-1 text-right font-medium">Tham chiếu</th>
              <th className="py-1 text-right font-medium">KS</th>
              <th className="py-1 text-right font-medium">Kết luận</th>
            </tr>
          </thead>
          <tbody className="tabular-nums">
            {Object.entries(drift.features).map(([k, f]) => (
              <tr key={k} className="border-t border-[var(--hairline)]">
                <td className="py-1">{FEATURE_NAMES[k] ?? k}</td>
                <td className="py-1 text-right">{f.current_mean.toFixed(3)}</td>
                <td className="py-1 text-right">{f.reference_mean.toFixed(3)}</td>
                <td className="py-1 text-right">{f.statistic.toFixed(2)}</td>
                <td className="py-1 text-right font-medium">{f.drifted ? "⚠ Trôi" : "✓ Ổn"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}

      <div className="mt-4 flex flex-wrap items-end gap-2 border-t border-[var(--hairline)] pt-3 text-xs">
        <label className="flex flex-col gap-1">
          <span className="text-[var(--muted)]">Cửa sổ (số bình luận gần nhất)</span>
          <input type="number" value={window} onChange={(e) => setWindow(Number(e.target.value))} className="w-36 rounded-lg border border-black/15 px-2 py-1.5" />
        </label>
        <label className="flex flex-col gap-1">
          <span className="text-[var(--muted)]">Tối thiểu</span>
          <input type="number" value={minSamples} onChange={(e) => setMinSamples(Number(e.target.value))} className="w-20 rounded-lg border border-black/15 px-2 py-1.5" />
        </label>
        <button onClick={run} disabled={running} className="rounded-lg bg-[#1659c7] px-3 py-2 font-semibold text-white disabled:opacity-50">
          {running ? "Đang kiểm tra…" : "Chạy kiểm tra drift"}
        </button>
        {msg && <span className="text-[var(--muted)]">{msg}</span>}
      </div>
    </Card>
  );
}

function DemoControls({ onDone }: { onDone: () => void }) {
  const [busy, setBusy] = useState<string | null>(null);
  const [msg, setMsg] = useState<string | null>(null);

  async function pump(count: number, teencode: boolean) {
    setBusy(teencode ? "teen" : "normal");
    setMsg(null);
    const r = await fetch("/api/admin/samples", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ count, teencode }),
    });
    const b = await r.json();
    setBusy(null);
    setMsg(r.ok ? `Đã gửi ${b.ok} bình luận ${b.source === "vihsd" ? "thật từ ViHSD" : "mẫu"} (lỗi ${b.failed}): ${b.labels.CLEAN} bình thường · ${b.labels.OFFENSIVE} thô tục · ${b.labels.HATE} thù ghét` : `Lỗi: ${b.error}`);
    onDone();
  }

  return (
    <Card title="Điều khiển demo">
      <p className="text-xs leading-relaxed text-[var(--muted)]">
        Gửi bình luận thật từ tập test ViHSD (hoặc bản teencode của nó) qua đúng luồng kiểm duyệt. Kịch bản drift: bơm khoảng 60 bình luận teencode, rồi bấm
        <b> Chạy kiểm tra drift</b> với cửa sổ 60. Trạng thái sẽ chuyển sang <b>⚠ Phát hiện trôi dữ liệu</b>.
      </p>
      <div className="mt-3 flex flex-wrap gap-2 text-sm">
        <button onClick={() => pump(20, false)} disabled={!!busy} className="rounded-lg border border-black/15 px-3 py-2 font-medium hover:bg-black/5 disabled:opacity-50">
          {busy === "normal" ? "Đang gửi…" : "Bơm 20 bình luận thường"}
        </button>
        <button onClick={() => pump(60, true)} disabled={!!busy} className="rounded-lg border border-black/15 px-3 py-2 font-medium hover:bg-black/5 disabled:opacity-50">
          {busy === "teen" ? "Đang gửi…" : "Bơm 60 bình luận teencode"}
        </button>
      </div>
      {msg && <p className="mt-2 text-xs text-[var(--muted)]">{msg}</p>}
    </Card>
  );
}

function NewPost({ onDone }: { onDone: () => void }) {
  const [title, setTitle] = useState("");
  const [body, setBody] = useState("");
  const [emoji, setEmoji] = useState("📝");
  async function submit(e: React.FormEvent) {
    e.preventDefault();
    const r = await fetch("/api/posts", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ title, body, emoji }) });
    if (r.ok) {
      setTitle("");
      setBody("");
      onDone();
    }
  }
  return (
    <Card title="Đăng bài review mới">
      <form onSubmit={submit} className="space-y-2 text-sm">
        <div className="flex gap-2">
          <input value={emoji} onChange={(e) => setEmoji(e.target.value)} className="w-14 rounded-lg border border-black/15 px-2 py-2 text-center" aria-label="Biểu tượng" />
          <input value={title} onChange={(e) => setTitle(e.target.value)} placeholder="Tiêu đề, ví dụ: Review thư viện Tạ Quang Bửu" className="flex-1 rounded-lg border border-black/15 px-3 py-2" />
        </div>
        <textarea value={body} onChange={(e) => setBody(e.target.value)} rows={3} placeholder="Nội dung bài viết…" className="w-full rounded-lg border border-black/15 px-3 py-2" />
        <button disabled={!title.trim() || !body.trim()} className="rounded-lg bg-[#1659c7] px-3 py-2 font-semibold text-white disabled:opacity-40">
          Đăng bài
        </button>
      </form>
    </Card>
  );
}

export default function AdminPage() {
  const [s, setS] = useState<AdminStats | null>(null);
  const load = useCallback(() => {
    fetch("/api/admin/stats", { cache: "no-store" }).then((r) => r.json()).then(setS);
  }, []);
  useEffect(() => {
    load();
    const t = setInterval(load, 5000);
    return () => clearInterval(t);
  }, [load]);

  if (!s) return <main className="mx-auto max-w-6xl p-6 text-sm text-[var(--muted)]">Đang tải…</main>;
  const prod = s.moderation.model?.production;
  const health = s.moderation.health;

  return (
    <main className="mx-auto max-w-6xl space-y-4 px-4 py-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold">Bảng điều khiển MLOps</h1>
          <p className="text-sm text-[var(--muted)]">Theo dõi mô hình kiểm duyệt đang chạy, chất lượng dữ liệu và phản hồi của người dùng</p>
        </div>
        <div className="flex gap-2 text-sm">
          {[
            ["Grafana", s.links.grafana],
            ["Prometheus", s.links.prometheus],
            ["API docs", s.links.apiDocs],
          ].map(([name, href]) => (
            <a key={name} href={href} target="_blank" rel="noreferrer" className="rounded-lg border border-black/15 bg-white px-3 py-2 font-medium hover:bg-black/5">
              {name} ↗
            </a>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
        <StatTile label="Mô hình production" value={prod ? shortModel(prod.run_id) : "base zero-shot"} sub={prod ? `promote ${timeAgo(prod.promoted_at)} · macro-F1 ${prod.metrics.mean_macro_f1?.toFixed(3) ?? "-"}` : s.moderation.model?.base_model} />
        <StatTile
          label="Dịch vụ kiểm duyệt"
          value={health ? (health.vllm ? "✓ Hoạt động" : "⚠ Suy giảm") : "✕ Mất kết nối"}
          sub={health ? `vLLM ${health.vllm ? "OK" : "lỗi"} · dự phòng TF-IDF ${health.fallback ? "sẵn sàng" : "không có"}` : "Không gọi được API"}
        />
        <StatTile label="Bình luận đã kiểm duyệt" value={s.totals.comments.toLocaleString("vi-VN")} sub={`${s.totals.fallback} lần dùng mô hình dự phòng`} />
        <StatTile label="Độ trễ kiểm duyệt" value={s.latency.p50 !== null ? `${Math.round(s.latency.p50)} ms` : "-"} sub={s.latency.p95 !== null ? `p50 · p95 ${Math.round(s.latency.p95)} ms (${s.latency.n} gần nhất)` : "p50"} />
        <StatTile label="Người dùng báo nhãn sai" value={s.totals.feedback} sub="dùng cho lần huấn luyện lại" />
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <Card title="Phân phối nhãn AI gán">
          <LabelDistribution byLabel={s.totals.byLabel} />
          {s.byModel.length > 0 && (
            <p className="mt-3 text-xs text-[var(--muted)]">
              Theo phiên bản mô hình: {s.byModel.map((m) => `${shortModel(m.model_version)} (${m.n})`).join(" · ")}
            </p>
          )}
        </Card>
        <DriftPanel drift={s.moderation.drift} onRan={load} />
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <DemoControls onDone={load} />
        <Card title="Human-in-the-loop: nhãn do người dùng sửa">
          {s.feedback.length === 0 ? (
            <p className="text-sm text-[var(--muted)]">Chưa có báo cáo. Người dùng bấm ⚑ ở bảng tin để sửa nhãn.</p>
          ) : (
            <ul className="max-h-64 space-y-2 overflow-auto text-sm">
              {s.feedback.map((f) => (
                <li key={f.id} className="border-b border-[var(--hairline)] pb-2">
                  <div className="truncate">{f.text}</div>
                  <div className="mt-1 flex items-center gap-1.5 text-xs text-[var(--muted)]">
                    <LabelBadge label={f.predicted} /> → <LabelBadge label={f.corrected} /> · {timeAgo(f.created_at)}
                  </div>
                </li>
              ))}
            </ul>
          )}
          <p className="mt-3 text-xs text-[var(--muted)]">
            Lần chạy <code>make retrain</code> tiếp theo sẽ tự gộp các nhãn này vào tập huấn luyện (<code>data.use_feedback=true</code>).
          </p>
        </Card>
      </div>

      <NewPost onDone={load} />

      <Card title="Hàng đợi kiểm duyệt (50 bình luận mới nhất, gồm cả nội dung bị ẩn)">
        <div className="overflow-x-auto">
          <table className="w-full min-w-[720px] text-xs">
            <thead className="text-left text-[var(--muted)]">
              <tr>
                <th className="whitespace-nowrap py-1.5 pr-2 font-medium">Thời gian</th>
                <th className="whitespace-nowrap py-1.5 pr-2 font-medium">Người viết</th>
                <th className="whitespace-nowrap py-1.5 pr-2 font-medium">Nội dung</th>
                <th className="whitespace-nowrap py-1.5 pr-2 font-medium">Nhãn AI</th>
                <th className="whitespace-nowrap py-1.5 pr-3 text-right font-medium">Độ trễ</th>
                <th className="whitespace-nowrap py-1.5 pr-2 font-medium">Mô hình</th>
                <th className="whitespace-nowrap py-1.5 pr-2 font-medium">Người dùng sửa</th>
              </tr>
            </thead>
            <tbody>
              {s.recent.map((c) => (
                <tr key={c.id} className="border-t border-[var(--hairline)] align-top">
                  <td className="whitespace-nowrap py-1.5 pr-2 text-[var(--muted)]">{timeAgo(c.created_at)}</td>
                  <td className="whitespace-nowrap py-1.5 pr-2">{c.author}</td>
                  <td className="py-1.5 pr-2">{c.text}</td>
                  <td className="py-1.5 pr-2"><LabelBadge label={c.label} /></td>
                  <td className="whitespace-nowrap py-1.5 pr-3 text-right tabular-nums">{Math.round(c.latency_ms)} ms</td>
                  <td className="whitespace-nowrap py-1.5 pr-2 text-[var(--muted)]">{c.source === "llm" ? shortModel(c.model_version) : "TF-IDF"}</td>
                  <td className="py-1.5">{c.reported ? <LabelBadge label={c.reported} /> : ""}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </main>
  );
}
