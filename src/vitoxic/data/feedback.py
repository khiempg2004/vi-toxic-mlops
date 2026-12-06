"""Human-in-the-loop: biến nhãn do người dùng sửa (logs/feedback.jsonl) thành dữ liệu huấn luyện.

Mỗi dòng feedback: {"ts", "text", "predicted", "corrected", "model_version", ...}.
Cùng một bình luận bị báo nhiều lần -> lấy nhãn được chọn nhiều nhất (hoà thì lấy lần gần nhất).

Chạy: python -m vitoxic.data.feedback
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from vitoxic.config import cfg_path, load_cfg
from vitoxic.labels import LABELS, normalize_text


def feedback_log(cfg) -> Path:
    return cfg_path(cfg, "logs_dir") / "feedback.jsonl"


def feedback_parquet(cfg) -> Path:
    return cfg_path(cfg, "processed_dir") / "feedback.parquet"


def load_feedback(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["text", "label", "n_reports"])
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("corrected") in LABELS and str(r.get("text", "")).strip():
                rows.append({"text": normalize_text(r["text"]), "label": r["corrected"], "ts": r.get("ts", "")})
    if not rows:
        return pd.DataFrame(columns=["text", "label", "n_reports"])
    df = pd.DataFrame(rows).sort_values("ts")
    votes = df.groupby(["text", "label"]).agg(n=("label", "size"), last=("ts", "max")).reset_index()
    best = votes.sort_values(["n", "last"]).groupby("text").tail(1)
    counts = df.groupby("text").size().rename("n_reports")
    return best[["text", "label"]].merge(counts, on="text").reset_index(drop=True)


def main(overrides: list[str] | None = None) -> pd.DataFrame:
    cfg = load_cfg(overrides)
    df = load_feedback(feedback_log(cfg))
    out = feedback_parquet(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"{len(df)} bình luận có nhãn sửa -> {out}")
    if len(df):
        print(df["label"].value_counts().to_dict())
    return df


if __name__ == "__main__":
    main(sys.argv[1:])
