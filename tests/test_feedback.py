import json

from vitoxic.config import load_cfg
from vitoxic.data import feedback
from vitoxic.data.io import load_training_frame


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")


def test_majority_vote_and_invalid_rows(tmp_path):
    p = tmp_path / "feedback.jsonl"
    _write(p, [
        {"ts": "1", "text": "ko bik j", "predicted": "CLEAN", "corrected": "OFFENSIVE"},
        {"ts": "2", "text": "ko bik j", "predicted": "CLEAN", "corrected": "OFFENSIVE"},
        {"ts": "3", "text": "ko bik j", "predicted": "CLEAN", "corrected": "HATE"},
        {"ts": "4", "text": "hay", "predicted": "HATE", "corrected": "CLEAN"},
        {"ts": "5", "text": "x", "predicted": "CLEAN", "corrected": "SPAM"},
    ])
    df = feedback.load_feedback(p).set_index("text")
    assert df.loc["ko bik j", "label"] == "OFFENSIVE" and df.loc["ko bik j", "n_reports"] == 3
    assert df.loc["hay", "label"] == "CLEAN" and "x" not in df.index


def test_feedback_joins_training_frame(project):
    _write(project / "logs" / "feedback.jsonl",
           [{"ts": "1", "text": "ngu vl", "predicted": "CLEAN", "corrected": "OFFENSIVE"}])
    feedback.main()
    cfg = load_cfg()
    df = load_training_frame(cfg)
    assert (df["source"] == "user_feedback").sum() == 1
    assert len(load_training_frame(load_cfg(["data.use_feedback=false"]))) == len(df) - 1
