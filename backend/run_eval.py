import json
import os
import sys
import time
from pathlib import Path
import pandas as pd

for env_key in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "LLM_API_KEY"):
    os.environ.pop(env_key, None)

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient
from main import app

client = TestClient(app)


def run_api(text: str = "", image_path: str | None = None) -> dict:
    data = {"text": text} if text else {}
    files = {}
    fh = None
    try:
        if image_path:
            p = Path(image_path)
            fh = p.open("rb")
            files["image"] = (p.name, fh, "image/jpeg")
        resp = client.post("/api/analyze", data=data, files=files if files else None)
        resp.raise_for_status()
        return resp.json()
    finally:
        if fh is not None:
            fh.close()


def load_test_samples(limit_per_class: int = 15):
    samples = []
    search_roots = [Path.cwd(), BACKEND_DIR, BACKEND_DIR.parent]
    seen_csvs = set()

    for root in search_roots:
        for sub in ("datasets", "data", "."):
            base = root / sub if sub != "." else root
            if not base.exists():
                continue
            for csv_path in sorted(base.rglob("*.csv")):
                resolved = csv_path.resolve()
                if resolved in seen_csvs or csv_path.name == "eval_results.json":
                    continue
                seen_csvs.add(resolved)
                try:
                    df = pd.read_csv(csv_path)
                except Exception:
                    continue

                cols = {c.lower(): c for c in df.columns}
                text_col = next((cols[k] for k in ("statement", "claim", "title", "text") if k in cols), None)
                label_col = next((cols[k] for k in ("label", "verdict", "target") if k in cols), None)
                if not text_col or not label_col:
                    continue

                for _, row in df[[text_col, label_col]].dropna().iterrows():
                    txt = str(row[text_col]).strip()
                    raw_lbl = str(row[label_col]).strip().lower()
                    if len(txt) < 20:
                        continue
                    if raw_lbl in ("1", "fake", "false", "pants-fire", "mostly-false"):
                        lbl = "FAKE"
                    elif raw_lbl in ("0", "true", "real", "mostly-true"):
                        lbl = "TRUE"
                    else:
                        continue
                    samples.append({"text": txt, "label": lbl, "source": csv_path.name})

    fake_samples = [s for s in samples if s["label"] == "FAKE"][:limit_per_class]
    true_samples = [s for s in samples if s["label"] == "TRUE"][:limit_per_class]
    return fake_samples + true_samples


def metrics_at_threshold(records, thresh: float):
    tp = fp = tn = fn = 0
    for r in records:
        pred_fake = r["score"] >= thresh
        actual_fake = r["actual_fake"]
        if pred_fake and actual_fake:
            tp += 1
        elif pred_fake and not actual_fake:
            fp += 1
        elif not pred_fake and not actual_fake:
            tn += 1
        else:
            fn += 1
    total = max(1, len(records))
    acc = round((tp + tn) / total * 100.0, 2)
    prec = round(tp / max(1, tp + fp) * 100.0, 2)
    rec = round(tp / max(1, tp + fn) * 100.0, 2)
    f1 = round((2 * prec * rec) / max(1e-6, prec + rec), 2)
    return {"threshold": thresh, "accuracy_pct": acc, "precision_pct": prec, "recall_pct": rec, "f1_score_pct": f1}


def main():
    print("Warming up pipeline...")
    t_cold0 = time.perf_counter()
    _ = run_api(text="Warm up check for MediaTrust.")
    cold_start_ms = round((time.perf_counter() - t_cold0) * 1000.0, 2)

    samples = load_test_samples(limit_per_class=15)
    if not samples:
        samples = [
            {"text": "Breaking: Government secretly bans all digital payments starting midnight.", "label": "FAKE"},
            {"text": "Reserve Bank of India releases annual monetary policy review report.", "label": "TRUE"},
            {"text": "Scientists confirm drinking salt water cures all viral infections overnight.", "label": "FAKE"},
            {"text": "ISRO announces launch window for upcoming Earth observation satellite.", "label": "TRUE"},
        ]

    latencies = []
    records = []
    tiers = {"LOW RISK": 0, "MEDIUM RISK": 0, "HIGH RISK": 0}
    scores_fake, scores_true = [], []

    for idx, item in enumerate(samples, start=1):
        t0 = time.perf_counter()
        res = run_api(text=item["text"])
        dt = (time.perf_counter() - t0) * 1000.0
        latencies.append(dt)

        score = float(res.get("threat_index", 0.0) or 0.0)
        tier = str(res.get("risk_tier", "LOW RISK")).upper()
        if "HIGH" in tier:
            tiers["HIGH RISK"] += 1
        elif "MEDIUM" in tier:
            tiers["MEDIUM RISK"] += 1
        else:
            tiers["LOW RISK"] += 1

        actual_fake = item["label"] == "FAKE"
        records.append({"score": score, "actual_fake": actual_fake})
        if actual_fake:
            scores_fake.append(score)
        else:
            scores_true.append(score)
        print(f"[{idx}/{len(samples)}] {item['label']} -> threat_index={score} ({round(dt, 1)} ms)")

    sweep = [metrics_at_threshold(records, th) for th in (25.0, 30.0, 32.0, 35.0, 40.0, 45.0, 50.0)]
    best = max(sweep, key=lambda m: (m["f1_score_pct"], m["accuracy_pct"]))

    report = {
        "evaluated_samples": len(samples),
        "cold_start_ms": cold_start_ms,
        "avg_inference_ms": round(sum(latencies) / max(1, len(latencies)), 2),
        "best_threshold_metrics": best,
        "threshold_sweep": sweep,
        "avg_threat_index_fake": round(sum(scores_fake) / max(1, len(scores_fake)), 2),
        "avg_threat_index_true": round(sum(scores_true) / max(1, len(scores_true)), 2),
        "tier_distribution": tiers,
    }

    (BACKEND_DIR / "eval_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nFINAL RESULTS:")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
