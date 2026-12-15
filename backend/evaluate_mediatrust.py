import json
import time
from pathlib import Path

# Apne backend function ke hisaab se is import/call ko adjust karo:
# Example: from ml_pipeline import analyze_media
from ml_pipeline import analyze_clipping

def call_pipeline(text: str = "", image_path: str | None = None) -> dict:
    image_bytes = Path(image_path).read_bytes() if image_path else None
    filename = Path(image_path).name if image_path else None

    result = analyze_clipping(
        text=text,
        image_bytes=image_bytes,
        filename=filename
    )

    return result.dict()


def main():
    # Apne local dataset se chhota test sample rakho:
    # Har item: {"text": "...", "image": None ya "sample.png", "label": "FAKE" ya "TRUE" ya None}
    samples = [
        {"text": "Breaking news claim sample 1", "image": None, "label": "FAKE"},
        {"text": "Official policy announcement sample 2", "image": None, "label": "TRUE"},
    ]

    latencies_ms = []
    scores = []
    tiers = {"LOW RISK": 0, "MEDIUM RISK": 0, "HIGH RISK": 0}
    correct = 0
    labeled_count = 0

    for item in samples:
        t0 = time.perf_counter()
        result = call_pipeline(text=item.get("text", ""), image_path=item.get("image"))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        # Result dictionary se threat index aur tier nikaalo (keys apne schema se match karo)
        score = float(result.get("threat_index", result.get("risk_score", 0.0)))
        tier = str(result.get("risk_tier", result.get("tier", "LOW RISK"))).upper()
        scores.append(score)

        if "HIGH" in tier:
            tiers["HIGH RISK"] += 1
        elif "MEDIUM" in tier:
            tiers["MEDIUM RISK"] += 1
        else:
            tiers["LOW RISK"] += 1

        # Agar text label diya hai toh simple accuracy check
        expected = item.get("label")
        pred_label = str(result.get("label", result.get("verdict", ""))).upper()
        if expected:
            labeled_count += 1
            if expected.upper() in pred_label:
                correct += 1

    avg_latency = sum(latencies_ms) / max(1, len(latencies_ms))
    avg_score = sum(scores) / max(1, len(scores))
    acc = (correct / labeled_count * 100.0) if labeled_count else None

    summary = {
        "total_samples": len(samples),
        "avg_latency_ms": round(avg_latency, 2),
        "avg_threat_index": round(avg_score, 2),
        "tier_counts": tiers,
        "text_accuracy_pct": round(acc, 2) if acc is not None else "N/A",
    }

    Path("eval_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()