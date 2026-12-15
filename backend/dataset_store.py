import csv
import json
import os
import joblib
from pathlib import Path
import sys
from typing import List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Allow large article fields in WELFake_Dataset.csv (especially on 64-bit Windows)
_limit = sys.maxsize
while True:
    try:
        csv.field_size_limit(_limit)
        break
    except OverflowError:
        _limit = int(_limit / 10)

DATA_DIR = Path(os.getenv("DATASET_DIR", Path(__file__).resolve().parent / "data"))
DATASET_MATCH_THRESHOLD = float(os.getenv("DATASET_MATCH_THRESHOLD", "0.60"))
MAX_RECORDS_PER_FILE = int(os.getenv("MAX_RECORDS_PER_FILE", "25000"))

FALSE_EXACT = {
    "false", "pants-fire", "pants on fire", "pants_fire",
    "mostly-false", "mostly false", "mostly_false",
    "fake", "0", "0.0", "unreliable", "hoax", "misleading"
}
TRUE_EXACT = {
    "true", "mostly-true", "mostly true", "mostly_true",
    "real", "1", "1.0", "reliable", "legitimate"
}

TEXT_KEYS = (
    "statement", "claim", "text", "title", "headline",
    "content", "body", "article", "news", "tweet", "post"
)
LABEL_KEYS = (
    "verdict", "label", "rating", "class", "target", "is_fake", "status"
)


class DatasetStore:
    def __init__(self, data_dir: Path = DATA_DIR):
        self.data_dir = data_dir
        self.records: List[dict] = []
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.matrix = None
        self._loaded = False

    def classify_label(self, raw_label: str, filename_hint: str = "") -> Optional[Tuple[str, int]]:
        val = (raw_label or "").strip().lower()
        if val in FALSE_EXACT or any(k in val for k in ("pants", "fake", "false", "hoax", "unreliable")):
            return ("FALSE_CLAIM", 0)
        if val in TRUE_EXACT or val == "true" or any(k in val for k in ("real", "mostly-true", "mostly true", "reliable")):
            return ("TRUE_CLAIM", 1)
        if any(k in val for k in ("half-true", "half true", "barely-true", "barely true", "half", "barely")):
            return ("MIXED_OR_OTHER", 0)

        hint = (filename_hint or "").lower()
        if "fake" in hint:
            return ("FALSE_CLAIM", 0)
        if "true" in hint or "real" in hint:
            return ("TRUE_CLAIM", 1)

        return None

    def _add_record(self, text: str, label: str, source: str, file_count: int, filename_hint: str = "") -> int:
        if file_count >= MAX_RECORDS_PER_FILE:
            return file_count

        clean_text = " ".join((text or "").split()).strip()
        if len(clean_text) < 8:
            return file_count
        if len(clean_text) > 4000:
            clean_text = clean_text[:4000]

        parsed = self.classify_label(label, filename_hint=filename_hint)
        if parsed is None:
            return file_count

        norm_label, binary_label = parsed
        self.records.append(
            {
                "text": clean_text,
                "raw_label": (label or "").strip() or ("FAKE" if binary_label == 0 else "REAL"),
                "norm_label": norm_label,
                "binary_label": binary_label,
                "source": source,
            }
        )
        return file_count + 1

    def _extract_text_and_label(self, row_dict: dict) -> Tuple[str, str]:
        lowered = {
            str(k).strip().lower(): v
            for k, v in row_dict.items()
            if k is not None and v is not None
        }

        text_parts = []
        for key in TEXT_KEYS:
            val = lowered.get(key)
            if val is not None and str(val).strip():
                text_parts.append(str(val).strip())
                if key in ("statement", "claim", "text", "content", "body", "article", "news", "tweet", "post"):
                    break

        combined_text = " — ".join(dict.fromkeys(text_parts))

        label_val = ""
        for key in LABEL_KEYS:
            val = lowered.get(key)
            if val is not None and str(val).strip():
                label_val = str(val).strip()
                break

        return combined_text, label_val

    def _load_json_or_jsonl(self, path: Path) -> int:
        count = 0
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            first_char = f.read(1)
            f.seek(0)

            if first_char == "[":
                try:
                    data = json.load(f)
                except json.JSONDecodeError:
                    data = []
                if isinstance(data, list):
                    for obj in data:
                        if count >= MAX_RECORDS_PER_FILE:
                            break
                        if isinstance(obj, dict):
                            txt, lbl = self._extract_text_and_label(obj)
                            src = str(obj.get("statement_source") or obj.get("source") or path.name)
                            count = self._add_record(txt, lbl, src, count, filename_hint=path.name)
                return count

            for line in f:
                if count >= MAX_RECORDS_PER_FILE:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    txt, lbl = self._extract_text_and_label(obj)
                    src = str(obj.get("statement_source") or obj.get("source") or path.name)
                    count = self._add_record(txt, lbl, src, count, filename_hint=path.name)
        return count

    def _load_file(self, path: Path):
        suffix = path.suffix.lower()
        count = 0

        if suffix in {".json", ".jsonl"}:
            self._load_json_or_jsonl(path)

        elif suffix in {".csv", ".tsv"}:
            delimiter = "\t" if suffix == ".tsv" else ","
            with path.open("r", encoding="utf-8", errors="ignore", newline="") as f:
                first_line = f.readline()
                f.seek(0)
                first_cells = next(csv.reader([first_line], delimiter=delimiter), [])

                looks_like_headerless_liar = (
                    len(first_cells) >= 3
                    and str(first_cells[1]).strip().lower() in FALSE_EXACT | TRUE_EXACT | {"half-true", "barely-true"}
                )

                if looks_like_headerless_liar:
                    raw_reader = csv.reader(f, delimiter=delimiter)
                    for cols in raw_reader:
                        if count >= MAX_RECORDS_PER_FILE:
                            break
                        if len(cols) >= 3:
                            count = self._add_record(cols[2], cols[1], path.name, count, filename_hint=path.name)
                else:
                    reader = csv.DictReader(f, delimiter=delimiter)
                    for row in reader:
                        if count >= MAX_RECORDS_PER_FILE:
                            break
                        txt, lbl = self._extract_text_and_label(row)
                        src = str(row.get("statement_source") or row.get("source") or path.name)
                        count = self._add_record(txt, lbl, src, count, filename_hint=path.name)

    def load_if_needed(self):
        if self._loaded:
            return
        self._loaded = True
        if not self.data_dir.exists():
            return

        cache_path = self.data_dir / ".tfidf_cache.joblib"
        if cache_path.exists():
            try:
                cached = joblib.load(cache_path)
                self.records = cached["records"]
                self.vectorizer = cached["vectorizer"]
                self.matrix = cached["matrix"]
                return
            except Exception:
                pass

        supported = {".csv", ".tsv", ".json", ".jsonl"}
        files = [
            p for p in sorted(self.data_dir.rglob("*"))
            if p.is_file() and p.suffix.lower() in supported
        ]
        for file_path in files:
            self._load_file(file_path)

        if self.records:
            corpus = [r["text"] for r in self.records]
            self.vectorizer = TfidfVectorizer(stop_words="english", max_features=15000)
            self.matrix = self.vectorizer.fit_transform(corpus)
            try:
                joblib.dump(
                    {"records": self.records, "vectorizer": self.vectorizer, "matrix": self.matrix},
                    cache_path,
                    compress=3,
                )
            except Exception:
                pass

    def get_training_samples(self) -> List[dict]:
        self.load_if_needed()

        return [
        {
            "text": record["text"],
            "label": int(record["binary_label"])
        }
        for record in self.records
        if record.get("norm_label") in {"FALSE_CLAIM", "TRUE_CLAIM"}
    ]

    def find_similar_claim(self, query_text: str, threshold: float = DATASET_MATCH_THRESHOLD) -> Optional[dict]:
        self.load_if_needed()
        if not self.records or self.vectorizer is None or self.matrix is None or not query_text.strip():
            return None

        q_vec = self.vectorizer.transform([query_text])
        sims = cosine_similarity(q_vec, self.matrix).ravel()
        best_idx = int(np.argmax(sims))
        best_score = float(sims[best_idx])

        if best_score < threshold:
            return None

        match = dict(self.records[best_idx])
        match["similarity"] = round(best_score, 4)
        return match


_store = DatasetStore()


def check_dataset_reference(text: str) -> dict:
    match = _store.find_similar_claim(text)
    if not match:
        return {
            "matched": False,
            "score_floor": 0.0,
            "explanation": None,
        }

    sim_pct = round(match["similarity"] * 100, 1)
    snippet = match["text"][:140] + ("..." if len(match["text"]) > 140 else "")

    if match["norm_label"] == "FALSE_CLAIM":
        return {
            "matched": True,
            "score_floor": 65.0,
            "explanation": (
                f'Dataset match ({sim_pct}% similarity) found a similar claim labeled "{match["raw_label"]}" '
                f'({match["source"]}): "{snippet}".'
            ),
        }

    if match["norm_label"] == "TRUE_CLAIM":
        return {
            "matched": True,
            "score_floor": 0.0,
            "explanation": (
                f'Dataset match ({sim_pct}% similarity) found a similar claim labeled "{match["raw_label"]}" '
                f'({match["source"]}): "{snippet}".'
            ),
        }

    return {
        "matched": True,
        "score_floor": 45.0,
        "explanation": (
            f'Dataset match ({sim_pct}% similarity) found a mixed/nuanced reference labeled "{match["raw_label"]}" '
            f'({match["source"]}): "{snippet}".'
        ),
    }