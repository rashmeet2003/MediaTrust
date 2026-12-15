import json
import os
from pathlib import Path
from typing import List, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def _load_dotenv_if_present():
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and not os.getenv(k):
            os.environ[k] = v


_load_dotenv_if_present()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_EXPLAINER_MODEL", "gpt-6-luna").strip()
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
OPENAI_TIMEOUT = float(os.getenv("OPENAI_TIMEOUT", "10.0"))


def _call_openai_explainer(evidence_bundle: dict) -> Tuple[str, List[str]]:
    system_prompt = (
        "You are a friendly, sharp human fact-checking assistant inside MediaTrust. "
        "Explain what you see in plain, natural, everyday human language—like a smart colleague "
        "walking someone through why a post or image looks trustworthy, suspicious, or needs a closer look.\n\n"
        "How to write like a real human:\n"
        "- Sound natural and conversational, never like a machine log or academic paper.\n"
        "- Do NOT say robotic phrases like 'Fine-tuned RoBERTa evaluated the phrasing' or dump raw internal numbers unless helpful.\n"
        "- Never treat a short label or event title (like 'Sagan Ceremony') as a full news claim unless it actually makes a factual claim.\n"
        "- If an image has no camera metadata (EXIF) or looks like an illustration/graphic/AI art, explain simply that it lacks original camera proof and could be edited, AI-made, or from social media.\n"
        "- If a dataset match is loosely related or off-topic, say plainly that no reliable match turned up rather than forcing an unrelated quote.\n"
        "- Keep 'verdict_headline' to 1 natural sentence, and 'explanations' to 3 to 4 short, clear, human points.\n"
        "- Return ONLY valid JSON: {\"verdict_headline\": \"...\", \"explanations\": [\"...\", \"...\"]}"
    )

    user_prompt = (
        "Look at this submission and its signals, and explain it naturally in JSON:\n"
        + json.dumps(evidence_bundle, indent=2, ensure_ascii=False)
    )

    url = f"{OPENAI_BASE_URL}/chat/completions"
    payload = {
        "model": OPENAI_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "response_format": {"type": "json_object"},
        "max_tokens": 350,
        "temperature": 0.4,
    }

    req = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {OPENAI_API_KEY}",
        },
        method="POST",
    )

    try:
        with urlopen(req, timeout=OPENAI_TIMEOUT) as resp:
            raw = json.loads(resp.read().decode("utf-8", errors="ignore"))
    except HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="ignore")[:220]
        except Exception:
            pass
        raise RuntimeError(f"OpenAI HTTP {exc.code}: {err_body or exc.reason}") from exc
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(f"OpenAI network error: {exc}") from exc

    choices = raw.get("choices") or []
    if not choices:
        raise ValueError("OpenAI returned no choices")

    content = ((choices[0].get("message") or {}).get("content") or "").strip()
    if not content:
        raise ValueError("OpenAI returned empty content")

    parsed = json.loads(content)
    headline = str(parsed.get("verdict_headline", "")).strip()
    bullets = [str(x).strip() for x in (parsed.get("explanations") or []) if str(x).strip()]

    if not headline or not bullets:
        raise ValueError("OpenAI JSON missing verdict_headline or explanations")

    return headline, bullets


def _dynamic_fallback(evidence_bundle: dict) -> Tuple[str, List[str]]:
    claim = (evidence_bundle.get("claim_text") or "").strip()
    short_claim = claim[:90] + ("..." if len(claim) > 90 else "")
    risk_tier = evidence_bundle.get("risk_tier", "MEDIUM RISK")
    ds = evidence_bundle.get("dataset_match") or {}
    img = evidence_bundle.get("image_signals") or {}

    bullets: List[str] = []

    if img.get("has_image"):
        if img.get("ocr_text"):
            bullets.append(f'The image has the text "{img["ocr_text"][:90]}" written on it.')
        if img.get("likely_ai"):
            bullets.append(
                "The visual texture and lack of camera details look closer to a graphic, illustration, or AI-generated image than a real photo."
            )
        elif not img.get("exif_present"):
            bullets.append(
                "There is no original camera info attached to this picture, which usually happens with screenshots, edits, or forwarded images."
            )
        else:
            bullets.append(
                f'The image keeps original device details ({img.get("device_label") or "camera metadata"}), which is a good sign for origin tracking.'
            )

        if img.get("clip_similarity") is not None and img["clip_similarity"] < 0.25:
            bullets.append(
                "The written caption and the picture don't seem to match the same scene, which often points to recycled or out-of-context posts."
            )

    sim = float(ds.get("similarity") or 0.0)
    if ds.get("matched") and sim >= 0.65:
        bullets.append(
            f'This sounds similar to an entry in our past records ({ds.get("source_dataset") or "archive"}), so it is worth double-checking the original context.'
        )
    elif claim and len(claim.split()) >= 4:
        bullets.append(
            "We didn't find a strong match for this exact statement in our saved fact-check records, so treat it cautiously until verified."
        )
    elif claim:
        bullets.append(
            f'"{short_claim}" looks more like a short label or title than a full news claim on its own.'
        )

    if not bullets:
        bullets.append("There isn't enough verifiable context here to confirm whether this is real or misleading.")

    if risk_tier == "HIGH RISK":
        if img.get("has_image") and not claim:
            headline = "This image raises strong red flags and shouldn't be taken at face value as real news."
        else:
            headline = f'"{short_claim}" looks risky and needs careful verification before you trust or share it.'
    elif risk_tier == "MEDIUM RISK":
        headline = f'There are mixed clues around "{short_claim or "this upload"}", so check a trusted source first.'
    else:
        headline = f'Nothing major looks off about "{short_claim or "this submission"}", though basic verification is always smart.'

    return headline, bullets[:4]


def generate_dynamic_explanation(evidence_bundle: dict) -> Tuple[str, List[str]]:
    api_key = os.getenv("OPENAI_API_KEY", OPENAI_API_KEY).strip()
    if api_key and api_key.startswith("sk-"):
        try:
            return _call_openai_explainer(evidence_bundle)
        except Exception as exc:
            print(f"[MediaTrust XAI fallback]: {exc}")
    return _dynamic_fallback(evidence_bundle)