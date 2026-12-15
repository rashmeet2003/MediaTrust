import io
import os
from pathlib import Path
from typing import Optional

import easyocr
import numpy as np
from PIL import ExifTags, Image, ImageFilter
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, CLIPModel, CLIPProcessor

from dataset_store import check_dataset_reference
from schemas import AnalysisResponse
from xai_explainer import generate_dynamic_explanation

BASE_DIR = Path(__file__).resolve().parent
FINE_TUNED_DIR = BASE_DIR / "models" / "roberta-mediatrust"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEFAULT_ROBERTA_MODEL = (
    str(FINE_TUNED_DIR)
    if (FINE_TUNED_DIR / "config.json").exists()
    else "hamzab/roberta-fake-news-classification"
)
ROBERTA_MODEL_NAME = os.getenv("ROBERTA_MODEL_NAME", DEFAULT_ROBERTA_MODEL)
CLIP_MODEL_NAME = os.getenv("CLIP_MODEL_NAME", "openai/clip-vit-base-patch32")
OOC_THRESHOLD = float(os.getenv("OOC_THRESHOLD", "0.25"))

_roberta_tokenizer = None
_roberta_model = None
_clip_model = None
_clip_processor = None
_ocr_reader = None


def get_roberta():
    global _roberta_tokenizer, _roberta_model
    if _roberta_model is None:
        _roberta_tokenizer = AutoTokenizer.from_pretrained(ROBERTA_MODEL_NAME)
        _roberta_model = AutoModelForSequenceClassification.from_pretrained(ROBERTA_MODEL_NAME).to(DEVICE)
        _roberta_model.eval()
    return _roberta_tokenizer, _roberta_model


def get_clip():
    global _clip_model, _clip_processor
    if _clip_model is None:
        _clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
        _clip_model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(DEVICE)
        _clip_model.eval()
    return _clip_processor, _clip_model


def get_ocr():
    global _ocr_reader
    if _ocr_reader is None:
        _ocr_reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available())
    return _ocr_reader


def extract_text_from_image(image: Image.Image) -> str:
    reader = get_ocr()
    results = reader.readtext(np.array(image), detail=0)
    return " ".join(results).strip()


def run_roberta_inference(text: str) -> dict:
    tokenizer, model = get_roberta()
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(DEVICE)

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0]
        conf, pred_idx = torch.max(probs, dim=-1)

    raw_label = model.config.id2label.get(pred_idx.item(), str(pred_idx.item())).upper()
    is_fake = "FAKE" in raw_label or raw_label == "LABEL_0"
    confidence = float(conf.item())

    lexical_score = (
        round(72.0 *  confidence, 2)
        if is_fake
        else round(14.0 * (2.0 - confidence), 2)
    )

    return {
        "label": "FAKE" if is_fake else "TRUE",
        "confidence": round(confidence, 4),
        "lexical_score": lexical_score,
    }


def extract_exif_metadata(image: Image.Image) -> dict:
    raw_exif = image.getexif()
    if not raw_exif:
        return {}
    return {
        ExifTags.TAGS.get(tag_id, str(tag_id)): str(val)
        for tag_id, val in raw_exif.items()
    }


def analyze_ai_image_signals(image: Image.Image, exif_present: bool) -> dict:
    resized = image.resize((512, 512)).convert("RGB")
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    blurred = np.asarray(resized.filter(ImageFilter.GaussianBlur(radius=1.5)), dtype=np.float32) / 255.0

    residual = np.abs(arr - blurred)
    hf_mean = float(np.mean(residual))
    hf_std = float(np.std(residual))

    r_ch = arr[:, :, 0].ravel()
    g_ch = arr[:, :, 1].ravel()
    if np.std(r_ch) > 1e-6 and np.std(g_ch) > 1e-6:
        rg_corr = float(np.corrcoef(r_ch, g_ch)[0, 1])
    else:
        rg_corr = 0.0

    ai_score = 0.0
    if not exif_present:
        ai_score += 0.35
    if hf_mean < 0.014 and hf_std < 0.018:
        ai_score += 0.40
    if rg_corr > 0.94:
        ai_score += 0.20

    ai_likelihood = min(0.95, round(ai_score, 2))
    return {
        "likely_ai": ai_likelihood >= 0.55,
        "ai_likelihood": ai_likelihood,
    }


def compute_clip_similarity(text: str, image: Image.Image) -> float:
    processor, model = get_clip()
    inputs = processor(
        text=[text],
        images=[image],
        return_tensors="pt",
        padding=True,
        truncation=True,
    ).to(DEVICE)

    with torch.no_grad():
        outputs = model(**inputs)
        img_embeds = outputs.image_embeds / outputs.image_embeds.norm(dim=-1, keepdim=True)
        txt_embeds = outputs.text_embeds / outputs.text_embeds.norm(dim=-1, keepdim=True)
        similarity = torch.matmul(txt_embeds, img_embeds.T).item()

    return round(float(similarity), 4)


def map_risk_tier(score: float) -> str:
    if score < 40.0:
        return "LOW RISK"
    if score < 70.0:
        return "MEDIUM RISK"
    return "HIGH RISK"


def analyze_clipping(
    text: Optional[str],
    image_bytes: Optional[bytes],
    filename: Optional[str],
) -> AnalysisResponse:
    user_text = text.strip() if text and text.strip() else ""
    pil_image = None

    if image_bytes and filename:
        pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    if not user_text and pil_image is None:
        return AnalysisResponse(
            threat_index=0.0,
            risk_tier="LOW RISK",
            verdict_headline="No news text or image clipping was provided.",
            extracted_text=None,
            explanations=[
                "Please enter a news headline/claim or upload a clipping image to run verification."
            ],
        )

    ocr_text = ""
    if pil_image is not None:
        ocr_text = extract_text_from_image(pil_image)

    effective_text = f"{user_text} {ocr_text}".strip()
    has_effective_text = len(effective_text) > 0
    has_image = pil_image is not None

    base_score = 0.0
    dataset_floor = 0.0
    ooc_floor = 0.0
    provenance_penalty = 0.0
    ai_penalty = 0.0

    roberta_res = None
    ds_res = {"matched": False}
    image_signals = {"has_image": has_image}

    if has_effective_text:
        roberta_res = run_roberta_inference(effective_text)
        base_score = roberta_res["lexical_score"]

        ds_res = check_dataset_reference(effective_text)
        if ds_res["matched"]:
            dataset_floor = ds_res["score_floor"]

    if has_image:
        exif_data = extract_exif_metadata(pil_image)
        exif_present = len(exif_data) > 0
        device_label = exif_data.get("Model") or exif_data.get("Make") or None

        if not exif_present:
            provenance_penalty = 20.0 if has_effective_text else 35.0

        ai_res = analyze_ai_image_signals(pil_image, exif_present)
        if ai_res["likely_ai"]:
            ai_penalty = 20.0

        clip_sim = None
        if user_text:
            clip_sim = compute_clip_similarity(user_text, pil_image)
            if clip_sim < OOC_THRESHOLD:
                ooc_floor = 85.0

        image_signals = {
            "has_image": True,
            "ocr_text": ocr_text,
            "exif_present": exif_present,
            "device_label": device_label,
            "likely_ai": ai_res["likely_ai"],
            "ai_likelihood": ai_res["ai_likelihood"],
            "clip_similarity": clip_sim,
        }

    raw_threat = max(base_score, dataset_floor, ooc_floor) + provenance_penalty + ai_penalty
    threat_index = min(99.0, max(5.0, round(raw_threat, 2)))
    risk_tier = map_risk_tier(threat_index)

    evidence_bundle = {
        "claim_text": effective_text,
        "threat_index": threat_index,
        "risk_tier": risk_tier,
        "roberta": roberta_res,
        "dataset_match": ds_res,
        "image_signals": image_signals,
    }

    verdict_headline, explanations = generate_dynamic_explanation(evidence_bundle)

    return AnalysisResponse(
        threat_index=threat_index,
        risk_tier=risk_tier,
        verdict_headline=verdict_headline,
        extracted_text=ocr_text if ocr_text else None,
        explanations=explanations,
    )