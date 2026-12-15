from typing import Optional

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from ml_pipeline import DEVICE, analyze_clipping
from schemas import AnalysisResponse
from ml_pipeline import analyze_clipping, get_roberta
from dataset_store import _store


app = FastAPI(title="MediaTrust API", version="1.0.0")

@app.on_event("startup")
def warm_up_models():
    get_roberta()
    _store.load_if_needed()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {
        "status": "MediaTrust backend running",
        "device": DEVICE,
        "endpoint": "/api/analyze",
    }


@app.post("/api/analyze", response_model=AnalysisResponse)
async def analyze_endpoint(
    text: Optional[str] = Form(default=None),
    image: Optional[UploadFile] = File(default=None),
):
    image_bytes = await image.read() if image is not None and image.filename else None
    filename = image.filename if image is not None else None
    return analyze_clipping(text=text, image_bytes=image_bytes, filename=filename)