from typing import List, Optional
from pydantic import BaseModel


class AnalysisResponse(BaseModel):
    threat_index: float
    risk_tier: str
    verdict_headline: str
    extracted_text: Optional[str] = None
    explanations: List[str]