import json
import os
from pathlib import Path
import re
from typing import List
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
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

NEWSDATA_API_KEY = os.getenv("NEWSDATA_API_KEY", "").strip()
LIVE_NEWS_TIMEOUT = float(os.getenv("LIVE_NEWS_TIMEOUT", "4.0"))

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of",
    "with", "by", "from", "as", "is", "are", "was", "were", "be", "been", "being",
    "has", "have", "had", "do", "does", "did", "will", "would", "could", "should",
    "may", "might", "can", "this", "that", "these", "those", "it", "its", "they",
    "them", "their", "he", "she", "his", "her", "we", "our", "you", "your", "not",
    "no", "after", "before", "into", "over", "under", "about", "new", "news", "says", "said"
}


def extract_search_query(text: str, max_terms: int = 3) -> str:
    tokens = re.findall(r"[A-Za-z]{3,}", (text or "").lower())
    keywords = []
    for tok in tokens:
        if tok not in STOPWORDS and tok not in keywords:
            keywords.append(tok)
        if len(keywords) >= max_terms:
            break
    return " ".join(keywords)


def _fetch_newsdata_articles(query: str, limit: int = 4) -> List[dict]:
    api_key = os.getenv("NEWSDATA_API_KEY", NEWSDATA_API_KEY).strip()
    if not api_key or not query.strip():
        return []

    params = urlencode({
        "apikey": api_key,
        "q": query,
        "language": "en",
    })
    url = f"https://newsdata.io/api/1/latest?{params}"
    req = Request(url, headers={"User-Agent": "Mozilla/5.0 MediaTrust/1.0"})

    try:
        with urlopen(req, timeout=LIVE_NEWS_TIMEOUT) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="ignore"))
    except HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="ignore")[:180]
        except Exception:
            pass
        raise RuntimeError(f"HTTP {exc.code}: {err_body or exc.reason}") from exc

    if str(payload.get("status", "")).lower() != "success":
        raise RuntimeError(str(payload.get("results") or payload.get("status") or "API error"))

    results = payload.get("results") or []
    articles = []
    for item in results[:limit]:
        if not isinstance(item, dict):
            continue
        title = (item.get("title") or "").strip()
        source_name = (item.get("source_name") or item.get("source_id") or "Live News").strip()
        pub_date = (item.get("pubDate") or "").strip()
        link = (item.get("link") or "").strip()
        if title:
            articles.append({
                "title": title,
                "source": source_name,
                "pubDate": pub_date,
                "link": link,
            })
    return articles


def verify_against_live_news(claim_text: str) -> dict:
    api_key = os.getenv("NEWSDATA_API_KEY", NEWSDATA_API_KEY).strip()
    query = extract_search_query(claim_text)
    if not query:
        return {"checked": False, "query": "", "articles": [], "status_note": "no searchable keywords found"}

    if not api_key:
        return {
            "checked": False,
            "query": query,
            "articles": [],
            "status_note": "live news API key not configured",
        }

    try:
        articles = _fetch_newsdata_articles(query=query, limit=4)
    except (URLError, TimeoutError, Exception) as exc:
        print(f"[MediaTrust LiveNews]: {exc}")
        return {
            "checked": False,
            "query": query,
            "articles": [],
            "status_note": "live news API unavailable or key invalid",
        }

    if not articles:
        return {
            "checked": True,
            "query": query,
            "articles": [],
            "status_note": f'no recent English news articles matched "{query}"',
        }

    return {
        "checked": True,
        "query": query,
        "articles": articles,
        "status_note": f'found {len(articles)} recent articles matching "{query}"',
    }