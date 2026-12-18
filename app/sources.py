"""Image sources: Openverse, Wikimedia Commons, Pexels, page screenshots + dedupe hash."""
from __future__ import annotations

import io
import re
from pathlib import Path

import requests
from PIL import Image

UA = {"User-Agent": "ReelStudio/0.1 (local video editor)"}
MIN_SIDE = 400


STOP = {"the", "a", "an", "of", "and", "or", "with", "for", "in", "on", "to"}


def relax(query: str) -> list[str]:
    """Specific queries often return nothing from free-license libraries:
    try the full query, then progressively looser versions."""
    words = [w for w in re.sub(r"[^\w\s-]", " ", query).split() if w.lower() not in STOP]
    out = [" ".join(words)]
    if len(words) > 2:
        out += [" ".join(words[:2]), " ".join(words[-2:])]
    out += sorted((w for w in words if len(w) > 3 and not w.isdigit()), key=len, reverse=True)[:2]
    return list(dict.fromkeys(o for o in out if o))


def _get(url: str, **kw) -> requests.Response:
    """GET with one polite retry when a free API rate-limits us (HTTP 429): after nine reels in a
    row Openverse answers 429, and that used to drop every web window of the next reel."""
    import time
    r = requests.get(url, timeout=20, **kw)
    if r.status_code == 429:
        try:
            wait = min(5.0, float(r.headers.get("Retry-After", 2)))
        except ValueError:
            wait = 2.0
        time.sleep(wait)
        r = requests.get(url, timeout=20, **kw)
    r.raise_for_status()
    return r


def _plain(html: str) -> str:
    html = re.sub(r"<[^>]*$", "", re.sub(r"<[^>]+>", "", html or ""))  # also cut-off tags
    return re.sub(r"\s+", " ", html).strip()


def openverse(query: str, n: int = 12) -> list[dict]:
    r = _get("https://api.openverse.org/v1/images/", headers=UA, params={
        "q": query, "page_size": n, "mature": "false", "license_type": "commercial"})
    return [{"url": x["url"], "source": "openverse", "license": f"{x.get('license', '').upper()} "
             f"{x.get('license_version', '')}".strip(), "creator": x.get("creator") or "",
             "landing": x.get("foreign_landing_url") or x["url"]}
            for x in r.json().get("results", [])]


def wikimedia(query: str, n: int = 12) -> list[dict]:
    r = _get("https://commons.wikimedia.org/w/api.php", headers=UA, params={
        "action": "query", "format": "json", "generator": "search", "gsrsearch": f"{query} filetype:bitmap",
        "gsrnamespace": 6, "gsrlimit": n, "prop": "imageinfo",
        "iiprop": "url|extmetadata", "iiurlwidth": 1400})
    out = []
    for p in (r.json().get("query", {}).get("pages", {}) or {}).values():
        ii = (p.get("imageinfo") or [{}])[0]
        meta = ii.get("extmetadata", {})
        out.append({"url": ii.get("thumburl") or ii.get("url"), "source": "wikimedia",
                    "license": _plain(meta.get("LicenseShortName", {}).get("value", "")),
                    "creator": _plain(meta.get("Artist", {}).get("value", ""))[:60],
                    "landing": ii.get("descriptionurl", "")})
    return [o for o in out if o["url"]]


def pexels(query: str, key: str, n: int = 12) -> list[dict]:
    if not key:
        return []
    r = _get("https://api.pexels.com/v1/search",
             headers={**UA, "Authorization": key}, params={"query": query, "per_page": n})
    return [{"url": p["src"]["large2x"], "source": "pexels", "license": "Pexels License",
             "creator": p.get("photographer", ""), "landing": p.get("url", "")}
            for p in r.json().get("photos", [])]


def download(url: str) -> Image.Image | None:
    try:
        r = requests.get(url, headers=UA, timeout=30)
        r.raise_for_status()
        img = Image.open(io.BytesIO(r.content))
        img.load()
        if min(img.size) < MIN_SIDE:
            return None
        return img.convert("RGB")
    except Exception:
        return None


def screenshot(url: str, out: Path) -> Image.Image | None:
    if not url.startswith("https://"):
        return None
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_page(viewport={"width": 1100, "height": 1300}, device_scale_factor=1.5)
        try:
            resp = page.goto(url, wait_until="networkidle", timeout=30000)
            if not resp or resp.status >= 400:
                return None
            page.screenshot(path=str(out))
        finally:
            b.close()
    return Image.open(out).convert("RGB")


def dhash(img: Image.Image, size: int = 8) -> str:
    g = img.convert("L").resize((size + 1, size), Image.LANCZOS)
    px = list(g.getdata())
    bits = 0
    for row in range(size):
        for col in range(size):
            bits = (bits << 1) | (px[row * (size + 1) + col] > px[row * (size + 1) + col + 1])
    return f"{bits:016x}"
