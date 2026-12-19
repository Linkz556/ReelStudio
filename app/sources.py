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


# What the image APIs answer is untrusted input (R5): each reader below takes what it
# understands and skips the rest, so one odd entry never costs the whole search.

def _json(r: requests.Response) -> dict:
    try:
        data = r.json()
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _dict(x) -> dict:
    return x if isinstance(x, dict) else {}


def _dicts(x) -> list[dict]:
    """The dict entries of a list (or of a dict's values)."""
    return [i for i in (x.values() if isinstance(x, dict) else x if isinstance(x, list) else ()) if isinstance(i, dict)]


def _text(x) -> str:
    return x if isinstance(x, str) else ""


def _https(url) -> bool:
    return isinstance(url, str) and url.startswith("https://")


def openverse(query: str, n: int = 12) -> list[dict]:
    r = _get("https://api.openverse.org/v1/images/", headers=UA, params={
        "q": query, "page_size": n, "mature": "false", "license_type": "commercial"})
    return [{"url": x["url"], "source": "openverse", "license": f"{_text(x.get('license')).upper()} "
             f"{_text(x.get('license_version'))}".strip(), "creator": _text(x.get("creator")),
             "landing": _text(x.get("foreign_landing_url")) or x["url"]}
            for x in _dicts(_json(r).get("results")) if _https(x.get("url"))]


def wikimedia(query: str, n: int = 12) -> list[dict]:
    r = _get("https://commons.wikimedia.org/w/api.php", headers=UA, params={
        "action": "query", "format": "json", "generator": "search", "gsrsearch": f"{query} filetype:bitmap",
        "gsrnamespace": 6, "gsrlimit": n, "prop": "imageinfo",
        "iiprop": "url|extmetadata", "iiurlwidth": 1400})
    out = []
    for p in _dicts(_dict(_json(r).get("query")).get("pages")):
        ii = (_dicts(p.get("imageinfo")) or [{}])[0]
        meta = _dict(ii.get("extmetadata"))
        out.append({"url": ii.get("thumburl") or ii.get("url"), "source": "wikimedia",
                    "license": _plain(_text(_dict(meta.get("LicenseShortName")).get("value"))),
                    "creator": _plain(_text(_dict(meta.get("Artist")).get("value")))[:60],
                    "landing": _text(ii.get("descriptionurl"))})
    return [o for o in out if _https(o["url"])]


def pexels(query: str, key: str, n: int = 12) -> list[dict]:
    if not key:
        return []
    r = _get("https://api.pexels.com/v1/search",
             headers={**UA, "Authorization": key}, params={"query": query, "per_page": n})
    return [{"url": url, "source": "pexels", "license": "Pexels License",
             "creator": _text(p.get("photographer")), "landing": _text(p.get("url"))}
            for p in _dicts(_json(r).get("photos")) if _https(url := _dict(p.get("src")).get("large2x"))]


MAX_BYTES = 40 * 1024 * 1024      # no still image a reel needs is larger; a bigger body is not read


def download(url: str) -> Image.Image | None:
    """The image at `url`, or None. Only https, and never more than MAX_BYTES: the address came
    from a search API or an LLM, so it may point anywhere and at anything."""
    if not _https(url):
        return None
    try:
        with requests.get(url, headers=UA, timeout=30, stream=True) as r:
            r.raise_for_status()
            if int(r.headers.get("Content-Length") or 0) > MAX_BYTES:
                return None
            body = bytearray()
            for chunk in r.iter_content(65536):
                body += chunk
                if len(body) > MAX_BYTES:
                    return None
        img = Image.open(io.BytesIO(bytes(body)))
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
