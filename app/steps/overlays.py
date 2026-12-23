"""8. Overlays (gather): collect several candidate images per planned slot.

Nothing is picked here - the next step (Overlay Check) looks at every candidate with
a vision model and keeps only images that match the window title and the words being
said. Duplicate check: perceptual hash vs. this video and the last N videos.
Output: assets/cand/NN_k.jpg, candidates.json
"""
from __future__ import annotations

import random

from .. import audit
from ..core import read_json, write_json
from .. import comfy, history, sources
from ..llm import chat_json, unload_all
from ..graphics import LAYOUTS

DUP_DISTANCE = 8          # dHash bits; <= this = "same picture"
AI_STYLE = " Sharp focus, true-to-life proportions, no text, no letters, no logos, no watermark."

PROMPT_WRITER = """You write prompts for FLUX, a text-to-image model, for small picture windows in a
vertical tech Instagram Reel (local AI / computer science). Each window has a TITLE (shown above
the picture) and SPOKEN (what the speaker says while it is on screen). The picture must make a
viewer connect it to the TITLE in under one second, on a phone, at a quarter of the screen.

For each window write ONE prompt of 60-100 words of plain natural language, in this order:
1. Medium and style - pick one: "Editorial product photograph", "Macro photograph",
   "Overhead flat-lay photograph", "Documentary photograph", or "Clean isometric 3D illustration
   on a plain background".
2. The ONE main subject: a real, physical object or simple real-world scene that shows what the
   TITLE MEANS in this AI / computing video - never a homonym (model "weights" are not gym
   dumbbells, a game "class" is not a classroom). Name its material, colour, size, condition and exactly how it is arranged.
3. At most two supporting objects that make the meaning obvious, and where they are.
4. Composition and camera: angle, lens (e.g. 50mm, macro 100mm), the subject centred with empty
   margin, filling about 60% of the frame, {orientation} framing.
5. Background: plain and uncluttered, name its colour/surface.
6. Lighting: e.g. soft studio light from the left, gentle shadow.

Hard rules - the image is rejected if it breaks one:
- Everything must be physically plausible: real objects in real proportions, nothing floating,
  melting, fused or impossible.
- NO text, letters, numbers, labels, signs, logos, screens showing words or UI, keyboards seen
  close up, book pages, charts. (FLUX writes garbled fake text.)
- NO people, faces or hands. NO glowing brains, holograms, robots, neon circuits, abstract
  networks, particles, "digital" or "cyber" anything, sci-fi or fantasy.
- Prefer ordinary objects as clear visual metaphors (a full measuring cup for "context limit",
  a stack of identical bricks for "tokens", a narrow funnel for "bottleneck").
If the TITLE is something no single physical object can show without text (a specific number,
a ratio, a named algorithm or model), set "skip": true and leave prompt empty - it becomes a
diagram instead.
JSON schema: {{"prompts": [{{"index": int, "skip": bool, "prompt": str}}]}}"""


def write_prompts(ctx, slots: list[dict], model: str | None = None) -> None:
    """Expand each AI slot's short idea into a detailed, literal FLUX prompt (in place).
    Sets slot['prompt'] (detailed) and slot['skip_ai'] for concepts that need a diagram."""
    if not slots:
        return
    model = model or ctx.settings["steps"].get("overlay_plan", "")
    if not model.startswith(("llamacpp:", "lmstudio:", "claude:")):
        return
    ctx.status(f"writing detailed image prompts for {len(slots)} window(s)")
    lines = []
    for s in slots:
        w, h = ai_size(s.get("layout", "top"))
        lines.append(f'{s["index"]}: TITLE="{s.get("title") or s.get("label")}" SPOKEN="{s.get("spoken", "")}" '
                     f'IDEA="{s.get("prompt", "")}" SHAPE={"portrait" if h > w * 1.1 else "landscape" if w > h * 1.1 else "square"}')
    orientation = "portrait, landscape or square as given by SHAPE,"
    try:
        reply = chat_json(model, PROMPT_WRITER.format(orientation=orientation), "\n".join(lines),
                          log=ctx.log, think=False)
    except Exception as e:
        ctx.log(f"prompt writer failed ({e}) - using the short prompts")
        return
    got = {r.get("index"): r for r in reply.get("prompts", []) if isinstance(r, dict)}
    for s in slots:
        r = got.get(s["index"])
        if not r:
            continue
        if r.get("skip"):
            s["skip_ai"] = True
            ctx.log(f'#{s["index"]} "{s.get("title") or s.get("label")}" is abstract - no AI image, diagram/web instead')
        elif len(str(r.get("prompt", "")).split()) >= 25:
            s["short_prompt"] = s.get("prompt", "")
            s["prompt"] = str(r["prompt"]).strip()


def ai_size(layout: str) -> tuple[int, int]:
    x, y, w, h = LAYOUTS.get(layout, LAYOUTS["top"])
    if layout == "full":
        return 768, 1344
    scale = 1024 / max(w, h)
    return max(512, int(w * scale)), max(512, int(h * scale))


class Pool:
    """Tracks hashes/urls already used (history + this video) so nothing repeats."""

    def __init__(self, slug: str, n_hist: int, group: str | None = None) -> None:
        past = history.recent(slug, n_hist, group)          # sibling plots are not "recent videos"
        self.hashes = [h for v in past for h in v.get("hashes", [])]
        self.urls = {u for v in past for u in v.get("urls", [])}

    def dup(self, hsh: str) -> bool:
        return any(history.hamming(hsh, u) <= DUP_DISTANCE for u in self.hashes)

    def add(self, hsh: str, url: str | None = None) -> None:
        self.hashes.append(hsh)
        if url:
            self.urls.add(url)


def gather(ctx, slot: dict, kind: str, n: int, pool: Pool, tag: str = "") -> list[dict]:
    """Return up to n fresh candidates of one kind for a slot (images saved to disk)."""
    out_dir = ctx.dir / "assets" / "cand"
    out_dir.mkdir(parents=True, exist_ok=True)
    i = slot["index"]
    found: list[dict] = []

    def keep(img, meta) -> None:
        hsh = sources.dhash(img)
        if pool.dup(hsh) or (meta.get("url") and meta["url"] in pool.urls):
            audit.decision(f"#{i} candidate image", "skipped",
                           "the same (or a near-identical) image is already used here or in a recent reel",
                           "no repeats", url=meta.get("url"), source=meta.get("source"))
            return
        pool.add(hsh, meta.get("url"))
        path = out_dir / f"{i:02d}{tag}_{len(found)}.jpg"
        img.save(path, quality=92)
        found.append({**meta, "kind": kind, "hash": hsh, "path": ctx.project.rel(path)})
        audit.decision(f"#{i} candidate image {path.name}", "collected", f"{kind} result for slot #{i}",
                       None, source=meta.get("source"), url=meta.get("url"), query=meta.get("query"),
                       prompt=meta.get("prompt"), license=meta.get("license"), creator=meta.get("creator"))

    try:
        if kind == "ai":
            prompt = (slot.get("prompt") or f"{slot['label'].lower()}, {slot.get('query', '')}").strip(", ")
            w, h = ai_size(slot["layout"])
            for _ in range(n):
                ctx.log(f"#{i} AI: {prompt[:160]}")
                keep(comfy.generate(prompt + AI_STYLE, w, h),
                     {"source": "flux-schnell", "prompt": prompt, "license": "generated"})
        elif kind == "screenshot" and slot.get("url"):
            ctx.log(f"#{i} screenshot: {slot['url']}")
            img = sources.screenshot(slot["url"], out_dir / f"{i:02d}{tag}_shot.png")
            if img is not None:
                keep(img, {"source": "screenshot", "url": slot["url"], "license": "screenshot"})
        elif kind == "web":
            q = slot.get("query") or slot["label"]
            order = [s for s in ("openverse", "wikimedia", "pexels")
                     if s in ctx.settings["overlays"]["sources"]]
            order = order[i % len(order):] + order[:i % len(order)]
            from ..overlay_rules import named_things
            if "wikimedia" in order and named_things(q):    # a real person/product: Commons has them
                order = ["wikimedia"] + [o for o in order if o != "wikimedia"]
            for qq in sources.relax(q):
                for src in order:
                    try:                     # one source failing (rate limit, outage) must not
                        cands = (sources.openverse(qq) if src == "openverse" else      # stop the rest
                                 sources.wikimedia(qq) if src == "wikimedia" else
                                 sources.pexels(qq, ctx.settings["keys"].get("pexels", "")))
                    except Exception as e:
                        ctx.log(f"#{i} {src} search failed ({e.__class__.__name__}: {str(e)[:80]}) - trying the next source")
                        continue
                    random.shuffle(cands)
                    for c in cands[:6]:
                        if len(found) >= n or c["url"] in pool.urls:
                            continue
                        img = sources.download(c["url"])
                        if img is not None:
                            keep(img, {**c, "query": qq})
                    if len(found) >= n:
                        break
                if found:           # stop loosening once the specific query worked
                    break
            ctx.log(f"#{i} web '{q}': {len(found)} candidate(s)")
            audit.tool("image search", [q], sources=order, found=len(found))
    except Exception as e:
        ctx.log(f"#{i} {kind} failed: {e}")
    return found


def run(ctx) -> None:
    plan = read_json(ctx.out("overlay_plan") / "overlay_plan.json")["overlays"]
    cfg = ctx.settings["overlays"]
    engine = ctx.model or "none"
    n = int(cfg.get("candidates_per_slot", 3))
    pool = Pool(ctx.project.slug, cfg["history_videos"], history.group_of(ctx.project.state))
    use_ai = engine.startswith("comfyui")

    tl = read_json(ctx.out("assemble") / "timeline.json")
    plan = [{**o, "index": i,
             "spoken": " ".join(w["w"] for w in tl["words"] if w["e"] >= o["start"] - 0.8 and w["s"] <= o["end"] + 0.3)}
            for i, o in enumerate(plan)]
    if use_ai and any(o["kind"] == "ai" for o in plan):
        write_prompts(ctx, [o for o in plan if o["kind"] == "ai"])     # while the LLM is still loaded
        ctx.progress(0.05)
        unload_all(ctx.log)
        comfy.ensure_running(ctx.log)

    slots = []
    for i, o in enumerate(plan):
        slot = dict(o)
        if o["kind"] in ("terminal", "diagram"):   # drawn from text/spec later, no image to find
            slots.append({**slot, "candidates": []})
            continue
        ctx.status(f'window {i + 1}/{len(plan)}: {o.get("label", "")}')
        kind = o["kind"] if (o["kind"] != "ai" or (use_ai and not o.get("skip_ai"))) else "web"
        if kind != o["kind"]:
            audit.decision(f"#{i} image source", kind, "AI images are off, or this idea is too abstract to "
                           "draw - searching photos instead", None, planned=o["kind"])
        cands = gather(ctx, slot, kind, n if kind != "ai" else 2, pool)
        if not cands and kind != "web":
            audit.decision(f"#{i} image source", "web", f"no usable {kind} image - falling back to a photo search")
            cands = gather(ctx, slot, "web", n, pool)
        slots.append({**slot, "candidates": cands})
        ctx.progress((i + 1) / max(len(plan), 1))

    if use_ai:
        comfy.free()
    write_json(ctx.dir / "candidates.json", {"slots": slots})
    total = sum(len(s["candidates"]) for s in slots)
    ctx.log(f"{total} candidates for {len(slots)} slots "
            f"({sum(not s['candidates'] for s in slots)} slots empty)")
    ctx.artifact(ctx.dir / "candidates.json", "all candidates")
