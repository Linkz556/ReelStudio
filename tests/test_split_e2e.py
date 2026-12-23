"""The split layout through the real pipeline: overlay on top, speaker below (SPL4-SPL7).

A full run on a machine with no GPU (real ffmpeg, headless Chromium, melt; WhisperX and the LLM
are canned, tests/fakes.py) in which the speaker's face fills the frame: no readable window can
stay off it, so the first overlay becomes a split. Checked in the files of the steps AND in the
frames of the rendered mp4:
  SPL4  the talking head is moved down by dy, not scaled, and the opaque panel hides the gap -
        from the split's first frame to its last (no frame of black above the speaker)
  SPL5  V1 plays the same source frames as without the split
  SPL6  every caption page is wholly inside the split (at the seam) or wholly outside it
and the same again with motion graphics switched off (PNG overlays, .ass captions).

Run just these:  pytest -m e2e tests/test_split_e2e.py"""
from __future__ import annotations

import json
import re
import subprocess
import xml.etree.ElementTree as ET

import pytest
from PIL import Image

from tests.conftest import isolate, make_video, needs_ffmpeg
from tests.test_pipeline_e2e import DURATION, HAVE_CHROMIUM, HAVE_MELT, _install_fakes, _steps

pytestmark = [pytest.mark.e2e, needs_ffmpeg]

FACE, CORE = (243, 200, 594, 900), (300, 520, 480, 480)     # a close-up: eyes a third of the way down


@pytest.fixture(scope="module")
def reel(tmp_path_factory):
    if not (HAVE_MELT and HAVE_CHROMIUM):
        pytest.skip("the full run needs a melt with frei0r + avfilter + qtblend and a launchable Chromium")
    from app import pipeline
    from app.core import Project
    import app.steps.overlay_check as oc
    mp = pytest.MonkeyPatch()
    ws = isolate(mp, tmp_path_factory.mktemp("split reel"))
    _install_fakes(mp, ws)
    mp.setattr(oc, "_face_track", lambda ctx, tl: [(k * 0.25, FACE, CORE) for k in range(int(tl["duration"] * 4) + 1)])
    make_video(ws.inbox / "Close Up.mp4", seconds=DURATION, size="1280x720")
    from tests import fakes
    fakes.run_like_the_queue(mp, Project.create(ws.inbox / "Close Up.mp4"))
    ws.clip = Project(next(d.name for d in ws.projects.iterdir() if d.is_dir() and "-plot" not in d.name))
    ws.slug = f"{ws.clip.slug}-plot1"
    ws.project, ws.mp = Project(ws.slug), mp
    yield ws
    mp.undo()


def _json(reel, rel):
    return json.loads((reel.project.dir / rel).read_text())


def _frame(video, n: int, tmp) -> Image.Image:
    out = tmp / f"f{n}.png"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-vf", f"select=eq(n\\,{n})",
                    "-frames:v", "1", str(out)], check=True)
    return Image.open(out).convert("L")


def _diff(a: Image.Image, b: Image.Image) -> float:
    from PIL import ImageChops, ImageStat
    return ImageStat.Stat(ImageChops.difference(a, b)).mean[0]


def _split(reel):
    kept = _json(reel, "steps/10_overlay_check/overlays.json")["overlays"]
    splits = [o for o in kept if o["layout"] == "split"]
    assert splits, [(o["label"], o["layout"], o["placed"]) for o in kept]
    return splits[0]


def test_close_up_gets_a_split_and_the_run_reaches_review(reel):
    from app import graphics
    assert reel.project.state["status"] == "awaiting_review", _steps(reel.slug)
    o = _split(reel)
    assert o["mode"] == "split" and o["rect"] == list(graphics.split_rect())
    assert 0 < o["dy"] <= graphics.SPLIT_H                                           # SPL4
    assert o["core"][1] + o["dy"] >= graphics.SPLIT_H + 180                          # SPL7: eyes under the seam caption
    assert o["end"] - o["start"] >= 2.5                                              # PC1 (focus is the default)
    assert o["text_px"]["title"] >= 28 and o["text_px"]["body"] >= 32                # TX1
    layer = Image.open(reel.project.dir / o["layer"])
    assert layer.getchannel("A").crop((0, 0, 1080, graphics.SPLIT_H)).getextrema() == (255, 255)   # SP1
    kept = _json(reel, "steps/10_overlay_check/overlays.json")["overlays"]
    for k in kept:                                                                   # RD1-RD4 for the windows
        if k["layout"] not in ("split", "full"):
            assert k["rect"][2] >= 594 and k["rect"][3] >= 360
            assert graphics._overlap(tuple(k["rect"]), CORE) == 0


def test_SPL6_caption_pages_are_inside_the_split_or_outside(reel):
    from app.layout_rules import caption_runs
    from app.steps.captions import layout
    from app import core
    o = _split(reel)
    caps = _json(reel, "steps/11_captions/captions.json")
    f0, f1 = round(o["start"] * 30), round(o["end"] * 30)
    assert caps["splits"] == [[f0, f1, o["dy"]]]
    tl = _json(reel, "steps/07_assemble/timeline.json")
    runs = layout(tl, core.load_settings())[3]
    assert len(runs) == len(caps["seam"])
    for (k0, k1), at_seam in zip(runs, caps["seam"]):
        assert (f0 <= k0 and k1 <= f1) == bool(at_seam)
        assert (f0 <= k0 and k1 <= f1) or k1 <= f0 or k0 >= f1, ((k0, k1), (f0, f1))
    assert any(caps["seam"]) and caps["seam_y"] < caps["y"]
    assert 700 < caps["seam_y"] - 60 and caps["seam_y"] + 60 < 700 + 180           # in its band under the panel
    ass = (reel.project.dir / "steps/11_captions/captions.ass").read_text()
    assert f'\\pos(540,{caps["seam_y"]})' in ass and f'\\pos(540,{caps["y"]})' in ass


def test_SPL5_V1_is_cut_at_the_split_with_an_editable_transform(reel):
    o = _split(reel)
    f0, f1 = round(o["start"] * 30), round(o["end"] * 30)
    root = ET.parse(reel.project.dir / f"{reel.slug}.kdenlive").getroot()
    tl = _json(reel, "steps/07_assemble/timeline.json")
    total = tl["clips"][-1]["out_out"]
    moved = []
    for pl in root.iter("playlist"):
        pos, here = 0, []
        for e in pl:
            if e.tag == "blank":
                pos += int(e.get("length"))
            elif e.tag == "entry":
                n = int(e.get("out")) - int(e.get("in")) + 1
                rects = [p.text for f in e.iter("filter") for p in f.iter("property") if p.get("name") == "rect"
                         and any(q.get("name") == "mlt_service" and q.text == "qtblend" for q in f.iter("property"))]
                here.append((pos, pos + n, int(e.get("in")), rects))
                pos += n
        if any(r for *_, r in here):
            moved.append(here)
    assert len(moved) == 2                                   # V1 (the speaker) and V4 (the captions clip)
    dys = set()
    for here in moved:
        with_rect = [(a, b) for a, b, _, r in here if r]
        assert min(a for a, _ in with_rect) == f0 and max(b for _, b in with_rect) == f1    # exactly the split
        assert all(f0 <= a and b <= f1 for a, b in with_rect)
        for a, b, _, r in here:
            for text in r:
                m = re.fullmatch(r"00:00:00.000=0 (-?\d+) 1080 1920 1.000000", text)     # moved, never scaled
                assert m, text
                dys.add(int(m.group(1)))
    assert o["dy"] in dys and len(dys) == 2                  # the speaker down by dy, the captions up to the seam
    v1 = next(h for h in moved if any(r and r[0].split()[1] == str(o["dy"]) for *_, r in h))
    want = {}
    for c in tl["clips"]:
        for f in range(c["out_in"], c["out_out"]):
            want[f] = c["src_in"] + f - c["out_in"]
    got = {a + k: src + k for a, b, src, _ in v1 for k in range(b - a)}
    assert got == want and len(got) == total                 # SPL5: the same source frames, none lost


def _check_frames(reel, tmp_path, animated: bool):
    from app import graphics
    from app.timing import out_to_src
    o = _split(reel)
    dy = o["dy"]
    f0, f1 = round(o["start"] * 30), round(o["end"] * 30)
    tl = _json(reel, "steps/07_assemble/timeline.json")
    mp4 = reel.project.dir / "render" / f"{reel.slug}.mp4"
    src = reel.clip.dir / "steps/04_reframe/reframed.mp4"
    # below the captions: the test pattern has a colour ramp across rows 1440-1680 of the frame,
    # so a vertical move shows there
    band = (0, 1470, 1080, 1880)
    moved_band = (0, 1470 - dy, 1080, 1880 - dy)
    rows = []
    for n, split in ((f0 - 1, False), (f0, True), (f0 + 1, True), (f1 - 1, True), (f1, False)):
        out = _frame(mp4, n, tmp_path)
        ref = _frame(src, out_to_src(tl["clips"], n), tmp_path)
        assert out.size == (1080, 1920)
        bar = out.crop((12, graphics.SPLIT_TOP + 8, 1068, graphics.SPLIT_TOP + graphics.TITLE_H - 8))
        rows.append({"frame": n, "split": split,
                     "same_place": round(_diff(out.crop(band), ref.crop(band)), 1),
                     "moved_down": round(_diff(out.crop(band), ref.crop(moved_band)), 1),
                     "top_max": out.crop((0, 0, 1080, 100)).getextrema()[1],
                     "bar_max": bar.getextrema()[1],
                     "edge_max": out.crop((0, graphics.SPLIT_H - 4, 1080, graphics.SPLIT_H - 1)).getextrema()[1]})
    for r in rows:
        if r["split"]:
            # SPL4: the speaker moved down by dy, not scaled ...
            assert r["moved_down"] < r["same_place"] / 3 and r["moved_down"] < 20, rows
            # ... and nothing of the video, and no black hole, above the seam: the panel is there
            assert r["top_max"] < 40, rows                         # IG's top bar zone: black
            assert r["bar_max"] > 200, rows                        # the title bar: the panel is not missing
            assert r["edge_max"] < 60, rows                        # the panel's bottom border
        else:
            assert r["same_place"] < r["moved_down"] / 3 and r["same_place"] < 20, rows     # where it always is
    return f0, f1


def test_SPL4_frames_of_the_rendered_reel(reel, tmp_path):
    motion = _json(reel, "steps/12_motion/motion.json")
    assert motion.get("overlays"), motion
    _check_frames(reel, tmp_path, animated=True)


def test_split_without_motion_graphics_png_overlay_and_ass_captions(reel, tmp_path):
    """Last in this file: it re-renders the reel with the fallback (PNG layers, .ass captions)."""
    from app import core, pipeline
    from app.core import Project
    s = core.load_settings()
    s["motion"]["enabled"] = False
    core.save_settings(s)
    try:
        pipeline.run_project(Project(reel.slug), "motion")
    finally:
        s["motion"]["enabled"] = True
        core.save_settings(s)
    assert Project(reel.slug).state["status"] == "awaiting_review", _steps(reel.slug)
    text = (reel.project.dir / f"{reel.slug}.kdenlive").read_text()
    assert "avfilter.subtitles" in text and "qtblend" in text
    _check_frames(reel, tmp_path, animated=False)
