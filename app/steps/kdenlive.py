"""10. Build the editable Kdenlive project: Projects/<slug>/<slug>.kdenlive

Document format 1.04 (Kdenlive upgrades it on open). Tracks, bottom -> top:
  A1  audio of the cut talking head
  V1  reframed talking head, one clip per kept segment
  V2  overlays (first layer)      V3 overlays (second, for overlaps)
  V4  animated captions (Motion Graphics) - or, without them, a subtitle track from captions.ass
Overlays use the animated clips from the Motion Graphics step (steps/NN_motion/clips/*.mov,
transparent) when present, else the still PNG layers.
A SPLIT (overlay_check: an opaque panel over the top of the frame) is three things on the
timeline, all at the same frames: its panel clip on V2/V3; V1 cut at its edges, the piece in
between with a Transform effect (qtblend rect) that moves the speaker down by dy; and the
captions clip on V4 cut there too, the piece in between moved up to the seam. Both transforms
are ordinary Kdenlive effects you can change. A1 is never cut, and V1 plays the same source
frames as without the split (layout_rules.v1_entries, SPL5).
The same file is what `melt` renders, so fixing it in Kdenlive and re-rendering
(or re-running 'render' in ReelStudio) can't drift from what you see.
"""
import shutil
import time
import xml.etree.ElementTree as ET

from .. import audit
from ..core import read_json
from ..layout_rules import cut_at, seam_shift, v1_entries

TRACK_FILTERS = [  # what Kdenlive itself adds to every track/tractor
    {"window": "75", "max_gain": "20dB", "mlt_service": "volume", "internal_added": "237", "disable": "1"},
    {"channel": "-1", "mlt_service": "panner", "internal_added": "237", "start": "0.5", "disable": "1"},
    {"iec_scale": "0", "mlt_service": "audiolevel", "peak": "1", "disable": "1"},
]


class Doc:
    def __init__(self, root_dir: str, fps: int) -> None:
        self.mlt = ET.Element("mlt", {"LC_NUMERIC": "C", "producer": "main_bin",
                                      "version": "7.36.1", "root": root_dir})
        ET.SubElement(self.mlt, "profile", {
            "description": f"Vertical 1080x1920 {fps}fps", "width": "1080", "height": "1920",
            "progressive": "1", "sample_aspect_num": "1", "sample_aspect_den": "1",
            "display_aspect_num": "9", "display_aspect_den": "16",
            "frame_rate_num": str(fps), "frame_rate_den": "1", "colorspace": "709"})
        self.n = {"producer": 0, "playlist": 0, "tractor": 0, "filter": 0, "transition": 0}

    def _id(self, kind: str) -> str:
        i = self.n[kind]
        self.n[kind] += 1
        return f"{kind}{i}"

    @staticmethod
    def props(el: ET.Element, d: dict) -> None:
        for k, v in d.items():
            p = ET.SubElement(el, "property", {"name": k})
            p.text = str(v)

    def producer(self, props: dict, length: int) -> str:
        pid = self._id("producer")
        el = ET.SubElement(self.mlt, "producer", {"id": pid, "in": "0", "out": str(length - 1)})
        self.props(el, {"length": length, "eof": "pause", **props})
        return pid

    def filters(self, parent: ET.Element, filters: list[dict]) -> None:
        for f in filters:
            attrs = {"id": self._id("filter")}
            if "_in" in f:                         # an effect over part of its clip (a fade)
                attrs.update({"in": str(f["_in"]), "out": str(f["_out"])})
            el = ET.SubElement(parent, "filter", attrs)
            self.props(el, {k: v for k, v in f.items() if k not in ("_in", "_out")})

    def track(self, entries: list[tuple], audio: bool, name: str) -> str:
        """entries: [(start_frame, producer_id, in, out, bin_id[, filters])] sorted - filters are
        effects on that one clip. Returns tractor id."""
        pl = self._id("playlist")
        el = ET.SubElement(self.mlt, "playlist", {"id": pl})
        if audio:
            self.props(el, {"kdenlive:audio_track": 1})
        pos = 0
        for start, pid, cin, cout, bin_id, *fx in entries:
            if start > pos:
                ET.SubElement(el, "blank", {"length": str(start - pos)})
            e = ET.SubElement(el, "entry", {"producer": pid, "in": str(cin), "out": str(cout)})
            self.props(e, {"kdenlive:id": bin_id})
            if fx and fx[0]:
                self.filters(e, fx[0])
            pos = start + (cout - cin + 1)
        pl2 = self._id("playlist")
        el2 = ET.SubElement(self.mlt, "playlist", {"id": pl2})
        if audio:
            self.props(el2, {"kdenlive:audio_track": 1})
        tid = self._id("tractor")
        tr = ET.SubElement(self.mlt, "tractor", {"id": tid, "in": "0"})
        self.props(tr, {**({"kdenlive:audio_track": 1} if audio else {}),
                        "kdenlive:trackheight": 67, "kdenlive:timeline_active": 1,
                        "kdenlive:collapsed": 0, "kdenlive:track_name": name})
        hide = "video" if audio else "audio"
        ET.SubElement(tr, "track", {"hide": hide, "producer": pl})
        ET.SubElement(tr, "track", {"hide": hide, "producer": pl2})
        if audio:
            self.filters(tr, TRACK_FILTERS)
        return tid


AUDIO_FADE = 1         # frames: 33 ms at 30 fps, inside the padding the cut leaves around the words


def audio_fades(cin: int, cout: int, frames: int = AUDIO_FADE) -> list[dict]:
    """Kdenlive's own "Fade in" / "Fade out" audio effects (MLT volume, gain 0 -> 1 and 1 -> 0)
    for the clip that plays source frames cin..cout: an audio join never starts or ends on a
    full-level sample, so it cannot click. A clip too short for both gets none. Editable in
    Kdenlive like any fade."""
    if cout - cin + 1 < 2 * frames + 1:
        return []
    base = {"window": 75, "max_gain": "20dB", "mlt_service": "volume", "kdenlive:collapsed": 0}
    return [{**base, "kdenlive_id": "fadein", "gain": 0, "end": 1, "_in": cin, "_out": cin + frames - 1 + 1},
            {**base, "kdenlive_id": "fadeout", "gain": 1, "end": 0, "_in": cout - frames, "_out": cout}]


def move_down(dy: int) -> dict:
    """Kdenlive's Transform effect (MLT qtblend) moving a clip by dy px (negative = up), no
    scaling: rect = x y w h opacity. Editable in Kdenlive's effect stack."""
    return {"rotate_center": 1, "mlt_service": "qtblend", "kdenlive_id": "qtblend", "compositing": 0,
            "distort": 0, "rect": f"00:00:00.000=0 {int(dy)} 1080 1920 1.000000", "rotation": "00:00:00.000=0",
            "kdenlive:collapsed": 0}


def run(ctx) -> None:
    proj = ctx.project
    fps = ctx.settings["fps"]
    tl = read_json(ctx.out("assemble") / "timeline.json")
    ovs = read_json(ctx.out("overlay_check") / "overlays.json")["overlays"]
    video = ctx.out("reframe") / "reframed.mp4"
    total = max(c["out_out"] for c in tl["clips"])
    src_len = max(c["src_out"] for c in tl["clips"]) + fps * 5

    try:
        motion = read_json(ctx.out("motion") / "motion.json")
    except FileNotFoundError:
        motion = {"enabled": False}
    anim = motion.get("overlays", {}) if motion.get("enabled") else {}
    cap_clip = motion.get("captions") if motion.get("enabled") else None
    # subtitle file lives next to the project, named the way Kdenlive expects
    kd_path = proj.dir / f"{proj.slug}.kdenlive"
    subs = proj.dir / f"{proj.slug}.kdenlive.ass"
    if cap_clip:
        subs.unlink(missing_ok=True)       # animated captions replace the subtitle track
    else:
        shutil.copyfile(ctx.out("captions") / "captions.ass", subs)

    doc = Doc(str(proj.dir), fps)
    bin_ids = {}
    next_bin = [2]

    def bin_clip(key: str) -> str:
        if key not in bin_ids:
            bin_ids[key] = str(next_bin[0])
            next_bin[0] += 1
        return bin_ids[key]

    # ---- bin (project clip list)
    av = {"resource": str(video), "mlt_service": "avformat", "seekable": 1,
          "kdenlive:clipname": "talking head (reframed)", "kdenlive:folderid": -1}
    bin_main = doc.producer({**av, "kdenlive:id": bin_clip("main")}, src_len)
    bin_entries = [(bin_main, src_len)]
    img_len = fps * 10

    def img_props(path, name, key):
        return {"resource": str(path), "mlt_service": "qimage", "ttl": 25, "aspect_ratio": 1,
                "kdenlive:clipname": name, "kdenlive:folderid": -1, "kdenlive:id": bin_clip(key),
                "kdenlive:duration": img_len}

    def mov_props(path, name, key):
        return {"resource": str(path), "mlt_service": "avformat", "seekable": 1, "aspect_ratio": 1,
                "kdenlive:clipname": name, "kdenlive:folderid": -1, "kdenlive:id": bin_clip(key)}

    def ov_props(o):
        """(props, length) for overlay o: animated clip if Motion Graphics made one, else the PNG."""
        name = f"overlay {o['index']:02d} {o['label']}"
        a = anim.get(str(o["index"]))
        if a:
            return mov_props(proj.dir / a["path"], name + " (animated)", f"ov{o['index']}"), a["frames"]
        return img_props(proj.dir / o["layer"], name, f"ov{o['index']}"), img_len

    for o in ovs:
        props, length = ov_props(o)
        bin_entries.append((doc.producer(props, length), length))
    if cap_clip:
        cap_len = cap_clip["frames"]
        bin_entries.append((doc.producer(mov_props(proj.dir / cap_clip["path"], "captions (animated)", "captions"),
                                         cap_len), cap_len))

    main_bin = ET.SubElement(doc.mlt, "playlist", {"id": "main_bin"})
    Doc.props(main_bin, {
        "kdenlive:docproperties.version": "1.04",
        "kdenlive:docproperties.kdenliveversion": "25.12.3",
        "kdenlive:docproperties.documentid": str(int(time.time() * 1000)),
        # stock MLT vertical profile (1080x1920) so Kdenlive doesn't fall back to 16:9
        "kdenlive:docproperties.profile": f"vertical_hd_{fps}",
        "kdenlive:docproperties.audioChannels": 2,
        "kdenlive:docproperties.activeTrack": 2,
        "kdenlive:docproperties.videoTarget": 2,
        "kdenlive:docproperties.audioTarget": 1,
        "kdenlive:docproperties.enableproxy": 0,
        "kdenlive:docproperties.position": 0,
        "kdenlive:docproperties.zoom": 8,
        "kdenlive:documentnotes": "Built by ReelStudio. See steps/ for every decision (cuts.json has reasons).",
        "xml_retain": 1})
    for pid, length in bin_entries:
        ET.SubElement(main_bin, "entry", {"producer": pid, "in": "0", "out": str(length - 1)})

    black = ET.SubElement(doc.mlt, "producer", {"id": "black_track", "in": "0", "out": str(total - 1)})
    Doc.props(black, {"length": 2147483647, "eof": "continue", "resource": "black", "aspect_ratio": 1,
                      "mlt_service": "color", "mlt_image_format": "rgba", "set.test_audio": 0})

    # ---- timeline producers (one per track, like Kdenlive does)
    a_prod = doc.producer({**av, "kdenlive:id": bin_ids["main"], "set.test_image": 1, "set.test_audio": 0}, src_len)
    v_prod = doc.producer({**av, "kdenlive:id": bin_ids["main"], "set.test_audio": 1, "set.test_image": 0}, src_len)
    clips = [(c["out_in"], c["src_in"], c["src_out"] - 1) for c in tl["clips"]]
    # PC-B: no click at a join - every piece of the voice fades in and out over AUDIO_FADE frame(s)
    a1 = doc.track([(s, a_prod, i, o, bin_ids["main"], audio_fades(i, o)) for s, i, o in clips], True, "A1 voice")

    # overlays -> two lanes so overlaps can coexist
    lanes: list[list[tuple]] = [[], []]
    lane_end = [0, 0]
    splits: list[tuple[int, int, int]] = []       # (first frame, end frame, dy) of the splits in the edit
    for o in sorted(ovs, key=lambda x: x["start"]):
        s, e = round(o["start"] * fps), min(round(o["end"] * fps), total)
        if e - s < 2:
            continue
        lane = 0 if lane_end[0] <= s else 1 if lane_end[1] <= s else None
        if lane is None:
            ctx.log(f"overlay {o['index']} dropped: more than two at once")
            audit.decision(f"overlay {o['index']} in the edit", "dropped", "more than two overlays at once", "two lanes")
            continue
        props, length = ov_props(o)
        e = min(e, s + length)               # an animated clip is exactly e - s frames long
        pid = doc.producer({**props, "set.test_audio": 1}, length)
        lanes[lane].append((s, pid, 0, e - s - 1, bin_ids[f"ov{o['index']}"]))
        lane_end[lane] = e
        if o.get("layout") == "split":
            splits.append((s, e, int(o.get("dy") or 0)))
    # V1: the talking head, cut at the edges of every split; the piece under a panel is moved down
    # (SPL4: never further than the panel is high, so the panel hides what the move uncovers)
    v1 = doc.track([(s, v_prod, i, o, bin_ids["main"], [move_down(dy)] if dy else None)
                    for s, i, o, dy in v1_entries([(c["out_in"], c["src_in"], c["src_out"]) for c in tl["clips"]],
                                                  splits)], False, "V1 talking head")
    v2 = doc.track(lanes[0], False, "V2 overlays")
    v3 = doc.track(lanes[1], False, "V3 overlays")
    video_tracks = [v1, v2, v3]
    if cap_clip:
        cap_pid = doc.producer({**mov_props(proj.dir / cap_clip["path"], "captions (animated)", "captions"),
                                "set.test_audio": 1}, cap_clip["frames"])
        # one clip, cut at the splits: between a split's edges the captions sit at the seam (SPL6)
        try:
            shift = seam_shift(read_json(ctx.out("captions") / "captions.json")["y"])
        except (FileNotFoundError, KeyError, TypeError):
            shift = seam_shift(1400)
        cap_total = min(total, cap_clip["frames"])
        video_tracks.append(doc.track(
            [(a, cap_pid, a, b - 1, bin_ids["captions"], [move_down(shift)] if k is not None else None)
             for a, b, k in cut_at(cap_total, splits)], False, "V4 captions"))

    # ---- main tractor
    main = ET.SubElement(doc.mlt, "tractor", {"id": "maintractor", "in": "0", "out": str(total - 1)})
    Doc.props(main, {"kdenlive:projectTractor": 1})
    for t in ["black_track", a1, *video_tracks]:
        ET.SubElement(main, "track", {"producer": t})
    tr = ET.SubElement(main, "transition", {"id": doc._id("transition")})
    Doc.props(tr, {"a_track": 0, "b_track": 1, "mlt_service": "mix", "kdenlive_id": "mix",
                   "internal_added": 237, "always_active": 1, "accepts_blanks": 1, "sum": 1})
    for b in range(2, 2 + len(video_tracks)):
        tr = ET.SubElement(main, "transition", {"id": doc._id("transition")})
        Doc.props(tr, {"a_track": 0, "b_track": b, "version": "0.1", "mlt_service": "frei0r.cairoblend",
                       "kdenlive_id": "frei0r.cairoblend", "internal_added": 237, "always_active": 1})
    doc.filters(main, TRACK_FILTERS + ([] if cap_clip else [{
        "mlt_service": "avfilter.subtitles", "internal_added": 237, "av.filename": str(subs),
        "av.alpha": 1, "kdenlive:locked": 0, "disable": 0}]))

    ET.indent(doc.mlt, space=" ")
    ET.ElementTree(doc.mlt).write(kd_path, encoding="utf-8", xml_declaration=True)
    n_anim = sum(1 for o in ovs if str(o["index"]) in anim)
    ctx.log(f"wrote {kd_path.name}: {len(tl['clips'])} clips on V1/A1, "
            f"{len(lanes[0]) + len(lanes[1])} overlays on V2/V3 ({n_anim} animated), "
            + ("animated captions on V4" if cap_clip else "captions as subtitles") + ", no hook card"
            + (f"; {len(splits)} split(s): V1 moved down and captions at the seam for "
               + ", ".join(f"{a / fps:.2f}-{b / fps:.2f}s (dy {dy})" for a, b, dy in splits) if splits else ""))
    ctx.artifact(kd_path, "Kdenlive project")
    if not cap_clip:
        ctx.artifact(subs, "subtitle track")
