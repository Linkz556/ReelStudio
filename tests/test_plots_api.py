"""Recordings, clips and plots on disk and through the API: the views, the three buttons
(pick, render anyway, plan again), the Plot and Pace & Cut steps with a fake model, and the
promise to projects made before plots existed - looking at one never changes it."""
from __future__ import annotations

import hashlib
import json

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from app import history, pipeline, plots
from app.clips import with_cta
from app.core import Project
from app.overlay_rules import cover_cuts
from app.pipeline import REEL_STEPS, SHARED, STEP_NAMES, first_step
from tests.fakes import fake_transcript

CLIP = "2026-12-22_local-models"
OLD_ORDERS = {      # the step folders three generations of the app left behind
    "13 steps": ["ingest", "transcribe", "reframe", "cut", "hooks", "assemble", "overlay_plan", "overlays",
                 "captions", "motion", "kdenlive", "render", "post_caption"],
    "15 steps": ["ingest", "transcribe", "split", "reframe", "cut", "hooks", "assemble", "overlay_plan", "overlays",
                 "overlay_check", "captions", "motion", "kdenlive", "render", "post_caption"],
}


def done(names) -> dict:
    return {n: {"status": "done", "progress": 1, "started": 100.0, "ended": 110.0, "artifacts": []} for n in names}


def a_plot(id, hook_seg, body, ending, weak=False, cta=(), goal="learn", **hook) -> dict:
    return {"id": id, "title": f"Plot {id + 1}", "goal": goal, "why": "clear",
            "hook": {"id": "H1", "kind": "claim", "text": "A line.", "seconds": 2.0, "mode": "opening", "seg": hook_seg,
                     "i0": 0, "i1": 3, **hook},
            "middle": [{"point": "the point", "ids": [i for i in body if i not in ending]}] if set(body) - set(ending) else [],
            "ending": {"ids": list(ending)}, "body": list(body), "order_reason": "", "seconds": 9.0, "cta_ids": list(cta),
            "weak": weak, "weak_reason": "it stops half way" if weak else None,
            "suggested_line": "And now it runs." if weak else None}


def seed_clip(ws, slug=CLIP, plan=None, transcript=None, **state) -> Project:
    d = ws.projects / slug
    for name, file, data in (("transcribe", "transcript.json", transcript or fake_transcript(10.0)),
                             ("plot", "plots.json", plan if plan is not None else {"topic": "local models", "cta": None, "plots": [
                                 a_plot(0, 0, [0, 1, 2, 3], [3]), a_plot(1, 1, [1, 2], [2], weak=True)]})):
        sd = d / "steps" / f"{STEP_NAMES.index(name) + 1:02d}_{name}"
        sd.mkdir(parents=True)
        (sd / file).write_text(json.dumps(data))
    (d / "project.json").write_text(json.dumps({"slug": slug, "source_name": "take.mp4", "source_path": "", "created": 1.7e9,
                                                "notes": [], "kind": "clip", "status": "plotted", "title": "Local models",
                                                "steps": {**done(SHARED), **{n: {"status": "skipped"} for n in REEL_STEPS}},
                                                **state}))
    return Project(slug)


def seed_reel(ws, clip=CLIP, plot_id=0, status="awaiting_review") -> Project:
    slug = plots.make_reel(Project(clip), {"id": plot_id, "title": f"Plot {plot_id + 1}"})
    Project(slug).update(status=status, steps=done(REEL_STEPS))
    return Project(slug)


def seed_legacy(ws, order="13 steps", slug="2026-11-02_old-reel", kind="reel") -> Project:
    d = ws.projects / slug
    for i, name in enumerate(OLD_ORDERS[order]):
        sd = d / "steps" / f"{i + 1:02d}_{name}"
        sd.mkdir(parents=True)
        (sd / "log.txt").write_text(f"log of {name}\n")
        (sd / "audit.jsonl").write_text(json.dumps({"kind": "begin", "step": name}) + "\n")
    (d / "steps" / f"{OLD_ORDERS[order].index('transcribe') + 1:02d}_transcribe" / "transcript.json").write_text(
        json.dumps(fake_transcript(10.0)))
    hooks = d / "steps" / f"{OLD_ORDERS[order].index('hooks') + 1:02d}_hooks"
    (hooks / "hooks.json").write_text(json.dumps({"options": [{"id": 1, "card_text": "X"}]}))
    (d / "render").mkdir()
    (d / "render" / f"{slug}.mp4").write_bytes(b"not really a video")
    (d / "caption.md").write_text("old caption")
    state = {"slug": slug, "source_name": "old.mp4", "source_path": "", "created": 1.69e9, "notes": [],
             "status": "awaiting_review", "selected_hook": 1, "title": "Old reel", "steps": done(OLD_ORDERS[order])}
    if kind:
        state["kind"] = kind
    (d / "project.json").write_text(json.dumps(state))
    return Project(slug)


def tree(root) -> dict:
    """Every file and folder under root: name -> (content hash, mtime). What 'unchanged' means."""
    out = {}
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        out[rel] = (hashlib.sha1(p.read_bytes()).hexdigest() if p.is_file() else "dir", p.stat().st_mtime_ns)
    return out


# --------------------------------------------------------------------------- pure

STATUSES = list(plots.URGENCY) + ["stopping", "plotted", "split", None, "weird"]


@given(st.lists(st.sampled_from(STATUSES), max_size=8), st.randoms())
def test_most_urgent_MU1_to_MU3(statuses, rnd):
    got = plots.most_urgent(statuses, "none")
    seen = {"running" if s == "stopping" else s for s in statuses if s}
    assert got in seen or got == "none"                                               # MU1
    if got in plots.URGENCY:
        assert not seen & set(plots.URGENCY[:plots.URGENCY.index(got)])               # MU2
    else:
        assert not seen & set(plots.URGENCY)
    shuffled = list(statuses)
    rnd.shuffle(shuffled)
    assert plots.most_urgent(shuffled, "none") == got                                 # MU3


@given(st.one_of(st.none(), st.fixed_dictionaries({"status": st.sampled_from(STATUSES)})))
def test_plot_status_PS1(state):
    s = plots.plot_status(state)
    assert s in plots.PLOT_STATUS and (s == "held") == (not state)


@given(st.sampled_from(["source", "clip", "reel", None]), st.booleans(), st.booleans(), st.sampled_from(STEP_NAMES))
def test_first_step_FS1_to_FS4(kind, is_plot, had_hooks, start):
    state = {"kind": kind, "steps": {"hooks": {}} if had_hooks else {}}
    if is_plot and kind == "reel":
        state["plot_of"] = "some-clip"
    got = first_step(state, start)
    i, g = STEP_NAMES.index(start), STEP_NAMES.index(got)
    if kind == "source":
        assert g == min(i, STEP_NAMES.index("split"))                                 # FS1
    elif state.get("plot_of"):
        assert got in REEL_STEPS and g == max(i, STEP_NAMES.index("cut"))             # FS3
    elif kind == "clip":
        assert got in SHARED and g == min(i, STEP_NAMES.index("plot"))                # FS2
    elif pipeline.is_legacy_reel(state):
        assert got == (start if i > STEP_NAMES.index("assemble") else STEP_NAMES[min(i, STEP_NAMES.index("plot"))])
    else:
        assert got == start                                                           # FS4


@given(st.lists(st.sampled_from(["Um,", "so", "join", "us.", "uh", "Every", "day", "UM"]), max_size=8))
def test_spoken_SK1(ws):
    out = plots.spoken(" ".join(ws), ["um", "uh"])
    want = [w for w in ws if w.lower().strip(",.") not in ("um", "uh")]
    assert out.lower().split() == [w.lower() for w in want] and out[1:] == " ".join(want)[1:]
    assert plots.spoken("Um, so join us.", ["um"]) == "So join us."


def test_step_order_keeps_the_numbers_of_the_edit_steps():
    """'hooks' went and 'plot' came in before 'cut': Assemble .. Post Caption keep 07..15, so the
    folders of every reel already made keep their names."""
    assert STEP_NAMES == ["ingest", "transcribe", "split", "reframe", "plot", "cut", "assemble", "overlay_plan",
                          "overlays", "overlay_check", "captions", "motion", "kdenlive", "render", "post_caption"]
    assert list(SHARED) == STEP_NAMES[:5] and list(REEL_STEPS) == STEP_NAMES[5:]
    assert [STEP_NAMES.index(n) + 1 for n in ("assemble", "render", "post_caption")] == [7, 14, 15]


spans_st = st.lists(st.tuples(st.floats(0.5, 55), st.floats(0.4, 6)), max_size=6).map(
    lambda xs: [(round(a, 2), round(a + d, 2)) for a, d in xs])


@given(spans_st, st.lists(st.floats(0.2, 60), max_size=12), st.floats(20, 62))
def test_cover_cuts_CC1_to_CC5(spans, cuts, dur):
    lead, reach, first, max_show = 0.15, 0.6, 0.5, 4.0
    out = cover_cuts(spans, cuts, dur, lead, reach, first, max_show)
    assert len(out) == len(spans)                                                     # CC1
    for (a, b), (x, y) in zip(spans, out):
        assert x <= a + 0.006 and y >= b - (a - x) - 0.011 and a - x < reach + lead + 0.01 and y - b < reach + lead + 0.01
        assert y - x >= (b - a) - 0.011 and y - x <= max(max_show, b - a) + 0.011     # CC2
        assert x >= min(first, a) - 0.006 and y <= max(dur - 0.2, b) + 0.006          # CC4
        near_start = [c for c in cuts if c - lead < a <= c + reach]
        near_end = [c for c in cuts if c - reach <= b < c + lead]
        if not near_start and not near_end:
            assert (x, y) == (a, b)                                                   # CC5
    for i in range(len(spans)):
        for j in range(len(spans)):
            if spans[i][1] <= spans[j][0]:
                assert out[i][1] <= out[j][0] + 0.011                                 # CC3


def test_cover_cuts_puts_the_window_over_the_jump():
    assert cover_cuts([(10.2, 13.0)], [10.0], 60) == [(9.85, 13.0)]       # starts just after a cut -> before it
    assert cover_cuts([(10.0, 12.8)], [13.0], 60) == [(10.0, 13.15)]      # ends just before a cut -> after it
    assert cover_cuts([(10.0, 13.0)], [11.5, 20.0], 60) == [(10.0, 13.0)]  # the cut is under it already
    assert cover_cuts([(21.0, 25.0)], [20.67], 60) == [(20.52, 24.52)]    # as long as it may be: shifted whole


@given(st.integers(3, 12), st.data())
def test_with_cta_WC1_to_WC3(n, data):
    from app.split_math import pieces
    segs = [{"id": i * 2, "start": i * 5.0, "end": i * 5.0 + 4.0, "text": "x"} for i in range(n)]
    ids = [g["id"] for g in segs]
    own = sorted(data.draw(st.lists(st.sampled_from(ids), min_size=1, unique=True)))
    cta = sorted(data.draw(st.lists(st.sampled_from(ids), max_size=2, unique=True)))
    pos_own = [ids.index(i) for i in own]
    clip = {"ids": own, "pieces": pieces(segs, pos_own)}
    ps, pos, extra = with_cta(clip, segs, cta)
    assert set(pos_own) <= set(pos) and pos == sorted(set(pos))                       # WC1
    assert extra == [ids.index(i) for i in cta] and set(extra) <= set(pos) | (set() if cta else set(extra))   # WC2
    assert ps == pieces(segs, pos)                                                    # WC3
    if not cta:
        assert (ps, pos) == (clip["pieces"], pos_own)


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture], max_examples=40)
@given(st.lists(st.tuples(st.sampled_from("abcdef"), st.sampled_from([None, "g1", "g2"])), max_size=10),
       st.sampled_from("abcdef"), st.sampled_from([None, "g1", "g2"]), st.integers(0, 6))
def test_history_recent_HR1_to_HR3(workspace, entries, me, group, n):
    history.PATH.unlink(missing_ok=True)
    for slug, g in entries:
        history.record(slug, {"title": slug, **({"group": g} if g else {})})
    got = history.recent(me, n, group)
    assert all(v["slug"] != me for v in got)                                          # HR1
    assert not group or all(v.get("group") != group for v in got)                     # HR2
    assert len(got) <= n and [v["ts"] for v in got] == sorted((v["ts"] for v in got), reverse=True)   # HR3
    assert history.group_of({"plot_of": "c"}) == "c" and history.group_of({"kind": "reel"}) is None


# --------------------------------------------------------------------------- views and buttons

def test_views_of_a_planned_clip(client, workspace):
    seed_clip(workspace)
    reel = seed_reel(workspace)
    r = client.get("/api/recordings").json()["recordings"]
    assert [(x["slug"], x["status"], x["legacy"]) for x in r] == [(CLIP, "awaiting_review", False)]
    rec = client.get(f"/api/recordings/{CLIP}").json()
    assert [c["slug"] for c in rec["clips"]] == [CLIP] and (rec["clips"][0]["plot_count"], rec["clips"][0]["ready_count"]) == (2, 0)
    for name in (CLIP, reel.slug):                                    # a reel's name means its clip
        v = client.get(f"/api/clips/{name}/plots").json()
        assert (v["slug"], v["legacy"], v["legacy_reel"], v["selected"]) == (CLIP, False, None, 0)
        assert [(p["id"], p["status"], p["reel"], p["weak"]) for p in v["plots"]] == [
            (0, "awaiting_review", reel.slug, False), (1, "held", None, True)]
        assert v["plots"][1]["weak_reason"] == "it stops half way" and v["plots"][1]["suggested_line"] == "And now it runs."
        assert v["plots"][0]["ending"]["text"] == "That is all you need to get started today."
        assert v["plots"][0]["middle"][0]["text"].startswith("Running models locally")
    state = client.get("/api/state").json()
    assert [s["name"] if isinstance(s, dict) else s[0] for s in state["steps"]] == STEP_NAMES
    by = {p["slug"]: p for p in state["projects"]}
    assert (by[reel.slug]["kind"], by[reel.slug]["plot_of"], by[reel.slug]["plot_id"]) == ("reel", CLIP, 0)
    assert by[CLIP]["kind"] == "clip"


def test_a_clip_whose_plots_are_all_held_is_held_and_one_not_planned_says_so(client, workspace):
    seed_clip(workspace, plan={"topic": "t", "cta": None, "plots": [a_plot(0, 0, [0, 1], [1], weak=True)]})
    assert client.get(f"/api/clips/{CLIP}/plots").json()["status"] == "held"
    assert client.get("/api/recordings").json()["recordings"][0]["status"] == "held"
    seed_clip(workspace, "2026-12-22_fresh", plan={}, status="queued", steps={})
    v = client.get("/api/clips/2026-12-22_fresh/plots").json()
    assert (v["legacy"], v["plots"], v["legacy_reel"], v["status"]) == (False, [], None, "queued")


def test_pick_a_plot_renders_nothing(client, workspace, no_jobs):
    seed_clip(workspace)
    assert client.post(f"/api/clips/{CLIP}/plot", json={"plot_id": 7}).status_code == 400
    assert client.post(f"/api/clips/{CLIP}/plot", json={"plot_id": 1}).status_code == 200
    assert Project(CLIP).state["selected_plot"] == 1 and no_jobs.submitted == []
    assert client.get(f"/api/clips/{CLIP}/plots").json()["selected"] == 1
    assert sorted(d.name for d in workspace.projects.iterdir()) == [CLIP]
    assert client.post("/api/clips/ghost/plot", json={"plot_id": 0}).status_code == 404


def test_render_anyway_makes_the_held_plots_reel_once(client, workspace, no_jobs):
    seed_clip(workspace)
    assert client.post(f"/api/clips/{CLIP}/plots/9/render").status_code == 404
    r = client.post(f"/api/clips/{CLIP}/plots/1/render")
    assert r.status_code == 200 and r.json()["reel"] == f"{CLIP}-plot2"
    assert no_jobs.submitted == [(f"{CLIP}-plot2", "cut")]
    st_ = Project(f"{CLIP}-plot2").state
    assert (st_["kind"], st_["plot_of"], st_["plot_id"], st_["status"]) == ("reel", CLIP, 1, "queued")
    assert client.post(f"/api/clips/{CLIP}/plots/1/render").status_code == 409        # already queued
    assert len(no_jobs.submitted) == 1
    assert client.get(f"/api/clips/{CLIP}/plots").json()["plots"][1]["status"] == "queued"


def test_render_anyway_is_refused_while_the_clip_is_planned(client, workspace, no_jobs):
    seed_clip(workspace)
    no_jobs.busy_slugs.add(CLIP)
    assert client.post(f"/api/clips/{CLIP}/plots/1/render").status_code == 409
    assert sorted(d.name for d in workspace.projects.iterdir()) == [CLIP]


def test_plan_again_sets_the_old_reels_aside_and_never_deletes(client, workspace, no_jobs):
    seed_clip(workspace)
    reel = seed_reel(workspace)
    (reel.dir / "render").mkdir()
    (reel.dir / "render" / "x.mp4").write_bytes(b"v")
    r = client.post(f"/api/clips/{CLIP}/replan")
    assert r.status_code == 200 and r.json()["archived"] == [reel.slug]
    assert no_jobs.submitted == [(CLIP, "plot")]
    old = list((workspace.projects / "_old").iterdir())
    assert len(old) == 1 and old[0].name.startswith(reel.slug) and (old[0] / "render" / "x.mp4").read_bytes() == b"v"
    assert not reel.dir.exists() and plots.reels_of(CLIP) == {}
    assert [p.slug for p in Project.all()] == [CLIP]                   # _old is not a project


@pytest.mark.parametrize("status,busy", [("approved", False), ("running", False), ("awaiting_review", True)])
def test_plan_again_is_refused_for_an_approved_or_busy_plot(client, workspace, no_jobs, status, busy):
    seed_clip(workspace)
    reel = seed_reel(workspace, status=status)
    if busy:
        no_jobs.busy_slugs.add(reel.slug)
    before = tree(workspace.projects)
    assert client.post(f"/api/clips/{CLIP}/replan").status_code == 409
    assert tree(workspace.projects) == before and no_jobs.submitted == []


def test_plots_belong_to_a_clip_not_to_a_recording_with_several(client, workspace):
    seed_clip(workspace, "2026-12-22-long", plan={}, kind="source", status="split")
    assert client.post("/api/clips/2026-12-22-long/replan").status_code == 400
    assert client.post("/api/clips/2026-12-22-long/plots/0/render").status_code == 400


def test_make_reels_skips_weak_plots_and_never_makes_one_twice(workspace):
    clip = seed_clip(workspace)
    logs = []
    assert plots.make_reels(clip, log=logs.append) == [f"{CLIP}-plot1"]
    assert any("weak ending - held" in m for m in logs)
    assert plots.make_reels(clip, log=logs.append) == []
    assert plots.reels_of(CLIP) == {0: f"{CLIP}-plot1"} and Project(CLIP).state["selected_plot"] == 0


def test_when_every_plot_is_weak_the_best_two_are_rendered(workspace):                             # TR2
    weak = [a_plot(n, 0, [0, 1], [1], weak=True) for n in range(3)]
    clip = seed_clip(workspace, plan={"topic": "t", "cta": None, "plots": weak})
    assert plots.make_reels(clip) == [f"{CLIP}-plot1", f"{CLIP}-plot2"]
    assert plots.make_reels(clip) == []
    assert [p["status"] for p in plots.clip_plots(CLIP)["plots"]] == ["queued", "queued", "held"]


def test_a_reel_finds_its_clip_after_the_clip_was_renamed(workspace):
    clip = seed_clip(workspace)
    reel = seed_reel(workspace)
    new = "2026-12-22_another-name"
    clip.dir.rename(workspace.projects / new)
    Project(new).update(slug=new, renamed_from=CLIP)
    assert pipeline.step_path(reel, "transcribe") == workspace.projects / new / "steps" / "02_transcribe"
    assert plots.plot_of_reel(reel)[1]["id"] == 0


# --------------------------------------------------------------------------- reels made before plots

@pytest.mark.parametrize("order", list(OLD_ORDERS))
@pytest.mark.parametrize("kind", ["reel", None])
def test_looking_at_an_old_reel_changes_nothing(client, workspace, order, kind):
    p = seed_legacy(workspace, order, kind=kind)
    before = tree(workspace.projects)
    assert client.get("/api/state").status_code == 200
    r = client.get("/api/recordings").json()["recordings"]
    assert [(x["slug"], x["legacy"]) for x in r] == [(p.slug, True)]
    assert client.get(f"/api/recordings/{p.slug}").status_code == 200
    v = client.get(f"/api/clips/{p.slug}/plots").json()
    assert (v["legacy"], v["plots"], v["legacy_reel"]) == (True, [], p.slug)
    full = client.get(f"/api/projects/{p.slug}").json()
    assert full["state"]["slug"] == p.slug and full["logs"]["cut"] == "log of cut\n" and full["caption"] == "old caption"
    for step in ("cut", "hooks", "overlay_plan", "render"):
        client.get(f"/api/projects/{p.slug}/io/{step}")
        client.get(f"/api/projects/{p.slug}/audit/{step}")
    # (GET .../audit is left out: it rebuilds AUDIT.md on purpose, as it always did)
    assert client.get(f"/api/projects/{p.slug}/file", params={"path": f"render/{p.slug}.mp4"}).status_code == 200
    for name in ("cut", "hooks", "render"):                            # found by name, whatever its number
        assert pipeline.find_step_dir(p, name).name == f"{OLD_ORDERS[order].index(name) + 1:02d}_{name}"
    assert tree(workspace.projects) == before


def test_planning_an_old_reel_again_moves_its_edit_aside_and_deletes_nothing(workspace):
    p = seed_legacy(workspace, "15 steps")
    files = {h for h, _ in tree(p.dir).values() if h != "dir"}
    assert first_step(p.state, "cut") == "plot" and first_step(p.state, "captions") == "captions"
    notes = pipeline.upgrade_legacy(p)
    st_ = Project(p.slug).state
    assert st_["kind"] == "clip" and set(st_["steps"]) <= set(SHARED) and "planned again" in notes[0]
    left = sorted(d.name for d in (p.dir / "steps").iterdir())
    assert left == ["01_ingest", "02_transcribe", "03_split", "04_reframe", "_old"]
    assert sorted(d.name[3:] for d in (p.dir / "steps" / "_old").iterdir()) == sorted(
        n for n in OLD_ORDERS["15 steps"] if n not in SHARED)
    assert (p.dir / "render" / f"{p.slug}.mp4").is_file() and (p.dir / "caption.md").read_text() == "old caption"
    after = {h for h, _ in tree(p.dir).values() if h != "dir"}
    assert files - after == {hashlib.sha1((p.dir / "project.json").read_bytes()).hexdigest()} - after or files - after <= {
        h for h in files if h not in after and len(files - after) == 1}             # only project.json changed


# --------------------------------------------------------------------------- the steps, with a fake model

def ctx_for(project, name):
    return pipeline.Ctx(project, STEP_NAMES.index(name) + 1, name)


def test_pace_and_cut_plays_the_plot_and_a_teaser_twice(workspace):
    tr = fake_transcript(40.0, ["Running models locally is easier than you think.", "Um first you check your memory.",
                                "Then you pick a model size that fits.", "After that it simply runs on your own card.",
                                "That is all you need to get started today.", "Follow along, I post every day."])
    n3 = sum(len(g["words"]) for g in tr["segments"][:3])
    teaser = a_plot(0, 3, [1, 2, 3, 4], [4], cta=[5], mode="front", kind="preview", i0=n3, i1=n3 + 4)
    seed_clip(workspace, plan={"topic": "local models", "cta": {"ids": [5], "text": "Follow along, I post every day."},
                               "plots": [teaser]}, transcript=tr)
    reel = seed_reel(workspace)
    from app.steps import cut
    cut.run(ctx_for(reel, "cut"))
    out = json.loads((reel.dir / "steps" / "06_cut" / "cuts.json").read_text())
    roles = [b["role"] for b in out["order"]]
    assert roles == ["hook", "middle", "middle", "middle", "ending", "cta"]
    assert out["pieces"][0]["role"] == "hook" and out["pieces"][1]["role"] == "middle"
    hook, body = out["pieces"][0], out["pieces"][1:]
    assert any(p["s"] <= hook["s"] and p["e"] >= hook["e"] for p in body)             # the teaser's words play again
    assert all(a["s"] < a["e"] for a in out["pieces"])
    reasons = {r["kind"]: r["reason"] for r in out["removed"]}
    assert reasons["content"] == "not in this plot" and reasons["filler"] == "filler 'Um'"
    assert out["kept_duration"] < out["source_duration"] and out["locked"] is False
    # a hand edit: sentence 2 out, locked
    path = reel.dir / "steps" / "06_cut" / "cuts.json"
    path.write_text(json.dumps({**out, "locked": True, "llm_removed": [{"id": 2, "reason": "mine"}]}))
    cut.run(ctx_for(reel, "cut"))
    again = json.loads(path.read_text())
    assert again["locked"] and 2 not in [i for m in again["plot"]["middle"] for i in m["ids"]]
    assert again["kept_duration"] < out["kept_duration"]


def planner(plan, judge=None, hook_ok=True, cta=True):
    asked = []

    def chat(model, system, user, **kw):
        asked.append(system.split("\n")[0][:40])
        if system.startswith("You plan short vertical videos"):
            return plan
        if system.startswith("A stranger scrolling"):
            return {"ok": hook_ok, "why": "x"}
        if system.startswith("You judge the ENDING"):
            return judge if judge is not None else {"payoff": "strong", "reason": "it lands", "suggested_line": ""}
        if system.startswith("Is this line"):
            return {"cta": cta}
        if system.startswith("You planned a short video and picked a hook"):
            return {"id": "H1", "kind": "claim"}
        return {"add": [], "remove": []}
    chat.asked = asked
    return chat


TALK = ["Running models locally is easier than you think.", "First you check how much memory your card has.",
        "Then you pick a model size that fits.", "After that it simply runs on your own card.",
        "That is all you need to get started today.", "So follow along, I post a new video every day."]


def plan_with(workspace, monkeypatch, chat, slug=CLIP):
    from app.steps import plot
    clip = seed_clip(workspace, slug, plan={}, transcript=fake_transcript(24.0, TALK), status="running")
    monkeypatch.setattr(plot, "chat_json", chat)
    plot.run(ctx_for(clip, "plot"))
    return json.loads((clip.dir / "steps" / "05_plot" / "plots.json").read_text())


def test_plot_step_validates_everything_the_model_says(workspace, monkeypatch):
    reply = {"topic": "Local models", "plots": [
        {"title": "Easy", "goal": "learn", "hook": {"id": "H1", "kind": "claim"},
         "middle": [{"point": "memory", "ids": [1, 0, 99, 5]}, {"point": "size", "ids": [2, 1]}], "ending": {"ids": [4, 5]}},
        {"title": "The same again", "goal": "try", "hook": {"id": "H1", "kind": "result"},
         "middle": [{"point": "memory", "ids": [0, 1, 2]}], "ending": {"ids": [4]}},
        {"title": "Nonsense", "goal": "sell", "hook": "H77", "middle": "all of it", "ending": None}]}
    out = plan_with(workspace, monkeypatch, planner(reply))
    assert out["topic"] == "Local models" and out["cta"]["ids"] == [5]
    assert len(out["plots"]) == 1 and out["dropped"]                                  # PL5: the twin is dropped
    p = out["plots"][0]
    assert p["body"] == [0, 1, 2, 4] and p["ending"]["ids"] == [4] and p["cta_ids"] == [5]   # PL7: never in the body
    assert p["hook"]["text"] == "Running models locally is easier than you think." and p["hook"]["mode"] == "opening"
    assert p["weak"] is False and p["goal"] == "learn" and p["id"] == 0


def test_plot_step_holds_a_weak_or_unjudged_ending_and_a_rule_can_make_it_weak(workspace, monkeypatch):
    reply = {"topic": "t", "plots": [{"title": "Easy", "goal": "learn", "hook": {"id": "H1", "kind": "claim"},
                                     "middle": [{"point": "m", "ids": [0, 1, 2]}], "ending": {"ids": [4]}}]}
    weak = plan_with(workspace, monkeypatch, planner(reply, judge={"payoff": "weak", "reason": "it trails off",
                                                                  "suggested_line": "And that is it."}))
    assert (weak["plots"][0]["weak"], weak["plots"][0]["weak_reason"], weak["plots"][0]["suggested_line"]) == (
        True, "it trails off", "And that is it.")
    junk = plan_with(workspace, monkeypatch, planner(reply, judge="???"), slug="2026-12-22_b")
    assert junk["plots"][0]["weak"] is True                                           # unreadable never passes
    clip = Project(CLIP)
    assert plots.make_reels(clip, log=lambda m: None) == [f"{CLIP}-plot1"]             # TR2: the only plot, though weak


def test_plot_step_falls_back_to_the_opening_sentence_when_no_hook_is_usable(workspace, monkeypatch):
    reply = {"topic": "t", "plots": [{"title": "Easy", "goal": "learn", "hook": {"id": "H42", "kind": "claim"},
                                     "middle": [{"point": "m", "ids": [1, 2]}], "ending": {"ids": [4]}}]}
    out = plan_with(workspace, monkeypatch, planner(reply, hook_ok=False))
    h = out["plots"][0]["hook"]
    assert h["mode"] == "opening" and h["kind"] != "preview" and h["seg"] == out["plots"][0]["body"][0]
    assert out["plots"][0]["note"]


@pytest.mark.parametrize("reply", [{}, {"plots": []}, {"plots": [{"title": "x", "middle": [], "ending": {"ids": [77]}}]}, "?"])
def test_plot_step_with_no_usable_plan_stops_with_a_clear_error(workspace, monkeypatch, reply):
    with pytest.raises(RuntimeError, match="plot"):
        plan_with(workspace, monkeypatch, planner(reply))


def test_no_call_to_action_is_ever_invented(workspace, monkeypatch):
    reply = {"topic": "t", "plots": [{"title": "Easy", "goal": "learn", "hook": {"id": "H1", "kind": "claim"},
                                     "middle": [{"point": "m", "ids": [0, 1, 2]}], "ending": {"ids": [4]}}]}
    out = plan_with(workspace, monkeypatch, planner(reply, cta=False))                 # the model says: not one
    assert out["cta"] is None and out["plots"][0]["cta_ids"] == []


def test_plot_step_uses_the_first_rule_found_line_that_fits_when_the_models_pick_does_not(workspace, monkeypatch):
    reply = {"topic": "t", "plots": [{"title": "Easy", "goal": "learn", "hook": {"id": "H42", "kind": "claim"},
                                     "middle": [{"point": "m", "ids": [1, 2]}], "ending": {"ids": [4]}}]}
    chat = planner(reply)
    monkeypatch.setattr(chat, "__defaults__", None, raising=False)
    out = plan_with(workspace, monkeypatch, lambda m, s, u, **k: {"id": "H43"} if s.startswith("You planned a short video and picked") else chat(m, s, u, **k))
    p = out["plots"][0]
    assert p["hook"]["id"] == "H1" and p["hook"]["mode"] == "front" and p["hook"]["seg"] == 0 and 0 not in p["body"]


def test_a_plot_too_short_to_be_a_video_is_dropped(workspace, monkeypatch):
    from app.steps import plot
    monkeypatch.setitem(plot.DEFAULTS, "min_usable", 14.0)
    reply = {"topic": "t", "plots": [
        {"title": "Whole", "goal": "learn", "hook": {"id": "H1", "kind": "claim"},
         "middle": [{"point": "m", "ids": [0, 1, 2, 3]}], "ending": {"ids": [4]}},
        {"title": "Stub", "goal": "try", "hook": {"id": "H1", "kind": "claim"}, "middle": [], "ending": {"ids": [3]}}]}
    out = plan_with(workspace, monkeypatch, planner(reply))
    assert [p["title"] for p in out["plots"]] == ["Whole"]
    assert any(d["title"] == "Stub" and "usable" in d["reason"] for d in out["dropped"])


def test_words_cut_by_hand_are_gone_from_the_cut_and_the_captions_and_stay_gone(workspace):        # HC1
    from app.steps import assemble, cut
    seed_clip(workspace)
    reel = seed_reel(workspace)
    path = reel.dir / "steps" / "06_cut" / "cuts.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    cut.run(ctx_for(reel, "cut"))
    before = json.loads(path.read_text())
    words = [w for g in fake_transcript(10.0)["segments"] for w in g["words"]]
    i = before["order"][0]["i0"] + 1
    path.write_text(json.dumps({**before, "cut_words": [{"i": i, "w": words[i]["w"]}, {"i": i + 1, "w": "not-that-word"},
                                                        {"i": 9999, "w": "x"}, "junk"]}))
    for _ in range(2):                                                    # a second run keeps the edit
        cut.run(ctx_for(reel, "cut"))
        out = json.loads(path.read_text())
        assert out["cut_words"] == [{"i": i, "w": words[i]["w"]}]
        assert out["kept_duration"] < before["kept_duration"]
    (reel.dir / "steps" / "07_assemble").mkdir(exist_ok=True)
    assemble.run(ctx_for(reel, "assemble"))
    tl = json.loads((reel.dir / "steps" / "07_assemble" / "timeline.json").read_text())
    assert i not in [w["i"] for w in tl["words"]] and i + 1 in [w["i"] for w in tl["words"]]
