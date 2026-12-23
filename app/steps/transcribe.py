"""2. Transcribe: WhisperX -> word-level timestamps.

Whisper normally "cleans up" disfluencies; the initial prompt below is written
the way people actually talk, which nudges it to keep um/uh so the cut step can
remove them. Output: transcript.json
  {language, duration, segments:[{id,start,end,text,words:[{w,s,e}]}]}
"""
import gc

from .. import audit
from ..core import read_json, write_json
from ..llm import unload_all

FILLER_PROMPT = ("Umm, so, uh, I was, like, running the model locally and, um, "
                 "it was, uh, you know, pretty fast. Hmm.")


def _fill_missing_times(words: list[dict], seg_start: float, seg_end: float) -> None:
    """WhisperX can't align some tokens (numbers, symbols): borrow neighbours' times."""
    for i, w in enumerate(words):
        if w.get("s") is None:
            prev_e = next((words[j]["e"] for j in range(i - 1, -1, -1)
                           if words[j].get("e") is not None), seg_start)
            w["s"] = prev_e
        if w.get("e") is None:
            nxt_s = next((words[j]["s"] for j in range(i + 1, len(words))
                          if words[j].get("s") is not None), seg_end)
            w["e"] = max(nxt_s, w["s"] + 0.05)


def run(ctx) -> None:
    # a clip of a long video: its transcript was cut from the source's (Find Clips), re-timed
    pre = ctx.project.state.get("transcript_from")
    if pre and (ctx.project.dir / pre).exists():
        tr = read_json(ctx.project.dir / pre)
        write_json(ctx.dir / "transcript.json", tr)
        (ctx.dir / "transcript.txt").write_text(
            "\n".join(f"[{s['id']:03d} {s['start']:7.2f}-{s['end']:7.2f}] {s['text']}" for s in tr["segments"]))
        ctx.log(f"reused the source video's transcript ({tr.get('from_source', '?')}): "
                f"{len(tr['segments'])} segments, no WhisperX run")
        ctx.artifact(ctx.dir / "transcript.json")
        ctx.artifact(ctx.dir / "transcript.txt", "readable transcript")
        return
    spec = ctx.model or "whisperx:large-v3"
    engine, _, size = spec.partition(":")
    if engine != "whisperx":
        raise ValueError(f"unsupported transcriber '{spec}'")

    unload_all(ctx.log)
    import torch
    import whisperx

    from .. import gpu
    from ..media import sound_file
    audio_path = sound_file(ctx.out("ingest"))          # normalized.mp4, or sound.m4a for 360 footage
    audio = whisperx.load_audio(str(audio_path))
    duration = len(audio) / 16000

    def transcribe(on_gpu: bool) -> dict:
        """WhisperX + word alignment on one device, from the start (the graphics card first:
        app/gpu.py - on the CPU the same models run in int8, many times slower)."""
        if on_gpu and not torch.cuda.is_available():
            raise RuntimeError("PyTorch finds no CUDA device")
        device = "cuda" if on_gpu else "cpu"
        compute = "float16" if on_gpu else "int8"
        ctx.log(f"loading WhisperX {size} on {device} ({compute})")
        audit.tool("whisperx", [f"model={size}", f"device={device}", f"compute_type={compute}", "language=en",
                                "batch_size=16", "word alignment=on"], audio=str(audio_path))
        model = align_model = None
        try:
            model = whisperx.load_model(size, device, compute_type=compute, language="en",
                                        asr_options={"initial_prompt": FILLER_PROMPT,
                                                     "suppress_tokens": []})
            ctx.progress(0.15)
            ctx.log("transcribing…")
            result = model.transcribe(audio, batch_size=16, language="en")
            del model
            model = None
            gc.collect()
            ctx.progress(0.6)

            ctx.log("aligning words…")
            align_model, meta = whisperx.load_align_model(language_code=result["language"], device=device)
            return whisperx.align(result["segments"], align_model, meta, audio, device,
                                  return_char_alignments=False)
        finally:
            del model, align_model
            gc.collect()
            if on_gpu and torch.cuda.is_available():
                torch.cuda.empty_cache()

    result = gpu.first("models", "the speech is transcribed", transcribe, ctx.log)
    ctx.progress(0.95)

    segments = []
    for i, seg in enumerate(result["segments"]):
        words = [{"w": w.get("word", "").strip(), "s": w.get("start"), "e": w.get("end")}
                 for w in seg.get("words", []) if w.get("word", "").strip()]
        _fill_missing_times(words, seg["start"], seg["end"])
        segments.append({"id": i, "start": round(seg["start"], 3), "end": round(seg["end"], 3),
                         "text": seg["text"].strip(),
                         "words": [{**w, "s": round(w["s"], 3), "e": round(w["e"], 3)}
                                   for w in words]})

    out = ctx.dir / "transcript.json"
    write_json(out, {"language": result.get("language", "en"), "duration": duration,
                     "segments": segments})
    (ctx.dir / "transcript.txt").write_text(
        "\n".join(f"[{s['id']:03d} {s['start']:7.2f}-{s['end']:7.2f}] {s['text']}"
                  for s in segments))
    ctx.log(f"{len(segments)} segments, {sum(len(s['words']) for s in segments)} words")
    ctx.artifact(out)
    ctx.artifact(ctx.dir / "transcript.txt", "readable transcript")
