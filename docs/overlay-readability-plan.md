# Overlay readability - plan (2026-12-22)

Planned with Opus, implemented with Fable.

## Problem (measured on the real projects)
`graphics.place()` keeps windows off the *whole* face box (union over the time the window is up, plus
a margin) by shrinking them to as little as 40 %. With a face ~175 px wide (Dec 15 reels) windows stay
at 90-100 %. In the Dec 21-22 reels the face area is often 300-800 px wide: 12 of 26 windows were at
half size or less, the smallest 200x188 px of 1080x1920; more diagrams were dropped as "does not fit".
Text may go down to 16 px (`MIN_TEXT`), window titles are at most 24 px with no floor.
The shrink rule predates the 360 work; close framing (360 and webcam) exposed it.

## What the user decided
1. No room beside the face: keep the window readable and let it cover hair, forehead, neck or shoulders
   - never eyes or mouth - AND ALSO use a split layout (overlay on top, speaker below). Both are used.
2. A normal window is 55-85 % of the screen width and at most about a third of its height.
3. Content still unreadable at that size: show it full screen when that makes sense for the topic.
4. The overlays' topics are fine; do not change what they are about.
5. Some videos show one window at a time (>= 2.5 s each), others keep the fast pace with two at once.
6. No camera zoom-out for 360 footage. `reframe` is not touched.
7. Check on `2026-12-22_introduction-to-an-ai-series` and `2026-12-21_how-local-ai-provides-context-to-frontie`,
   keeping cuts, hooks and post caption.

## Rules to build (pure functions first, Hypothesis property tests, thin IO glue)

### Sizes (graphics.py)
- `LAYOUTS` get new readable sizes. For every non-full, non-split window, always:
  RD1 594 <= w <= 918 (55-85 % of 1080); RD2 360 <= h <= 640; RD3 inside the safe area.
  No fallback may go below RD1/RD2. The 40 % shrink ladder goes away.
- Core zone = the part of the face that may never be covered: eyes to mouth. Derive it from the face
  box (start: x 8-92 %, y 22-92 % of the box). Check the constants against real frames; YuNet also
  returns eye and mouth landmarks, use those if they are simple to carry through.
- `place()` returns the window, or "none" when no RD-size rect clears the core zone (RD4). It no
  longer avoids the entire face box, but prefers the least face overlap, then the planned spot.
- Keep the face union over time, computed from the core zones.

### Window or split (one pure decision function)
- SPL1 window if it clears the core zone and covers <= 15 % of the face box; otherwise split.
- SPL2 not two splits in a row when a window that clears the core zone and covers <= 30 % exists.
- SPL3 no face found -> window at its planned spot. Full-screen slots are not affected.
- Log and audit every decision with the numbers, like the existing decisions.

### Split layout
- Panel: full width, opaque, from y = 0 to ~700, in the existing poster/retro window style; its content
  starts below the IG top bar (y >= 120). It is opaque from its first to its last frame (only its
  content animates in), so no black shows behind it.
- Speaker: the talking head is moved DOWN by dy, no scaling: dy = clamp(target - face_top, 0, panel_h).
  0 <= dy <= panel_h means the panel hides everything the move uncovers (SPL4).
- V1 is cut at the split's edges and those entries get an editable Kdenlive transform (qtblend rect).
  A1 is untouched; V1's frames are the same source frames as before, none lost or repeated (SPL5).
- Captions during a split move to the seam between panel and speaker so they never sit on the mouth.
  Snap the split's start/end to caption page borders so no page is on screen across the change (SPL6).
  Both paths: animated captions and the .ass fallback. After any later change of start/end
  (`_hold_gaps`) SPL6 must still hold.
- Nothing else is on screen during a split. The eyes and mouth are visible below the panel and the seam
  caption: measure on real frames (SPL7).

### Readable text
- TX1 text in diagrams >= 36 px, terminals >= 32 px, window titles >= 28 px (two lines if needed; make
  the title bar taller). Every place that knows the bar's height must agree (graphics, motion,
  motion_math, motion.css/js). The still PNG and the animated clip must match.
- A diagram that cannot show all its text at that size does not "fit" (DG4 stays: never a crash).
- `short_title`'s limit may need to change to keep TX1; titles are never cut off.

### Unreadable content -> full screen
- Pictures: the blind LOOK also reports whether the picture depends on small text or fine detail that a
  viewer could not read in a window (e.g. the flowchart used for "AUTOMATION POTENTIAL").
- For an unreadable picture or a diagram that does not fit, in this order:
  FS1 a full-screen picture, only if it passes FW1-FW5 unchanged;
  FS2 a full-screen diagram DRAWN for 1080x1920 (nothing cropped, text >= 48 px, content inside
      y 120-1240 so captions stay clear), only if its spec passes clean_diagram (CD1-CD6);
  FS3 another readable candidate in a window or split;
  FS4 dropped, with an audit decision.
- FW1 stays for pictures of text (cropping slices them). FS2 is a separate, native layout.
- Full screens count against `max_fullscreen`; past it go to FS3. A text full screen stays >= 2.5 s.

### Pace per reel
- `overlays.pace`: "auto" (default) | "focus" | "fast". In auto the planning model answers "pace" with a
  reason: focus for explanations, tutorials and step by step; fast for stories, lists, hype. Missing or
  invalid -> focus.
- PC1 focus: never two at once, each >= 2.5 s. PC2 fast: at most two at once, each >= 1.5 s.
- PC3 two at once only when both fit at RD size, clear the core zone and do not overlap each other;
  otherwise the later one starts after the first one ends, or is dropped. Never shrink.
- PC4 `max_silence` still holds as well as it does now.

## Not to change
Cuts, hooks, transcript, reframe, what overlays are about, relevance thresholds.

## Done when
- Property tests cover RD, SPL, TX, FS, PC. Old invariants that say otherwise (G2, G3, G5, FT3, FT4 ...)
  are rewritten to the new rules with their docstrings, not deleted or loosened quietly.
- The full test suite passes.
- Both reels are re-rendered in a separate REELSTUDIO_HOME and checked in frames taken from the mp4.
- README and settings documentation describe the new behaviour.
