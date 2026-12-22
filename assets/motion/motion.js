/* ReelStudio motion runtime.
 *
 * window.__rs.load(spec) builds the DOM and ONE paused GSAP timeline from a spec written by
 * app/motion.py; window.__rs.seek(t) puts every element in its state at clip time t.
 * Nothing here reads the clock or uses CSS transitions/animations, so seek(t) is a pure
 * function of (spec, t): the same frame every render. All *timing decisions* (when a caption
 * group is killed, which characters are typed at t) come from app/motion_math.py; this file
 * only draws them. Seek-and-capture technique and the mulberry32 PRNG / kinetic-slam pattern
 * are adapted from HyperFrames (Apache-2.0) - see NOTICE.
 */
(function () {
  "use strict";

  // mulberry32 seeded PRNG (from HyperFrames' caption-kinetic-slam component)
  function mulberry32(seed) {
    return function () {
      seed |= 0;
      seed = (seed + 0x6d2b79f5) | 0;
      var t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function el(tag, cls, parent, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }

  var tl = null;
  var hooks = [];          // functions of t run after tl.time(t): typed text, carets
  var waits = [];          // promises (fonts, images) load() must wait for

  function img(src, parent) {
    var i = el("img", "", parent);
    i.src = src;
    waits.push(i.decode().catch(function () {}));
    return i;
  }

  // caret blink: on for 0.4 s, off for 0.3 s - a pure function of t
  function caretOn(t) { return (t % 0.7) < 0.4; }

  // ------------------------------------------------------------------ retro window shell
  function windowShell(item, stage, extraCls) {
    var r = item.rect;
    var win = el("div", "rs-win" + (extraCls ? " " + extraCls : "") + (item.split ? " split" : ""), stage);
    win.style.left = r[0] + "px"; win.style.top = r[1] + "px";
    win.style.width = r[2] + "px"; win.style.height = r[3] + "px";
    if (item.split) {            // black from the top of the frame down to the panel's title bar
      var band = el("div", "band", win);
      band.style.top = -r[1] + "px"; band.style.height = r[1] + "px";
    }
    var frame = el("div", "frame", win);
    var bar = el("div", "bar", frame);
    el("div", "box", bar);
    el("div", "rules", bar);
    var label = el("div", "label", bar, "");
    el("div", "rules", bar);
    var body = el("div", "body", frame);
    return { win: win, frame: frame, label: label, body: body };
  }

  // label types itself in after the window lands: "> LABEL_" style without the prompt
  function typeLabel(labelEl, text, t0, dur, px) {
    text = String(text || "").toUpperCase();      // may hold one "\n" (app/motion_math.fit_title)
    if (px) labelEl.style.fontSize = px + "px";
    hooks.push(function (t) {
      var n = t < t0 ? 0 : t >= t0 + dur ? text.length : Math.floor(text.length * (t - t0) / dur);
      labelEl.textContent = text.slice(0, n) + (n < text.length && t >= t0 ? "_" : "");
    });
  }

  // ------------------------------------------------------------------ entrances
  function enter(win, item, rnd, stage) {
    var d = item.enter_d, style = item.enter, r = item.rect;
    tl.set(win, { visibility: "visible" }, 0);
    if (d <= 0) return;
    if (style === "pop") {
      tl.fromTo(win, { scale: 0.55, opacity: 0, rotation: -2.5 },
        { scale: 1, opacity: 1, rotation: 0, duration: d, ease: "back.out(2.2)" }, 0);
    } else if (style === "slide") {
      var fromLeft = r[0] + r[2] / 2 < 540;
      var dx = fromLeft ? -(r[0] + r[2] + 40) : (1080 - r[0] + 40);
      tl.fromTo(win, { x: dx, skewX: fromLeft ? -10 : 10 },
        { x: 0, skewX: 0, duration: d, ease: "expo.out" }, 0);
    } else if (style === "wipe") {
      tl.fromTo(win, { clipPath: "inset(0% 100% 0% 0%)" },
        { clipPath: "inset(0% 0% 0% 0%)", duration: d, ease: "power4.out" }, 0);
      tl.set(win, { clipPath: "none" }, d);
    } else if (style === "glitch") {
      // red + ink ghosts jump around the window for d seconds, window flickers, then settles
      var ghosts = [el("div", "rs-ghost red", stage), el("div", "rs-ghost ink", stage)];
      ghosts.forEach(function (g) {
        g.style.left = r[0] + "px"; g.style.top = r[1] + "px";
        g.style.width = r[2] + "px"; g.style.height = r[3] + "px";
        stage.insertBefore(g, win);
      });
      var steps = 6, dt = d / steps;
      for (var k = 0; k < steps; k++) {
        var at = k * dt, amp = 40 * (1 - k / steps);
        var band = Math.floor(rnd() * 70);
        tl.set(win, { x: (rnd() - 0.5) * amp,
          clipPath: "inset(" + band + "% 0% " + Math.floor(rnd() * (90 - band)) + "% 0%)" }, at);
        tl.set(ghosts[0], { visibility: "visible", x: (rnd() - 0.5) * amp * 1.6, y: (rnd() - 0.5) * 18,
          opacity: k % 2 ? 0 : 0.9 }, at);
        tl.set(ghosts[1], { visibility: "visible", x: (rnd() - 0.5) * amp * 1.6, y: (rnd() - 0.5) * 18,
          opacity: k % 2 ? 0.9 : 0 }, at);
      }
      tl.set(win, { x: 0, opacity: 1, clipPath: "none" }, d);
      tl.set(ghosts, { visibility: "hidden" }, d);
    }
  }

  // A window flies in and out. A split panel does neither: it is there, opaque and with its
  // content, from the first frame to the last (the speaker is moved down behind it for exactly
  // those frames, and a panel that is still empty would be a blank window). Only its title types
  // itself and the picture pushes in a little; checklists tick and terminals type as always.
  function arrive(w, item, rnd, stage, picture) {
    if (!item.split) { enter(w.win, item, rnd, stage); exit(w.win, item); return; }
    // not tl.set(..., 0): a paused timeline sought to 0 does not run a set at 0, and frame 0 of
    // the clip would be empty - one frame of black above the speaker who has already moved down
    gsap.set(w.win, { visibility: "visible" });
    tl.set(w.win, { visibility: "hidden" }, item.duration);
  }

  function exit(win, item) {
    var D = item.duration, d = item.exit_d;
    if (d > 0) {
      tl.to(win, { scale: 0.9, opacity: 0, duration: d, ease: "power2.in" }, D - d);
    }
    tl.set(win, { visibility: "hidden" }, D);          // hard kill (HyperFrames caption rule)
  }

  // ------------------------------------------------------------------ item builders
  function buildWindow(item, stage, rnd) {
    var w = windowShell(item, stage);
    var picture = img(item.image, w.body);
    // slow push-in keeps a still picture alive
    tl.fromTo(picture, { scale: 1.0 }, { scale: 1.07, duration: item.duration, ease: "none" }, 0);
    typeLabel(w.label, item.label, item.enter_d * 0.5, Math.min(0.45, item.duration * 0.2), item.title_px);
    arrive(w, item, rnd, stage, picture);
  }

  // checklist template: black boxes + text, red ticks drawn into the boxes one by one.
  // Geometry from app/graphics.checklist_layout, timing from app/motion_math.check_times (CT1-CT4).
  var SVG_NS = "http://www.w3.org/2000/svg";
  function textAt(parent, text, x, y, px, lh, cls) {
    var e = el("div", "rs-cl-text" + (cls ? " " + cls : ""), parent, text);
    e.style.left = x + "px"; e.style.top = y + "px";
    e.style.fontSize = px + "px"; e.style.lineHeight = lh + "px";
    return e;
  }
  function buildChecklist(item, stage, rnd) {
    var w = windowShell(item, stage, "checklist");
    var lay = item.checklist, pts = item.check_pts;
    if (lay.heading) {
      var hd = lay.heading;
      hd.lines.forEach(function (l, k) { textAt(w.body, l, hd.x, hd.y + k * hd.lh, hd.px, hd.lh, "head"); });
    }
    var svg = document.createElementNS(SVG_NS, "svg");
    svg.setAttribute("class", "rs-cl-svg");
    w.body.appendChild(svg);
    lay.rows.forEach(function (r, i) {
      var b = el("div", "rs-cl-box", w.body);
      b.style.left = r.bx + "px"; b.style.top = r.by + "px";
      b.style.width = r.box + "px"; b.style.height = r.box + "px";
      b.style.borderWidth = Math.max(4, Math.floor(r.box / 12)) + "px";
      r.lines.forEach(function (l, k) { textAt(w.body, l, r.tx, r.ty + k * r.lh, r.px, r.lh); });
      var path = document.createElementNS(SVG_NS, "path");
      path.setAttribute("d", pts.map(function (p, k) {
        return (k ? "L" : "M") + (r.bx + p[0] * r.box) + " " + (r.by + p[1] * r.box);
      }).join(" "));
      path.setAttribute("stroke-width", Math.max(5, Math.floor(r.box / 6.5)));
      svg.appendChild(path);
      var L = Math.ceil(path.getTotalLength()) + 2;
      var t = item.checks[i], d = Math.max(t[1] - t[0], 0.01);
      tl.set(path, { attr: { "stroke-dasharray": L, "stroke-dashoffset": L } }, 0);
      tl.to(path, { attr: { "stroke-dashoffset": 0 }, duration: d, ease: "power2.out" }, t[0]);
      // the box punches when its tick lands
      tl.to(b, { scale: 1.18, duration: d * 0.5, ease: "power2.out" }, t[0] + d * 0.5);
      tl.to(b, { scale: 1, duration: d * 0.6, ease: "back.out(3)" }, t[0] + d);
    });
    typeLabel(w.label, item.label, item.enter_d * 0.5, Math.min(0.45, item.duration * 0.2), item.title_px);
    arrive(w, item, rnd, stage, null);
  }

  function buildTerminal(item, stage, rnd) {
    var w = windowShell(item, stage, "term");
    w.body.style.fontSize = item.font_px + "px";
    var rows = item.lines.map(function (ln) {
      var row = el("div", "rs-term-line" + (ln.kind === "out" ? " out" : ""), w.body);
      row.style.fontSize = item.font_px + "px";
      row.style.display = "none";
      return row;
    });
    typeLabel(w.label, item.label, item.enter_d * 0.5, Math.min(0.45, item.duration * 0.2), item.title_px);
    hooks.push(function (t) {
      var lastShown = -1;
      item.lines.forEach(function (ln, i) {
        // same formula as motion_math.typed_chars (TY1-TY3)
        var n = ln.text.length, c;
        if (t < ln.t0) c = -1;
        else if (t >= ln.t1 || ln.kind !== "cmd" || ln.t1 <= ln.t0) c = n;
        else c = Math.min(n, Math.floor(n * (t - ln.t0) / (ln.t1 - ln.t0)));
        var row = rows[i];
        if (c < 0) { row.style.display = "none"; return; }
        row.style.display = "block";
        lastShown = i;
        row.textContent = "";
        if (ln.kind === "cmd") el("span", "p", row, "> ");
        row.appendChild(document.createTextNode(ln.text.slice(0, c)));   // text is pre-wrapped
      });
      // caret after the last visible line
      rows.forEach(function (row) { var k = row.querySelector(".rs-caret"); if (k) k.remove(); });
      if (lastShown >= 0 && caretOn(t)) el("span", "rs-caret", rows[lastShown], "_");
    });
    arrive(w, item, rnd, stage, null);
  }

  function buildFull(item, stage) {
    var box = el("div", "rs-full", stage);
    var picture = img(item.image, box);
    var flash = el("div", "flash", box);
    var D = item.duration, d = item.enter_d;
    tl.set(box, { visibility: "visible" }, 0);
    tl.fromTo(flash, { opacity: 0.7 }, { opacity: 0, duration: Math.min(0.15, D * 0.1) }, 0);
    if (item.plain) {
      // a full-screen diagram: a finished picture with its own title bar. A short, slight push
      // from the middle, then still - its text is never cropped for longer than the entrance.
      picture.style.transformOrigin = "50% 50%";
      tl.fromTo(picture, { scale: 1.05 }, { scale: 1.0, duration: Math.max(d * 1.6, 0.01), ease: "expo.out" }, 0);
      tl.set(box, { visibility: "hidden" }, D);
      return;
    }
    var tag = el("div", "tag", box);
    tl.fromTo(picture, { scale: 1.22 }, { scale: 1.04, duration: Math.max(d * 1.6, 0.01), ease: "expo.out" }, 0);
    tl.to(picture, { scale: 1.0, duration: Math.max(D - d * 1.6, 0.01), ease: "none" }, d * 1.6);
    tl.fromTo(tag, { x: -600 }, { x: 0, duration: Math.max(d, 0.01), ease: "expo.out" }, d * 0.4);
    var text = "> " + String(item.label || "").replace(/\n/g, " ").toUpperCase() + " ";
    hooks.push(function (t) {
      tag.textContent = text;
      if (caretOn(t)) el("span", "caret", tag, "_");
    });
    if (item.exit_d > 0) tl.to(box, { opacity: 0, duration: item.exit_d, ease: "power1.in" }, D - item.exit_d);
    tl.set(box, { visibility: "hidden" }, D);
  }

  function buildCaptions(spec, stage) {
    var y = spec.y;
    var words = [];
    spec.pages.forEach(function (p, pi) {
      var g = el("div", "rs-cap", stage);
      g.style.fontSize = p.size + "px";
      g.style.lineHeight = p.size * 1.15 + "px";
      g.style.top = (y - p.size * 0.6) + "px";
      words[pi] = p.words.map(function (w) {
        var s = el("span", "w", g, w);
        gsap.set(s, { skewX: -11, visibility: "visible", opacity: 0 });   // unspoken words keep their space
        return s;
      });
      // display (not visibility) so a word made visible can never outlive its group
      gsap.set(g, { display: "none", visibility: "visible" });
      if (p.t1 > p.t0) {
        tl.set(g, { display: "block" }, p.t0);
        tl.set(g, { display: "none" }, p.t1);             // hard kill: CG1, one group at a time
      }
    });
    // one event per spoken word (timing.caption_events, E1-E3): the word slams in red,
    // and turns white when the next word starts (HyperFrames kinetic-slam, toned down)
    spec.events.forEach(function (ev) {
      var s = ev[0], e = ev[1], w = words[ev[2]][ev[3]];
      tl.set(w, { opacity: 1, color: "#E53935" }, s);
      tl.fromTo(w, { scale: 1.25, y: -8 }, { scale: 1, y: 0, duration: Math.min(0.14, (e - s) * 0.8),
        ease: "back.out(2.4)", immediateRender: false }, s);
      tl.set(w, { color: "#FFFFFF" }, e);
    });
  }

  // ------------------------------------------------------------------ API
  window.__rs = {
    load: function (spec) {
      var stage = document.getElementById("stage");
      stage.innerHTML = "";
      hooks = []; waits = [document.fonts.ready];
      tl = gsap.timeline({ paused: true });
      var rnd = mulberry32(spec.seed || 1);
      (spec.items || []).forEach(function (item) {
        if (item.type === "window") buildWindow(item, stage, rnd);
        else if (item.type === "terminal") buildTerminal(item, stage, rnd);
        else if (item.type === "checklist") buildChecklist(item, stage, rnd);
        else if (item.type === "full") buildFull(item, stage);
      });
      if (spec.captions) buildCaptions(spec.captions, stage);
      // force fonts to load even before any text is visible
      ["Anton", "JetBrains Mono"].forEach(function (f) {
        waits.push(document.fonts.load("40px \"" + f + "\"").catch(function () {}));
      });
      return Promise.all(waits).then(function () { window.__rs.seek(0); return true; });
    },
    seek: function (t) {
      tl.time(t, false);
      for (var i = 0; i < hooks.length; i++) hooks[i](t);
      return true;
    },
    duration: function () { return tl ? tl.duration() : 0; },
  };
})();
