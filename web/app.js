(() => {
  "use strict";

  // Iron Man palette
  const COLORS = {
    GUITAR: "#3cdcff",
    BASS: "#f54444",
    SYNTH: "#ffc632",
    EMERALD: "#6eeb78",
    WHITE: "#f5faff",
    CYAN: "#3cdcff",
    GOLD: "#ffc632",
    RED: "#f54444",
  };

  const NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
  const SCALES = [
    ["C PENTATONIC", [36, 48, 60, 72].flatMap((o) => [0, 2, 4, 7, 9].map((s) => o + s))],
    ["A MINOR BLUES", [33, 45, 57, 69].flatMap((o) => [0, 3, 5, 6, 7, 10].map((s) => o + s))],
    ["D DORIAN", [38, 50, 62, 74].flatMap((o) => [0, 2, 3, 5, 7, 9, 10].map((s) => o + s))],
    ["HIRAJOSHI", [36, 48, 60, 72].flatMap((o) => [0, 2, 3, 7, 8].map((s) => o + s))],
  ].map(([name, notes]) => [name, [...new Set(notes.filter((m) => m >= 40 && m <= 79))].sort((a, b) => a - b)]);

  const INST_MODES = ["DUAL", "GUITAR", "BASS", "SYNTH"];
  const SIGN_DEFS = [
    { key: "CLEAR", title: "CLEAR", pose: "Fist", label: "FIST: CLEAR", hold: 0.9, color: COLORS.RED, icon: "icons/clear.png" },
    { key: "UNDO", title: "UNDO", pose: "Rock-On", label: "ROCK-ON: UNDO", hold: 0.6, color: COLORS.CYAN, icon: "icons/undo.png" },
    { key: "DARK", title: "DARK", pose: "Palm", label: "PALM: DARK", hold: 0.7, color: COLORS.GOLD, icon: "icons/dark.png" },
    { key: "SCALE", title: "SCALE", pose: "3 Fingers", label: "3-FINGERS: SCALE", hold: 0.7, color: COLORS.EMERALD, icon: "icons/scale.png" },
    { key: "MUTE", title: "MUTE", pose: "Thumb Up", label: "THUMB UP: MUTE", hold: 0.45, color: COLORS.GOLD, icon: "icons/mute.png" },
    { key: "HUD", title: "HUD", pose: "Thumb Dn", label: "THUMB DN: HUD", hold: 0.6, color: COLORS.CYAN, icon: "icons/hud.png" },
    { key: "QUIT", title: "RESET", pose: "Shaka", label: "SHAKA: RESET", hold: 1.0, color: COLORS.RED, icon: "icons/quit.png" },
  ];

  // MediaPipe hand bone connections
  const CONNECTIONS = [
    [0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],
    [5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],
    [13,17],[17,18],[18,19],[19,20],[0,17],
  ];

  // DOM refs
  const video = document.getElementById("webcam");
  const canvas = document.getElementById("canvas");
  const ctx = canvas.getContext("2d");
  const overlay = document.getElementById("overlay");
  const hudTL = document.getElementById("hud-tl");
  const hudTR = document.getElementById("hud-tr");
  const toastEl = document.getElementById("toast");
  const loopPill = document.getElementById("loop-pill");
  const loopText = document.getElementById("loop-text");
  const loopFill = document.getElementById("loop-fill");
  const dockEl = document.getElementById("dock");

  // App state
  let W = 1280, H = 720;
  let cameraReady = false;
  let darkMode = false;
  let showHud = true;
  let drumsOn = true;
  let muted = false;
  let scaleIdx = 0;
  let instModeIdx = 0;
  let nextStringId = 1;
  let strings = [];
  let particles = [];
  let rings = [];
  let drumLast = {};
  let latestHands = [];
  let drawing = {};
  let lastPinch = {};
  let prevTip = {};
  let signState = {};
  let statusUntil = 0;
  let fpsSmooth = 60;
  let lastFrameT = performance.now();

  // Loop engine state
  let loopState = "IDLE"; // IDLE | REC | LOOP | STOP
  let loopEvents = [];
  let loopStart = 0;
  let loopDur = 0;
  let loopCursor = 0;

  // Web Audio Engine (zero external audio files!)
  let audioCtx = null;
  let masterGain = null;
  const noteBuffers = { GUITAR: {}, BASS: {}, SYNTH: {} };

  function midiHz(m) { return 440 * Math.pow(2, (m - 69) / 12); }
  function midiName(m) { return `${NOTE_NAMES[m % 12]}${Math.floor(m / 12) - 1}`; }

  function ensureAudio() {
    if (!audioCtx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      audioCtx = new AC();
      masterGain = audioCtx.createGain();
      masterGain.gain.value = 0.85;
      masterGain.connect(audioCtx.destination);
      buildGuitarBufferBank();
    }
    if (audioCtx.state === "suspended") audioCtx.resume();
  }

  function makeKarplusBuffer(freq, dur = 1.6, bass = false) {
    const sr = audioCtx.sampleRate;
    const f = bass ? Math.max(41.2, freq * 0.5) : freq;
    const len = Math.floor(sr * dur);
    const buffer = audioCtx.createBuffer(1, len, sr);
    const data = buffer.getChannelData(0);
    const exactDelay = Math.max(2, sr / f - 0.5);
    const period = Math.floor(exactDelay);
    const frac = exactDelay - period;
    const c = (1 - frac) / (1 + frac);
    const line = new Float32Array(period);
    let mean = 0;
    for (let i = 0; i < period; i++) {
      const v = Math.random() * 2 - 1;
      line[i] = v;
      mean += v;
    }
    mean /= period;
    for (let i = 0; i < period; i++) line[i] -= mean;
    if (bass) {
      for (let i = 0; i < period; i++) {
        line[i] = 0.25 * line[(i - 1 + period) % period] + 0.5 * line[i] + 0.25 * line[(i + 1) % period];
      }
    }
    const t60 = bass ? 2.2 : 2.6;
    const decay = Math.pow(0.001, (period / sr) / t60);
    let ptr = 0, prevOut = 0;
    for (let i = 0; i < len; i++) {
      const cur = line[ptr];
      const next = line[(ptr + 1) % period];
      const lp = decay * 0.5 * (cur + next);
      const out = (1 - c) * lp + c * prevOut;
      prevOut = lp;
      line[ptr] = out;
      const t = i / sr;
      const fund = (bass ? 0.45 : 0.22) * Math.sin(2 * Math.PI * f * t) * Math.exp(-2.4 * t);
      data[i] = Math.tanh((cur * 0.8 + fund) * 1.1) * (i > len - sr * 0.04 ? (len - i) / (sr * 0.04) : 1);
      ptr = (ptr + 1) % period;
    }
    return buffer;
  }

  function buildGuitarBufferBank() {
    for (let m = 40; m <= 79; m++) {
      const hz = midiHz(m);
      noteBuffers.GUITAR[m] = makeKarplusBuffer(hz, 1.5, false);
      noteBuffers.BASS[m] = makeKarplusBuffer(hz, 1.6, true);
    }
  }

  function playNote(inst, midi, vel = 0.9, pan = 0) {
    if (muted || !audioCtx) return;
    const now = audioCtx.currentTime;
    const panner = audioCtx.createStereoPanner();
    panner.pan.value = Math.max(-1, Math.min(1, pan));
    const gain = audioCtx.createGain();
    gain.gain.value = Math.max(0.25, Math.min(1, vel)) * (inst === "BASS" ? 0.72 : 0.56);
    gain.connect(panner).connect(masterGain);

    if (inst === "SYNTH") {
      const hz = midiHz(midi);
      const osc = audioCtx.createOscillator();
      const mod = audioCtx.createOscillator();
      const modGain = audioCtx.createGain();
      osc.type = "sine";
      osc.frequency.value = hz;
      mod.frequency.value = hz * 2;
      modGain.gain.setValueAtTime(hz * 1.4, now);
      modGain.gain.exponentialRampToValueAtTime(1, now + 0.35);
      mod.connect(modGain).connect(osc.frequency);
      gain.gain.setValueAtTime(0.001, now);
      gain.gain.linearRampToValueAtTime(0.45 * vel, now + 0.01);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 1.1);
      osc.connect(gain);
      osc.start(now); mod.start(now);
      osc.stop(now + 1.15); mod.stop(now + 1.15);
      return;
    }

    const buf = noteBuffers[inst]?.[midi];
    if (!buf) return;
    const src = audioCtx.createBufferSource();
    src.buffer = buf;
    src.connect(gain);
    src.start(now);
  }

  function playDrum(key, vel = 0.9) {
    if (muted || !audioCtx) return;
    const now = audioCtx.currentTime;
    const g = audioCtx.createGain();
    g.connect(masterGain);
    if (key === "KICK") {
      const osc = audioCtx.createOscillator();
      osc.frequency.setValueAtTime(150, now);
      osc.frequency.exponentialRampToValueAtTime(46, now + 0.14);
      g.gain.setValueAtTime(0.85 * vel, now);
      g.gain.exponentialRampToValueAtTime(0.001, now + 0.34);
      osc.connect(g); osc.start(now); osc.stop(now + 0.35);
    } else if (key === "TOM") {
      const osc = audioCtx.createOscillator();
      osc.frequency.setValueAtTime(220, now);
      osc.frequency.exponentialRampToValueAtTime(98, now + 0.18);
      g.gain.setValueAtTime(0.7 * vel, now);
      g.gain.exponentialRampToValueAtTime(0.001, now + 0.30);
      osc.connect(g); osc.start(now); osc.stop(now + 0.32);
    } else {
      const dur = key === "HIHAT" ? 0.1 : 0.22;
      const len = Math.floor(audioCtx.sampleRate * dur);
      const buf = audioCtx.createBuffer(1, len, audioCtx.sampleRate);
      const d = buf.getChannelData(0);
      for (let i = 0; i < len; i++) d[i] = Math.random() * 2 - 1;
      const src = audioCtx.createBufferSource();
      src.buffer = buf;
      const filt = audioCtx.createBiquadFilter();
      filt.type = "highpass";
      filt.frequency.value = key === "HIHAT" ? 6500 : 1200;
      g.gain.setValueAtTime((key === "HIHAT" ? 0.32 : 0.55) * vel, now);
      g.gain.exponentialRampToValueAtTime(0.001, now + dur);
      src.connect(filt).connect(g);
      src.start(now);
    }
  }

  // Geometry helpers
  const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
  const ccw = (a, b, c) => (c.y - a.y) * (b.x - a.x) > (b.y - a.y) * (c.x - a.x);
  const crosses = (p1, p2, a, b) => ccw(p1, a, b) !== ccw(p2, a, b) && ccw(p1, p2, a) !== ccw(p1, p2, b);

  function noteForLength(len) {
    const scale = SCALES[scaleIdx][1];
    const t = (Math.min(Math.max(len, 80), 900) - 80) / 820;
    return Math.max(0, Math.min(scale.length - 1, Math.round((1 - t) * (scale.length - 1))));
  }

  function currentInstForHand(label) {
    const mode = INST_MODES[instModeIdx];
    if (mode === "DUAL") return label.startsWith("Left") ? "GUITAR" : "SYNTH";
    return mode;
  }

  function getDrumPads() {
    const y = Math.max(115, H * 0.21);
    const r = Math.max(28, Math.min(48, W / 26));
    return [
      { key: "KICK", label: "KICK", x: W * 0.14, y, r, color: COLORS.RED },
      { key: "SNARE", label: "SNARE", x: W * 0.30, y, r, color: COLORS.GOLD },
      { key: "HIHAT", label: "HAT", x: W * 0.70, y, r, color: COLORS.CYAN },
      { key: "TOM", label: "TOM", x: W * 0.86, y, r, color: COLORS.EMERALD },
    ];
  }

  function spawnSparks(x, y, color, count = 18, speed = 1) {
    for (let i = 0; i < count; i++) {
      const ang = Math.random() * Math.PI * 2;
      const spd = (110 + Math.random() * 220) * speed;
      particles.push({ x, y, vx: Math.cos(ang) * spd, vy: Math.sin(ang) * spd - 40, life: 0.35 + Math.random() * 0.3, max: 0.65, color: Math.random() > 0.2 ? color : "#fff", size: 2 + Math.random() * 2.5 });
    }
    if (particles.length > 220) particles.splice(0, particles.length - 220);
  }

  function spawnRing(x, y, color, maxR = 66) {
    rings.push({ x, y, maxR, color, life: 0.42, max: 0.42 });
  }

  function toast(msg, dur = 1500) {
    toastEl.textContent = msg;
    toastEl.classList.remove("hidden");
    statusUntil = performance.now() + dur;
  }

  function addString(a, b, inst = "GUITAR") {
    const len = dist(a, b);
    if (len < 60) return null;
    const s = { id: nextStringId++, a: { ...a }, b: { ...b }, length: len, note: noteForLength(len), last: -1000, lastInst: inst, lastVel: 1 };
    strings.push(s);
    spawnSparks(b.x, b.y, COLORS.GOLD, 12, 0.7);
    return s;
  }

  function triggerString(s, pt, inst, vel, now, pan = 0, record = true) {
    const midi = SCALES[scaleIdx][1][s.note];
    s.last = now; s.lastInst = inst; s.lastVel = vel;
    playNote(inst, midi, vel, pan);
    spawnSparks(pt.x, pt.y, COLORS[inst] || COLORS.CYAN, Math.round(12 + 10 * vel), 0.8 + 0.45 * vel);
    spawnRing(pt.x, pt.y, COLORS[inst] || COLORS.CYAN, 46 + 26 * vel);
    if (record && loopState === "REC" && loopEvents.length < 2000) {
      loopEvents.push({ t: (now - loopStart) / 1000, type: "note", midi, inst, vel, pt: { ...pt }, sid: s.id, pan });
    }
  }

  function triggerDrum(pad, now, vel = 0.9, record = true) {
    drumLast[pad.key] = now;
    playDrum(pad.key, vel);
    spawnSparks(pad.x, pad.y, pad.color, 18, 1.05);
    spawnRing(pad.x, pad.y, pad.color, pad.r + 38);
    if (record && loopState === "REC" && loopEvents.length < 2000) {
      loopEvents.push({ t: (now - loopStart) / 1000, type: "drum", key: pad.key, vel });
    }
  }

  function applyAction(action, now = performance.now()) {
    ensureAudio();
    if (action === "CLEAR") { strings = []; toast("CLEARED ALL STRINGS"); }
    else if (action === "UNDO") { strings.length ? (strings.pop(), toast("UNDID LAST STRING")) : toast("NO STRINGS TO UNDO"); }
    else if (action === "DARK") { darkMode = !darkMode; toast(`DARK MODE ${darkMode ? "ON" : "OFF"}`); }
    else if (action === "SCALE") {
      scaleIdx = (scaleIdx + 1) % SCALES.length;
      strings.forEach((s) => (s.note = noteForLength(s.length)));
      toast(`SCALE: ${SCALES[scaleIdx][0]}`);
    } else if (action === "MUTE") { muted = !muted; toast(muted ? "AUDIO MUTED" : "AUDIO ON"); }
    else if (action === "HUD") { showHud = !showHud; updateHudVisibility(); toast(`HUD ${showHud ? "ON" : "OFF"}`); }
    else if (action === "DRUMS") { drumsOn = !drumsOn; toast(`AIR DRUMS ${drumsOn ? "ON" : "OFF"}`); }
    else if (action === "INST") {
      instModeIdx = (instModeIdx + 1) % INST_MODES.length;
      const m = INST_MODES[instModeIdx];
      toast(`INSTRUMENT: ${m === "DUAL" ? "DUAL (L:GUITAR / R:SYNTH)" : m}`);
    } else if (action === "LOOP") {
      if ((loopState === "IDLE" || loopState === "STOP") && !loopEvents.length) {
        loopEvents = []; loopStart = now; loopState = "REC"; toast("REC ● PLAY YOUR PHRASE");
      } else if (loopState === "REC") {
        loopDur = Math.max(0.6, (now - loopStart) / 1000);
        if (loopEvents.length) { loopState = "LOOP"; loopStart = now; loopCursor = 0; toast(`LOOPING ${loopDur.toFixed(1)}s`); }
        else { loopState = "IDLE"; toast("LOOP EMPTY"); }
      } else if (loopState === "LOOP") { loopState = "STOP"; toast("LOOP PAUSED"); }
      else { loopState = "LOOP"; loopStart = now; loopCursor = 0; toast(`LOOPING ${loopDur.toFixed(1)}s`); }
    } else if (action === "CLEAR_LOOP") { loopEvents = []; loopState = "IDLE"; loopDur = 0; toast("LOOP CLEARED"); }
    else if (action === "QUIT") { strings = []; loopEvents = []; loopState = "IDLE"; darkMode = false; toast("STUDIO RESET"); }
  }

  function updateHudVisibility() {
    hudTL.classList.toggle("hidden", !showHud);
    hudTR.classList.toggle("hidden", !showHud);
    dockEl.classList.toggle("hidden", !showHud);
  }

  // Build dynamic bottom dock with real hand icon PNGs
  const dockCards = {};
  SIGN_DEFS.forEach((def) => {
    const el = document.createElement("div");
    el.className = "dock-card";
    el.style.setProperty("--accent", def.color);
    el.innerHTML = `
      <img src="${def.icon}" alt="${def.pose}" />
      <div class="dock-meta">
        <div class="dock-title">${def.title}</div>
        <div class="dock-pose">${def.pose}</div>
      </div>
      <div class="dock-prog"><div class="dock-prog-fill"></div></div>
    `;
    el.addEventListener("click", () => applyAction(def.key));
    dockEl.appendChild(el);
    dockCards[def.key] = { el, title: el.querySelector(".dock-title"), fill: el.querySelector(".dock-prog-fill") };
  });

  // Static hand sign detector
  function detectSign(pts, size) {
    const w = pts[0];
    const up = [], dn = [];
    for (const [m, p, t] of [[5,6,8],[9,10,12],[13,14,16],[17,18,20]]) {
      const wt = dist(w, pts[t]), wp = dist(w, pts[p]);
      const mt = dist(pts[m], pts[t]), mp = dist(pts[m], pts[p]);
      up.push(wt > wp * 1.15 && mt > mp * 1.35);
      dn.push(wt < wp * 1.12 || mt < mp * 1.30);
    }
    const [iu, mu, ru, pu] = up;
    const [id, md, rd, pd] = dn;
    const thumbOut = dist(pts[4], pts[17]) > dist(pts[3], pts[17]) * 1.05 && dist(pts[4], pts[5]) > 0.38 * size;
    if (!iu && md && rd && pd && dist(pts[4], pts[9]) > 0.55 * size) {
      if (pts[4].y < pts[3].y && pts[3].y < pts[2].y && pts[2].y - pts[4].y > 0.32 * size) return "MUTE";
      if (pts[4].y > pts[3].y && pts[3].y > pts[2].y && pts[4].y - pts[2].y > 0.32 * size) return "HUD";
    }
    if (id && md && rd && pd) return dist(w, pts[8]) < dist(w, pts[5]) * 1.30 && !thumbOut ? "CLEAR" : null;
    if (iu && md && rd && pu) return "UNDO";
    if (iu && mu && ru && pu && thumbOut) return "DARK";
    if (iu && mu && ru && pd) return "SCALE";
    if (id && md && rd && pu && dist(pts[4], pts[5]) > 0.38 * size) return "QUIT";
    return null;
  }

  function resize() {
    W = canvas.width = window.innerWidth;
    H = canvas.height = window.innerHeight;
  }
  window.addEventListener("resize", resize);
  resize();

  // Seed 4 welcoming demo strings so users can strum immediately
  function seedDemoStrings() {
    const cx = W / 2, span = Math.min(480, W * 0.62);
    const ys = [H * 0.42, H * 0.52, H * 0.62, H * 0.72];
    const lens = [span, span * 0.84, span * 0.68, span * 0.54];
    ys.forEach((y, i) => addString({ x: cx - lens[i] / 2, y }, { x: cx + lens[i] / 2, y }, "GUITAR"));
  }

  // Mouse / Touch interaction fallback
  let mouseDown = false, mouseStart = null, mouseCur = null, mousePrev = null;
  canvas.addEventListener("pointerdown", (e) => {
    ensureAudio();
    const p = { x: e.clientX, y: e.clientY };
    // Check drum pads click
    if (drumsOn) {
      for (const pad of getDrumPads()) {
        if (dist(p, pad) <= pad.r) { triggerDrum(pad, performance.now(), 0.95); return; }
      }
    }
    mouseDown = true; mouseStart = p; mouseCur = p; mousePrev = p;
  });
  canvas.addEventListener("pointermove", (e) => {
    const cur = { x: e.clientX, y: e.clientY };
    const now = performance.now();
    if (mouseDown) {
      mouseCur = cur;
    } else if (mousePrev) {
      const vel = Math.min(1, Math.max(0.4, dist(mousePrev, cur) / 36));
      for (const s of strings) {
        if (now - s.last > 140 && crosses(mousePrev, cur, s.a, s.b)) {
          triggerString(s, cur, currentInstForHand("Left"), vel, now, (cur.x / W) * 2 - 1);
        }
      }
    }
    mousePrev = cur;
  });
  canvas.addEventListener("pointerup", () => {
    if (mouseDown && mouseStart && mouseCur) {
      if (dist(mouseStart, mouseCur) >= 60) addString(mouseStart, mouseCur, currentInstForHand("Left"));
    }
    mouseDown = false; mouseStart = null; mouseCur = null;
  });

  // Keyboard shortcuts
  window.addEventListener("keydown", (e) => {
    const map = { c: "CLEAR", u: "UNDO", b: "DARK", s: "SCALE", m: "MUTE", h: "HUD", d: "DRUMS", i: "INST", r: "LOOP", x: "CLEAR_LOOP" };
    const action = map[e.key.toLowerCase()];
    if (action) applyAction(action);
  });

  // Main render loop
  function render(now) {
    const dt = Math.max(0.001, Math.min(0.08, (now - lastFrameT) / 1000));
    lastFrameT = now;
    fpsSmooth = fpsSmooth * 0.9 + (1 / dt) * 0.1;

    // Background (mirrored webcam or sleek dark studio grid)
    ctx.save();
    if (cameraReady && video.readyState >= 2) {
      ctx.translate(W, 0); ctx.scale(-1, 1);
      ctx.drawImage(video, 0, 0, W, H);
      ctx.restore();
      if (darkMode) {
        ctx.fillStyle = "rgba(6, 9, 16, 0.65)";
        ctx.fillRect(0, 0, W, H);
      }
    } else {
      ctx.restore();
      ctx.fillStyle = darkMode ? "#04060a" : "#0b101b";
      ctx.fillRect(0, 0, W, H);
      ctx.strokeStyle = "rgba(60, 220, 255, 0.06)";
      ctx.lineWidth = 1;
      for (let x = 0; x < W; x += 48) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke(); }
      for (let y = 0; y < H; y += 48) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke(); }
    }

    // Loop playback scheduler
    let loopProg = 0;
    if (loopState === "LOOP" && loopDur > 0 && loopEvents.length) {
      let elapsed = (now - loopStart) / 1000;
      while (elapsed >= loopDur) {
        while (loopCursor < loopEvents.length) {
          const ev = loopEvents[loopCursor++];
          fireLoopEvent(ev, now);
        }
        loopStart += loopDur * 1000;
        elapsed -= loopDur;
        loopCursor = 0;
      }
      while (loopCursor < loopEvents.length && loopEvents[loopCursor].t <= elapsed) {
        fireLoopEvent(loopEvents[loopCursor++], now);
      }
      loopProg = Math.min(1, elapsed / loopDur);
    }

    // Process tracked hands
    const seen = new Set();
    const activeProgress = {};
    const pads = drumsOn ? getDrumPads() : [];

    for (const { label: rawLabel, landmarks } of latestHands) {
      let label = rawLabel;
      if (seen.has(label)) label += "2";
      seen.add(label);
      const pts = landmarks.map((p) => ({ x: (1 - p.x) * W, y: p.y * H }));
      const inst = currentInstForHand(label);
      const col = COLORS[inst];
      const pan = label.startsWith("Left") ? -0.25 : 0.25;

      // Glowing skeleton
      ctx.save();
      ctx.shadowBlur = 14; ctx.shadowColor = col; ctx.strokeStyle = col; ctx.lineWidth = 2.6;
      for (const [a, b] of CONNECTIONS) {
        ctx.beginPath(); ctx.moveTo(pts[a].x, pts[a].y); ctx.lineTo(pts[b].x, pts[b].y); ctx.stroke();
      }
      for (const p of pts) { ctx.fillStyle = "#fff"; ctx.beginPath(); ctx.arc(p.x, p.y, 3, 0, Math.PI * 2); ctx.fill(); }
      // Rotating Arc Reactor palm reticle
      const size = dist(pts[0], pts[9]) + 1e-6;
      const r = Math.max(14, size * 0.22);
      ctx.translate(pts[9].x, pts[9].y);
      ctx.rotate((now * 0.002));
      ctx.strokeStyle = col; ctx.lineWidth = 1.6;
      for (let k = 0; k < 3; k++) {
        ctx.beginPath(); ctx.arc(0, 0, r, k * 2.09, k * 2.09 + 0.9); ctx.stroke();
      }
      ctx.restore();

      // Pinch draw
      const pinchD = dist(pts[4], pts[8]);
      const pinchPt = { x: (pts[4].x + pts[8].x) / 2, y: (pts[4].y + pts[8].y) / 2 };
      const idxExt = dist(pts[0], pts[8]) > dist(pts[0], pts[5]) * 1.15;
      let sign = drawing[label] ? null : detectSign(pts, size);

      if (!drawing[label]) {
        if (idxExt && pinchD < 0.30 * size) { drawing[label] = pinchPt; lastPinch[label] = pinchPt; sign = null; }
      } else {
        if (pinchD > 0.45 * size) {
          addString(drawing[label], lastPinch[label], inst);
          delete drawing[label];
        } else lastPinch[label] = pinchPt;
      }

      if (drawing[label]) {
        delete signState[label];
        ctx.save();
        ctx.strokeStyle = COLORS.GOLD; ctx.lineWidth = 3; ctx.shadowBlur = 16; ctx.shadowColor = COLORS.GOLD;
        ctx.beginPath(); ctx.moveTo(drawing[label].x, drawing[label].y); ctx.lineTo(lastPinch[label].x, lastPinch[label].y); ctx.stroke();
        ctx.restore();
        delete prevTip[label + "8"]; delete prevTip[label + "12"];
        continue;
      }

      if (sign) {
        const def = SIGN_DEFS.find((d) => d.key === sign);
        let st = signState[label];
        if (!st || st.sign !== sign) st = signState[label] = { sign, frames: 0, start: null, latched: false };
        st.frames++;
        if (st.frames >= 3) {
          if (st.start === null) st.start = now;
          if (!st.latched) {
            const p = Math.min(1, (now - st.start) / (def.hold * 1000));
            activeProgress[sign] = Math.max(activeProgress[sign] || 0, p);
            if (p >= 1) { st.latched = true; applyAction(sign, now); }
          }
        }
        delete prevTip[label + "8"]; delete prevTip[label + "12"];
        continue;
      }
      delete signState[label];

      // Strum strings & strike air drums
      for (const fi of [8, 12]) {
        const cur = pts[fi];
        const k = label + fi;
        const prev = prevTip[k];
        if (prev) {
          const vel = Math.min(1, Math.max(0.35, dist(prev, cur) / 36));
          for (const s of strings) {
            if (now - s.last > 140 && crosses(prev, cur, s.a, s.b)) {
              triggerString(s, cur, inst, vel, now, pan);
            }
          }
          if (pads.length && cur.y - prev.y > 10) {
            for (const pad of pads) {
              if (now - (drumLast[pad.key] || -999) > 130 && dist(cur, pad) <= pad.r) {
                triggerDrum(pad, now, Math.min(1, Math.max(0.5, (cur.y - prev.y) / 30)));
              }
            }
          }
        }
        prevTip[k] = cur;
        ctx.save(); ctx.fillStyle = COLORS.GOLD; ctx.shadowBlur = 14; ctx.shadowColor = COLORS.GOLD;
        ctx.beginPath(); ctx.arc(cur.x, cur.y, 6, 0, Math.PI * 2); ctx.fill(); ctx.restore();
      }
    }

    // Mouse drawing preview
    if (mouseDown && mouseStart && mouseCur) {
      ctx.save(); ctx.strokeStyle = COLORS.GOLD; ctx.lineWidth = 3; ctx.shadowBlur = 16; ctx.shadowColor = COLORS.GOLD;
      ctx.beginPath(); ctx.moveTo(mouseStart.x, mouseStart.y); ctx.lineTo(mouseCur.x, mouseCur.y); ctx.stroke(); ctx.restore();
    }

    // Draw floating Arc Drum pads
    for (const pad of pads) {
      const age = (now - (drumLast[pad.key] || -9999)) / 1000;
      const hit = age < 0.25;
      const pr = pad.r + (hit ? 10 * (1 - age / 0.25) : 0);
      ctx.save();
      ctx.shadowBlur = hit ? 28 : 12; ctx.shadowColor = pad.color;
      ctx.fillStyle = hit ? `${pad.color}44` : "rgba(14,18,28,0.52)";
      ctx.strokeStyle = hit ? "#fff" : pad.color; ctx.lineWidth = hit ? 3 : 1.8;
      ctx.beginPath(); ctx.arc(pad.x, pad.y, pr, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      ctx.beginPath(); ctx.arc(pad.x, pad.y, Math.max(8, pr - 11), 0, Math.PI * 2); ctx.stroke();
      ctx.fillStyle = hit ? "#fff" : pad.color;
      ctx.font = "700 12px ui-sans-serif, system-ui, sans-serif";
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText(pad.label, pad.x, pad.y);
      ctx.restore();
    }

    // Draw strings (straight or vibrating sine wave)
    const scale = SCALES[scaleIdx][1];
    for (const s of strings) {
      const age = (now - s.last) / 1000;
      const col = COLORS[s.lastInst] || COLORS.CYAN;
      ctx.save();
      ctx.shadowBlur = age < 0.85 ? 20 : 12;
      ctx.shadowColor = age < 0.25 ? COLORS.GOLD : col;
      ctx.beginPath();
      if (age < 0.85) {
        const amp = 14 * (1 - age / 0.85) * s.lastVel;
        const dx = s.b.x - s.a.x, dy = s.b.y - s.a.y;
        const len = Math.hypot(dx, dy) + 1e-6;
        const nx = -dy / len, ny = dx / len;
        for (let i = 0; i <= 36; i++) {
          const t = i / 36;
          const w = Math.sin(t * Math.PI) * Math.sin(t * Math.PI * 6 + now * 0.064) * amp;
          const px = s.a.x + dx * t + nx * w, py = s.a.y + dy * t + ny * w;
          i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py);
        }
        ctx.strokeStyle = "#fff"; ctx.lineWidth = 2.6;
      } else {
        ctx.moveTo(s.a.x, s.a.y); ctx.lineTo(s.b.x, s.b.y);
        ctx.strokeStyle = "#e8f8ff"; ctx.lineWidth = 2.2;
      }
      ctx.stroke();
      for (const p of [s.a, s.b]) {
        ctx.fillStyle = age < 0.3 ? COLORS.GOLD : COLORS.CYAN;
        ctx.beginPath(); ctx.arc(p.x, p.y, 4.5, 0, Math.PI * 2); ctx.fill();
      }
      ctx.shadowBlur = 0;
      ctx.fillStyle = age < 0.3 ? COLORS.GOLD : COLORS.CYAN;
      ctx.font = "700 13px ui-monospace, monospace";
      ctx.fillText(midiName(scale[s.note]), s.b.x + 12, s.b.y + 4);
      ctx.restore();
    }

    // Particles & shockwave rings
    particles = particles.filter((p) => {
      p.life -= dt;
      if (p.life <= 0) return false;
      p.x += p.vx * dt; p.y += p.vy * dt; p.vy += 420 * dt; p.vx *= 0.96;
      const a = Math.max(0, p.life / p.max);
      ctx.save(); ctx.globalAlpha = a; ctx.fillStyle = p.color;
      ctx.shadowBlur = 10; ctx.shadowColor = p.color;
      ctx.beginPath(); ctx.arc(p.x, p.y, p.size * a, 0, Math.PI * 2); ctx.fill();
      ctx.restore();
      return true;
    });

    rings = rings.filter((rg) => {
      rg.life -= dt;
      if (rg.life <= 0) return false;
      const p = 1 - rg.life / rg.max;
      ctx.save(); ctx.globalAlpha = 1 - p; ctx.strokeStyle = rg.color; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(rg.x, rg.y, 10 + (rg.maxR - 10) * p, 0, Math.PI * 2); ctx.stroke();
      ctx.restore();
      return true;
    });

    // Update HUD DOM
    document.getElementById("stat-strings").textContent = `STRINGS: ${strings.length}`;
    document.getElementById("stat-fps").textContent = `FPS: ${Math.round(fpsSmooth)}`;
    document.getElementById("stat-scale").textContent = `SCALE: ${SCALES[scaleIdx][0]}`;
    const instEl = document.getElementById("stat-inst");
    const m = INST_MODES[instModeIdx];
    instEl.textContent = `${m === "DUAL" ? "L:GUITAR R:SYNTH" : `MODE: ${m}`}${muted ? " | MUTED" : ""}`;
    instEl.classList.toggle("muted", muted);

    if (now > statusUntil) toastEl.classList.add("hidden");

    if (loopState === "IDLE") {
      loopPill.classList.add("hidden");
    } else {
      loopPill.classList.remove("hidden", "rec", "stop");
      if (loopState === "REC") {
        loopPill.classList.add("rec");
        loopText.textContent = `REC ● ${((now - loopStart) / 1000).toFixed(1)}s (${loopEvents.length})`;
        loopFill.style.width = "100%";
      } else if (loopState === "STOP") {
        loopPill.classList.add("stop");
        loopText.textContent = `STOP ${loopDur.toFixed(1)}s (${loopEvents.length} hits)`;
        loopFill.style.width = "0%";
      } else {
        loopText.textContent = `LOOP ${loopDur.toFixed(1)}s (${loopEvents.length} hits)`;
        loopFill.style.width = `${Math.round(loopProg * 100)}%`;
      }
    }

    for (const def of SIGN_DEFS) {
      const c = dockCards[def.key];
      const p = activeProgress[def.key] || 0;
      c.el.classList.toggle("active", p > 0);
      const isMute = def.key === "MUTE" && muted;
      c.el.classList.toggle("muted-on", isMute);
      c.title.textContent = isMute ? "MUTED" : def.title;
      c.fill.style.width = `${Math.round(p * 100)}%`;
    }

    requestAnimationFrame(render);
  }

  function fireLoopEvent(ev, now) {
    if (ev.type === "note") {
      const s = strings.find((x) => x.id === ev.sid);
      if (s) triggerString(s, ev.pt, ev.inst, ev.vel, now, ev.pan, false);
      else { playNote(ev.inst, ev.midi, ev.vel, ev.pan); spawnSparks(ev.pt.x, ev.pt.y, COLORS[ev.inst] || COLORS.CYAN, 10); }
    } else {
      const pad = getDrumPads().find((p) => p.key === ev.key);
      if (pad) triggerDrum(pad, now, ev.vel, false);
      else playDrum(ev.key, ev.vel);
    }
  }

  async function startStudio(useCamera) {
    ensureAudio();
    overlay.classList.add("hidden");
    updateHudVisibility();
    seedDemoStrings();
    toast("AIR GUITAR STUDIO READY");

    if (useCamera && navigator.mediaDevices?.getUserMedia) {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" }, audio: false });
        video.srcObject = stream;
        await video.play();
        cameraReady = true;
        if (window.Hands) {
          const hands = new window.Hands({ locateFile: (f) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${f}` });
          hands.setOptions({ maxNumHands: 2, modelComplexity: 1, minDetectionConfidence: 0.65, minTrackingConfidence: 0.55 });
          hands.onResults((res) => {
            latestHands = (res.multiHandLandmarks || []).map((landmarks, i) => ({
              label: res.multiHandedness?.[i]?.label || (i === 0 ? "Left" : "Right"),
              landmarks,
            }));
          });
          let busy = false;
          const pump = async () => {
            if (!busy && video.readyState >= 2) {
              busy = true;
              try { await hands.send({ image: video }); } catch {}
              busy = false;
            }
            requestAnimationFrame(pump);
          };
          requestAnimationFrame(pump);
        }
      } catch (err) {
        toast("CAMERA UNAVAILABLE - USE MOUSE/TOUCH", 3000);
      }
    }
  }

  document.getElementById("btn-cam").addEventListener("click", () => startStudio(true));
  document.getElementById("btn-mouse").addEventListener("click", () => startStudio(false));
  requestAnimationFrame(render);
})();
