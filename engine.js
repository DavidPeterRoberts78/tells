/*
 * Tells engine: platform-agnostic facial signal analysis.
 *
 * No DOM, no camera, no ML. Feed it MediaPipe-topology face landmarks
 * (468 points, or 478 with iris refinement) plus timestamps, and it
 * returns per-frame features, z-scores against a personal baseline,
 * a combined "deviation index", blink / micro-expression events and a
 * remote-photoplethysmography (rPPG) pulse estimate.
 *
 * Runs unchanged in browsers, Node, React Native, Capacitor or any JS
 * runtime. The maths is plain enough to port line-for-line to Swift or
 * Kotlin; see README.md.
 *
 * IMPORTANT: this measures change from a person's own baseline. It does
 * not and cannot detect lies. Stress, nerves, speech, lighting and head
 * movement all move these numbers.
 *
 * v2 scoring follows the deception-cue research (see README "Evidence"):
 *  - weights favour the cues with the most meta-analytic support
 *    (response latency, pauses, pitch rise, blink suppression + rebound,
 *    lip press, chin raise), and only count change in the predicted
 *    direction;
 *  - cues experts agree are not diagnostic (gaze aversion) are shown but
 *    carry zero weight; micro-expression "flickers" are logged, not scored;
 *  - no voice "micro-tremor" analysis, which has no scientific support;
 *  - each question is scored against the baseline AND against control
 *    questions (comparison-question design).
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.Tells = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  // MediaPipe Face Mesh landmark indices (subject's right = image left)
  const IDX = {
    rEye: { outer: 33, inner: 133, u1: 160, u2: 158, l1: 144, l2: 153, top: 159, bot: 145, iris: 468 },
    lEye: { outer: 263, inner: 362, u1: 385, u2: 387, l1: 380, l2: 373, top: 386, bot: 374, iris: 473 },
    rBrow: 105, lBrow: 334, rBrowIn: 107, lBrowIn: 336,
    nose: 1, chin: 152, forehead: 10,
    mouthR: 61, mouthL: 291, lipUpIn: 13, lipLoIn: 14, lipUpOut: 0, lipLoOut: 17,
    roi: [10, 109, 338, 151, 67, 297, 108, 337]
  };

  // Landmarks that drive each channel (for highlighting on an overlay)
  const REGIONS = {
    blink: [33, 133, 160, 158, 144, 153, 263, 362, 385, 387, 380, 373],
    gaze: [468, 473, 33, 133, 263, 362],
    head: [1, 152, 10, 33, 263],
    lip: [0, 17, 13, 14, 61, 291],
    brow: [105, 334, 66, 296, 70, 300, 159, 386],
    furrow: [107, 336, 9],
    asym: [61, 291],
    chin: [17, 18, 200, 152],
    saccade: [468, 473],
    glance: [468, 473, 1],
    down: [468, 473, 1, 152],
    lines: [10, 109, 338, 67, 297, 151],
    pulse: IDX.roi
  };

  // w = weight in the live face score; dir = direction research predicts for
  // deception (+1 up, -1 down, 0 either way). ev = evidence note for the UI.
  const CHANNELS = [
    { k: 'blink',  label: 'Blink rate',      unit: '/min', w: 0.4, dir: 0,  floor: 3,     dp: 0, ev: 'Moderate: suppression while lying, rebound after (scored per question)' },
    { k: 'lip',    label: 'Lip press',       unit: '',     w: 0.5, dir: -1, floor: 0.012, dp: 3, ev: 'Small effect in the largest meta-analysis' },
    { k: 'chin',   label: 'Chin raise',      unit: '',     w: 0.4, dir: -1, floor: 0.01,  dp: 3, ev: 'Small effect in the largest meta-analysis' },
    { k: 'brow',   label: 'Eyebrow raise',   unit: '',     w: 0.3, dir: 1,  floor: 0.012, dp: 3, ev: 'More "surprise" brow raising in high-stakes lies (one major study)' },
    { k: 'lines',  label: 'Forehead lines',  unit: '',     w: 0.2, dir: 1,  floor: 0.01,  dp: 2, ev: 'Texture check of the same brow-raising muscle (frontalis)' },
    { k: 'furrow', label: 'Brow furrow',     unit: '',     w: 0.15, dir: 0, floor: 0.01,  dp: 3, ev: 'Commoner in genuine distress; also concentration' },
    { k: 'head',   label: 'Head movement',   unit: '',     w: 0.3, dir: -1, floor: 0.05,  dp: 2, ev: 'Liars tend to move and nod less (meta-analysis)' },
    { k: 'pulse',  label: 'Pulse (est.)',    unit: 'bpm',  w: 0.3, dir: 1,  floor: 3,     dp: 0, ev: 'Arousal only; not specific to lying' },
    { k: 'saccade', label: 'Eye movements',  unit: '/min', w: 0.15, dir: 0, floor: 6,     dp: 0, ev: 'Mixed: change under mental load' },
    { k: 'glance', label: 'Glances away',    unit: '/min', w: 0.1, dir: 0,  floor: 2,     dp: 0, ev: 'No link in meta-analyses; some liars hold MORE eye contact' },
    { k: 'down',   label: 'Looking down',    unit: '%',    w: 0.05, dir: 1, floor: 6,     dp: 0, ev: 'Popular belief; linked to shame, not to lying' },
    { k: 'asym',   label: 'Mouth asymmetry', unit: '',     w: 0.1, dir: 0,  floor: 0.008, dp: 3, ev: 'Inconsistent' },
    { k: 'gaze',   label: 'Gaze shift',      unit: '',     w: 0,   dir: 0,  floor: 0.04,  dp: 2, ev: 'Shown for reference; not scored' }
  ];

  /**
   * Weighting profiles. live = live face-bar weights, vlive = live voice-bar
   * weights, cue = per-question cue weights, faceShare = face share of the
   * combined score. 'research' follows the evidence strictly; 'faceEyes'
   * boosts facial and eye cues (several have weak or no research support).
   */
  const PROFILES = {
    research: {
      label: 'Research defaults', faceShare: 0.5,
      live: { blink: 0.4, lip: 0.5, chin: 0.4, brow: 0.3, lines: 0.2, furrow: 0.15, head: 0.3, pulse: 0.3, saccade: 0.15, glance: 0.1, down: 0.05, asym: 0.1, gaze: 0 },
      vlive: { pitch: 0.8, loud: 0.4, pvar: 0.3, jitter: 0.2, shimmer: 0.2, tilt: 0.2 },
      cue: { latency: 0.9, pauses: 0.8, pitch: 0.7, loud: 0.3, voicequal: 0.2, blink: 0.6, lip: 0.4, chin: 0.3, brows: 0.3, still: 0.3, eyes: 0.15, glance: 0.1, down: 0.05, other: 0.1, pulse: 0.2 }
    },
    faceEyes: {
      label: 'Face & eyes emphasis', faceShare: 0.65,
      live: { blink: 0.9, lip: 0.8, chin: 0.7, brow: 0.7, lines: 0.6, furrow: 0.4, head: 0.4, pulse: 0.3, saccade: 0.7, glance: 0.6, down: 0.5, asym: 0.3, gaze: 0.3 },
      vlive: { pitch: 0.8, loud: 0.4, pvar: 0.3, jitter: 0.2, shimmer: 0.2, tilt: 0.2 },
      cue: { latency: 0.9, pauses: 0.8, pitch: 0.7, loud: 0.3, voicequal: 0.2, blink: 1.0, lip: 0.7, chin: 0.6, brows: 0.7, still: 0.4, eyes: 0.7, glance: 0.6, down: 0.5, other: 0.3, pulse: 0.3 }
    }
  };
  const clone = o => JSON.parse(JSON.stringify(o));
  const VOICE_CUES = new Set(['latency', 'pauses', 'pitch', 'loud', 'voicequal']);
  const SPIKE_KEYS = ['lip', 'chin', 'brow', 'furrow', 'asym'];

  // ---------- small maths helpers ----------
  const dist = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1]);
  const mid = (p, q) => [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2];
  const ema = (prev, v, dt, tau) => (prev == null || !(dt > 0)) ? v : prev + (v - prev) * (1 - Math.exp(-dt / tau));
  const median = a => { if (!a.length) return null; const s = a.slice().sort((x, y) => x - y); const m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
  function welford() { return { n: 0, mean: 0, m2: 0 }; }
  function wAdd(w, v) { w.n++; const d = v - w.mean; w.mean += d / w.n; w.m2 += d * (v - w.mean); }
  const wSd = w => w.n > 1 ? Math.sqrt(w.m2 / (w.n - 1)) : 0;
  const mean = a => a.length ? a.reduce((x, y) => x + y, 0) / a.length : null;
  /** Deviation counted only in the direction research predicts (dir 0: either way). */
  const dirZ = (z, dir) => dir === 0 ? Math.abs(z) : dir * z;
  const cueScore = comps => {
    let a = 0, w = 0;
    for (const c of comps) if (c.dz != null && isFinite(c.dz)) { a += c.w * Math.max(0, Math.min(4, c.dz) - 0.5); w += c.w; }
    return w > 0 ? 100 * (1 - Math.exp(-(a / w) / 1.2)) : null;
  };

  /**
   * Geometric features from one frame of landmarks.
   * lm: array of {x,y,z} normalised to image width/height.
   * aspect: image width / height (so x and y share units).
   * All distances are in "inter-eye" units, so they are scale-invariant.
   */
  function features(lm, aspect) {
    const a = aspect || 1;
    const g = i => [lm[i].x * a, lm[i].y];
    const rC = mid(g(33), g(133)), lC = mid(g(263), g(362));
    const eyeMid = mid(rC, lC);
    const scale = dist(rC, lC) || 1e-6;
    const roll = Math.atan2(lC[1] - rC[1], lC[0] - rC[0]);
    const c = Math.cos(-roll), s = Math.sin(-roll);
    // rotate into an upright, unit-scaled face frame centred between the eyes
    const r = i => { const p = g(i), dx = p[0] - eyeMid[0], dy = p[1] - eyeMid[1]; return [(dx * c - dy * s) / scale, (dx * s + dy * c) / scale]; };

    const ear = e => (dist(g(e.u1), g(e.l1)) + dist(g(e.u2), g(e.l2))) / (2 * (dist(g(e.outer), g(e.inner)) || 1e-6));
    const earVal = (ear(IDX.rEye) + ear(IDX.lEye)) / 2;

    const nose = r(IDX.nose), chinP = r(IDX.chin);
    const yaw = nose[0];                       // ~0 facing camera
    const pitch = nose[1] / (chinP[1] || 1);    // ratio, rises when head tips down

    let gx = 0, gy = 0, hasIris = lm.length > 473;
    if (hasIris) {
      const gz = e => {
        const o = r(e.outer), n = r(e.inner), t = r(e.top), b = r(e.bot), ir = r(e.iris);
        const w = Math.abs(o[0] - n[0]) || 1e-6, h = Math.abs(b[1] - t[1]) || 1e-6;
        return [(ir[0] - (o[0] + n[0]) / 2) / w, (ir[1] - (t[1] + b[1]) / 2) / h];
      };
      const A = gz(IDX.rEye), B = gz(IDX.lEye);
      gx = (A[0] + B[0]) / 2; gy = (A[1] + B[1]) / 2;
    }

    const lipH = r(IDX.lipLoOut)[1] - r(IDX.lipUpOut)[1];
    const gap = r(IDX.lipLoIn)[1] - r(IDX.lipUpIn)[1];
    const lip = lipH - gap;   // visible lip tissue; shrinks when lips press or roll in
    const brow = ((r(159)[1] - r(IDX.rBrow)[1]) + (r(386)[1] - r(IDX.lBrow)[1])) / 2;
    const furrow = Math.abs(r(IDX.lBrowIn)[0] - r(IDX.rBrowIn)[0]);
    const asym = r(IDX.mouthL)[1] - r(IDX.mouthR)[1];
    const chin = r(IDX.chin)[1] - r(IDX.lipLoOut)[1];  // shrinks when the chin boss pushes up (AU17)

    return { ear: earVal, gx, gy, hasIris, yaw, pitch, roll, lip, gap, brow, furrow, asym, chin,
             hx: eyeMid[0] / scale, hy: eyeMid[1] / scale, scale };
  }

  /**
   * Forehead-line energy from a greyscale patch of the forehead (row-major,
   * 0–255). Horizontal wrinkles are rows of light/dark, so they show up as
   * vertical brightness gradients. Normalised by brightness so lighting
   * level matters less. Returns { h, v, ratio }.
   */
  function wrinkleEnergy(gray, w, h) {
    let gv = 0, gh = 0, m = 0, n = 0;
    for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
      const i = y * w + x, c = gray[i];
      // 3-tap smoothing across, difference down (Sobel-like): responds to horizontal lines
      const up = gray[i - w - 1] + 2 * gray[i - w] + gray[i - w + 1], dn = gray[i + w - 1] + 2 * gray[i + w] + gray[i + w + 1];
      const lf = gray[i - w - 1] + 2 * gray[i - 1] + gray[i + w - 1], rt = gray[i - w + 1] + 2 * gray[i + 1] + gray[i + w + 1];
      gv += Math.abs(dn - up); gh += Math.abs(rt - lf); m += c; n++;
    }
    if (!n || m <= 0) return null;
    const mean = m / n;
    return { h: gv / n / (mean + 1), v: gh / n / (mean + 1), ratio: gv / (gv + gh + 1e-9) };
  }

  /** Pulse from a colour trace using a simplified chrominance signal and a DFT. */
  function estimatePulse(samples, tNow, winSec) {
    const arr = samples.filter(p => p[0] >= tNow - winSec);
    if (arr.length < 60) return null;
    const T0 = arr[0][0], T1 = arr[arr.length - 1][0];
    if (T1 - T0 < 8) return null;
    const fs = 20, n = Math.floor((T1 - T0) * fs);
    let mr = 0, mg = 0, mb = 0;
    for (const p of arr) { mr += p[1]; mg += p[2]; mb += p[3]; }
    mr /= arr.length; mg /= arr.length; mb /= arr.length;
    if (!(mg > 0 && mr > 0 && mb > 0)) return null;
    // resample to uniform 20 Hz
    const x = new Float64Array(n); let j = 0;
    for (let i = 0; i < n; i++) {
      const t = T0 + i / fs;
      while (j < arr.length - 2 && arr[j + 1][0] < t) j++;
      const p = arr[j], q = arr[j + 1], u = (q[0] - p[0]) > 0 ? (t - p[0]) / (q[0] - p[0]) : 0;
      const R = (p[1] + (q[1] - p[1]) * u) / mr, G = (p[2] + (q[2] - p[2]) * u) / mg, B = (p[3] + (q[3] - p[3]) * u) / mb;
      x[i] = G - (R + B) / 2;      // green carries most of the pulse; subtracting R/B cancels some lighting/motion
    }
    // detrend with 2 s moving average, then Hann window
    const half = fs, y = new Float64Array(n);
    let acc = 0, lo = 0, hi = -1;
    for (let i = 0; i < n; i++) {
      while (hi < Math.min(n - 1, i + half)) acc += x[++hi];
      while (lo < Math.max(0, i - half)) acc -= x[lo++];
      y[i] = (x[i] - acc / (hi - lo + 1)) * (0.5 - 0.5 * Math.cos(2 * Math.PI * i / (n - 1)));
    }
    let best = 0, bestBpm = 0, total = 0; const pw = [];
    for (let bpm = 45; bpm <= 180; bpm++) {
      const w = 2 * Math.PI * (bpm / 60) / fs; let re = 0, im = 0;
      for (let i = 0; i < n; i++) { re += y[i] * Math.cos(w * i); im += y[i] * Math.sin(w * i); }
      const p = re * re + im * im; pw.push(p); total += p;
      if (p > best) { best = p; bestBpm = bpm; }
    }
    let near = 0;
    for (let k = 0; k < pw.length; k++) if (Math.abs(k + 45 - bestBpm) <= 5) near += pw[k];
    return { bpm: bestBpm, conf: total > 0 ? near / total : 0 };
  }

  class Session {
    constructor(opts) {
      this.o = Object.assign({ baselineSec: 30, windowSec: 8, blinkWindowSec: 20, pulseWindowSec: 12 }, opts || {});
      this.ls = {}; this.voice = null;
      this.setProfile(this.o.profile || 'faceEyes');
      this.reset();
    }
    /** Use a named profile ('research' | 'faceEyes') or a full profile object. */
    setProfile(p) {
      this.profile = clone(typeof p === 'string' ? (PROFILES[p] || PROFILES.faceEyes) : p);
      if (this.voice) this.voice.weights = this.profile.vlive;
      return this;
    }
    wLive(c) { const w = this.profile.live[c.k]; return w != null ? w : c.w; }
    wCue(k, d) { const w = this.profile.cue[k]; return w != null ? w : d; }
    /** Link a VoiceSession so question windows and the timeline include voice. */
    attachVoice(v) { this.voice = v; v.weights = this.profile.vlive; return this; }
    voiceIndex(t) { const s = this.voice && this.voice.snap; return s && Math.abs(t - s.t) < 0.6 ? s.index : null; }
    combined(face, voice) { return combine(face, voice, this.profile.faceShare); }
    on(ev, fn) { (this.ls[ev] = this.ls[ev] || []).push(fn); return this; }
    emit(ev, d) { (this.ls[ev] || []).forEach(f => { try { f(d); } catch (e) { console.error(e); } }); }

    reset() {
      this.phase = 'idle';
      this.tStart = null; this.last = null;
      this.sm = {}; this.fast = {};
      this.base = {}; CHANNELS.forEach(c => this.base[c.k] = welford());
      this.gRef = null; this.gBase = { n: 0, x: 0, y: 0 };
      this.eye = { open: null, closed: false, since: 0 };
      this.blinks = []; this.spikes = []; this.spk = {};
      this.timeline = []; this.lastTl = -1;
      this.questions = []; this.qSeq = 0;
      this.colors = []; this.lastPulseT = 0; this.bpmHist = []; this.bpm = null; this.bpmConf = 0;
      this.frames = 0; this.faceFrames = 0; this.baseStart = null; this.baseFace = 0; this.baseFrames = 0;
      this.saccades = []; this.lastSacc = -1; this.gPrev = null;
      this.glances = []; this.glanceOn = false; this.offSince = null; this.downHist = [];
      this.yawRef = null; this.pitchRef = null; this.poseBase = { n: 0, yaw: 0, pitch: 0 };
      this.snap = null;
    }

    startBaseline(t) {
      CHANNELS.forEach(c => this.base[c.k] = welford());
      this.gBase = { n: 0, x: 0, y: 0 }; this.poseBase = { n: 0, yaw: 0, pitch: 0 };
      this.phase = 'baseline'; this.baseStart = t; this.baseFace = 0; this.baseFrames = 0;
      this.emit('phase', this.phase);
    }

    baselineProgress(t) { return this.phase === 'baseline' ? Math.min(1, (t - this.baseStart) / this.o.baselineSec) : (this.phase === 'live' ? 1 : 0); }

    blinkRate(t) {
      if (this.tStart == null) return null;
      const span = Math.min(this.o.blinkWindowSec, t - this.tStart);
      if (span < 6) return null;
      let n = 0; for (let i = this.blinks.length - 1; i >= 0 && this.blinks[i] >= t - span; i--) n++;
      return n * 60 / span;
    }

    pushNoFace(t) {
      this.frames++;
      if (this.phase === 'baseline') { this.baseFrames++; this.checkBaselineDone(t); }
      this.tickQuestions(t, null);
      this.last = null;
    }

    /** Greyscale forehead patch for the forehead-lines channel (any size ≥ 8×8). */
    pushForehead(t, gray, w, h) {
      const e = wrinkleEnergy(gray, w, h); if (!e) return;
      const dt = this.lastLinesT != null && t > this.lastLinesT && t - this.lastLinesT < 1 ? t - this.lastLinesT : 0;
      this.lastLinesT = t; this.sm.lines = ema(this.sm.lines, e.h, dt, 0.3); this.linesRaw = e;
    }

    pushColor(t, r, g, b) {
      this.colors.push([t, r, g, b]);
      const cut = t - this.o.pulseWindowSec - 2;
      while (this.colors.length && this.colors[0][0] < cut) this.colors.shift();
      if (t - this.lastPulseT >= 1) {
        this.lastPulseT = t;
        const est = estimatePulse(this.colors, t, this.o.pulseWindowSec);
        if (est && est.conf > 0.2) {
          this.bpmHist.push(est.bpm); if (this.bpmHist.length > 5) this.bpmHist.shift();
          this.bpm = median(this.bpmHist); this.bpmConf = est.conf;
        } else { this.bpmConf = est ? est.conf : 0; if (this.bpmConf < 0.12) this.bpm = null; }
      }
    }

    pushFrame(t, lm, aspect) {
      const f = features(lm, aspect);
      const L = this.last, dt = L && t > L.t && t - L.t < 1 ? t - L.t : 0;
      this.frames++; this.faceFrames++;
      if (this.tStart == null) this.tStart = t;

      // ---- blinks (adaptive eye-aspect-ratio threshold) ----
      const E = this.eye;
      if (E.open == null) E.open = f.ear;
      if (!E.closed) {
        if (f.ear > E.open * 0.8) E.open = E.open * 0.97 + f.ear * 0.03;
        if (f.ear < E.open * 0.62) { E.closed = true; E.since = t; }
      } else if (f.ear > E.open * 0.8) {
        E.closed = false;
        const d = t - E.since;
        if (d > 0.04 && d < 0.6) { this.blinks.push(t); this.emit('blink', { t, dur: d }); }
      }
      while (this.blinks.length && this.blinks[0] < t - 600) this.blinks.shift();

      // ---- gaze relative to reference direction ----
      if (!E.closed && f.hasIris) {
        if (this.phase === 'baseline') { const B = this.gBase; B.n++; B.x += (f.gx - B.x) / B.n; B.y += (f.gy - B.y) / B.n; this.gRef = [B.x, B.y]; }
        else if (this.phase === 'idle') this.gRef = this.gRef ? [ema(this.gRef[0], f.gx, dt, 8), ema(this.gRef[1], f.gy, dt, 8)] : [f.gx, f.gy];
        this.sm.gaze = ema(this.sm.gaze, Math.hypot(f.gx - this.gRef[0], (f.gy - this.gRef[1]) * 0.6), dt, 0.3);
        // saccades: a jump of the iris within the eye between consecutive frames
        const gv = [f.gx, f.gy * 0.6];
        if (this.gPrev && t - this.gPrev.t < 0.25) {
          const d = Math.hypot(gv[0] - this.gPrev.v[0], gv[1] - this.gPrev.v[1]);
          if (d > 0.06 && t - this.lastSacc > 0.12) { this.saccades.push(t); this.lastSacc = t; }
        }
        this.gPrev = { t, v: gv };
      } else this.gPrev = null;

      // ---- head-pose reference (baseline mean; slow drift before a baseline) ----
      if (this.phase === 'baseline') { const P = this.poseBase; P.n++; P.yaw += (f.yaw - P.yaw) / P.n; P.pitch += (f.pitch - P.pitch) / P.n; this.yawRef = P.yaw; this.pitchRef = P.pitch; }
      else if (this.phase === 'idle') { this.yawRef = this.yawRef == null ? f.yaw : ema(this.yawRef, f.yaw, dt, 8); this.pitchRef = this.pitchRef == null ? f.pitch : ema(this.pitchRef, f.pitch, dt, 8); }
      // ---- glances away: eyes or head leave the person's usual line of sight sideways/up for ≥150 ms ----
      const gdx = this.gRef && f.hasIris ? f.gx - this.gRef[0] : 0, gdy = this.gRef && f.hasIris ? f.gy - this.gRef[1] : 0;
      const yawD = f.yaw - (this.yawRef == null ? f.yaw : this.yawRef), pitchD = f.pitch - (this.pitchRef == null ? f.pitch : this.pitchRef);
      const away = !E.closed && (Math.abs(gdx) > 0.14 || gdy < -0.3 || Math.abs(yawD) > 0.18);
      const back = Math.abs(gdx) < 0.08 && gdy > -0.15 && Math.abs(yawD) < 0.1;
      if (away) { if (this.offSince == null) this.offSince = t; if (!this.glanceOn && t - this.offSince >= 0.15) { this.glanceOn = true; this.glances.push(t); this.emit('glance', { t }); } }
      else if (back) { this.offSince = null; this.glanceOn = false; }
      // ---- looking down: head pitched down or eyes lowered, relative to baseline ----
      const isDown = pitchD > 0.06 || (!E.closed && f.hasIris && gdy > 0.35);
      this.downHist.push([t, isDown ? 1 : 0]);
      while (this.saccades.length && this.saccades[0] < t - 60) this.saccades.shift();
      while (this.glances.length && this.glances[0] < t - 120) this.glances.shift();
      while (this.downHist.length && this.downHist[0][0] < t - 4) this.downHist.shift();
      const rate = (arr, win) => { if (t - this.tStart < 5) return null; const span = Math.min(win, t - this.tStart); let n = 0; for (let i = arr.length - 1; i >= 0 && arr[i] >= t - span; i--) n++; return n * 60 / span; };
      const saccRate = rate(this.saccades, 10), glanceRate = rate(this.glances, 20);
      const down = this.downHist.length >= 8 ? this.downHist.reduce((a, p) => a + p[1], 0) / this.downHist.length * 100 : null;

      // ---- head movement (translation + rotation per second) ----
      if (dt > 0) {
        const sp = Math.hypot(f.hx - L.f.hx, f.hy - L.f.hy) / dt + (Math.abs(f.yaw - L.f.yaw) + Math.abs(f.roll - L.f.roll) * 2 + Math.abs(f.pitch - L.f.pitch)) / dt;
        this.sm.head = ema(this.sm.head, Math.min(sp, 10), dt, 0.5);
      } else if (this.sm.head == null) this.sm.head = 0;

      for (const k of SPIKE_KEYS) {
        this.sm[k] = ema(this.sm[k], f[k], dt, 0.3);
        this.fast[k] = ema(this.fast[k], f[k], dt, 0.05);
      }

      const vals = {
        blink: this.blinkRate(t), gaze: this.sm.gaze == null ? null : this.sm.gaze, head: this.sm.head,
        lip: this.sm.lip, chin: this.sm.chin, brow: this.sm.brow, furrow: this.sm.furrow, asym: this.sm.asym,
        pulse: this.bpm, saccade: saccRate, glance: glanceRate, down, lines: this.sm.lines == null ? null : this.sm.lines
      };

      if (this.phase === 'baseline') {
        this.baseFrames++; this.baseFace++;
        for (const c of CHANNELS) if (vals[c.k] != null && isFinite(vals[c.k])) wAdd(this.base[c.k], vals[c.k]);
        this.checkBaselineDone(t);
      }

      // ---- z-scores + deviation index ----
      const z = {}; let wsum = 0, acc = 0;
      if (this.phase === 'live') {
        for (const c of CHANNELS) {
          const b = this.base[c.k], v = vals[c.k];
          if (v == null || b.n < 5) { z[c.k] = null; continue; }
          const sd = Math.max(wSd(b), c.floor);
          z[c.k] = (v - b.mean) / sd;
          const w = this.wLive(c); if (w > 0) { acc += w * Math.max(0, dirZ(z[c.k], c.dir) - 1); wsum += w; }
        }
      }
      const index = wsum > 0 ? 100 * (1 - Math.exp(-(acc / wsum) / 1.5)) : null;

      // ---- micro-expression spikes: >3 SD excursion that returns within 0.5 s ----
      const active = {};
      if (this.phase === 'live') {
        for (const k of SPIKE_KEYS) {
          const b = this.base[k]; if (b.n < 5) continue;
          const sd = Math.max(wSd(b), CHANNELS.find(c => c.k === k).floor);
          const zf = (this.fast[k] - b.mean) / sd, st = this.spk[k] || (this.spk[k] = { on: false });
          if (!st.on && Math.abs(zf) > 3) { st.on = true; st.t = t; st.peak = zf; }
          else if (st.on) {
            if (Math.abs(zf) > Math.abs(st.peak)) st.peak = zf;
            if (Math.abs(zf) < 1.5) {
              const dur = t - st.t; st.on = false;
              if (dur >= 0.04 && dur <= 0.5) { const sp = { t: st.t, k, dur, peak: st.peak }; this.spikes.push(sp); this.emit('spike', sp); }
            }
          }
        }
        for (const sp of this.spikes) if (t - sp.t < 0.8) active[sp.k] = true;
        if (this.spikes.length > 2000) this.spikes.shift();
      }

      // ---- timeline at 4 Hz ----
      if (this.lastTl < 0 || t - this.lastTl >= 0.25) {
        this.lastTl = t; const vi = this.voiceIndex(t); this.timeline.push({ t: t - this.tStart, i: index, v: vi, c: this.combined(index, vi), ph: this.phase });
        if (this.timeline.length > 14400) this.timeline.shift();
      }

      const snap = { t, f, vals, z, index, blinking: E.closed, active, phase: this.phase, bpmConf: this.bpmConf };
      this.tickQuestions(t, snap);
      this.last = { t, f }; this.snap = snap;
      return snap;
    }

    checkBaselineDone(t) {
      if (this.phase === 'baseline' && t - this.baseStart >= this.o.baselineSec) {
        const ok = this.baseFrames ? this.baseFace / this.baseFrames : 0;
        this.phase = 'live';
        this.emit('phase', this.phase);
        this.emit('baseline', { faceRatio: ok, stats: this.baselineStats() });
      }
    }

    baselineStats() {
      const o = {};
      for (const c of CHANNELS) { const b = this.base[c.k]; o[c.k] = { mean: b.n ? b.mean : null, sd: wSd(b), n: b.n }; }
      return o;
    }

    /**
     * Mark the moment the interviewer finishes asking a question.
     * kind: baseline | neutral | control | relevant. Marks made while the
     * baseline is recording become 'baseline' and calibrate response
     * latency and pausing for this person.
     * Answer window = windowSec; blink-rebound window = the windowSec after it.
     */
    mark(t, label, kind) {
      if (this.phase === 'idle') return null;
      if (this.phase === 'baseline') kind = 'baseline';
      const W = this.o.windowSec;
      const q = { id: ++this.qSeq, label: label || (kind === 'baseline' ? 'Baseline question' : 'Question ' + this.qSeq), kind: kind || 'relevant',
        t0: t, t1: t + W, t2: t + 2 * W, rel: this.tStart != null ? t - this.tStart : 0,
        n: 0, nf: 0, iSum: 0, iPeak: 0, gz: 0, hz: 0, bpm: [], vn: 0, vSum: 0, vPeak: 0,
        zs: {}, zn: {}, vz: {}, vzn: {}, open: true };
      this.questions.push(q); this.emit('mark', q); return q;
    }

    tickQuestions(t, snap) {
      for (const q of this.questions) {
        if (!q.open) continue;
        if (t <= q.t2) {
          if (t <= q.t1) q.nf++;
          const vi = this.voiceIndex(t);
          if (vi != null && t <= q.t1) { q.vn++; q.vSum += vi; q.vPeak = Math.max(q.vPeak, vi); }
          if (snap && t <= q.t1) for (const k in snap.z) if (snap.z[k] != null) { q.zs[k] = (q.zs[k] || 0) + snap.z[k]; q.zn[k] = (q.zn[k] || 0) + 1; }
          const vsn = this.voice && this.voice.snap;
          if (vsn && t <= q.t1 && Math.abs(vsn.t - t) < 0.6 && vsn.speaking) for (const k in vsn.z) if (vsn.z[k] != null) { q.vz[k] = (q.vz[k] || 0) + vsn.z[k]; q.vzn[k] = (q.vzn[k] || 0) + 1; }
          if (snap && snap.index != null && t <= q.t1) {
            q.n++; q.iSum += snap.index; q.iPeak = Math.max(q.iPeak, snap.index);
            if (snap.z.gaze != null) q.gz += Math.abs(snap.z.gaze);
            if (snap.z.head != null) q.hz += Math.abs(snap.z.head);
            if (snap.vals.pulse != null) q.bpm.push(snap.vals.pulse);
          }
        } else this.closeQuestion(q);
      }
    }

    /** Latency / pause baseline from baseline-question marks, else population defaults. */
    speechBaseline() {
      const bq = this.questions.filter(q => q.kind === 'baseline' && q.result && q.result.voice && q.result.voice.spoke);
      const lat = bq.map(q => q.result.voice.latency), pr = bq.map(q => q.result.voice.pauseRatio);
      const sd = (a, m) => Math.sqrt(a.reduce((x, y) => x + (y - m) * (y - m), 0) / Math.max(1, a.length - 1));
      if (lat.length >= 2) {
        const ml = mean(lat), mp = mean(pr);
        return { src: 'baseline', n: lat.length, latMean: ml, latSd: Math.max(0.25, sd(lat, ml)), pauseMean: mp, pauseSd: Math.max(0.06, sd(pr, mp)) };
      }
      return { src: 'default', n: lat.length, latMean: 0.9, latSd: 0.5, pauseMean: 0.15, pauseSd: 0.08 };
    }

    closeQuestion(q) {
      q.open = false;
      const W = this.o.windowSec, base = this.baselineStats();
      const blinks = this.blinks.filter(b => b >= q.t0 && b <= q.t1).length;
      const blinksAfter = this.blinks.filter(b => b > q.t1 && b <= q.t2).length;
      const zMean = k => q.zn[k] ? q.zs[k] / q.zn[k] : null;
      const vzMean = k => q.vzn[k] ? q.vz[k] / q.vzn[k] : null;
      const V = this.voice, voice = V ? V.answerStats(q.t0, q.t1) : null;
      const sb = this.speechBaseline();

      // ---- evidence-weighted cue components (dz = deviation in the predicted direction, in SDs)
      const cues = [];
      const add = (k, label, w, dz, value) => cues.push({ k, label, w: this.wCue(k, w), dz: dz == null || !isFinite(dz) ? null : +dz.toFixed(2), value });
      if (voice && voice.spoke) {
        add('latency', 'Response delay', 0.9, (voice.latency - sb.latMean) / sb.latSd, +voice.latency.toFixed(2) + ' s');
        add('pauses', 'Pausing', 0.8, (voice.pauseRatio - sb.pauseMean) / sb.pauseSd, Math.round(voice.pauseRatio * 100) + '%');
        if (voice.f0 != null && V.bf0.n > 20) add('pitch', 'Pitch rise', 0.7, (voice.f0 - V.bf0.mean) / Math.max(wSd(V.bf0) * 0.35, 5), (voice.f0 - V.bf0.mean >= 0 ? '+' : '') + Math.round(voice.f0 - V.bf0.mean) + ' Hz');
        if (voice.db != null && V.bdb.n > 20) add('loud', 'Louder', 0.3, (voice.db - V.bdb.mean) / Math.max(wSd(V.bdb) * 0.35, 1.5), (voice.db - V.bdb.mean >= 0 ? '+' : '') + (voice.db - V.bdb.mean).toFixed(1) + ' dB');
        const vq = ['jitter', 'shimmer', 'tilt'].map(vzMean).filter(v => v != null);
        if (vq.length) add('voicequal', 'Voice quality', 0.2, mean(vq.map(Math.abs)), null);
      }
      const bRate = base.blink.mean;
      if (bRate != null) {
        const b = Math.max(bRate, 6), during = blinks * 60 / W, after = blinksAfter * 60 / W;
        const supp = (bRate - during) / b, reb = (after - bRate) / b;
        const pat = supp > 0 && reb > 0 ? (supp + reb) * 2.5 : Math.max(0, supp) * 1.2;
        add('blink', 'Blink suppress + rebound', 0.6, pat, Math.round(during) + '→' + Math.round(after) + '/min');
      }
      if (zMean('lip') != null) add('lip', 'Lip press', 0.4, -zMean('lip'), null);
      if (zMean('chin') != null) add('chin', 'Chin raise', 0.3, -zMean('chin'), null);
      const br = [zMean('brow'), zMean('lines')].filter(v => v != null);
      if (br.length) add('brows', 'Eyebrow raise / forehead lines', 0.3, mean(br), null);
      if (zMean('head') != null) add('still', 'Stillness', 0.3, -zMean('head'), null);
      if (zMean('saccade') != null) add('eyes', 'Eye movements', 0.15, Math.abs(zMean('saccade')), null);
      const glN = this.glances.filter(g => g >= q.t0 && g <= q.t1).length;
      if (zMean('glance') != null || glN) add('glance', 'Glances away', 0.1, zMean('glance') != null ? Math.abs(zMean('glance')) : null, glN + ' in answer');
      if (zMean('down') != null) add('down', 'Looking down', 0.05, zMean('down'), null);
      const oth = ['furrow', 'asym'].map(zMean).filter(v => v != null);
      if (oth.length) add('other', 'Other face change', 0.1, mean(oth.map(Math.abs)), null);
      if (zMean('pulse') != null) add('pulse', 'Pulse rise', 0.2, zMean('pulse'), null);
      const cue = this.combined(cueScore(cues.filter(c => !VOICE_CUES.has(c.k))), cueScore(cues.filter(c => VOICE_CUES.has(c.k))));
      const faceCue = cueScore(cues.filter(c => !VOICE_CUES.has(c.k))), voiceCue = cueScore(cues.filter(c => VOICE_CUES.has(c.k)));
      const spikes = this.spikes.filter(s => s.t >= q.t0 && s.t <= q.t1);
      const meanI = q.n ? q.iSum / q.n : null;
      const meanV = q.vn ? q.vSum / q.vn : null, comb = this.combined(meanI, meanV);
      const bpm = median(q.bpm);
      q.result = {
        meanIndex: meanI, peakIndex: q.n ? q.iPeak : null,
        voiceMean: meanV, voicePeak: q.vn ? q.vPeak : null, combined: comb,
        faceCoverage: q.nf ? q.n / q.nf : 0,
        blinkRate: blinks * 60 / W, baselineBlinkRate: base.blink.mean,
        gazeZ: q.n ? q.gz / q.n : null, headZ: q.n ? q.hz / q.n : null,
        pulse: bpm, pulseDelta: bpm != null && base.pulse.mean != null ? bpm - base.pulse.mean : null,
        microSpikes: spikes.length, spikeKinds: [...new Set(spikes.map(s => s.k))],
        cues, cueScore: cue, faceCue, voiceCue, voice, speechBaseline: sb.src, profile: this.profile.label,
        blinkAfter: blinksAfter * 60 / W,
        level: cue == null ? 'no data' : cue < 20 ? 'low' : cue < 45 ? 'moderate' : 'high'
      };
      this.emit('question', q);
    }

    /** Mean reaction of relevant vs control questions (Comparison Question Technique style). */
    comparison() {
      const done = this.questions.filter(q => q.result && q.result.cueScore != null);
      const avg = k => { const a = done.filter(q => q.kind === k).map(q => q.result.cueScore); return a.length ? a.reduce((x, y) => x + y, 0) / a.length : null; };
      const rel = avg('relevant'), ctl = avg('control');
      return { relevant: rel, control: ctl, diff: rel != null && ctl != null ? rel - ctl : null,
        nRelevant: done.filter(q => q.kind === 'relevant').length, nControl: done.filter(q => q.kind === 'control').length };
    }

    report() {
      return {
        app: 'Tells', engine: '2.1',
        disclaimer: 'Measures deviation from a personal baseline. Not a lie detector; not evidence of deception.',
        options: this.o, profile: this.profile, frames: this.frames, faceFrames: this.faceFrames,
        voiceGate: this.voice ? { options: { snrDb: this.voice.o.snrDb, maxFlat: this.voice.o.maxFlat, speakerLock: this.voice.o.speakerLock }, frames: this.voice.rej } : null,
        baseline: this.baselineStats(),
        voiceBaseline: this.voice ? this.voice.baselineStats() : null,
        speechBaseline: this.speechBaseline(),
        questions: this.questions.map(q => ({ id: q.id, label: q.label, kind: q.kind, atSec: +q.rel.toFixed(2), result: q.result || null })),
        comparison: this.comparison(),
        spikes: this.spikes.map(s => ({ atSec: +(s.t - this.tStart).toFixed(2), channel: s.k, durMs: Math.round(s.dur * 1000), peakZ: +s.peak.toFixed(2) })),
        timeline: this.timeline.filter((_, i) => i % 4 === 0).map(p => ({ s: +p.t.toFixed(1), face: p.i == null ? null : Math.round(p.i), voice: p.v == null ? null : Math.round(p.v) }))
      };
    }
  }

  // =====================================================================
  // Voice stress analysis. Feed raw mono PCM frames (Float32, -1..1) of
  // roughly 20–60 ms with their sample rate. Pure maths, no Web Audio.
  // =====================================================================
  const VCHANNELS = [
    { k: 'pitch',   label: 'Pitch',         unit: 'Hz', w: 0.8, dir: 1, floor: 6,     dp: 0, ev: 'Small but replicated rise when lying' },
    { k: 'loud',    label: 'Loudness',      unit: 'dB', w: 0.4, dir: 1, floor: 2,     dp: 0, ev: 'Mixed; one recent study found a rise' },
    { k: 'pvar',    label: 'Pitch wobble',  unit: '',   w: 0.3, dir: 0, floor: 0.012, dp: 3, ev: 'Inconsistent' },
    { k: 'jitter',  label: 'Jitter',        unit: '',   w: 0.2, dir: 0, floor: 0.006, dp: 3, ev: 'Inconsistent; direction varies by study and gender' },
    { k: 'shimmer', label: 'Shimmer',       unit: 'dB', w: 0.2, dir: 0, floor: 0.35,  dp: 1, ev: 'Inconsistent; direction varies by study and gender' },
    { k: 'tilt',    label: 'Voice tension', unit: '',   w: 0.2, dir: 0, floor: 0.003, dp: 2, ev: 'Weak' }
  ];

  // ---------- DSP helpers for voice isolation ----------
  /** RBJ biquad coefficients: 'hp' or 'lp', Butterworth Q. */
  function biquad(type, f, sr) {
    const w = 2 * Math.PI * f / sr, c = Math.cos(w), s = Math.sin(w), al = s / (2 * Math.SQRT1_2);
    const b = type === 'hp' ? [(1 + c) / 2, -(1 + c), (1 + c) / 2] : [(1 - c) / 2, 1 - c, (1 - c) / 2];
    const a0 = 1 + al; return [b[0] / a0, b[1] / a0, b[2] / a0, -2 * c / a0, (1 - al) / a0];
  }
  function filt(x, co) {
    const y = new Float32Array(x.length); let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
    for (let i = 0; i < x.length; i++) { const v = co[0] * x[i] + co[1] * x1 + co[2] * x2 - co[3] * y1 - co[4] * y2; x2 = x1; x1 = x[i]; y2 = y1; y1 = v; y[i] = v; }
    return y;
  }
  /** Power spectrum by radix-2 FFT (length must be a power of two). */
  function powerSpectrum(x) {
    const n = x.length, re = Float64Array.from(x), im = new Float64Array(n);
    for (let i = 1, j = 0; i < n; i++) { let bit = n >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit; if (i < j) { const tmp = re[i]; re[i] = re[j]; re[j] = tmp; } }
    for (let len = 2; len <= n; len <<= 1) {
      const ang = -2 * Math.PI / len, wr = Math.cos(ang), wi = Math.sin(ang), h = len >> 1;
      for (let i = 0; i < n; i += len) {
        let cr = 1, ci = 0;
        for (let k = 0; k < h; k++) {
          const a = i + k, b = a + h, tr = re[b] * cr - im[b] * ci, ti = re[b] * ci + im[b] * cr;
          re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
          const ncr = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = ncr;
        }
      }
    }
    const p = new Float64Array(n >> 1); for (let k = 0; k < p.length; k++) p[k] = re[k] * re[k] + im[k] * im[k];
    return p;
  }
  /**
   * Spectral flatness (0 = pure tones, 1 = white noise) over 100–3500 Hz.
   * Voiced speech is harmonic and scores low; fans, traffic, hiss score high.
   */
  function flatnessOf(buf, sr) {
    const d = Math.max(1, Math.floor(sr / 12000)), fs = sr / d;
    let n = 1; while (n * 2 <= Math.floor(buf.length / d)) n *= 2;
    if (n < 128) return 1;
    const off = Math.floor(buf.length / d) - n, x = new Float64Array(n);
    for (let i = 0; i < n; i++) { let s = 0; for (let k = 0; k < d; k++) s += buf[(off + i) * d + k]; x[i] = s / d * (0.5 - 0.5 * Math.cos(2 * Math.PI * i / (n - 1))); }
    const p = powerSpectrum(x), k0 = Math.ceil(100 / fs * n), k1 = Math.min(p.length - 1, Math.floor(3500 / fs * n));
    let lg = 0, ar = 0, m = 0;
    for (let k = k0; k <= k1; k++) { lg += Math.log(p[k] + 1e-12); ar += p[k]; m++; }
    return m ? Math.exp(lg / m) / (ar / m + 1e-12) : 1;
  }
  const percentile = (a, q) => { if (!a.length) return null; const s = a.slice().sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(q * s.length))]; };

  /** Fundamental frequency by normalised autocorrelation on a decimated frame. */
  function pitchOf(buf, sr) {
    const d = Math.max(1, Math.floor(sr / 12000)), fs = sr / d, n = Math.floor(buf.length / d);
    const x = new Float32Array(n); let m = 0;
    for (let i = 0; i < n; i++) { let s = 0; for (let k = 0; k < d; k++) s += buf[i * d + k]; x[i] = s / d; m += x[i]; }
    m /= n; for (let i = 0; i < n; i++) x[i] -= m;
    const lo = Math.floor(fs / 400), hi = Math.min(n - 2, Math.ceil(fs / 70));
    if (hi <= lo + 2) return null;
    const r = new Float32Array(hi + 2); let best = 0;
    for (let tau = lo; tau <= hi + 1; tau++) {
      let s = 0, e1 = 0, e2 = 0;
      for (let i = 0; i + tau < n; i++) { s += x[i] * x[i + tau]; e1 += x[i] * x[i]; e2 += x[i + tau] * x[i + tau]; }
      r[tau] = e1 > 0 && e2 > 0 ? s / Math.sqrt(e1 * e2) : 0;
      if (tau <= hi && r[tau] > best) best = r[tau];
    }
    if (best < 0.55) return { f0: null, clarity: best };
    let tau = lo; // first strong local peak avoids octave errors
    for (let t = lo + 1; t < hi; t++) if (r[t] >= 0.9 * best && r[t] >= r[t - 1] && r[t] >= r[t + 1]) { tau = t; break; }
    const a = r[tau - 1] || 0, b = r[tau], c = r[tau + 1] || 0, den = a - 2 * b + c;
    const shift = den ? 0.5 * (a - c) / den : 0;
    return { f0: fs / (tau + shift), clarity: best };
  }

  class VoiceSession {
    /**
     * opts.snrDb: dB above the noise floor a frame needs (default 10)
     * opts.maxFlat: max spectral flatness for voice (default 0.35)
     * opts.minClarity: min pitch periodicity (default 0.6)
     * opts.speakerLock: after the baseline, ignore voiced sound whose pitch
     *   or loudness falls outside the respondent's own range (other people,
     *   TV, the interviewer at a different distance). Default true.
     */
    constructor(opts) {
      this.o = Object.assign({ baselineSec: 30, snrDb: 10, maxFlat: 0.35, minClarity: 0.6, speakerLock: true }, opts || {});
      this.ls = {}; this.weights = {}; this.coefs = {}; this.reset();
    }
    weight(c) { return this.weights[c.k] != null ? this.weights[c.k] : c.w; }
    coef(sr) { return this.coefs[sr] || (this.coefs[sr] = { hp: biquad('hp', 80, sr), lp: biquad('lp', 3400, sr) }); }
    on(ev, fn) { (this.ls[ev] = this.ls[ev] || []).push(fn); return this; }
    emit(ev, d) { (this.ls[ev] || []).forEach(f => { try { f(d); } catch (e) { console.error(e); } }); }
    reset() {
      this.phase = 'idle'; this.baseStart = null; this.sm = {}; this.prev = null; this.last = null;
      this.base = {}; VCHANNELS.forEach(c => this.base[c.k] = welford());
      this.noise = null; this.voicedTimes = []; this.snap = null; this.frames = 0;
      this.track = []; this.bf0 = welford(); this.bdb = welford();
      this.dbHist = []; this.prevRaw = false; this.prevRawT = -1;
      this.gate = { reason: 'quiet', snr: 0, flat: 1, clarity: 0 };
      this.rej = { quiet: 0, noise: 0, 'other voice': 0, voice: 0 };
    }
    startBaseline(t) { VCHANNELS.forEach(c => this.base[c.k] = welford()); this.bf0 = welford(); this.bdb = welford(); this.phase = 'baseline'; this.baseStart = t; }

    /**
     * Speech timing for one answer: delay from t0 (end of question) to speech
     * onset, silent pauses (> 250 ms) and mean pitch/loudness while answering.
     */
    answerStats(t0, t1) {
      const fr = this.track.filter(p => p[0] > t0 + 0.05 && p[0] <= t1);
      if (fr.length < 3) return { spoke: false, latency: null };
      // typical sampling interval, so timing works even when frames arrive slowly
      const iv = []; for (let i = 1; i < fr.length; i++) iv.push(fr[i][0] - fr[i - 1][0]);
      const dtm = Math.max(0.01, median(iv));
      const need = Math.max(0.12, 1.5 * dtm);     // speech must persist this long to count as onset
      let onset = null;
      for (let i = 0; i < fr.length && onset == null; i++) {
        if (!fr[i][1]) continue;
        let j = i; while (j + 1 < fr.length && fr[j + 1][1] && fr[j + 1][0] - fr[j][0] < 3 * dtm) j++;
        if (fr[j][0] - fr[i][0] >= need || (j > i && dtm > 0.1)) onset = fr[i][0];
      }
      if (onset == null) return { spoke: false, latency: null };
      const gapMin = Math.max(0.25, 2.5 * dtm);
      let lastV = onset, prevV = onset, sawSilence = false, gapT = 0, gaps = 0; const f0s = [], dbs = [];
      for (const p of fr) {
        if (p[0] < onset) continue;
        if (!p[1]) { sawSilence = true; continue; }
        const g = p[0] - prevV;
        if (sawSilence && g > gapMin) { gapT += g; gaps++; }
        sawSilence = false; prevV = lastV = p[0]; f0s.push(p[2]); dbs.push(p[3]);
      }
      const span = Math.max(0.5, lastV - onset);
      return { spoke: true, latency: onset - t0, pauseRatio: Math.min(1, gapT / span), pauses: gaps, speechSec: +span.toFixed(2), f0: mean(f0s), db: mean(dbs), sampleMs: Math.round(dtm * 1000) };
    }

    baselineStats() { const o = {}; for (const c of VCHANNELS) { const b = this.base[c.k]; o[c.k] = { mean: b.n ? b.mean : null, sd: wSd(b), n: b.n }; } return o; }
    speaking(t) { return this.voicedTimes.length && t - this.voicedTimes[this.voicedTimes.length - 1] < 1.5; }

    pushAudio(t, buf, sr) {
      this.frames++;
      const dt = this.last != null && t > this.last && t - this.last < 1 ? t - this.last : 0; this.last = t;
      // 1) speech band only: 80–3400 Hz removes rumble, hum harmonics below voice, hiss above
      const co = this.coef(sr), x = filt(filt(buf, co.hp), co.lp);
      let e = 0, hf = 0;
      for (let i = 0; i < x.length; i++) { e += x[i] * x[i]; if (i) { const dd = x[i] - x[i - 1]; hf += dd * dd; } }
      const db = 20 * Math.log10(Math.sqrt(e / x.length) + 1e-9);
      // 2) robust noise floor: 20th percentile of recent NON-speech frames (so long talking never raises it)
      if (this.noise == null) this.noise = db;
      const snr = db - this.noise;
      // 3) voice-activity gate: loud enough, periodic (pitched) and harmonic (not flat noise)
      let raw = false, f0 = null, clarity = 0, flat = 1, reason = 'quiet';
      if (snr >= this.o.snrDb && db > -65) {
        const p = pitchOf(x, sr); clarity = p ? p.clarity : 0;
        flat = flatnessOf(x, sr);
        if (p && p.f0 && clarity >= this.o.minClarity && flat <= this.o.maxFlat) { raw = true; f0 = p.f0; reason = 'voice'; }
        else reason = 'noise';
      }
      // 4) speaker lock: after the baseline, only the respondent's own pitch/loudness range
      if (raw && this.o.speakerLock && this.phase === 'live' && this.bf0.n > 40) {
        const m = this.bf0.mean;
        if (f0 < m * 0.7 || f0 > m * 1.6 || (this.bdb.n > 40 && db < this.bdb.mean - 11)) { raw = false; reason = 'other voice'; }
      }
      // 5) continuity: a voiced frame only counts if the previous frame was voiced too (drops clicks and blips)
      const voiced = raw && this.prevRaw && t - this.prevRawT < 0.3;
      this.prevRaw = raw; if (raw) this.prevRawT = t;
      if (!raw) {
        this.dbHist.push([t, db]);
        while (this.dbHist.length && (this.dbHist[0][0] < t - 15 || this.dbHist.length > 600)) this.dbHist.shift();
        this.noise = this.dbHist.length >= 8 ? percentile(this.dbHist.map(p => p[1]), 0.2) : Math.min(this.noise, db);
      }
      this.rej[reason] = (this.rej[reason] || 0) + 1;
      this.gate = { reason, snr: +snr.toFixed(1), flat: +flat.toFixed(2), clarity: +clarity.toFixed(2), accepted: voiced };
      if (voiced) {
        this.voicedTimes.push(t); while (this.voicedTimes.length && this.voicedTimes[0] < t - 10) this.voicedTimes.shift();
        const pv = this.prev && t - this.prev.t < 0.12 ? this.prev : null;
        this.sm.pitch = ema(this.sm.pitch, f0, dt, 1.2);
        this.sm.pvar = ema(this.sm.pvar, Math.abs(f0 - this.sm.pitch) / this.sm.pitch, dt, 1.2);
        if (pv) {
          this.sm.jitter = ema(this.sm.jitter, Math.min(0.3, Math.abs(f0 - pv.f0) / ((f0 + pv.f0) / 2)), dt, 1.0);
          this.sm.shimmer = ema(this.sm.shimmer, Math.min(12, Math.abs(db - pv.db)), dt, 1.0);
        }
        this.sm.tilt = ema(this.sm.tilt, e > 0 ? hf / e : 0, dt, 1.0);
        this.sm.loud = ema(this.sm.loud, db, dt, 1.0);
        this.prev = { t, f0, db };
      }
      this.track.push([t, voiced ? 1 : 0, f0 || 0, db]);
      while (this.track.length && this.track[0][0] < t - 90) this.track.shift();
      if (this.phase === 'baseline' && voiced) { wAdd(this.bf0, f0); wAdd(this.bdb, db); }
      const speaking = this.speaking(t);
      const vals = {}; for (const c of VCHANNELS) vals[c.k] = this.sm[c.k] == null ? null : this.sm[c.k];

      if (this.phase === 'baseline') {
        if (voiced) for (const c of VCHANNELS) if (vals[c.k] != null && isFinite(vals[c.k])) wAdd(this.base[c.k], vals[c.k]);
        if (t - this.baseStart >= this.o.baselineSec) { this.phase = 'live'; this.emit('baseline', { voicedFrames: this.base.pitch.n, stats: this.baselineStats() }); }
      }
      const z = {}; let acc = 0, wsum = 0;
      if (this.phase === 'live' && speaking) {
        for (const c of VCHANNELS) {
          const b = this.base[c.k], v = vals[c.k];
          if (v == null || b.n < 10) { z[c.k] = null; continue; }
          z[c.k] = (v - b.mean) / Math.max(wSd(b), c.floor);
          const w = this.weight(c); if (w > 0) { acc += w * Math.max(0, dirZ(z[c.k], c.dir) - 1); wsum += w; }
        }
      }
      const index = wsum > 0 ? 100 * (1 - Math.exp(-(acc / wsum) / 1.5)) : null;
      this.snap = { t, db, noise: this.noise, voiced, f0, speaking, vals, z, index, phase: this.phase, gate: this.gate };
      return this.snap;
    }
  }

  /** Blend face and voice indices into one stress-reaction score (either may be null). */
  function combine(face, voice, wFace) {
    const w = wFace == null ? 0.5 : wFace;
    if (face == null && voice == null) return null;
    if (face == null) return voice; if (voice == null) return face;
    return face * w + voice * (1 - w);
  }

  return { IDX, REGIONS, CHANNELS, VCHANNELS, PROFILES, features, estimatePulse, pitchOf, flatnessOf, combine, cueScore, Session, VoiceSession, version: '2.1' };
});
