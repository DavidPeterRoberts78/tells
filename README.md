# Tells: face and voice stress-reaction analyser

Live AR face mesh (478 tracked points with dots and lines) plus voice analysis, scored against a person's own calm baseline. It shows two live bars: **face stress** and **voice stress**, and a combined score.

> **This is not a lie detector.** No facial or vocal measure has been shown to reliably separate lying from truth-telling. Polygraphs and commercial voice-stress analysers fail for the same reason. A high score means "this person's face or voice changed from their baseline", which nerves, speech, lighting or movement can cause. Use it only with the person's consent, and never as evidence.

## Files

| File | What it is |
|---|---|
| `index.html` | The app: camera/mic/video input, AR overlay, bars, timeline, question log |
| `engine.js` | Platform-agnostic analysis engine (no DOM). Face features, rPPG pulse, voice pitch/jitter/shimmer/tension, baselines, scoring |
| `vendor/` | Google MediaPipe Face Mesh 0.4.1633559619 (Apache-2.0), unmodified from the official npm package `@mediapipe/face_mesh` |

## Running it

Camera and microphone need **HTTPS** (or `localhost`). Opening `index.html` straight from disk will not work.

* **Quick local test on a Mac:** `cd tells && python3 -m http.server 8000`, then open `http://localhost:8000` in Safari or Chrome.
* **iPhone / Android:** host the folder on any HTTPS static host, e.g. GitHub Pages (push the folder to a repo, Settings → Pages → deploy from branch). Open the URL in Safari (iOS) or Chrome (Android). On iOS, Share → Add to Home Screen gives it a full-screen app icon.
* **Video files** work in any of these: tap *Video file*. The video's soundtrack drives the voice bar.

## Using it

1. Start the camera (allow camera + microphone) or load a video.
2. **Record baseline** (30 s default). Ask three or four easy, true questions and tap **Mark** the moment you finish asking each one. This calibrates the person's normal reply delay, pausing, pitch and blink rate.
3. Ask test questions. Tap **Mark** (or press Space) the moment you stop speaking. The next 8 s (the answer) are scored, then 8 s more for the blink rebound. Tag questions as Control, Relevant, Neutral or High-load (reverse order / unexpected).
4. The log shows a **cue score** per answer and compares relevant vs control averages. **Copy report** exports everything as JSON.

## Voice isolation (v2.1)

Each audio frame passes five stages before it counts as the respondent's voice:

1. **Speech-band filter** 80–3400 Hz (removes rumble, mains hum and hiss).
2. **Noise floor** = 20th percentile of recent non-speech frames; a frame must be `snrDb` (default 10 dB, adjustable) above it.
3. **Voice test**: pitched (autocorrelation clarity ≥ 0.6, 70–400 Hz) and harmonic (spectral flatness ≤ 0.35; fans, traffic and hiss are flat).
4. **Speaker lock** (default on): after the baseline, voiced sound outside 0.7–1.6× the respondent's baseline pitch, or more than 11 dB quieter than their baseline loudness, is ignored (other people, TV, a distant interviewer).
5. **Continuity**: a frame only counts if the previous one passed too (drops clicks).

The Tuning panel shows the gate live (SNR, flatness, clarity, % rejected). Limits: two voices of similar pitch at the same distance cannot be separated, and very loud noise can mask speech. Browser noise suppression is on by default and can be switched off.

## Brows, forehead and gaze (v2.2)

| Metric | How it is measured | Direction scored | Research weight | Face & eyes weight | Basis |
|---|---|---|---|---|---|
| Eyebrow raise | Brow-to-upper-lid distance (landmarks 105/334/66/296 vs 159/386), in inter-eye units | Up | 0.3 | 0.7 | ten Brinke & Porter 2012: more upper-face "surprise" in deceptive high-stakes pleas |
| Forehead lines | Sobel energy of horizontal edges in a 96×32 greyscale forehead patch, brightness-normalised | Up | 0.2 | 0.6 | Same frontalis action; a texture check that confirms a real raise |
| Brow furrow | Inner-brow spacing | Either | 0.15 | 0.4 | Corrugator action was commoner in *genuine* distress (ten Brinke et al.) |
| Stillness | Head movement speed | Down | 0.3 | 0.4 | Sporer & Schwandt 2007: nodding and movement decrease; DePaulo & Morris: motivated liars unusually still |
| Glances away | Eyes > 0.14 eye-widths sideways, or up, or head yaw > 0.18, from the baseline line of sight for ≥ 150 ms; counted per minute | Either | 0.1 | 0.6 | No link in meta-analyses (DePaulo 2003; Sporer & Schwandt 2007); liars often make *more* deliberate eye contact (Mann et al. 2012, 2013) |
| Looking down | % of last 4 s with head pitched down (> 0.06 vs baseline) or eyes lowered | Up | 0.05 | 0.5 | Belief only; downward gaze relates to shame/guilt, not lying |

## Weighting profiles (v2.1)

* **Face & eyes emphasis** (default): blink pattern 1.0, lip press 0.7, chin raise 0.6, eye movements (saccade rate) 0.7, gaze off-centre 0.6, other face 0.4; face is 65% of the combined score.
* **Research defaults**: weights strictly by evidence (gaze off-centre 0, eye movements 0.15, 50/50 face–voice).
* **Custom**: any slider change in Tuning. Saved in the browser.

Boosting weakly supported cues makes scores more reactive, not more accurate.

## Evidence and how Tells v2 applies it

The research consensus is that cues to deception are weak, inconsistent and probably inflated by publication bias (DePaulo et al. 2003; Hartwig & Bond 2011; Luke 2019). People judging lies average about 54% accuracy (Bond & DePaulo 2006). Tells v2 therefore:

| Cue | Evidence | Tells v2 |
|---|---|---|
| Reply delay | Longer before lies (Sporer & Schwandt 2006 meta-analysis; Spence et al. 2012) | Weight 0.9, calibrated from baseline answers |
| Silent pauses | More and longer when lying (e.g. social-deduction study, PMC8836341); listeners rely on pauses most | Weight 0.8 |
| Pitch rise | Small positive effect (Sporer & Schwandt 2006); not always replicated | Weight 0.7, upward only |
| Loudness | Rise in one recent acoustic study (JSLHR 2024, Mandarin) | Weight 0.3 |
| Jitter, shimmer, tension | Inconsistent direction, gender-specific (JSLHR 2024) | Weight 0.2, either direction |
| Voice micro-tremor (VSA/CVSA/LVA) | No evidence; NIJ field test ≈ chance (only 15% of drug-use lies detected) | Not implemented |
| Blink suppression → rebound | Leal & Vrij 2008; 81% classification in one later study (PMC3932793) | Weight 0.6, answer window vs following 8 s |
| Lip press, chin raise | Small effects (DePaulo et al. 2003) | Weights 0.4 / 0.3, predicted direction only |
| Micro-expressions | Did not separate liars from truth-tellers (Burgoon 2018) | Logged as flickers, not scored |
| Gaze aversion | >80% of experts say not diagnostic (Luke et al. 2023 survey; Sporer & Schwandt 2007) | Shown, weight 0 |
| Pulse, head movement | Arousal, not deception | Low weight |

**Cue score** per answer: each cue's deviation from baseline in the direction research predicts (in SDs, capped at 4), weighted as above: `100·(1−exp(−Σw·max(0,dz−0.5)/Σw/1.2))`. Under 20 low, 20–45 moderate, over 45 high. The live face and voice bars use the same weights and directions.

**Ceiling:** a 2024 review of 28 automated facial lie-detection studies (Delmas et al., *J. Nonverbal Behavior*) found about 62–73% average accuracy on small lab samples, and audio-visual models degrade on new settings (Guo et al. cross-domain benchmark, 2024–25). Tells shows a score, never a probability.

**Interview technique** adds more than sensors: the cognitive-load approach (reverse-order recall, unexpected questions; Vrij et al. 2008) widens differences between liars and truth-tellers. Use the High-load question type for these.

## Porting to native iOS / Android / macOS

`engine.js` is pure JS with no browser dependencies:

```js
const Tells = require('./engine.js');           // or a <script> tag, or import in React Native
const face = new Tells.Session({ baselineSec: 30, windowSec: 8 });
const voice = new Tells.VoiceSession({ baselineSec: 30 });
face.attachVoice(voice);
face.mark(tSeconds, 'Did you…?', 'relevant');            // when the question ends
face.pushFrame(tSeconds, landmarks478, width / height); // {x,y,z} normalised 0..1
face.pushColor(tSeconds, r, g, b);                       // mean forehead RGB for pulse
voice.pushAudio(tSeconds, float32Pcm, sampleRate);       // ~20–60 ms mono frames
```

* **React Native / Capacitor / Expo:** use the engine as-is; feed it landmarks from a MediaPipe plugin and PCM from a mic module.
* **Android (Kotlin):** MediaPipe Tasks *Face Landmarker* outputs the same 478-point topology, so the indices in `IDX` match directly. Get audio from `AudioRecord`. Port `features`, `pitchOf`, `estimatePulse` and the two Session classes (roughly 400 lines; plain arithmetic).
* **iOS / macOS (Swift):** use MediaPipe Tasks for iOS (same topology) rather than ARKit's `ARFaceAnchor`, whose 1,220-vertex mesh uses different indices. ARKit's 52 blendshapes (`eyeBlinkLeft`, `browInnerUp`, `mouthPressLeft`, …) can replace several geometric features if you prefer. Get audio from `AVAudioEngine` input tap.

## Licence notes

MediaPipe files in `vendor/` are © Google, Apache License 2.0. The rest is yours to use.
