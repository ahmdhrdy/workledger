# Fan false-positive suppression â€” 2026-12-05

## Evidence and root causes

Screenshot shows a wall-fan face proposal with detection score0.520. Active Settings.live_detection_threshold was0.45, so that proposal was allowed. Existing live anatomy allowed width/height0.4â€“1.8 and landmark clustering down to8% eye width through the generic quality validator. The old stationary filter required IoU>.95 and grayscale change<=.75; a moving/oscillating object can evade it. A single screenshot does not prove that earlier track IDs came from that same fan or quantify its motion.

## Applied thresholds

- Default live detector confidence:0.70, in config and .env.example. FaceEngine passes the setting into RetinaFace before tracks/publication; guard also enforces it. An explicit existing environment override still wins; set WORKLEDGER_LIVE_DETECTION_THRESHOLD=0.70 if overriding.
- Live-only box aspect ratio:0.60â€“1.35 inclusive.
- Inter-eye distance>=.22*box width; mouth-corner distance>=.18*box width; upper bound mouth width2.5*eye distance retained.
- Both eyes above nose; both mouth corners below nose, checked by projection onto eye-aligned vertical axis to preserve tilted-camera/side-view behavior. This intentionally uses roll-aware ordering rather than brittle raw image y comparisons. No nose-between-eyes requirement added.
- Finite coordinates and25% boundary tolerance retained; extreme nose displacement>2.5eye distances rejected. No new pixel-size minimum or multi-hit display waiting.
- Optimized scalar math gate average0.0653ms per call over3000calls in local microbenchmark. Not a guaranteed worst-case latency bound.

## Oscillating hotspot policy

Per-camera guard records distinct positive model track IDs over30s, capped256. Three never-matched, non-travelling track IDs within radius.12*frame width create a15s temporary mute region; capped64regions. A track that travels>=.12*frame width from its origin does not contribute. Repeated polls/observations of one ID cannot count as three spawns. Cache is independent of strict IoU, so modest oscillator shifts no longer defeat it.

Locked/recognized identities clear nearby hotspots. Confidence>=.90 bypasses hotspot suppression to protect strong first-frame face evidence. Existing stationary patch suppression remains for weak, exactly stationary proposals. These heuristics cannot guarantee zero false positives or preserve every stationary unknown visitor; temporary mute + match/high-score override deliberately limits permanent masking risk. No hardcoded scene coordinates or manual masks added.

Hotspot regions and suppressed proposals reach detected-progress and final metadata. Preview also tests carried unknown rectangles against those regions: optical flow cannot keep a muted ghost drawn. Its face count falls with the removed rectangle. Locked labels are exempt from hotspot rendering suppression.

## Developer Change Log

| Modified path | Function/block | What and why |
|---|---|---|
| src/workledger/config.py | Settings.live_detection_threshold line39 |0.45â†’0.70 default |
| .env.example | WORKLEDGER_LIVE_DETECTION_THRESHOLD line38 |Match effective default; copied config must not restore0.45 |
| src/workledger/vision/face_align.py | live_geometry line87 |Fast live-only spacing, aspect and ordered-landmark checks; generic alignment/enrollment validator untouched |
| src/workledger/vision/face_proposals.py | __init__,accept,in_hotspot,observe_tracks,regions |Confidence defense, per-camera distinct-spawn/motion history and bounded expiring hotspot cache |
| src/workledger/vision/inference.py | Inference.analyze |Configured guard, observe IDs before progress, propagate block regions, mark successful matches after embedding |
| src/workledger/vision/presentation.py | detection_overlay |Publish active learned background regions with progress metadata |
| src/workledger/vision/runtime.py | final overlay assembly |Publish same hotspot regions with completed inference metadata |
| src/workledger/vision/preview.py | _filter_ghost_boxes |Hide carried Unknown rectangles in active hotspots; locked identities unchanged |
| tests/test_fan_suppression.py (new) |11 regression cases |Screenshot0.52 rejection, geometry failures, immediate valid detection, distinct oscillator IDs, single-ID exclusion, travelled tracks, expiry, match override and carried-box suppression |
| tests/test_face_only.py | existing stationary-cache scenario |Use0.75 proposal to exercise stationary logic above new0.70 confidence floor |
| FAN_SUPPRESSION_REPORT.md (new) |This document |Root cause, exact thresholds, policy limits, change map and verification |

YOLOX/body ReID remain disabled. No changes to identity-lock manager, matching thresholds, AdaFace BGR normalization/alignment, attendance rules, database schema or frontend source. No models downloaded or camera configuration changed. Existing unrelated uncommitted edits preserved.

## Verification

- Model selftest:passed;512-D AdaFace;YOLOX/body ReID executing=[] with policydisabled. Load4.41s/blank1441.2ms under concurrent tests; smoke measurement is not live latency acceptance.
- Focused anatomy/side-view/provider tests:18passed before added carried-overlay case.
- Final full pytest:254passed,one upstream Starlette/httpx deprecation warning.
- Ruff:all checks passed.

Restart the API to apply the new threshold and clear old preview/tracker caches, then refresh browser. Empty-room fan should no longer create the52%proposal or inflate face count. Check side views/distant employees on native stream; real detection scores are not guaranteed>=.75, and raising the threshold trades recall for precision. The screenshot was reviewed; no physical live camera acceptance run was performed here.
