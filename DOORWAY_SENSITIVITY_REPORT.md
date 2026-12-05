# Doorway sensitivity calibration — 2026-12-05

## Read-only diagnosis and measured scores

Reviewed git diff HEAD~1 with quoted revision. It spans many earlier uncommitted changes, so no blanket checkout/revert was performed. Task-only before/after source diff is below. The live detector had0.70 threshold,22%eye span and18%mouth span plus0.60–1.35aspect gating before preview publication. These are detector/geometry gates, not AdaFace similarity thresholds.

Replayed earlier test.mp4 with raw RetinaFace proposals at diagnostic threshold0.30 (offline only; not a production setting). This is a filmed browser screen, not native RTSP. Measured boxes are16–28px in the recording and cannot establish native35–80px doorway performance.

| Recording time | Proposal | Detector score | Eye span/width | Mouth span/width | Old result | New result |
|---|---|---|---|---|---|---|
|4.5s|real face|0.9699|0.340|0.246|pass|pass|
|4.5s|fan region|0.5774|0.446|0.342|score reject|score reject|
|6.0s|real angled face|0.7932|0.212|0.125|eye/mouth reject|pass|
|8.0s|real face|0.8905|0.299|0.210|pass|pass|

The6s face proves the previous spacing rules could reject real faces despite a high detector score. The .5774fan proposal also shows morphology alone is not a reliable object classifier. No claims about all real faces scoring>=.60 are made; actual native footage is needed for operational recall measurement.

## Exact applied rules

- Live confidence default0.70→0.58 in Settings(line39), FaceProposalGuard(line18), .env.example(line38). Explicit env overrides still win; restart API after changing.
- Live bbox width/height0.60–1.35→0.55–1.50 inclusive in face_align.live_geometry(line103).
- Eye span22%→10% of bbox width(line108). No absolute pixel-size cutoff added.
- Remove18%mouth-width minimum, relative mouth-width upper bound and lateral nose-offset cutoff from live-only gate. Finite coordinates, positive bounds and25%landmark boundary tolerance retained.
- Eye/nose/mouth vertical ordering remains eye-aligned/roll-aware. No nose-inside-eye-span restriction.
- Face-only path no longer uses unchanged-pixel, single-track stationary muting. One legitimate stationary Unknown is not a hotspot. Existing3distinctUnknownID,30swindow,12%widthradius/limited-motion hotspot logic remains intact with15smute TTL, locked/matched and high-confidence overrides.
- No YOLOX execution, no new min_hits waiting, no recognition/alignment/embedding threshold change, no identity-lock or attendance rule change, no model download.

## First-pass flow verification

New regression uses a0.60detection, asserts detected progress immediately has a positive integer ID, then embedding/matched progress occurs on the same source, and tracker.update locks that same employee/ID. Existing tests assert no subsequent AdaFace inference for locked tracks.12parameterized tests cover widths35/45/65/80px at scores.58/.60/.69 with foreshortened eye span12% and mouth span6%. Invalid vertical anatomy and0.52fan score remain rejected.

## Developer Change Log

|Modified file|Function/block|Change|
|---|---|---|
|src/workledger/config.py:39|Settings.live_detection_threshold|Default0.58|
|src/workledger/vision/face_align.py:87|live_geometry|Relax aspect/spacing; preserve basic anatomy|
|src/workledger/vision/face_proposals.py:18,50|__init__,accept|Default0.58; hotspot-only default face-mode suppression, no single-track static-patch muting|
|.env.example:38|WORKLEDGER_LIVE_DETECTION_THRESHOLD|0.58|
|tests/test_fan_suppression.py|threshold/anatomy cases|Expect calibrated floor; keep collapsed-eye/inverted-order/aspect rejection; remove obsolete mouth-width test|
|tests/test_face_only.py|stationary unknown case|Assert one stationary low-confidence valid face is not treated as a hotspot|
|tests/test_doorway_sensitivity.py(new)|14cases|35–80px side geometry, low-confidence floor, first-source positive-ID overlay then matching/lock|
|DOORWAY_SENSITIVITY_REPORT.md(new)|this report|Evidence, exact diff and verification|

## Verification output

- pytest:267passed,one upstream Starlette/httpx deprecation warning.
- workledger.vision.selftest:passed;512D AdaFace,YOLOX/body ReIDdisabled. Load4.63s/blank2044ms during concurrent verification; not a native-stream latency or accuracy benchmark.
- Ruff and git diff --check:passed.
- Frontend source untouched; no new UI build required for this calibration.

Restart API once, refresh browser and check native doorway crossings including side views. .52fan remains below floor; higher-scoring new background patterns can appear before hotspot evidence accumulates. First-frame means first valid completed neural detection, not zero CPU inference duration. Enrollment blur/alignment/identity thresholds remain unchanged and may still reject poor-quality embeddings even when a face box is displayed.

## Task-only before/after source diff

```diff
--- before/src/workledger/config.py
+++ after/src/workledger/config.py
@@ -36,7 +36,7 @@
     attendance_face_margin: float = 0.08
     gallery_backend: Literal["local", "pgvector"] = "local"
     detector_size: int = Field(default=640, ge=320, le=1280, multiple_of=32)
-    live_detection_threshold: float = Field(default=0.70, ge=0.3, le=1)
+    live_detection_threshold: float = Field(default=0.58, ge=0.3, le=1)
     enrollment_detection_threshold: float = Field(default=0.70, ge=0.5, le=1)
     enrollment_face_min_pixels: int = Field(default=65, ge=32, le=512)
     face_edge_margin: int = Field(default=0, ge=0, le=20)
--- before/src/workledger/vision/face_align.py
+++ after/src/workledger/vision/face_align.py
@@ -100,15 +100,12 @@
             return False
         x1, y1, x2, y2 = bounds
         width, height = x2 - x1, y2 - y1
-        if min(width, height) <= 0 or not 0.60 <= width / height <= 1.35:
+        if min(width, height) <= 0 or not 0.55 <= width / height <= 1.50:
             return False
         (lx, ly), (rx, ry), (nx, ny), (ml_x, ml_y), (mr_x, mr_y) = points
         dx, dy = rx - lx, ry - ly
         eye_distance = hypot(dx, dy)
-        mouth_distance = hypot(mr_x - ml_x, mr_y - ml_y)
-        if eye_distance < 0.22 * width or mouth_distance < 0.18 * width:
-            return False
-        if mouth_distance > 2.5 * eye_distance:
+        if eye_distance < 0.10 * width:
             return False
         for x, y in points:
             if (
@@ -126,8 +123,6 @@
             return False
         if not min(vertical(ml_x, ml_y), vertical(mr_x, mr_y)) > nose:
             return False
-        return (
-            abs(((nx - (lx + rx) / 2) * dx + (ny - (ly + ry) / 2) * dy) / (eye_distance**2)) <= 2.5
-        )
+        return True
     except (ValueError, TypeError, IndexError, ZeroDivisionError):
         return False
--- before/src/workledger/vision/face_proposals.py
+++ after/src/workledger/vision/face_proposals.py
@@ -15,7 +15,7 @@
 
 
 class FaceProposalGuard:
-    def __init__(self, min_confidence=0.70):
+    def __init__(self, min_confidence=0.58):
         self.min_confidence = min_confidence
         self.background = []
         self.spawn_history = {}
@@ -48,7 +48,9 @@
         if face_only and not locked and confidence < 0.90 and self.in_hotspot(box, shape, at):
             return False, "background_hotspot"
         if face_only:
-            return self.stationary(box, confidence, frame, at, locked)
+            # Only distinct-track hotspots mute the default face-only path.
+            # One motionless genuine unknown is not evidence of a background object.
+            return True, "anatomy_valid"
         h, w = shape[:2]
         x1, y1, x2, y2 = np.asarray(box, float)
         close = (
--- before/.env.example
+++ after/.env.example
@@ -35,7 +35,7 @@
 WORKLEDGER_IDENTITY_VOTE_SECONDS=8.0
 WORKLEDGER_IDENTITY_SWITCH_SCORE=0.65
 WORKLEDGER_IDENTITY_SWITCH_MARGIN=0.15
-WORKLEDGER_LIVE_DETECTION_THRESHOLD=0.70
+WORKLEDGER_LIVE_DETECTION_THRESHOLD=0.58
 WORKLEDGER_FACE_BLUR_MIN=35
 WORKLEDGER_FACE_THRESHOLD=0.45
 WORKLEDGER_FACE_MARGIN=0.08
```
