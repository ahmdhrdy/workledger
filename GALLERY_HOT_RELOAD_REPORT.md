# Gallery hot-reload and capture reclassification — 2026-12-06

## Phase1 architecture assessment (completed before source edits)

The proposed in-memory normalized(N,512)matrix is appropriate and largely existed already. The defects were global camera/tracker reset on every refresh,absence of employee/name in the fingerprint,readers fetching templates and matcher separately,and repeated employee-mask computation on each query. The old system was a custom Kalman/Hungarian IoU tracker with optical-flow hints,not full ByteTrack.

API-driven mutation is preferable to raw folder watching here. The source of truth is encrypted samples in.local/vision/local.db using vault.key,with company/site access derived from authenticated database records. Ordinary folders do not contain the authoritative labels/model IDs/augmentations or transaction/audit intent. No watchdog dependency or arbitrary image-folder import added.

Default gallery_backend islocal:matching uses normalized read-only contiguousfloat32 RAM vectors and ID/group arrays. The optionalpgvector adapter is preserved; it has different database-query behavior and is not the default. Enrollment updates a nearest-neighbor embedding gallery;AdaFace model weights do not train or change.

## Implemented data flow

Photo upload/capture addition -> original + horizontal flip embeddings -> encrypted sample commit -> common runtime.refresh_gallery -> validated new generation under.local/vision/adaface/{company}/{site}/generations/{version} -> atomic CURRENTpointer -> atomic matcher snapshot publication. Deletion removes the active vault row and publishes a matrix without it. Reclassification updates only the crossing-linked sample's owner/pose; other employee photos stay unchanged.

The in-flight inference pass holds one immutable generation. If a newer generation publishes before it finishes,old progress/final results are dropped. Future passes acquire the new template/matcher pair. Routine additions do not reset camera connections,integer IDs,locked employees or overlays. Explicit deletion/correction invalidates only affected employee identities in the same tenant/site,so wrong/deleted biometric labels cannot stay locked indefinitely.

Disk publication uses closed/reloaded validation,fsync and atomic replace,withPOSIX directory fsync. RAM publication is lock-protected. Old generations/backups are retained;deletion removes active samples from recognition,not every historical cache/backup artifact. NumPy caches are derived biometric data and not encrypted;vault encryption andprivate directory/file access remain necessary.

scripts/rebuild-face-gallery.py already uses the same refresh hook and benefits without a script change. It regenerates approved model-tagged records;it does not watch/import an arbitrary image folder. When run as a separate process,the active runtime's existing5-second source refresh picks up external vault changes. UI/API mutations in the running process publish immediately before successful response. Use one local vision/API owner per machine;these locks are in-process,not a distributed multi-worker notification system.

## TimeLogs workflow

Every row with a snapshot hasEnroll/Reclassify,regardless of known/unknown status. Modal shows original and horizontal flip,searchable active employees,Auto/Front/Left~30/Right~30/Masked tags,and an optionalUpdateTimeLog/Attendance checkbox. Known employee is preselected;unenrolled Unknown starts blank. Auto uses default/uncovered pose annotation when native pose metadata is unavailable;manual tags are available and do not retrain a model.

POST/api/v1/local/cameras/{camera_id}/door-crossings/{crossing_id}/enrollment is admin/HR-only. Employee must be active/non-demo and belong to the camera's company/site. Capture is read through the scoped encrypted evidence path. Aligned112BGR captures use the existing AdaFace input formula and get original/flip embeddings directly;blurred crops are rejected. Nonaligned crops use normal enrollment detection/alignment/quality checks.

A captured sample is keyed by its crossing/model ID in the vault,so repeated requests cannot create multiple rows. Reassigning moves that same sample to the selected employee. Image digest,employee,pose and workflow options distinguish a true duplicate from an updated capture. History badges reflect active samples and pending operations;deleting a sample removes the active Enrolled marker.

SelectingUpdateTimeLog writes an auditedEventReview over the source movement. Original SourceEvent employee/fingerprint/timestamp are preserved;for a pending crossing with no source yet,one canonical source is created first. Existing Attendance event_query/day_rows derives the corrected employee'sFirstEntry/LastOut/trips on next request. Browser dispatches the existing door-events notification to refresh Attendance immediately;normal polling/SSE remains. No new fake crossing or fabricated timestamp is created.

Business SQLite,vault SQLite and filesystem are separate durability domains. There is no claim of a single ACID transaction across all three. A UUID-version compare-and-swap pending intent is committed before crossing stores;sample replacement is a vault transaction;gallery export must succeed before completion/optionalreview commit. Partial failures return an explicit error/pending state. Retry from the row safely finishes the same operation;permanent validation failures such as20sample limit return422 with guidance. Pending jobs are not automatically replayed by a new scheduler:operator retry is supported and tested. Model/generation failures fail closed instead of continuing to match deleted vectors.

## Tracking behavior

High-confidence>=.70 observations associate to existing tracks first. Remaining accepted detections(.58live floor to<.70)associate to remaining tracks. This is ByteTrack-style staged association over the existing Kalman/Hungarian tracker,not an imported full ByteTrack implementation. New anatomically valid lower-confidence faces still appear immediately,rather than waiting for3hits. Ambiguous assignments cannot borrow a locked identity.

Runtime detector-confirmation window is now1.5seconds while valid visual flow exists;visual-loss/prediction grace is.5seconds,so unavailable faces do not float for2seconds. These are explicit latest-guideline adjustments from the prior.8/.3policy. EmbeddedPreviewTracker callers retain old defaults unless settings are passed;real runtime/API constructors pass the new configuration. Freshness requirements for attendance geometry remain separate. Locks continue in background recovery;no model,threshold,BGR preprocessing,hotspot logic or doorway sequence rules changed. YOLOX/bodyReIDremain disabled.

## Verification

- Full pytest:282passed,one upstream Starlette/httpx deprecation warning.
- workledger.vision.selftest:passed,512D AdaFace;CPU providers on this Windows machine;YOLOX/bodyReIDdisabled. Smoke blank1616.2ms under validation;not live accuracy/capacity acceptance.
- pnpm --dir apps/web build:passed TypeScript/Vite.
- Ruff and git diff --check:passed.
- Local matcher benchmark:1000embeddings x512,float32,contiguous/read-only,median.377ms over100queries. Pure matcher timing only,not detection/embedding latency.
- Tests cover direct storedBGR/flip data,same-ID no-reset additions,next-generation deletion,reassignment/attendance/immutable source,tenant/site rejection,stale-dialog409,duplicate requests,failed export andretry,pending crossing persistence,immutable snapshots andtwo-stage association.
- Live physical camera,MacCoreMLandmanualbrowseracceptance were not exercised. No production records were reclassified or enrolled during tests;test databases are isolated. No model download or schema migration needed.

## Developer Change Log

|Modified/created file|Function/block|Change|
|---|---|---|
|`src/workledger/vision/pose_matcher.py`|PoseAdaptiveMatcher.__init__,match|L2-normalized contiguous float32 buffers,read-only snapshots,precomputed employee groups and vectorized maximum-per-employee aggregation. Preserve thresholds/margins and per-photo vectors.|
|`src/workledger/vision/gallery_index.py`|update,snapshot,snapshots,sync_directory|Include employee assignment/name in fingerprint;validated immutable generations,fsynced files,atomic CURRENT replacement and locked reference publication;POSIX directory fsync;private cache file permissions.|
|`src/workledger/vision/runtime.py`|gallery_snapshot,refresh_gallery,invalidate_identities,inference publication|Capture templates+matcher as one generation;preserve tracks on additions,drop stale in-flight results,scope deletion/correction invalidation to affected employees. Fail closed with visible gallery error on export failure.|
|`src/workledger/vision/store.py`|upsert_crossing_template,templates|Encrypted idempotent crossing-linked sample replacement/reassignment;BEGIN IMMEDIATE,20-sample capacity enforcement,original/flip metadata;source ID and image digest for retry checks.|
|`src/workledger/vision/inference.py`|capture_enrollment|Extract original+horizontal-flip AdaFace embeddings directly from stored aligned112BGR captures with blur validation;other crops use existing single-face enrollment/alignment. No fabricated detection score for a crop that was not re-detected.|
|`src/workledger/vision/enrollment.py`|sample_metadata|Allow unavailable detection score for a pre-aligned capture;retain encrypted preview/quality metadata.|
|`src/workledger/vision/crossing_enrollment.py (new)`|CaptureEnrollment,register_capture_enrollment/enroll_crossing|Role/company/site/camera checks;known and Unknown capture enrollment,pose tagging,idempotency,UUID optimistic version CAS,durable pending intent and audit;optional EventReview correction preserving immutable source timestamp.|
|`src/workledger/vision/door_routes.py`|register_door_routes,crossing history response|Register workflow;return active enrollment/pending/version metadata for each row.|
|`src/workledger/vision/door_service.py`|persist|Preserve enrollment workflow metadata when background crossing status is retried/updated.|
|`src/workledger/vision/routes.py`|save_face,remove_enrollment_sample,remove_enrollment,model status|Use scoped common hot-reload hook;remove global tracker/cache clearing on sample mutations;report atomic snapshots and visual grace.|
|`src/workledger/vision/tracking.py`|Tracker.__init__,associate|High-confidence(.70+) Hungarian/Kalman/IoU association first,remaining valid lower-confidence detections second. Preserve ambiguity checks,locks and immediate new-track display.|
|`src/workledger/config.py`|Settings|Add tracking_high_confidence.70,active visual grace.5s and detector confirmation window1.5s. Detection threshold.58 and recognition settings unchanged.|
|`src/workledger/vision/preview.py`|__init__,_advance,render,active_people|Configurable visual-loss grace for prediction/render/count;existing freshness checks for attendance retained.|
|`.env.example`|preview/tracker settings|Document1.5s confirmation budget,.5s visual-loss grace,.70 high-confidence association threshold.|
|`apps/web/src/CaptureEnrollment.tsx (new)`|CaptureEnrollment|Native accessible dialog with original/flip previews,searchable active employee selector,pose tag,optional movement correction,busy/error states,conflict/version handling.|
|`apps/web/src/DoorwayTimeLogs.tsx`|row actions,refresh effects|Action on every row with a face crop,Enrolled/pending markers,immediate reload/Attendance notification after success.|
|`apps/web/src/vision.css`|capture-enrollment dialog/previews/check/badge|Responsive modal and clean face review/action styling.|
|`tests/test_capture_gallery.py (new)`|10regression cases|Known/Unknown capture workflow,duplicate prevention,same-sample reassignment,immutable source+Attendance rollup,site isolation,enrollment-only option,deletion,failed export/retry,pending source review,disk pointer safety,BGR/flip and staged tracking.|
|`tests/test_preview_stability.py`|default configuration assertion|Expect new1.5s runtime detector confirmation window;explicit.8s embedded regression remains supported.|

GALLERY_HOT_RELOAD_REPORT.md is also a new file containing this assessment/change record.

## Check after deployment

Restart API once to load the new routes/code,and refresh frontend. Thereafter add/delete/reclassify operations hot-reload without restarting. OpenCameras→TimeLogs,choose a row with a face,clickEnroll/Reclassify,review previews/select employee/pose and decide whether to correct movement identity.Save and verifyEnrolledmarker,FaceEnrollmentreview samples(including flip),ModelStatusgallery version/count,andAttendanceon the event's correct business date/site. Repeat the same request to confirm no duplicate;reassign a known capture to verifyoldsample leaves the wrong gallery while immutable movement audit remains. Forpending errors fix the reported issue and retry the same row. Verify live ID preservation during ordinary uploads and short occlusions;no claim of perfect recognition or zero hardware latency.
