# WorkLedger: independent raw video — developer walkthrough

This is a walkthrough of the code already applied, not instructions to paste a
second implementation. Read the files in the order below. Ownership and safety
comments are placed beside the new code; this guide explains the reasons and
trade-offs in more detail.

## 1. The dependency being removed

Previously the normal frame endpoint preferred the JPEG bundled with the last
geometry result. Even with current capture, a slow `PreviewTracker.render()` or
history catch-up could hold back the next displayed JPEG. Queue consumption also
occurred through `VisionRuntime.latest_frame()` under `runtime.lock`.

Now:

```mermaid
flowchart LR
  RTSP[Existing RTSP reader] --> Q[Existing one-slot decoder queue]
  Q --> D[One RawFrameDistributor per camera]
  D --> R[One latest immutable raw frame]
  R --> HTTP[Authorized frame endpoint]
  R --> G[Existing geometry worker]
  R --> N[Existing recognition worker]
  G --> O[Independent immutable display metadata]
  O --> HTTP
  HTTP --> B[Sequential browser fetch and decode]
```

No second `VideoCapture`, RTSP connection, model, inference pipeline, transport,
gallery or attendance engine was added. Shared CPU/hardware capacity and HTTP
authentication still matter: scheduling independence is not a hard latency bound.

## 2. Start with `vision/raw_frames.py`

### `RawFrame`

- A frozen dataclass represents one published JPEG and its native-resolution JPEG.
- `captured_at` is the original host retrieval wall-clock timestamp.
- `captured_tick` is the capture process's monotonic timestamp. On the same host,
  this clock supports duration measurements without wall-clock adjustment artifacts.
- `generation` distinguishes connection epochs. `sequence` advances on published
  decoder frames. Neither is an employee or tracking ID.
- `revision` identifies video independently of detection/geometry progress.
- `age_ms()` uses monotonic time and never changes the original capture timestamp.
- `as_frame()` copies a small dictionary of references, not JPEG image bytes. It
  preserves the original `jpeg`, `native_jpeg`, and `at` interface for recognition.

The distributor's slot holds one latest raw frame, not a FIFO of historical video.
Other existing consumers can retain their own bounded/in-flight references.

### `GeometryFrame`

This frozen dataclass contains display metadata, not images or attendance decisions:

- `frame_at`: frame to which the tracker advanced positions.
- `observation_at`: original neural observation used by that tracker result.
- `revision`: display-metadata revision, independent of video revision.
- Pre-encoded labels, full geometry, and static geometry without moving anchors.

The headers are encoded before taking the slot lock. This prevents expensive
serialization from holding the lock used by raw publication.

### `RawFrameDistributor`

Read these methods in sequence:

1. `__init__`: creates a short publication lock, a stop event, one frame slot, one
   geometry slot and a bounded timing/counter deque. It does not open a camera.
2. `start`: starts only a queue-consumer thread in the parent process.
3. `_run`: the ONLY production caller of `Decoder.poll()`. It does no decoding,
   resize, optical flow, inference, matching, door intersection or database write.
4. `ingest`: validates message shape/clocks, preserves encoded bytes, advances the
   raw sequence and replaces the latest reference. Reconnect status invalidates
   old video/geometry and changes generation. It does not reset backend identities.
5. `snapshot`/`read`/`view`: return immutable references or a small coherent status
   copy. They do not wait for a frame, consume the queue, or run processing.
6. `publish_geometry`: serializes an existing worker result and atomically installs
   its metadata. Generation checks reject results belonging to an old connection.
7. `geometry_ticket`/`invalidate_geometry`: protect explicit administrator identity
   corrections. A result rendered before a correction cannot resurrect invalidated
   display labels afterward. The identity correction itself remains the old logic.
8. `status`: calculates rolling counter/publication rates. Insufficient samples are
   unavailable (`None`), never replaced with configured target FPS.
9. `close`: invalidates snapshots before stopping/joining the consumer, so a late
   decoder message cannot publish after stop. It does not close the camera itself.

`raw_replacements` counts intentional latest-slot replacements; it does not count
network loss or frames that every viewer missed. Capture/retrieve rates use child
counter differences over a bounded receive-time window. Raw FPS counts frames
actually received by the distributor, which can differ from retrieve FPS.

If an underlying queue poll unexpectedly never returns, Python cannot forcibly kill
its thread. Close uses a bounded join and reports `shutdown_timeout` rather than
blocking forever. Normal shutdown/reconnect is tested; this exceptional state must
be investigated rather than silently reported as healthy.

### `preview_delivery`

This pure function selects response content; it never calls a processing worker:

1. Missing or over-eight-second-old raw data yields no delivery (HTTP maps to 503).
2. The JPEG always comes from the raw slot, never from geometry.
3. Geometry is eligible only for the same connection, no future position frame,
   and an age within the existing `preview_visual_grace` setting.
4. Stale geometry removes labels/moving anchors. Static zone geometry can remain.
5. Original neural timestamps remain original. A new JPEG is not a new recognition.
6. The combined preview revision can change for geometry-only updates, but the
   separate frame revision stays unchanged so browser FPS cannot be inflated.

## 3. `vision/capture.py`: a timestamp, not a new decoder

The online queue message now includes `capture_monotonic`, copied from the existing
reader's successful retrieval tick. The existing wall-clock `at` remains unchanged.

`Decoder.poll()` documents its sole-consumer contract. Its capture queue, draining,
JPEG quality/resizing, native JPEG and RTSP reconnect implementation are unchanged.
Do not call this method from HTTP, inference or geometry again.

## 4. `vision/runtime.py`: ownership and lifecycle

- `raw_lock` protects short distributor-registry operations only. It is never held
  during process joins, geometry, models, encoding or file/database I/O.
- `camera_lifecycle_lock` serializes control actions, not video. It prevents two
  concurrent reconnect requests from leaving duplicate decoders.
- `raw_source`/`raw_status` retrieve that independent publisher and its counters.
- `connect` wraps the old connection implementation (`_connect`). It creates the
  original Decoder plus one distributor and starts that distributor. It rejects
  new connections once runtime shutdown begins.
- `disconnect` removes the publisher from the registry, stops its queue consumer,
  then runs original decoder/cache cleanup. Consumers cannot acquire a stopped
  publisher from the registry. Other cameras' raw HTTP delivery is independent.
- `shutdown` serializes the stopping transition against connect, preserves existing
  worker/storage shutdown, and disconnects camera sources. Joins tolerate workers
  not started in embedded/tests.
- `latest_frame` is now an adapter: it reads a distributor snapshot and updates the
  legacy frame/status dictionaries for existing recognition/tracking consumers.
  It never polls the multiprocessing queue. Native JPEG and capture timestamps are
  preserved; no crop/alignment/color/embedding decision is changed.
- `state` includes current capture health rather than relying only on when a slow
  model/geometry worker last consumed a frame.
- `preview_loop` keeps its existing render and `doors.observe` calls. After them it
  freezes display metadata separately. Attendance proof comes from the existing
  service, not from the raw publisher or browser.
- `invalidate_identities` keeps the original administrator correction behavior and
  additionally clears the independent display snapshot. Its in-flight ticket check
  prevents old geometry from reappearing after that clear.

The old `preview_frames` cache remains for internal compatibility; the HTTP route
does not use its JPEG anymore. Keeping this bounded cache is not a second reader.

## 5. `vision/routes.py`: raw JPEG selection

The frame route still runs `camera_for` and `site_for` with existing dependencies.
Local-only access, authentication and company/site checks are retained.

After authorization it obtains a distributor, reads an immutable view, and calls
`preview_delivery`. It does not take runtime/preview/model locks, call `render`,
wait for recognition, generate door observations or read camera credentials.

Unchanged revision returns HTTP 204; unavailable capture returns 503. Geometry
updates cannot stop new video revisions. Existing no-store behavior remains.

New/clarified headers:

| Header | Meaning |
|---|---|
| `X-Captured-At` | Original host retrieval timestamp |
| `X-Frame-Revision` | Video generation + sequence |
| `X-Preview-Revision` | Video + applicable geometry state/revision |
| `X-Frame-Age-Ms` | Monotonic raw-frame age at response construction |
| `X-Geometry-Captured-At` | Source frame of display coordinates |
| `X-Geometry-Age-Ms` | Age of those coordinates, not neural execution time |
| `X-Geometry-Remaining-Ms` | Remaining display-position lifetime |
| `X-Analysis-Captured-At` | Original recognition observation timestamp |
| `X-Analysis-Age-Ms` | How far neural observation lags the video frame |
| `X-Overlay-State` | Geometry availability/freshness, NOT a new match |

No valid geometry means people count is unavailable, not a fabricated zero.

## 6. `LocalVision.tsx` and `previewFreshness.ts`

Existing serialized fetch/body/decode deadlines and object-URL cleanup remain.

New blocks are commented at their insertion points:

- Header parsing treats blank/missing/negative unavailable ages correctly.
- Body/decode time consumes the server's remaining geometry lifetime. Pre-response
  connection queueing is NOT subtracted twice from the server's fresh sample.
- A display-only expiry timer clears boxes/anchors if geometry stops, including
  while a fetch is stalled. It does not reset track IDs or backend identity locks.
- `PreviewRate` counts distinct video revisions in bounded rolling history.
  Overlay-only responses do not inflate FPS or refresh last-new-video time.
- Footer/console distinguish video age, geometry age and neural observation lag.
- Cleanup clears the extra overlay timer; no new browser polling/subscription or
  camera session is introduced.

The rate is decoded/state-applied updates, NOT proven compositor/screen presentation
FPS. Tracking coordinates are timestamped snapshots, not automatically projected
to every newer raw frame in the browser. They can lag within the configured grace.

IMPORTANT DISPLAY TRADE-OFF: during slow geometry, video continues but boxes/counts
can temporarily disappear/be unavailable. This avoids pinning old boxes to new
people/background. Locked identities remain in backend memory exactly as before.

## 7. Logging and diagnostics API

`stream_logging.py` only adds allowlisted numeric FPS/replacement fields and removes
unused imports. It reuses the existing nonblocking logging path.

The existing authenticated diagnostic endpoint exposes `raw_distribution` counters.
It does not start another camera, publish face payloads into general logs, or alter
recognition diagnostics. New INFO events are sampled `raw_frames/publication_summary`.

## 8. What deliberately did NOT change

- Model files, provider selection, RetinaFace/AdaFace preprocessing/alignment.
- Matching thresholds, voting, permanent identity locks and track association.
- `PreviewTracker` optical flow/history replay parameters and algorithms.
- Door anchors, crossings, confirmation, persistence, rollup or payroll rules.
- Enrollment/vault/key/gallery data or database schemas/migrations.
- Existing request-congestion fixes, FPS configuration defaults or browser transport.

More current frame sampling can naturally produce different live observations.
Preserving algorithms does not mean a differently scheduled live stream must select
the exact same sequence of input frames as before.

## 9. Verification and activation

From project root:

```powershell
node --test apps/web/tests/previewFreshness.test.cjs apps/web/tests/readScheduler.test.cjs
.\.venv-ai\Scripts\python.exe -B tests/run_raw_checks.py
pnpm.cmd --dir apps/web build
```

The Python runner bootstraps module import with an in-memory database. Its camera
tests use fake queue producers, not live cameras, production enrollment or a video
replay workflow. New tests cover blocked workers, bounded storage, exact JPEG bytes,
generation/expiry semantics, admin invalidation, authorization, reconnect races,
single-reader consumption, and shutdown.

Existing archived regression tests are exercised in a separate workspace because
the old project tests/scripts are absent. Three old HTTP fixture setups now seed
the distributor rather than the obsolete paired-JPEG cache; their original result
assertions are retained. Those fixture updates are NOT production compatibility
fallbacks, not weakened recognition tests, and not restored over project files.

Restart the existing backend normally (Ctrl+C), then run one instance:

```powershell
$env:WORKLEDGER_STREAM_DIAGNOSTICS = 'true'
$env:WORKLEDGER_STREAM_LOG_LEVEL = 'INFO'
.\.venv-ai\Scripts\python.exe -m uvicorn workledger.main:app --host 127.0.0.1 --port 8000
```

Use `pnpm.cmd --dir apps/web dev` in a second terminal if the frontend is stopped.
Close obsolete browser tabs, reopen WorkLedger and hard reload (Ctrl+Shift+R).
Do not run an older complete-file installer over these current files.

Live check: open/expand/close/reopen; observe movement for 3-5 minutes; compare raw
publication FPS, frame age, geometry age and decoded FPS. Confirm JPEG sequence
advances even when geometry/inference is slow. Confirm Attendance and identity review
still behave normally. No production camera restart/disconnection is required to
collect these observations.

## 10. Capacity limits and honest results

This code does not guarantee 15-20 displayed FPS. Existing defaults target 15 and
the earlier observed retrieve/encode rate was about 11.8 FPS. If capture produces
11.8 JPEGs/sec, separating workers cannot create 20 unique JPEGs/sec. The existing
sequential browser path also needs a sufficiently short fetch/body/decode cycle.

Do not lower recognition thresholds or JPEG/native quality to improve these numbers
without a separate measured change. No MJPEG/WebSocket or FPS-setting change was
made. Live before/after performance remains to be measured after restart.


## 11. Executed checks

- 16 current targeted Python checks passed (raw distribution/API plus enrollment-read regression).
- 12 frontend unit checks passed (freshness/FPS plus existing request scheduler).
- 328 archived regressions passed against the current implementation in an isolated workspace,
  including identity-lock, pose and doorway/attendance coverage. Three HTTP fixture setups
  were adapted to seed the new publisher; assertions were not removed.
- Frontend TypeScript + production Vite build passed.
- Project Ruff checks passed on changed Python files.
- Protected source SHA-256 checks passed, including configuration, main application,
  inference, identity, tracking, preview algorithms, presentation and attendance modules.
- AST checks confirmed the inference loop, event/attendance worker functions and the
  original render/door-observation calls are unchanged. Capture processing differs only
  by adding monotonic timestamp metadata; the RTSP reader class is unchanged.
- No live camera session was restarted or contacted for before/after performance testing.

## 12. Code reading index (line numbers at delivery)

### `src/workledger/vision/raw_frames.py`

- `RawFrame`: line 27.
- `GeometryFrame`: line 52.
- `preview_delivery`: line 64.
- `RawFrameDistributor`: line 106.

### `src/workledger/vision/runtime.py`

- `raw_source`: line 250.
- `raw_status`: line 258.
- `connect`: line 264.
- `_connect`: line 271.
- `disconnect`: line 352.
- `_disconnect`: line 356.
- `latest_frame`: line 409.
- `preview_loop`: line 116.
- `state`: line 436.
- `shutdown`: line 393.

### `src/workledger/vision/routes.py`

- `frame`: line 390.

