# Capture Enrollment, Identity Review and Database Inspection

## Findings and limits of the diagnosis

Inspected on December 6, 2026. The supplied screenshot contains only the generic HTTP 500 message, not its traceback. `.local/logs/api.error.log` was last modified November 16, 2026; its older `sqlite3.OperationalError: disk I/O error` traces cannot establish the cause of this later screenshot. Both active databases currently report `PRAGMA quick_check = ok`. The installed model successfully processed one retained aligned 112x112 capture and produced a 512-D embedding in a read-only probe.

A definite Identity Review image bug was found: `routes.evidence` selected `SourceEvent.id` (a string), then read `source.site_id`. It now loads the scoped event object. Identity Review previously wrote an attendance review (and sometimes a temporary body profile), but did not enroll a permanent AdaFace template. It also omitted pending doorway crossings without a SourceEvent. The frontend tied all camera workspace loads to one Promise.all; a review failure prevented successful gallery responses from updating the UI.

The aligned-capture path already bypassed detection. Aligned crops legitimately have `detection_score=None`; this remains valid metadata, not a detector failure. Stored alignment metadata, not image dimensions alone, determines whether detection may be bypassed. An arbitrary 112x112 upload is not presumed aligned.

History was retained: inspection found 621 doorway rows, 567 encrypted doorway previews and 51 local template rows, including earlier-model samples. The per-camera history route already supported all days when `day` was omitted. Identity Review was restricted to the selected day, while history lacked date-range and effective-employee search controls. No history was deleted or reconstructed by these changes.

## How to use the repaired workflow

1. Restart the API using the project's existing launcher, then reload the browser.
2. Open **Cameras > Time logs**, select a camera, and leave both date fields blank to see all days. Use employee name/code, inclusive business-date range, and Older/Newer pagination as needed. The first page refreshes every two seconds.
3. Open a retained capture's **Enroll / Reclassify** action. Select **Assign to Existing Employee**, or **Create & Assign New Employee** and enter name, unique code, department and designation.
4. Choose the pose tag. Leave **Update this time log and recalculate daily attendance** checked to correct the movement's identity. The original movement time is retained.
5. Open **Face enrollment**. The original and horizontal-flip previews are in the same encrypted template store as uploaded enrollment photos; they can be reviewed/deleted there. Model weights are not trained or changed.
6. In **Identity review**, the Employee action enrolls the capture and assigns attendance. The explicit enrollment button also offers new-employee creation. Visitor and false-detection actions record reviews without adding an employee template. Legacy evidence that has expired cannot be recovered: upload a photo through Face enrollment instead.

Validation failures return 400, duplicate employee codes 409, stale capture edits 409, and malformed request fields 422. Storage/gallery failures return a retryable 503. Unexpected failures are logged with a reference in the active API console and returned error; check the console of the process actually serving port 8000, not an old log file.

The two SQLite databases and NumPy gallery directory cannot share one ACID transaction. Doorway enrollment uses a durable pending intent plus idempotent sample upsert and atomic gallery publication; retry completes an interrupted action without duplicating the employee/sample. Legacy review uses a durable audit intent for retry. A newly created employee may exist while enrollment is pending after a storage failure; retry the same action. Samples are published only against committed employee records. Do not restart/reinitialize databases to fix a pending action.

## Storage map

Default paths below are relative to the repository root; configured `WORKLEDGER_DATABASE_URL` and `WORKLEDGER_LOCAL_DATA_DIR` can override them.

| Path | Purpose / manager |
|---|---|
| `.local/workledger.db` | Business SQLite, SQLAlchemy models and Alembic migrations: employees, doorway events, encrypted crossing previews, immutable source events and HR review overlays. |
| `.local/vision/local.db` | Local SQLite, Python sqlite3 / LocalStore: encrypted templates, encrypted thumbnails and legacy evidence, camera connection data, local observations. |
| `.local/vision/vault.key` | Fernet encryption key for the sealed local payloads and business `door_face_evidence.jpeg`. Not a database. Losing/replacing it prevents decrypting existing images. |
| `.local/vision/adaface/<company>/<site>/generations/<uuid>/emp_ids.npy`, `emp_embeddings.npy`, `manifest.json` | Rebuildable, unencrypted biometric gallery cache: employee IDs and L2-normalized float32 `(N,512)` vectors. Original + flip vectors are separate rows. `CURRENT` atomically selects a generation. These are not training checkpoints or images. |
| `.local/backups/workledger-before-architecture-20261205-073753.db` | Existing historical business-database backup found during inspection; not used by the running application. It has its own older schema/counts. |
| `*.db-wal`, `*.db-shm` | SQLite live transaction companions, not separate logical databases. Do not delete them while the app is running. |

No new database/table/migration was needed. The active local gallery is a NumPy matching index, not a pgvector database. Configured pgvector deployments are a separate optional backend; these changes do not enable it.

### Business database tables

- `companies`: company identity/demo flag.
- `sites`: company, timezone, shift, weekdays, grace/break/retention and payroll policy.
- `users`, `sessions`: accounts/roles/password hashes and expiring login sessions.
- `employees`: id, company_id, site_id, code, name, department, designation, active, monthly_salary, overtime_rate, salary_version, nickname, sample, joined_on, left_on.
- `cameras`, `agents`: camera role/FPS/site and registered ingest agents.
- `camera_zones`, `camera_zone_versions`: current versioned normalized configuration and historical configurations.
- `door_crossings`: id, zone_id, zone_version, camera_id, company_id, site_id, track_id, employee_id, kind, status, occurred_at, received_at, source_event_id, details JSON. Enrollment operation/version metadata lives in details.
- `door_face_evidence`: crossing_id, company_id, site_id, camera_id, captured_at, jpeg (Fernet-encrypted bytes).
- `source_events`: id, company_id, site_id, agent_id, camera_id, employee_id, kind, identity_status, occurred_at, received_at, boot_id, sequence, fingerprint, simulated. Original events remain immutable.
- `event_reviews`: event_id, company_id, employee_id, outcome, reason, approved_by, approved_at, visitor_name. Effective identity overrides the original event when attendance is queried.
- `attendance_decisions`: HR approval/payment decisions, business_date, employee/site/company, outcome, paid_leave, overtime_minutes, reason, source_revision, approved_by/at, holiday_minutes. This is **not** a daily First In / Last Out cache.
- `calendar_days`: office calendar and versioned exceptions.
- `pay_adjustments`, `payroll_runs`: financial adjustments and payroll snapshots.
- `audit_log`: id, company_id, actor_id, action, target, detail JSON, created_at. Review/enrollment intents and completion are audited here.
- `alembic_version`: migration revision.

Daily First In / Last Out and trip intervals are computed from source events plus review overlays on attendance requests; there is no `daily_attendance` table to inspect. Review changes appear through the existing attendance query/refresh path. Storage timestamps are UTC; UI formatting and business-day boundaries use the site's timezone/shift. A business day begins four hours before configured shift start, so midnight-based SQL grouping below is only a storage overview.

### Local vault tables

- `templates(id, company, employee, variant, payload)`: payload is Fernet-encrypted JSON containing model ID, embedding, augmentation vectors/previews and metadata. Original thumbnail is `metadata.thumbnail` (base64 JPEG); horizontal flip is in `augmentations[].thumbnail`. Source capture ID, pose and approved status are metadata. Uploaded photos and time-log captures use this same table.
- `cameras(id, payload)`: encrypted camera credentials/configuration. Do not print decrypted payloads.
- `evidence(event_id, company, camera, at, jpeg)`: encrypted legacy event JPEGs, subject to site retention.
- `evidence_context(event_id, expires, payload)`: short-lived encrypted body context.
- `daily_profiles(site, employee, day, expires, payload)`: expiring appearance profiles, not permanent face enrollment.
- `observations(employee, camera, at, zone, method, score, counts_work, zone_kind)`: local presence observations, subject to retention.
- `zones(camera, payload)`: local zone configuration.

Use the inspection utility below to print exact columns and current counts for every table, including the backup. It never prints credentials, keys or embeddings. Doorway history/enrollment is not purged at midnight; legacy evidence/observations and daily appearance profiles have separate retention.

## Mac inspection commands

Open Terminal and change to your Mac checkout (replace this example path):

```bash
cd ~/Projects/Workledger_V1-main
uv run python scripts/inspect-local-data.py
sqlite3 -readonly .local/workledger.db '.tables'
sqlite3 -readonly .local/workledger.db '.schema door_crossings'
sqlite3 -readonly .local/workledger.db '.schema event_reviews'
sqlite3 -readonly .local/vision/local.db '.schema templates'
sqlite3 -readonly .local/workledger.db 'SELECT id,code,name FROM employees ORDER BY code;'
sqlite3 -readonly .local/workledger.db 'SELECT kind,status,COUNT(*) FROM door_crossings GROUP BY kind,status;'
sqlite3 -readonly .local/workledger.db 'SELECT substr(occurred_at,1,10) AS stored_date,COUNT(*) FROM door_crossings GROUP BY stored_date ORDER BY stored_date DESC;'
sqlite3 -readonly .local/vision/local.db 'SELECT employee,variant,COUNT(*) FROM templates GROUP BY employee,variant;'
```

Use `python` from the project's installed environment if you do not use `uv run`. Do not pass `vault.key` to sqlite3: it is not a SQLite database.

### Export and view original/flip enrollment previews and doorway captures

Exports are explicitly requested, decrypted JPEG copies stored in a private directory. The app's original databases stay untouched.

```bash
uv run python scripts/inspect-local-data.py \
  --export-enrollments --export-crossings \
  --output "$HOME/WorkLedger-private-previews"
open "$HOME/WorkLedger-private-previews"
```

To export only one employee, add `--employee-id 'EMPLOYEE-UUID-FROM-SQL-ABOVE'` (not their numeric employee code). Files are named `<sample-uuid>-original.jpg`, `...-horizontal-flip.jpg`, or `<crossing-uuid>-doorway.jpg`. Unknown crossing snapshots are included when no employee filter is supplied. Exports contain retained previews, not necessarily original full-resolution uploads.

For a direct Python example that decrypts one retained enrollment preview without starting the application:

```bash
uv run python - <<'PY'
import base64, json, os, sqlite3
from pathlib import Path
from cryptography.fernet import Fernet
root = Path('.local').resolve()
key = Fernet((root / 'vision/vault.key').read_bytes())
with sqlite3.connect((root / 'vision/local.db').as_uri() + '?mode=ro', uri=True) as db:
    row = db.execute('SELECT id,payload FROM templates ORDER BY id LIMIT 1').fetchone()
if row:
    payload = json.loads(key.decrypt(row[1]))
    thumbnail = payload.get('metadata', {}).get('thumbnail')
    if thumbnail:
        path = Path.home() / 'workledger-one-preview.jpg'
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, 'wb') as image:
            image.write(base64.b64decode(thumbnail))
        os.chmod(path, 0o600)
        print(path)
PY
open "$HOME/workledger-one-preview.jpg"
```

For business doorway images the corresponding decryption is `key.decrypt(jpeg)` from `SELECT jpeg FROM door_face_evidence WHERE crossing_id=?`; there is no JSON/base64 wrapper in that table. The export utility implements both formats and both flip/original extraction paths.

### Consistent backups

Use SQLite's backup API/command rather than copying only a live `.db` while WAL writes are occurring. Stop the API first when you need the two databases and key to represent the same maintenance point.

```bash
mkdir -p "$HOME/WorkLedger-private-backup"
chmod 700 "$HOME/WorkLedger-private-backup"
umask 077
sqlite3 -readonly .local/workledger.db ".backup '$HOME/WorkLedger-private-backup/workledger.db'"
sqlite3 -readonly .local/vision/local.db ".backup '$HOME/WorkLedger-private-backup/local.db'"
cp .local/vision/vault.key "$HOME/WorkLedger-private-backup/vault.key"
chmod 600 "$HOME/WorkLedger-private-backup/"*
```

## Developer change log

| File / functions | Layer | Change |
|---|---|---|
| `src/workledger/vision/crossing_enrollment.py`: CaptureEnrollment, NewEmployee, capture_features, capture_employee, capture_errors, enroll_crossing, enroll_review | Backend / enrollment | Shared validated BGR capture handling, existing/new employees, original+flip templates, approved metadata, scoped locks, durable retry intents, review endpoint and actionable storage errors with traceback references. |
| `src/workledger/vision/routes.py`: evidence, resolve, identity_reviews, enrollments | Backend API | Fix string/object evidence crash; include pending crossings; materialize unknown source for visitor/dismiss review; all-day reviews; preview/enrollment metadata; expose employee code/pose/approval. |
| `src/workledger/vision/door_routes.py`: crossings | Backend API | Inclusive business-date ranges and effective reviewed employee name/code search before pagination; all days remain default; corrected identities do not match their former employee name. |
| `src/workledger/vision/store.py`: templates | Local vault API | Expose pose_type and approved metadata while retaining the existing encrypted payload/table. |
| `apps/web/src/CaptureEnrollment.tsx`: save / dialog | Frontend | Existing/new employee mode, searchable existing selection, inline profile fields, shared review endpoint, gallery refresh event and nested-form event isolation. |
| `apps/web/src/EnrollmentPhotos.tsx`: EnrollmentSample / SavedEnrollmentSamples | Frontend | Show approved status beside saved samples, retaining original/flip preview and deletion controls. |
| `apps/web/src/IdentityReview.tsx`: Card / submit | Frontend | Reuse capture modal for existing/new assignment; normal employee submit enrolls before reviewing; keep visitor/dismiss actions. |
| `apps/web/src/LocalVision.tsx`: load / gallery update effect | Frontend | Refresh gallery/reviews on enrollment; independent fulfilled loads survive another panel's failure; reviews no longer restricted to selected date. |
| `apps/web/src/DoorwayTimeLogs.tsx`: load / filters | Frontend | All days by default, inclusive From/To business dates, employee search and filter-aware keyset pagination. |
| `scripts/inspect-local-data.py`: inventory / export | Maintenance | Read-only schema/count/integrity inspection, explicit private original/flip/doorway JPEG export. |
| `tests/test_capture_review_regressions.py` | Tests | New employee creation/retry, no employee on rejected image, duplicate code, pending review, evidence route, visitor/dismiss, multi-day search/pagination, legacy/storage retry. |
| `CAPTURE_REVIEW_DATABASE_GUIDE.md` | Documentation | This guide and storage/verification instructions. |

No detection, alignment, AdaFace preprocessing, matching threshold, live tracking, zone geometry or database schema changes were made for this repair. Current inference remains BGR `(img - 127.5) / 127.5`, NCHW float32, normalized 512-D vectors. Atomic in-memory gallery swap is supplied by the existing runtime gallery lock and GalleryIndex generation publication.

Verification on Windows CPU:

- `python -m pytest -q`: **291 passed**, one existing Starlette/httpx deprecation warning; 38.98 seconds.
- `python -m workledger.vision.selftest`: **passed**, AdaFace 512-D, RetinaFace/AdaFace CPU providers, YOLOX/body Re-ID disabled. Blank-frame inference 947.3 ms is a smoke-test measurement, not a live throughput guarantee.
- `pnpm --dir apps/web build`: **passed**, TypeScript and Vite build completed.
- Synthetic encrypted export probe: **passed**, original/flip/doorway bytes round-tripped and read-only connections closed.
- Both active databases: **quick_check ok**; production identities/images/events were not edited by the test suite or read-only probe.

 Restart the API and refresh the browser to load the changed routes/UI; verify one capture against an existing employee, one new employee, Face Enrollment previews, Identity Review visitor/dismiss and a historical date range. The tests do not establish live camera recognition accuracy or Apple Silicon provider performance.


## Follow-up: legacy-vector enrollment failure (December 6, 2026)

The reference `a5cde7d1-dd4c-4e67-b439-45035af0c5db` was not present in the available `.local/logs` files (the original API files still date to November 16). Its original terminal traceback cannot be recovered from those files. A read-only vault audit found **5 encrypted list payloads and 46 dictionary payloads**. The latest captured-enrollment intent was pending without a linked sample.

A targeted HTTP integration test reproduced the same enrollment 500 before this fix, with traceback:

```text
crossing_enrollment.py:290, enroll_crossing
    runtime.store.upsert_crossing_template(...)
store.py:188, upsert_crossing_template
    value.get("metadata", {}).get("source_crossing_id")
AttributeError: 'list' object has no attribute 'get'
```

These are pre-fix line numbers. Older models stored encrypted bare-vector lists; the new upsert loop incorrectly assumed every row contained the current dictionary schema. `templates()` already skipped list payloads, which is why prior gallery tests passed until legacy data was added to the fixture.

The upsert now checks payload type and model ID before reading metadata. Old rows remain unchanged and are not counted or enrolled as AdaFace embeddings. No production data was deleted, reassigned or migrated by this repair. Pending actions can be retried with the same employee/pose options after restarting the API.

Changes for this follow-up:

- `src/workledger/vision/store.py`, `LocalStore.upsert_crossing_template`: skip bare-vector/non-current-model rows before dictionary access; shared by existing/new/review enrollment.
- `src/workledger/vision/crossing_enrollment.py`, `record_capture_failure` / `capture_errors`: persist unexpected/storage reference tracebacks to `.local/logs/enrollment.error.log` (relative to configured vault parent), rotated at 2 MB with three backups. Console logging remains. Logging failure does not replace the original exception.
- `scripts/inspect-local-data.py`, `export`: skip legacy bare vectors that have no image metadata.
- `tests/test_capture_legacy_templates.py`: unknown/known snapshots, Ridoy code101 assignment, new employee and Identity Review assignment, original/flip preview access, approved sample, hot-loaded matcher, updated log, exact original attendance timestamp, immutable source, preserved legacy payload and idempotent retry; persistent traceback-reference test.
- `CAPTURE_REVIEW_DATABASE_GUIDE.md`: this diagnosis/change report.

Verification: **298 pytest tests passed** (one existing Starlette/httpx deprecation warning); **frontend TypeScript/Vite build passed**. Six flow combinations plus one reference-persistence case cover the reproduced failure. Recognition preprocessing, thresholds, tracking and zone rules were untouched.
