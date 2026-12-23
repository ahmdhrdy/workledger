import { useEffect, useRef, useState } from "react";
import { Activity } from "lucide-react";
import { api } from "./api";

type Candidate = { employee_id: string; name: string; score: number };
type Face = {
  face_index: number;
  track_id: number | null;
  native_width: number;
  native_height: number;
  detection_confidence: number;
  sharpness: number | null;
  sharpness_version: string;
  alignment_status: string;
  rejection_reason: string | null;
  decision: string;
  fresh: boolean;
  cached: boolean;
  top1: Candidate | null;
  top2: Candidate | null;
  margin: number | null;
  threshold?: number;
  required_margin?: number;
  cached_score?: number;
  gallery_version: string;
  model_id: string;
};
type Track = {
  track_id: number;
  candidate_name: string | null;
  locked_name: string | null;
  candidate_id: string | null;
  locked_id: string | null;
  identity_state: string;
  transition_reason: string;
  seen_at: number;
};
type Event = {
  id: number;
  type: string;
  timestamp: number;
  frame_at: number;
  camera_id: string;
  track_id: number | null;
  employee_id: string | null;
  employee_name?: string | null;
  detail: string | null;
};
type Snapshot = {
  enabled: boolean;
  camera_id: string;
  camera_name: string;
  stale: boolean;
  sample_age_ms: number | null;
  input_age_ms: number | null;
  events: Event[];
  cursor: number;
  history_gap: boolean;
  diagnostic_samples_dropped: number;
  aggregation_ms: number;
  event_capacity: number;
  performance: {
    connection: string;
    capture_fps_measured: number | null;
    inference_fps_measured: number | null;
    inference_fps_target: number;
    preview_fps_target: number;
    source_fps_nominal: number | null;
    frame_age_ms: number | null;
    capture_counters: Record<string, number> | null;
  };
  sample: null | {
    frame_at: number;
    completed_at: number;
    gallery_version: string;
    model_id: string;
    faces: Face[];
    tracks: Track[];
    stages: Record<string, number>;
    total_inference_ms: number;
    observer_ms: number;
  };
};

function number(value: number | undefined | null, suffix = "") {
  return value == null || !Number.isFinite(value)
    ? "Unavailable"
    : `${value.toFixed(1)}${suffix}`;
}
function candidate(value: Candidate | null) {
  return value ? `${value.name} · ${value.score.toFixed(3)}` : "Unavailable";
}
function text(value: string) {
  return value.replaceAll("_", " ");
}

export default function RecognitionDiagnostics({
  cameraId,
  cameraName,
  timezone,
}: {
  cameraId: string;
  cameraName: string;
  timezone: string;
}) {
  const [enabled, setEnabled] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [snapshot, setSnapshot] = useState<Snapshot | null>(null);
  const [events, setEvents] = useState<Event[]>([]);
  const [filter, setFilter] = useState({ employee: "", track: "", type: "" });
  const [received, setReceived] = useState(0);
  const [now, setNow] = useState(Date.now());
  const lease = useRef<string | null>(null);
  const cursor = useRef(0);
  const mounted = useRef(true);
  const request = useRef<AbortController | null>(null);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      request.current?.abort();
      const token = lease.current;
      lease.current = null;
      if (token)
        void api(`/local/cameras/${cameraId}/diagnostics`, {
          method: "POST",
          body: JSON.stringify({ enabled: false, lease_id: token }),
          keepalive: true,
        }).catch(() => {});
    };
  }, [cameraId]);

  async function toggle() {
    if (busy) return;
    setBusy(true);
    setError("");
    try {
      request.current?.abort("diagnostics-toggle");
      const response = await api<{ enabled: boolean; lease_id?: string }>(
        `/local/cameras/${cameraId}/diagnostics`,
        {
          method: "POST",
          body: JSON.stringify({ enabled: !enabled, lease_id: lease.current }),
        },
      );
      if (!mounted.current) {
        if (response.lease_id)
          void api(`/local/cameras/${cameraId}/diagnostics`, {
            method: "POST",
            body: JSON.stringify({
              enabled: false,
              lease_id: response.lease_id,
            }),
            keepalive: true,
          }).catch(() => {});
        return;
      }
      lease.current = response.lease_id ?? null;
      cursor.current = 0;
      setEvents([]);
      setSnapshot(null);
      setEnabled(response.enabled);
    } catch (reason) {
      if (mounted.current)
        setError(
          reason instanceof Error ? reason.message : "Diagnostics unavailable",
        );
    } finally {
      if (mounted.current) setBusy(false);
    }
  }

  useEffect(() => {
    if (!enabled) return;
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout>;
    const clock = setInterval(() => setNow(Date.now()), 1000);
    async function poll() {
      const controller = new AbortController();
      request.current = controller;
      const timeout = setTimeout(() => controller.abort(), 4000);
      try {
        const data = await api<Snapshot>(
          `/local/cameras/${cameraId}/diagnostics?lease_id=${lease.current}&after=${cursor.current}`,
          { signal: controller.signal },
        );
        if (cancelled) return;
        setError("");
        setSnapshot(data);
        setReceived(Date.now());
        setNow(Date.now());
        cursor.current = data.cursor;
        setEvents((previous) =>
          Array.from(
            new Map(
              [...previous, ...data.events].map((event) => [event.id, event]),
            ).values(),
          ).slice(-256),
        );
        if (!data.enabled) {
          lease.current = null;
          setEnabled(false);
          setSnapshot(null);
          setError("Diagnostics session expired. Enable again to resume.");
        }
      } catch (reason) {
        if (!cancelled && controller.signal.reason !== "diagnostics-toggle")
          setError(
            reason instanceof Error
              ? reason.message
              : "Diagnostics unavailable",
          );
      } finally {
        clearTimeout(timeout);
        if (!cancelled) timer = setTimeout(poll, 1000);
      }
    }
    void poll();
    return () => {
      cancelled = true;
      clearTimeout(timer);
      clearInterval(clock);
      request.current?.abort();
    };
  }, [enabled, cameraId]);

  const sample = snapshot?.sample;
  const stale = Boolean(
    error ||
    !snapshot ||
    snapshot.stale ||
    now - received > 3500 ||
    (snapshot.input_age_ms != null &&
      snapshot.input_age_ms + now - received > 3000),
  );
  const visibleEvents = events.filter(
    (event) =>
      (!filter.track || String(event.track_id ?? "").includes(filter.track)) &&
      (!filter.employee ||
        (event.employee_id ?? "")
          .toLowerCase()
          .includes(filter.employee.toLowerCase()) ||
        (event.employee_name ?? "")
          .toLowerCase()
          .includes(filter.employee.toLowerCase()) ||
        (event.detail ?? "")
          .toLowerCase()
          .includes(filter.employee.toLowerCase())) &&
      (!filter.type || event.type === filter.type),
  );
  const clock = (seconds: number) =>
    new Date(seconds * 1000).toLocaleTimeString(undefined, {
      timeZone: timezone,
      hour12: false,
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });

  return (
    <aside
      className="recognition-diagnostics"
      aria-label="Live Recognition Diagnostics"
    >
      <header className="diagnostic-heading">
        <div>
          <h3>
            <Activity size={17} /> Live Recognition Diagnostics
          </h3>
          <p>{cameraName} · observation only</p>
        </div>
        <button
          className={`button ${enabled ? "secondary" : "primary"}`}
          onClick={() => void toggle()}
          disabled={busy}
        >
          {busy
            ? "Please wait…"
            : enabled
              ? "Disable diagnostics"
              : "Enable diagnostics"}
        </button>
      </header>
      {error && (
        <p className="diagnostic-warning" role="status">
          {error}
        </p>
      )}
      {!enabled ? (
        <p className="fineprint">
          Diagnostics are off. Your existing camera preview and recognition
          continue unchanged.
        </p>
      ) : (
        <>
          <p
            className={`diagnostic-freshness ${stale ? "is-stale" : ""}`}
            role="status"
          >
            {stale
              ? "Waiting / last observation — not current"
              : "Current observation"}
            {sample &&
              ` · frame ${clock(sample.frame_at)} · ${number((snapshot?.input_age_ms ?? 0) + Math.max(0, now - received), " ms old")}`}
          </p>
          <section>
            <h4>Live performance</h4>
            <dl className="diagnostic-metrics">
              <div>
                <dt>Connection</dt>
                <dd>{snapshot?.performance.connection ?? "Waiting"}</dd>
              </div>
              <div>
                <dt>Capture FPS · measured grab rate</dt>
                <dd>{number(snapshot?.performance.capture_fps_measured)}</dd>
              </div>
              <div>
                <dt>Inference FPS · measured completions</dt>
                <dd>{number(snapshot?.performance.inference_fps_measured)}</dd>
              </div>
              <div>
                <dt>Inference FPS · configured cap</dt>
                <dd>{number(snapshot?.performance.inference_fps_target)}</dd>
              </div>
              <div>
                <dt>Frame age · host arrival</dt>
                <dd>
                  {number(
                    snapshot?.performance.frame_age_ms == null
                      ? null
                      : snapshot.performance.frame_age_ms +
                          Math.max(0, now - received),
                    " ms",
                  )}
                </dd>
              </div>
              <div>
                <dt>Face detection</dt>
                <dd>{number(sample?.stages.face_detection_ms, " ms")}</dd>
              </div>
              <div>
                <dt>AdaFace execution</dt>
                <dd>{number(sample?.stages.adaface_ms, " ms")}</dd>
              </div>
              <div>
                <dt>Matching</dt>
                <dd>{number(sample?.stages.matching_ms, " ms")}</dd>
              </div>
              <div>
                <dt>Total inference cycle</dt>
                <dd>{number(sample?.total_inference_ms, " ms")}</dd>
              </div>
              <div>
                <dt>Capture queue overwrites · total</dt>
                <dd>
                  {snapshot?.performance.capture_counters
                    ?.queue_overwrites_total ?? "Unavailable"}
                </dd>
              </div>
              <div>
                <dt>Consumer discards · total</dt>
                <dd>
                  {snapshot?.performance.capture_counters
                    ?.poll_discards_total ?? "Unavailable"}
                </dd>
              </div>
              <div>
                <dt>Failed publications · total</dt>
                <dd>
                  {snapshot?.performance.capture_counters
                    ?.publish_failures_total ?? "Unavailable"}
                </dd>
              </div>
              <div>
                <dt>Grabs not retrieved · connection</dt>
                <dd>
                  {snapshot?.performance.capture_counters
                    ?.not_retrieved_since_connection ?? "Unavailable"}
                </dd>
              </div>
            </dl>
            <p className="fineprint">
              Measured FPS uses a 5-second window; startup may undercount.
              Buffer overwrites are intentional, not measured network loss.
              AdaFace latency is unavailable when every track uses its cached
              lock.
            </p>
          </section>
          <section>
            <h4>Face detection & quality</h4>
            {!sample?.faces.length ? (
              <p className="fineprint">
                No face observations in the latest completed pass.
              </p>
            ) : (
              sample.faces.map((face) => (
                <article className="diagnostic-face" key={face.face_index}>
                  <strong>
                    Face {face.face_index} ·{" "}
                    {face.track_id == null
                      ? "No track assigned"
                      : `Track #${face.track_id}`}
                  </strong>
                  <p>
                    {number(face.native_width)} × {number(face.native_height)}{" "}
                    native px · RetinaFace{" "}
                    {number(face.detection_confidence * 100)}%
                  </p>
                  <p>
                    Sharpness: <b>{number(face.sharpness)}</b> ·{" "}
                    {face.sharpness_version}
                  </p>
                  <p>Alignment: {text(face.alignment_status)}</p>
                  {face.rejection_reason && (
                    <p className="diagnostic-warning">
                      {face.rejection_reason}
                    </p>
                  )}
                  <h5>Recognition attempt</h5>
                  <p>
                    Top-1 candidate · <b>{candidate(face.top1)}</b>
                  </p>
                  <p>Top-2 distinct employee · {candidate(face.top2)}</p>
                  <p>
                    Decision margin:{" "}
                    {face.margin == null
                      ? "Unavailable"
                      : face.margin.toFixed(3)}
                  </p>
                  {face.threshold != null && (
                    <p className="fineprint">
                      Required similarity: {face.threshold.toFixed(3)} ·
                      required margin:{" "}
                      {face.required_margin?.toFixed(3) ?? "Unavailable"}
                    </p>
                  )}
                  <p>
                    <span
                      className={`badge ${face.decision === "accepted" ? "green" : "amber"}`}
                    >
                      {text(face.decision)}
                    </span>{" "}
                    ·{" "}
                    {stale
                      ? "Historical sample"
                      : face.cached
                        ? "Cached lock — no new embedding"
                        : face.fresh
                          ? "Fresh embedding in this sample"
                          : "No embedding attempted"}
                  </p>
                  {face.cached && face.cached_score != null && (
                    <p>
                      Cached lock score: {face.cached_score.toFixed(3)} ·
                      historical, not a new match
                    </p>
                  )}
                  <p className="fineprint">
                    Candidates are diagnostic rankings, not verified employee
                    assignments. Sharpness is a Laplacian score, not accuracy.
                  </p>
                </article>
              ))
            )}
          </section>
          <section>
            <h4>Tracking & identity continuity</h4>
            <div className="diagnostic-table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Track</th>
                    <th>Candidate</th>
                    <th>Locked identity</th>
                    <th>State</th>
                  </tr>
                </thead>
                <tbody>
                  {sample?.tracks.map((track) => (
                    <tr key={track.track_id}>
                      <td>#{track.track_id}</td>
                      <td>
                        {track.candidate_name ?? track.candidate_id ?? "None"}
                      </td>
                      <td>{track.locked_name ?? track.locked_id ?? "None"}</td>
                      <td>
                        {track.identity_state}
                        <small>{text(track.transition_reason)}</small>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="fineprint">
              Track loss means removal from tracker memory. A failed quality
              gate or rejected match is a different event.
            </p>
          </section>
          <section>
            <h4>Event timeline · oldest → newest</h4>
            <div className="diagnostic-filters">
              <label>
                Employee / ID
                <input
                  value={filter.employee}
                  onChange={(e) =>
                    setFilter({ ...filter, employee: e.target.value })
                  }
                />
              </label>
              <label>
                Track ID
                <input
                  value={filter.track}
                  onChange={(e) =>
                    setFilter({ ...filter, track: e.target.value })
                  }
                />
              </label>
              <label>
                Event
                <select
                  value={filter.type}
                  onChange={(e) =>
                    setFilter({ ...filter, type: e.target.value })
                  }
                >
                  <option value="">All events</option>
                  {Array.from(new Set(events.map((event) => event.type)))
                    .sort()
                    .map((type) => (
                      <option key={type} value={type}>
                        {text(type)}
                      </option>
                    ))}
                </select>
              </label>
            </div>
            {snapshot?.history_gap && (
              <p className="fineprint">
                Some older events expired from the bounded buffer.
              </p>
            )}
            <ol className="diagnostic-timeline">
              {visibleEvents.slice(-100).map((event) => (
                <li key={event.id}>
                  <time>{clock(event.timestamp)}</time>{" "}
                  <strong>{text(event.type)}</strong>
                  <span title={event.camera_id}>
                    {cameraName}
                    {event.track_id != null ? ` · #${event.track_id}` : ""}
                  </span>
                  {event.employee_name && <span>{event.employee_name}</span>}
                  {event.detail && <small>{event.detail}</small>}
                </li>
              ))}
            </ol>
            <p className="fineprint">
              Latest 100 matching events shown; client/server buffers hold at
              most 256. Diagnostic samples skipped:{" "}
              {snapshot?.diagnostic_samples_dropped ?? 0}.
            </p>
          </section>
          <footer className="diagnostic-provenance">
            <p>Gallery: {sample?.gallery_version ?? "Waiting"}</p>
            <p>Model: {sample?.model_id ?? "Waiting"}</p>
            <p>
              Observer bookkeeping:{" "}
              {sample?.observer_ms == null
                ? "Unavailable"
                : `${sample.observer_ms.toFixed(3)} ms`}{" "}
              · aggregation worker:{" "}
              {snapshot?.aggregation_ms == null
                ? "Unavailable"
                : `${snapshot.aggregation_ms.toFixed(3)} ms`}
            </p>
          </footer>
        </>
      )}
    </aside>
  );
}
