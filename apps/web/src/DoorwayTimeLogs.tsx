import { useEffect, useRef, useState } from "react";
import { api } from "./api";
import CaptureEnrollment, { type CaptureRow } from "./CaptureEnrollment";

type Crossing = CaptureRow & {
  id: string;
  employee_name: string | null;
  employee_code: string | null;
  camera_name: string;
  zone_name: string;
  kind: string;
  occurred_at: string;
  timestamp: string;
  timezone: string;
  timestamp_precision?: string;
  status: string;
  confidence: number | null;
  reason: string;
  track_id: string;
  face_preview_url: string | null;
  face_preview_kind?: string;
  face_preview_at?: number;
  direction_rule?: string;
};
type Page = { items: Crossing[]; next_cursor: string | null; total: number };
function Face({ row }: { row: Crossing }) {
  const [failed, setFailed] = useState(false);
  const [flipped, setFlipped] = useState(false);
  return (
    <div className="door-face">
      {row.face_preview_url && !failed ? (
        <>
          <img
            src={row.face_preview_url}
            alt={`Crossing face of ${row.employee_name || "unknown person"}`}
            title={
              row.face_preview_at
                ? `Face observed ${new Date(row.face_preview_at * 1000).toLocaleString(undefined, { timeZone: row.timezone })}`
                : "Crossing face preview"
            }
            width={72}
            height={72}
            loading="lazy"
            style={{ transform: flipped ? "scaleX(-1)" : undefined }}
            onError={() => setFailed(true)}
          />
          <button
            type="button"
            className="door-face-flip"
            onClick={() => setFlipped((v) => !v)}
            aria-pressed={flipped}
          >
            Flip preview
          </button>
        </>
      ) : (
        <span className="door-face-missing">
          No face
          <br />
          captured
        </span>
      )}
    </div>
  );
}
export default function DoorwayTimeLogs({
  camera,
}: {
  camera: { id: string; name: string };
}) {
  const [data, setData] = useState<Page>({
    items: [],
    next_cursor: null,
    total: 0,
  });
  const [error, setError] = useState("");
  const [selected, setSelected] = useState<Crossing | null>(null);
  const [saved, setSaved] = useState(false);
  const [refreshKey, setRefreshKey] = useState(0);
  const [day, setDay] = useState("");
  const [toDay, setToDay] = useState("");
  const [search, setSearch] = useState("");
  const [updated, setUpdated] = useState<Date | null>(null);
  const [loading, setLoading] = useState(true);
  const [cursors, setCursors] = useState<(string | null)[]>([null]);
  const before = cursors[cursors.length - 1];
  const revision = useRef("");
  useEffect(() => {
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout>;
    let active = false;
    let again = false;
    async function load() {
      if (active) {
        again = true;
        return;
      }
      clearTimeout(timer);
      active = true;
      try {
        const page = await api<Page>(
          `/local/cameras/${camera.id}/door-crossings?page=true&limit=50${before ? `&before=${encodeURIComponent(before)}` : ""}${day ? `&from_day=${day}` : ""}${toDay ? `&to_day=${toDay}` : ""}${search ? `&search=${encodeURIComponent(search)}` : ""}`,
        );
        if (!cancelled) {
          const next = page.items
            .map((r) => `${r.id}:${r.status}:${r.employee_name}`)
            .join("|");
          if (next !== revision.current) {
            revision.current = next;
            window.dispatchEvent(new Event("workledger:door-events"));
          }
          setData(page);
          setUpdated(new Date());
          setError("");
        }
      } catch (e) {
        if (!cancelled) setError((e as Error).message);
      } finally {
        active = false;
        if (!cancelled) {
          setLoading(false);
          timer = setTimeout(load, again ? 0 : 2000);
          again = false;
        }
      }
    }
    setData({ items: [], next_cursor: null, total: 0 });
    setLoading(true);
    void load();
    const refresh = () => {
      void load();
    };
    window.addEventListener("workledger:door-events", refresh);
    return () => {
      window.removeEventListener("workledger:door-events", refresh);
      cancelled = true;
      clearTimeout(timer);
    };
  }, [camera.id, before, day, toDay, search, refreshKey]);
  return (
    <section className="door-log-panel" aria-label="Doorway event history">
      <header>
        <div>
          <h3>Entry & exit history</h3>
          <p>
            {camera.name} · {data.total} events · Newest first
          </p>
        </div>
        <span className="fineprint">
          {updated ? `Updated ${updated.toLocaleTimeString()}` : "Connecting…"}
        </span>
      </header>
      <label className="door-history-date">
        From business date (blank shows all days)
        <input
          type="date"
          value={day}
          onChange={(e) => {
            setDay(e.target.value);
            setCursors([null]);
          }}
        />
        To business date
        <input
          type="date"
          value={toDay}
          onChange={(e) => {
            setToDay(e.target.value);
            setCursors([null]);
          }}
        />
        Employee name or code
        <input
          type="search"
          value={search}
          onChange={(e) => {
            setSearch(e.target.value);
            setCursors([null]);
          }}
        />
        {(day || toDay || search) && (
          <button
            className="button secondary"
            onClick={() => {
              setDay("");
              setToDay("");
              setSearch("");
              setCursors([null]);
            }}
          >
            All history
          </button>
        )}
      </label>
      <p className="fineprint">
        Includes confirmed, pending and review events. Times use{" "}
        {data.items[0]?.timezone || "the camera site's timezone"}. Confirmed
        employee events update Attendance automatically.
      </p>
      {error && (
        <p className="form-error" role="alert">
          Could not refresh logs: {error}. Retrying automatically.
        </p>
      )}
      {saved && (
        <p className="fineprint" role="status">
          Enrollment saved. The recognition gallery is live; selected time-log
          corrections refresh Attendance automatically.
        </p>
      )}
      {selected && (
        <CaptureEnrollment
          row={selected}
          cameraId={camera.id}
          onClose={() => setSelected(null)}
          onSaved={() => {
            setSelected(null);
            setSaved(true);
            setRefreshKey((n) => n + 1);
          }}
        />
      )}
      <div className="door-table-scroll">
        <table className="door-history-table">
          <thead>
            <tr>
              <th>Face</th>
              <th>Person</th>
              <th>Direction</th>
              <th>Time & date</th>
              <th>Camera / doorway</th>
              <th>Match / status</th>
              <th>Enrollment</th>
            </tr>
          </thead>
          <tbody>
            {data.items.map((row) => {
              const at = new Date(row.timestamp || row.occurred_at);
              return (
                <tr key={row.id}>
                  <td>
                    <Face row={row} />
                  </td>
                  <td title={`Track: ${row.track_id}`}>
                    <strong>{row.employee_name || "Unknown Person"}</strong>
                    <small>
                      {row.employee_code || "Identity not confirmed"}
                    </small>
                  </td>
                  <td>
                    <span
                      className={`door-direction ${row.kind === "entry" ? "in" : "out"}`}
                    >
                      {row.kind === "entry" ? "ENTRY (IN)" : "EXIT (OUT)"}
                    </span>
                    {row.direction_rule === "alternate" && (
                      <small>Inferred direction</small>
                    )}
                  </td>
                  <td>
                    <time dateTime={row.timestamp}>
                      {at.toLocaleTimeString(undefined, {
                        timeZone: row.timezone,
                        hour: "2-digit",
                        minute: "2-digit",
                        second: "2-digit",
                        hour12: true,
                      })}
                    </time>
                    <small>
                      {at.toLocaleDateString(undefined, {
                        timeZone: row.timezone,
                        year: "numeric",
                        month: "short",
                        day: "numeric",
                      })}
                    </small>
                    {row.timestamp_precision === "interpolated" && (
                      <small title="Estimated between camera observations">
                        Estimated crossing time
                      </small>
                    )}
                  </td>
                  <td>
                    {row.camera_name}
                    <small>{row.zone_name}</small>
                  </td>
                  <td>
                    <span className={`door-event-status ${row.status}`}>
                      {row.status === "confirmed"
                        ? "Confirmed"
                        : row.status === "pending"
                          ? "Verifying identity"
                          : row.status === "review"
                            ? "Needs review"
                            : row.status}
                    </span>
                    <small>
                      Similarity:{" "}
                      {row.confidence == null
                        ? "Unavailable"
                        : row.confidence.toFixed(3)}
                    </small>
                    <details>
                      <summary>Details</summary>
                      {row.reason.replaceAll("_", " ")}
                    </details>
                  </td>
                  <td>
                    {row.face_preview_url ? (
                      <>
                        <button
                          className="button secondary"
                          onClick={() => {
                            setSelected(row);
                            setSaved(false);
                          }}
                        >
                          Enroll / Reclassify
                        </button>
                        {row.enrollment?.sample_id &&
                          row.enrollment?.state !== "pending" && (
                            <small className="capture-enrolled-badge">
                              Enrolled
                            </small>
                          )}
                        {row.enrollment?.state === "pending" && (
                          <small>Update pending · retry to finish</small>
                        )}
                      </>
                    ) : (
                      <small>No captured face</small>
                    )}
                  </td>
                </tr>
              );
            })}
            {!data.items.length && (
              <tr>
                <td colSpan={7}>
                  {loading
                    ? "Loading events…"
                    : error
                      ? "Event history unavailable."
                      : "No completed doorway crossings yet. Open troubleshooting above to check the selected anchor and zone path."}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      <div className="door-history-pagination">
        <span>
          Page {cursors.length} · Up to 50 events per page · Refreshes every 2
          seconds
        </span>
        <button
          className="button secondary"
          disabled={loading || cursors.length === 1}
          onClick={() => setCursors([null])}
        >
          Latest
        </button>
        <button
          className="button secondary"
          disabled={loading || cursors.length === 1}
          onClick={() => setCursors((v) => v.slice(0, -1))}
        >
          Newer
        </button>
        <button
          className="button secondary"
          disabled={loading || !data.next_cursor}
          onClick={() => setCursors((v) => [...v, data.next_cursor])}
        >
          Older events
        </button>
      </div>
    </section>
  );
}
