import { useEffect, useState } from "react";
import { api } from "./api";
import DoorwayTimeLogs from "./DoorwayTimeLogs";

type Camera = { id: string; name: string };
type Status = {
  camera_running: boolean;
  active: boolean;
  anchor?: string;
  mode?: "single" | "directional";
  single_direction?: string;
  writer_running: boolean;
  writer_error?: string;
  pending_writes: number;
  last_processed_age_ms?: number | null;
  visual_tracking_error: boolean;
  tracks: {
    track_id: string;
    employee_name?: string;
    reason: string;
    zone?: string;
    point?: number[];
    verification?: string;
  }[];
};
export default function DoorwayMonitor<T extends Camera>({
  cameras,
  siteId,
  canManage,
  editZones,
}: {
  cameras: T[];
  siteId: string;
  canManage: boolean;
  editZones: (camera: T) => void;
}) {
  const [selected, setSelected] = useState("");
  useEffect(() => {
    try {
      setSelected(
        localStorage.getItem(`workledger.door-camera.${siteId}`) || "",
      );
    } catch {
      setSelected("");
    }
  }, [siteId]);
  const camera = cameras.find((c) => c.id === selected) || cameras[0];
  const [status, setStatus] = useState<Status | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    setStatus(null);
    setError("");
    if (!camera) return;
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout>;
    const id = camera.id;
    async function poll() {
      try {
        const data = await api<Status>(`/local/cameras/${id}/door-zone/status`);
        if (!cancelled) {
          setStatus(data);
          setError("");
        }
      } catch (e) {
        if (!cancelled) setError((e as Error).message);
      }
      if (!cancelled) timer = setTimeout(poll, 2000);
    }
    void poll();
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [camera?.id]);
  if (!camera) return <p>No cameras available for this site.</p>;
  return (
    <div className="doorway-monitor">
      <section className="panel">
        <div className="doorway-monitor-controls">
          <h2>Doorway time logs</h2>
          <label>
            Camera
            <select
              value={camera.id}
              onChange={(e) => {
                setSelected(e.target.value);
                try {
                  localStorage.setItem(
                    `workledger.door-camera.${siteId}`,
                    e.target.value,
                  );
                } catch {
                  /* Storage is optional. */
                }
              }}
            >
              {cameras.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.name}
                </option>
              ))}
            </select>
          </label>
          {canManage && (
            <button
              className="button secondary"
              onClick={() => editZones(camera)}
            >
              Edit door zones / Test anchors
            </button>
          )}
          <p>
            Standing in one region does not create attendance. Complete A →
            Transition → B for IN, or the reverse for OUT, according to your
            saved direction.
          </p>
          {status?.mode === "single" &&
            status.single_direction === "camera" && (
              <p className="note amber">
                This area uses the camera designation. An Entry camera records
                IN only; it cannot produce Last Out. Use a real Exit camera,
                directional zones, or explicitly select inferred alternation for
                both directions.
              </p>
            )}
          {error && (
            <p className="form-error" role="alert">
              Trigger diagnostics unavailable: {error}
            </p>
          )}
          {status && (
            <>
              <p>
                Camera: {status.camera_running ? "running" : "stopped"} · Zones:{" "}
                {status.active ? "enabled" : "disabled / not saved"} · Anchor:{" "}
                {status.anchor || "not set"} · Writer:{" "}
                {status.writer_running ? "running" : "stopped"} · Queued:{" "}
                {status.pending_writes}
              </p>
              {(status.last_processed_age_ms == null ||
                status.last_processed_age_ms > 2000) && (
                <p className="form-error" role="alert">
                  Door processing has no recent frames. Check the API and camera
                  connection.
                </p>
              )}
              {status.writer_error && (
                <p className="form-error" role="alert">
                  {status.writer_error}
                </p>
              )}
              {status.visual_tracking_error && (
                <p className="form-error" role="alert">
                  Body tracking failed; reliable anchors are unavailable.
                </p>
              )}
              {status.tracks.some((t) => t.reason === "outside_zones") && (
                <p role="status">
                  A person's selected anchor is outside the saved doorway areas.
                  Use Test anchors and draw around the body marker's path. The
                  updated editor uses an automatic torso-based marker when you
                  save.
                </p>
              )}
              <details className="door-troubleshooting">
                <summary>
                  Live troubleshooting � anchors and identity checks
                </summary>
                <div className="door-table-scroll">
                  <table>
                    <thead>
                      <tr>
                        <th>Person</th>
                        <th>Region</th>
                        <th>Anchor (0–1)</th>
                        <th>Trigger state</th>
                        <th>Identity evidence</th>
                      </tr>
                    </thead>
                    <tbody>
                      {status.tracks.map((t) => (
                        <tr key={t.track_id}>
                          <td title={`Track: ${t.track_id}`}>
                            {t.employee_name || "Unknown Person"}
                          </td>
                          <td>{t.zone || "outside / unavailable"}</td>
                          <td>
                            {t.point?.map((v) => v.toFixed(3)).join(", ") ||
                              "—"}
                          </td>
                          <td>{t.reason.replaceAll("_", " ")}</td>
                          <td>{t.verification?.replaceAll("_", " ") || "—"}</td>
                        </tr>
                      ))}
                      {!status.tracks.length && (
                        <tr>
                          <td colSpan={5}>
                            No recent body-anchor observations.
                          </td>
                        </tr>
                      )}
                    </tbody>
                  </table>
                </div>
              </details>
            </>
          )}
        </div>
      </section>
      <DoorwayTimeLogs key={camera.id} camera={camera} />
    </div>
  );
}
