import { useEffect, useRef, useState } from "react";
import { api, post, type Employee } from "./api";
export type CaptureRow = {
  id: string;
  site_id: string;
  employee_id: string | null;
  employee_name: string | null;
  face_preview_url: string | null;
  enrollment?: {
    sample_id?: string;
    employee_id?: string;
    version?: string;
    state?: string;
  };
};
export default function CaptureEnrollment({
  row,
  cameraId,
  onClose,
  onSaved,
  endpoint,
}: {
  row: CaptureRow;
  cameraId: string;
  onClose: () => void;
  onSaved: () => void;
  endpoint?: string;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [employees, setEmployees] = useState<Employee[]>([]);
  const [employee, setEmployee] = useState(row.employee_id || "");
  const [mode, setMode] = useState("existing");
  const [profile, setProfile] = useState({
    name: "",
    code: "",
    department: "Operations",
    designation: "Employee",
  });
  const [search, setSearch] = useState("");
  const [pose, setPose] = useState("auto");
  const [update, setUpdate] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  useEffect(() => {
    const node = dialog.current;
    node?.showModal();
    return () => node?.close();
  }, []);
  useEffect(() => {
    let cancelled = false;
    api<Employee[]>(`/employees?site_id=${encodeURIComponent(row.site_id)}`)
      .then((items) => {
        if (!cancelled) {
          const active = items.filter((e) => e.active);
          setEmployees(active);
          setEmployee((current) =>
            active.some((e) => e.id === current) ? current : "",
          );
        }
      })
      .catch((e) => {
        if (!cancelled) setError(e.message);
      });
    return () => {
      cancelled = true;
    };
  }, [row.site_id]);
  async function save(event: React.FormEvent) {
    event.preventDefault();
    event.stopPropagation();
    setBusy(true);
    setError("");
    try {
      await post(
        endpoint ||
          `/local/cameras/${cameraId}/door-crossings/${row.id}/enrollment`,
        {
          employee_id: mode === "existing" ? employee : null,
          new_employee: mode === "new" ? profile : null,
          pose_type: pose,
          update_time_log: update,
          expected_version: row.enrollment?.version || null,
        },
      );
      window.dispatchEvent(new Event("workledger:door-events"));
      window.dispatchEvent(new Event("workledger:gallery-updated"));
      onSaved();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  const options = employees.filter(
    (e) =>
      e.id === employee ||
      `${e.name} ${e.nickname} ${e.code}`
        .toLowerCase()
        .includes(search.toLowerCase()),
  );
  return (
    <dialog
      ref={dialog}
      className="capture-enrollment-dialog"
      aria-labelledby="capture-enrollment-title"
      onCancel={(e) => {
        e.preventDefault();
        if (!busy) onClose();
      }}
    >
      <div className="modal-heading">
        <h2 id="capture-enrollment-title">Enroll / Reclassify capture</h2>
        <button
          type="button"
          className="button secondary"
          onClick={onClose}
          disabled={busy}
          aria-label="Close enrollment"
        >
          Close
        </button>
      </div>
      <form onSubmit={save}>
        <div className="capture-enrollment-previews">
          <figure>
            <img
              src={row.face_preview_url!}
              width={112}
              height={112}
              alt="Original captured face"
            />
            <figcaption>Original capture</figcaption>
          </figure>
          <figure>
            <img
              src={row.face_preview_url!}
              width={112}
              height={112}
              style={{ transform: "scaleX(-1)" }}
              alt="Horizontal flip of captured face"
            />
            <figcaption>Horizontal flip</figcaption>
          </figure>
        </div>
        <p className="fineprint">
          Adds this capture and its horizontal flip to the employee's
          recognition gallery. AdaFace model weights stay fixed. Reassigning
          moves only this captured sample; other enrollment photos stay
          unchanged.
        </p>
        <label>
          Assignment mode
          <select
            value={mode}
            onChange={(e) => setMode(e.target.value)}
            disabled={busy}
          >
            <option value="existing">Assign to Existing Employee</option>
            <option value="new">Create & Assign New Employee</option>
          </select>
        </label>
        {mode === "new" ? (
          <fieldset disabled={busy}>
            <legend>New employee</legend>
            {(["name", "code", "department", "designation"] as const).map(
              (key) => (
                <label key={key}>
                  {
                    {
                      name: "Full name",
                      code: "Unique employee code",
                      department: "Department",
                      designation: "Designation",
                    }[key]
                  }
                  <input
                    value={profile[key]}
                    required
                    maxLength={key === "code" ? 32 : key === "name" ? 100 : 80}
                    minLength={key === "name" ? 2 : 1}
                    onChange={(e) =>
                      setProfile({ ...profile, [key]: e.target.value })
                    }
                  />
                </label>
              ),
            )}
          </fieldset>
        ) : (
          <>
            <label>
              Search employees
              <input
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Name or employee code"
                disabled={busy}
              />
            </label>
            <label>
              Employee
              <select
                value={employee}
                onChange={(e) => setEmployee(e.target.value)}
                required
                disabled={busy}
              >
                <option value="">Select employee</option>
                {options.map((e) => (
                  <option key={e.id} value={e.id}>
                    {e.name} · {e.code}
                  </option>
                ))}
              </select>
            </label>
          </>
        )}
        <label>
          Pose tag
          <select
            value={pose}
            onChange={(e) => setPose(e.target.value)}
            disabled={busy}
          >
            <option value="auto">Auto</option>
            <option value="front">Front</option>
            <option value="left_30">Left ~30°</option>
            <option value="right_30">Right ~30°</option>
            <option value="masked">Masked</option>
          </select>
        </label>
        <label className="capture-enrollment-check">
          <input
            type="checkbox"
            checked={update}
            onChange={(e) => setUpdate(e.target.checked)}
            disabled={busy}
          />
          Update this time log and recalculate daily attendance
        </label>
        <p className="fineprint">
          Identity corrections are audited. The original movement timestamp is
          preserved.
        </p>
        {error && (
          <p className="form-error" role="alert">
            {error}
          </p>
        )}
        <div className="modal-actions">
          <button
            type="button"
            className="button secondary"
            disabled={busy}
            onClick={onClose}
          >
            Cancel
          </button>
          <button
            className="button"
            disabled={busy || (mode === "existing" && !employee)}
          >
            {busy ? "Updating recognition gallery…" : "Save enrollment"}
          </button>
        </div>
      </form>
    </dialog>
  );
}
