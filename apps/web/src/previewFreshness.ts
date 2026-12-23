// Video and geometry revisions are different clocks. Never refresh a face
// observation merely because a newer JPEG arrived.
export function headerNumber(headers: Headers, name: string): number | null {
  const text = headers.get(name);
  if (text == null || text.trim() === "") return null;
  const value = Number(text);
  return Number.isFinite(value) && value >= 0 ? value : null;
}

export function geometryRemaining(
  headers: Headers,
  elapsedAfterHeaders: number,
): number {
  if (headers.get("X-Overlay-State") !== "current") return 0;
  return Math.max(
    0,
    (headerNumber(headers, "X-Geometry-Remaining-Ms") ?? 0) -
      elapsedAfterHeaders,
  );
}

export class PreviewRate {
  private ticks: number[] = [];
  private revision = "";
  mark(revision: string, now: number): boolean {
    if (!revision || revision === this.revision) return false;
    this.revision = revision;
    this.ticks.push(now);
    if (this.ticks.length > 128) this.ticks.shift();
    this.prune(now);
    return true;
  }
  private prune(now: number) {
    while (this.ticks.length && now - this.ticks[0] > 5000) this.ticks.shift();
  }
  fps(now: number): number | null {
    this.prune(now);
    if (this.ticks.length < 2) return null;
    const elapsed = this.ticks[this.ticks.length - 1] - this.ticks[0];
    return elapsed > 0 ? ((this.ticks.length - 1) * 1000) / elapsed : null;
  }
}
