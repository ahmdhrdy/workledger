// Reserve browser connections for live frames, SSE and diagnostics.
type Job = { start: () => void };
const queue: Job[] = [];
let active = 0;
function drain() {
  while (active < 2 && queue.length) queue.shift()!.start();
}

export class ReadScheduler {
  closed = false;
  private pending = new Map<string, Promise<unknown>>();
  private controllers = new Set<AbortController>();
  private leases = 0;

  constructor(
    private fetcher: (path: string, signal: AbortSignal) => Promise<unknown>,
    private timeoutMs = 20000,
  ) {}

  retain() {
    this.leases += 1;
    return () => {
      this.leases -= 1;
      // React StrictMode immediately reacquires an effect during its dev probe.
      queueMicrotask(() => {
        if (this.leases === 0) this.dispose();
      });
    };
  }

  get<T>(path: string): Promise<T> {
    if (this.closed) return Promise.reject(new Error("Read scope closed"));
    const existing = this.pending.get(path);
    if (existing) return existing as Promise<T>;
    const controller = new AbortController();
    this.controllers.add(controller);
    const promise = new Promise<unknown>((resolve, reject) => {
      let started = false;
      const job: Job = {
        start: () => {
          started = true;
          active += 1;
          const timer = setTimeout(
            () => controller.abort("read-timeout"),
            this.timeoutMs,
          );
          Promise.resolve()
            .then(() => this.fetcher(path, controller.signal))
            .then((value) => {
              if (controller.signal.aborted)
                reject(new Error("Read cancelled"));
              else resolve(value);
            }, reject)
            .finally(() => {
              clearTimeout(timer);
              active -= 1;
              drain();
            });
        },
      };
      controller.signal.addEventListener(
        "abort",
        () => {
          if (started) return; // The active fetch owns its slot until it settles.
          const index = queue.indexOf(job);
          if (index >= 0) queue.splice(index, 1);
          reject(new Error("Read cancelled"));
        },
        { once: true },
      );
      queue.push(job);
      drain();
    });
    this.pending.set(path, promise);
    const cleanup = () => {
      if (this.pending.get(path) === promise) this.pending.delete(path);
      this.controllers.delete(controller);
    };
    void promise.then(cleanup, cleanup);
    return promise as Promise<T>;
  }

  dispose() {
    this.closed = true;
    for (const controller of this.controllers)
      controller.abort("scope-disposed");
    this.controllers.clear();
  }
}
