const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const Module = require("node:module");
const ts = require("typescript");
const file = path.join(__dirname, "../src/readScheduler.ts");
const compiled = ts.transpileModule(fs.readFileSync(file, "utf8"), {
  compilerOptions: {
    target: ts.ScriptTarget.ES2022,
    module: ts.ModuleKind.CommonJS,
  },
}).outputText;
const moduleCopy = new Module(file, module);
moduleCopy._compile(compiled, file);
const { ReadScheduler } = moduleCopy.exports;
const tick = () => new Promise((resolve) => setImmediate(resolve));

test("deduplicates a pending path and bounds active background reads to two", async () => {
  let count = 0,
    maximum = 0;
  const releases = [];
  const scope = new ReadScheduler(
    () =>
      new Promise((resolve) => {
        count++;
        maximum = Math.max(maximum, count);
        releases.push(() => {
          count--;
          resolve("ok");
        });
      }),
  );
  const first = scope.get("/a");
  assert.equal(scope.get("/a"), first);
  const second = scope.get("/b");
  const third = scope.get("/c");
  await tick();
  assert.equal(releases.length, 2);
  releases.shift()();
  await tick();
  assert.equal(maximum, 2);
  releases.splice(0).forEach((release) => release());
  assert.deepEqual(await Promise.all([first, second, third]), [
    "ok",
    "ok",
    "ok",
  ]);
  scope.dispose();
});

test("separate scopes share the two-request budget", async () => {
  const releases = [];
  const fetcher = () => new Promise((resolve) => releases.push(resolve));
  const a = new ReadScheduler(fetcher),
    b = new ReadScheduler(fetcher);
  const promises = [a.get("/a"), b.get("/b"), b.get("/c")];
  await tick();
  assert.equal(releases.length, 2);
  releases.shift()("ok");
  await tick();
  assert.equal(releases.length, 2);
  releases.splice(0).forEach((resolve) => resolve("ok"));
  await Promise.all(promises);
  a.dispose();
  b.dispose();
});

test("failed reads release their slot and can be retried", async () => {
  let attempt = 0;
  const scope = new ReadScheduler(async () => {
    if (++attempt === 1) throw new Error("temporary");
    return 42;
  });
  await assert.rejects(scope.get("/a"), /temporary/);
  assert.equal(await scope.get("/a"), 42);
  scope.dispose();
});

test("a timeout aborts an active read and allows a later read", async () => {
  const scope = new ReadScheduler(
    (_, signal) =>
      new Promise((resolve, reject) => {
        signal.addEventListener(
          "abort",
          () => reject(new Error(String(signal.reason))),
          { once: true },
        );
      }),
    10,
  );
  await assert.rejects(scope.get("/a"), /read-timeout/);
  scope.dispose();
  const next = new ReadScheduler(async () => "fresh");
  assert.equal(await next.get("/b"), "fresh");
  next.dispose();
});

test("disposing cancels queued and active work without issuing queued requests", async () => {
  let calls = 0;
  const scope = new ReadScheduler(
    (_, signal) =>
      new Promise((resolve, reject) => {
        calls++;
        signal.addEventListener("abort", () => reject(new Error("aborted")), {
          once: true,
        });
      }),
  );
  const promises = [scope.get("/a"), scope.get("/b"), scope.get("/c")];
  const settled = Promise.allSettled(promises);
  await tick();
  scope.dispose();
  assert.equal(
    (await settled).every((x) => x.status === "rejected"),
    true,
  );
  assert.equal(calls, 2);
  await assert.rejects(scope.get("/d"), /closed/);
});

test("an obsolete response cannot succeed after scope disposal", async () => {
  let release;
  const scope = new ReadScheduler(
    () =>
      new Promise((resolve) => {
        release = resolve;
      }),
  );
  const pending = scope.get("/old");
  const rejected = assert.rejects(pending, /cancelled/);
  await tick();
  scope.dispose();
  release("old employee");
  await rejected;
});

test("React StrictMode effect release/reacquire retains the scope", async () => {
  const scope = new ReadScheduler(async () => "ok");
  const first = scope.retain();
  first();
  const second = scope.retain();
  await tick();
  assert.equal(scope.closed, false);
  assert.equal(await scope.get("/a"), "ok");
  second();
  await tick();
  assert.equal(scope.closed, true);
});

test("aborted or unreadable response bodies never become successful empty data", async () => {
  const apiFile = path.join(__dirname, "../src/api.ts");
  const apiCompiled = ts.transpileModule(fs.readFileSync(apiFile, "utf8"), {
    compilerOptions: {
      target: ts.ScriptTarget.ES2022,
      module: ts.ModuleKind.CommonJS,
    },
  }).outputText;
  const copy = new Module(apiFile, module);
  copy._compile(apiCompiled, apiFile);
  const previous = global.fetch;
  const controller = new AbortController();
  try {
    global.fetch = async () => ({
      ok: true,
      status: 200,
      json: async () => {
        controller.abort("read-timeout");
        throw new Error("body aborted");
      },
    });
    await assert.rejects(
      copy.exports.api("/employees", { signal: controller.signal }),
      /timed out/,
    );
    global.fetch = async () => ({
      ok: true,
      status: 200,
      json: async () => {
        throw new Error("incomplete JSON");
      },
    });
    await assert.rejects(
      copy.exports.api("/employees", { signal: new AbortController().signal }),
      /incomplete JSON/,
    );
  } finally {
    global.fetch = previous;
  }
});
