const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const Module = require("node:module");
const ts = require("typescript");
const file = path.join(__dirname, "../src/previewFreshness.ts");
const output = ts.transpileModule(fs.readFileSync(file, "utf8"), {
  compilerOptions: {
    target: ts.ScriptTarget.ES2022,
    module: ts.ModuleKind.CommonJS,
  },
}).outputText;
const copy = new Module(file, module);
copy._compile(output, file);
const { headerNumber, geometryRemaining, PreviewRate } = copy.exports;

test("missing/negative ages and blank people counts are unavailable, not zero", () => {
  const headers = new Headers({ people: "", age: "-1", valid: "0" });
  assert.equal(headerNumber(headers, "missing"), null);
  assert.equal(headerNumber(headers, "people"), null);
  assert.equal(headerNumber(headers, "age"), null);
  assert.equal(headerNumber(headers, "valid"), 0);
});

test("body/decode time consumes geometry lifetime without refreshing identity", () => {
  const headers = new Headers({
    "X-Overlay-State": "current",
    "X-Geometry-Remaining-Ms": "250",
  });
  assert.equal(geometryRemaining(headers, 40), 210);
  assert.equal(geometryRemaining(headers, 300), 0);
  headers.set("X-Overlay-State", "unavailable_or_stale");
  assert.equal(geometryRemaining(headers, 0), 0);
});

test("overlay-only revisions do not inflate unique decoded video FPS", () => {
  const rate = new PreviewRate();
  assert.equal(rate.mark("camera:1", 0), true);
  assert.equal(rate.mark("camera:1", 30), false);
  assert.equal(rate.mark("camera:2", 100), true);
  assert.equal(rate.fps(100), 10);
  assert.equal(rate.fps(6000), null);
});

test("rolling timestamps remain bounded during a long preview session", () => {
  const rate = new PreviewRate();
  for (let index = 0; index < 10000; index++)
    rate.mark(String(index), index * 50);
  assert.ok(Math.abs(rate.fps(9999 * 50) - 20) < 0.001);
  assert.ok(rate.ticks.length <= 128);
});
