// Run after ml/train.py. The reference outputs are computed by scikit-learn.
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
import { assess } from "../site/model.js";
const load = (path) => JSON.parse(readFileSync(path, "utf8"));
const { inputs, expected } = load(".cache/parity.json");
const model = load((process.argv[2] || "site") + "/assets/model.json");
const committed = load("site/assets/model.json");
assert.equal(inputs.length, 1950);
assert.equal(expected.length, inputs.length);
let max = 0,
  drift = 0;
for (const [index, x] of inputs.entries()) {
  const { value } = assess(model, x);
  const live = assess(committed, x).value;
  assert.ok(Number.isFinite(value) && Number.isFinite(live));
  max = Math.max(max, Math.abs(value - expected[index]));
  drift = Math.max(drift, Math.abs(live - expected[index]));
}
console.log({
  hours: inputs.length,
  maxAbsoluteError: max,
  committedModelDrift: drift,
});
assert.ok(max < 1e-10, "Browser and Python implementations differ");
// BLAS / platform variation can affect the optimizer on a fresh fit.
assert.ok(drift < 1e-3, "Committed predictions diverge from the new fit");
