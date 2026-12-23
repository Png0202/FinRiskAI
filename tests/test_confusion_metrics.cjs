const test = require("node:test");
const assert = require("node:assert/strict");
const { confusionMetrics } = require("../frontend/static/confusion-metrics.js");

test("example, zero denominators and invalid counts", () => {
  const m = confusionMetrics(85, 45, 15, 855);
  assert.deepEqual(m.map(x => (100 * x).toFixed(2)), ["94.00", "65.38", "85.00", "73.91", "95.00", "90.00"]);
  assert.deepEqual(confusionMetrics(0, 0, 0, 0), Array(6).fill(null));
  assert.deepEqual(confusionMetrics(0, 0, 4, 6), [0.6, null, 0, 0, 1, 0.5]);
  for (const v of [-1, 1.5, NaN, Infinity]) assert.equal(confusionMetrics(v, 0, 0, 0), null);
});
