const test = require("node:test");
const assert = require("node:assert/strict");
const { resolveSplitPreview, previewTrainSampling, attachSplitPreview, attachProviderToggle } = require("../frontend/static/dataset-splits.js");

test("resolves chronological split counts, boundary exclusions, and class warnings", () => {
  const buckets = [
    ["2016-12-31", "2017-12-31", 1, 10, 2, 8],
    ["2017-12-31", "2018-12-31", 2, 10, 2, 8],
    ["2018-12-31", "2019-12-31", 3, 10, 3, 7],
    ["2019-12-31", "2020-12-31", 3, 10, 2, 8],
    ["2020-12-31", "2021-12-31", 3, 10, 0, 10],
  ];

  const badSum = resolveSplitPreview(buckets, 1, [70, 20, 20]);
  assert.equal(badSum.ok, false);
  assert.match(badSum.error, /100%/);

  const ok = resolveSplitPreview(buckets, 1, [40, 20, 40]);
  assert.equal(ok.ok, true);
  assert.equal(ok.cloudOnly, false);
  assert.equal(ok.validationStart, "2018-12-31");
  assert.equal(ok.testStart, "2020-12-31");
  assert.equal(ok.observedThrough, "2021-12-31");
  assert.equal(ok.splits.train.samples, 10);
  assert.equal(ok.splits.validation.samples, 10);
  assert.equal(ok.splits.test.samples, 10);
  assert.equal(ok.excludedWindows, 20);
  assert.match(ok.classWarning, /Testing Set/);

  const twoClass = resolveSplitPreview(buckets, 1, [34, 33, 33]);
  assert.equal(twoClass.ok, true);
  if (twoClass.splits.test.positive > 0 && twoClass.splits.validation.positive > 0 && twoClass.splits.train.positive > 0) {
    assert.equal(twoClass.classWarning, null);
  }

  const cloud = resolveSplitPreview(null, 3, [60, 20, 20], { firstYear: 2006, lastYear: 2021, horizonYears: 2 });
  assert.equal(cloud.ok, true);
  assert.equal(cloud.cloudOnly, true);
  assert.ok(cloud.estimatedRanges.train);
});

test("previewTrainSampling computes train before/after distribution and pos_weight for E1-E4", () => {
  const train = { positive: 10, negative: 100, samples: 110 };

  const e1 = previewTrainSampling(train, "E1", 5);
  assert.equal(e1.undersampling, false);
  assert.equal(e1.weightedBce, false);
  assert.deepEqual(e1.before, { positive: 10, negative: 100, total: 110 });
  assert.deepEqual(e1.after, { positive: 10, negative: 100, total: 110 });
  assert.equal(e1.posWeight, null);

  const e2 = previewTrainSampling(train, "E2", 5);
  assert.equal(e2.undersampling, true);
  assert.equal(e2.weightedBce, false);
  assert.deepEqual(e2.after, { positive: 10, negative: 50, total: 60 });
  assert.equal(e2.posWeight, null);

  const e3 = previewTrainSampling(train, "E3", 5);
  assert.equal(e3.undersampling, false);
  assert.equal(e3.weightedBce, true);
  assert.deepEqual(e3.after, { positive: 10, negative: 100, total: 110 });
  assert.equal(e3.posWeight, 10);

  const e4 = previewTrainSampling(train, "E4", 3);
  assert.equal(e4.undersampling, true);
  assert.equal(e4.weightedBce, true);
  assert.deepEqual(e4.after, { positive: 10, negative: 30, total: 40 });
  assert.equal(e4.removedNegatives, 70);
  assert.equal(e4.missingClass, false);
  assert.equal(e4.posWeight, 3);
  assert.equal(Number(e4.chart.afterPosPct.toFixed(2)), 25);
  assert.equal(Number(e4.chart.afterNegPct.toFixed(2)), 75);
  assert.equal(Number((e4.chart.afterPosWidthPct + e4.chart.afterNegWidthPct).toFixed(2)), Number(((40 / 110) * 100).toFixed(2)));
  assert.equal(Number((e4.chart.beforePosWidthPct + e4.chart.beforeNegWidthPct).toFixed(2)), 100);

  const scarceNeg = previewTrainSampling({ positive: 10, negative: 25, samples: 35 }, "E4", 5);
  assert.deepEqual(scarceNeg.after, { positive: 10, negative: 25, total: 35 });
  assert.equal(scarceNeg.removedNegatives, 0);
  assert.equal(scarceNeg.posWeight, 2.5);
  assert.equal(Number((scarceNeg.chart.afterPosWidthPct + scarceNeg.chart.afterNegWidthPct).toFixed(2)), 100);

  const empty = previewTrainSampling({ positive: 0, negative: 0, samples: 0 }, "E2", 5);
  assert.equal(empty.chart.beforePosPct, 0);
  assert.equal(empty.chart.afterPosPct, 0);
  assert.equal(empty.missingClass, true);
  assert.equal(empty.removedNegatives, 0);

  const oneClass = previewTrainSampling({ positive: 0, negative: 50, samples: 50 }, "E3", 5);
  assert.equal(oneClass.missingClass, true);
  assert.equal(oneClass.posWeight, null);
});

test("attachSplitPreview resyncs preview and chart after browser Back pageshow without clearing restored values", () => {
  const buckets = [
    ["2016-12-31", "2017-12-31", 3, 100, 10, 90],
    ["2017-12-31", "2018-12-31", 3, 100, 10, 90],
    ["2018-12-31", "2019-12-31", 3, 100, 10, 90],
    ["2019-12-31", "2020-12-31", 3, 100, 10, 90],
    ["2020-12-31", "2021-12-31", 3, 100, 10, 90],
  ];
  const makeEl = (value = "") => {
    const listeners = {};
    return {
      value,
      disabled: false,
      hidden: false,
      textContent: "",
      className: "",
      style: {},
      addEventListener(type, fn) {
        (listeners[type] ||= []).push(fn);
      },
      dispatch(type, evt = {}) {
        for (const fn of listeners[type] || []) fn(evt);
      },
    };
  };

  const controls = {
    'input[name="train-pct"]': makeEl("60"),
    'input[name="val-pct"]': makeEl("20"),
    'input[name="test-pct"]': makeEl("20"),
    'input[name="window"]': makeEl("3"),
    'select[name="v4-task"]': makeEl("h2"),
    'input[name="max-companies"]': makeEl("0"),
    'select[name="experiment"]': makeEl("E1"),
    'select[name="negative-ratio"]': makeEl("5"),
  };
  const byName = {
    '[name="train-pct"]': controls['input[name="train-pct"]'],
    '[name="val-pct"]': controls['input[name="val-pct"]'],
    '[name="test-pct"]': controls['input[name="test-pct"]'],
    '[name="window"]': controls['input[name="window"]'],
    '[name="v4-task"]': controls['select[name="v4-task"]'],
    '[name="max-companies"]': controls['input[name="max-companies"]'],
    '[name="experiment"]': controls['select[name="experiment"]'],
    '[name="negative-ratio"]': controls['select[name="negative-ratio"]'],
  };
  const splitEls = {};
  for (const key of ["train", "validation", "test"]) {
    splitEls[`[data-split-bar="${key}"]`] = makeEl();
    splitEls[`[data-split-share="${key}"]`] = makeEl();
    splitEls[`[data-split-range="${key}"]`] = makeEl();
    splitEls[`[data-split-samples="${key}"]`] = makeEl();
    splitEls[`[data-split-labels="${key}"]`] = makeEl();
  }
  const chartEls = {};
  for (const b of ["before-pos", "before-neg", "after-pos", "after-neg", "before-share-pos", "before-share-neg", "after-share-pos", "after-share-neg"]) {
    chartEls[`[data-sampling-bar="${b}"]`] = makeEl();
  }
  for (const m of ["before-count", "after-count", "before-share", "after-share"]) {
    chartEls[`[data-sampling-meta="${m}"]`] = makeEl();
  }

  const samplingPreview = makeEl();
  const samplingChart = {
    hidden: true,
    querySelector: (sel) => chartEls[sel] || null,
  };
  const cutoffNote = makeEl();
  const warningEl = makeEl();
  const fieldset = {
    dataset: {
      datasetId: "v4finbench",
      splitProfiles: JSON.stringify({ h2: { buckets } }),
    },
    form: { querySelector: (sel) => byName[sel] || null },
    querySelector: (sel) => splitEls[sel] || null,
  };
  const doc = {
    getElementById: (id) => ({ "split-config": fieldset, "split-cutoff-note": cutoffNote, "split-warning": warningEl }[id] || null),
    querySelector: (sel) => ({ "[data-train-sampling-preview]": samplingPreview, "[data-train-sampling-chart]": samplingChart }[sel] || null),
  };
  const win = makeEl();
  win.setTimeout = (fn) => fn();

  attachSplitPreview(doc, win);
  assert.match(samplingPreview.textContent, /BCE gốc/);

  // Simulate browser Back restoring E3 without firing change/input
  byName['[name="experiment"]'].value = "E3";
  win.dispatch("pageshow", { persisted: true });
  assert.equal(byName['[name="experiment"]'].value, "E3");
  assert.equal(byName['[name="negative-ratio"]'].disabled, true);
  assert.match(samplingPreview.textContent, /Weighted BCE pos_weight/);
  assert.equal(samplingChart.hidden, false);

  // Simulate browser Back restoring E4 + ratio 3
  byName['[name="experiment"]'].value = "E4";
  byName['[name="negative-ratio"]'].value = "3";
  win.dispatch("pageshow", { persisted: true });
  assert.equal(byName['[name="experiment"]'].value, "E4");
  assert.equal(byName['[name="negative-ratio"]'].value, "3");
  assert.equal(byName['[name="negative-ratio"]'].disabled, false);
  assert.match(samplingPreview.textContent, /Weighted BCE pos_weight/);
  assert.equal(chartEls['[data-sampling-bar="after-share-pos"]'].style.width, "25%");
});

test("attachProviderToggle syncs cloud visibility and required fields on Back for CPU and Kaggle without auto-checking consent", () => {
  const makeNode = (value = "") => {
    const listeners = {};
    return {
      value,
      disabled: false,
      hidden: false,
      required: false,
      checked: false,
      addEventListener(type, fn) {
        (listeners[type] ||= []).push(fn);
      },
      dispatch(type, evt = {}) {
        for (const fn of listeners[type] || []) fn(evt);
      },
    };
  };

  const provider = makeNode("kaggle");
  const username = makeNode("");
  const consent = makeNode("");
  const cloudOptions = {
    disabled: false,
    hidden: false,
    querySelector: (sel) => ({ "[name=username]": username, "[name=consent]": consent }[sel] || null),
  };
  const doc = {
    getElementById: (id) => ({ provider, "cloud-options": cloudOptions }[id] || null),
  };
  const win = makeNode();
  win.setTimeout = (fn) => fn();

  attachProviderToggle(doc, win);
  // Initial: Kaggle selected -> cloud options visible & required, consent never auto-checked
  assert.equal(cloudOptions.hidden, false);
  assert.equal(cloudOptions.disabled, false);
  assert.equal(username.required, true);
  assert.equal(consent.required, true);
  assert.equal(consent.checked, false);

  // Browser Back restores provider='local' (CPU) without firing change -> cloud options hidden & not required
  provider.value = "local";
  win.dispatch("pageshow", { persisted: true });
  assert.equal(provider.value, "local");
  assert.equal(cloudOptions.hidden, true);
  assert.equal(cloudOptions.disabled, true);
  assert.equal(username.required, false);
  assert.equal(consent.required, false);
  assert.equal(consent.checked, false);

  // Browser Back restores provider='kaggle' without firing change -> cloud options visible & required, consent still unchecked
  provider.value = "kaggle";
  win.dispatch("pageshow", { persisted: true });
  assert.equal(provider.value, "kaggle");
  assert.equal(cloudOptions.hidden, false);
  assert.equal(cloudOptions.disabled, false);
  assert.equal(username.required, true);
  assert.equal(consent.required, true);
  assert.equal(consent.checked, false);
});
