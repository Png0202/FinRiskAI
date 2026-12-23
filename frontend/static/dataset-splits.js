const SPLIT_TITLES = {
  train: "Training Set",
  validation: "Validation Set",
  test: "Testing Set",
};

function upperBoundDates(sortedDates, target) {
  let lo = 0;
  let hi = sortedDates.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (sortedDates[mid] <= target) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function estimateCloudYearRanges(windowSize, ratios, fallbackMeta) {
  const first = (fallbackMeta && fallbackMeta.firstYear) || 2006;
  const last = (fallbackMeta && fallbackMeta.lastYear) || 2021;
  const horizon = (fallbackMeta && fallbackMeta.horizonYears) || 0;
  const minTarget = first + Math.max(1, windowSize) - 1;
  const maxTarget = last - horizon;
  if (maxTarget - minTarget < 2) {
    return {
      train: `Trước mốc validation (${ratios[0]}%)`,
      validation: `Giữa hai mốc cắt (${ratios[1]}%)`,
      test: `Từ mốc test (${ratios[2]}%)`,
    };
  }
  const span = maxTarget - minTarget + 1;
  const valYear = Math.min(maxTarget - 1, Math.max(minTarget + 1, minTarget + Math.round((span * ratios[0]) / 100)));
  const testYear = Math.min(
    maxTarget,
    Math.max(valYear + 1, minTarget + Math.round((span * (ratios[0] + ratios[1])) / 100))
  );
  const trainEnd = Math.max(minTarget, valYear - Math.max(1, horizon));
  const valEnd = Math.max(valYear, testYear - Math.max(1, horizon));
  return {
    train: `Ước tính năm ${minTarget}–${trainEnd}`,
    validation: `Ước tính năm ${valYear}–${valEnd}`,
    test: `Ước tính năm ${testYear}–${maxTarget}`,
  };
}

function resolveSplitPreview(buckets, windowSize, ratios, fallbackMeta) {
  const parsed = ratios.map((x) => Number(x));
  const totalPct = parsed.reduce((acc, x) => acc + (Number.isFinite(x) ? x : 0), 0);
  if (parsed.some((x) => !Number.isFinite(x) || x < 1 || x > 98)) {
    return {
      ok: false,
      totalPct,
      error: "Tỷ lệ Training Set, Validation Set và Testing Set phải nằm trong khoảng 1–98%.",
    };
  }
  if (Math.abs(totalPct - 100) > 1e-6) {
    return {
      ok: false,
      totalPct,
      error: `Tổng tỷ lệ hiện tại là ${Number(totalPct.toFixed(2))}% — cần đúng bằng 100%.`,
    };
  }
  if (!Number.isInteger(windowSize) || windowSize < 1 || windowSize > 60) {
    return {
      ok: false,
      totalPct,
      error: "Số kỳ trong cửa sổ phải là số nguyên từ 1 đến 60.",
    };
  }

  if (!Array.isArray(buckets)) {
    return {
      ok: true,
      cloudOnly: true,
      totalPct: 100,
      estimatedRanges: estimateCloudYearRanges(windowSize, parsed, fallbackMeta),
      note: "Tệp Parquet của kỳ dự báo này gắn trực tiếp trên Kaggle Cloud — mốc ngày và số mẫu chính xác sẽ được tính tự động theo tỷ lệ thời gian khi chạy.",
    };
  }

  const grouped = new Map();
  for (const [asOf, endDate, seqLen, total, pos, neg] of buckets) {
    if (seqLen < windowSize) continue;
    const key = `${asOf}|${endDate}`;
    const prev = grouped.get(key);
    if (prev) {
      prev[2] += total;
      prev[3] += pos;
      prev[4] += neg;
    } else {
      grouped.set(key, [asOf, endDate, total, pos, neg]);
    }
  }

  const entries = [...grouped.values()];
  if (entries.length === 0) {
    return {
      ok: false,
      totalPct: 100,
      error: "Không đủ quan sát có nhãn cho độ dài cửa sổ đã chọn.",
    };
  }

  let observedThrough = entries[0][1];
  const dateSet = new Set();
  for (const [asOf, endDate] of entries) {
    dateSet.add(asOf);
    if (endDate > observedThrough) observedThrough = endDate;
  }
  const uniqueDates = [...dateSet].sort();
  const m = uniqueDates.length;
  if (m < 3) {
    return {
      ok: false,
      totalPct: 100,
      error: "Cần ít nhất 3 mốc thời gian khác nhau để chia Training Set, Validation Set và Testing Set.",
    };
  }

  const dateIndex = new Map(uniqueDates.map((d, i) => [d, i]));
  const trainDiff = new Array(m + 1).fill(0);
  const byDateTotals = new Array(m).fill(0);
  const entriesByIdx = Array.from({ length: m }, () => []);

  for (const [asOf, endDate, total] of entries) {
    const idx = dateIndex.get(asOf);
    byDateTotals[idx] += total;
    entriesByIdx[idx].push([endDate, total]);
    const firstValidV = upperBoundDates(uniqueDates, endDate);
    if (firstValidV < m) trainDiff[firstValidV] += total;
  }

  const nTrain = new Array(m).fill(0);
  let runTrain = 0;
  for (let i = 0; i < m; i++) {
    runTrain += trainDiff[i];
    nTrain[i] = runTrain;
  }

  const nTest = new Array(m).fill(0);
  let runTest = 0;
  for (let i = m - 1; i >= 0; i--) {
    runTest += byDateTotals[i];
    nTest[i] = runTest;
  }

  const [pTrain, pVal, pTest] = parsed.map((x) => x / 100);
  let best = null;
  for (let tIdx = 2; tIdx < m; tIdx++) {
    const testCut = uniqueDates[tIdx];
    const testCount = nTest[tIdx];
    if (testCount <= 0) continue;
    let valCount = 0;
    for (let vIdx = tIdx - 1; vIdx >= 1; vIdx--) {
      for (const [endDate, total] of entriesByIdx[vIdx]) {
        if (endDate < testCut) valCount += total;
      }
      const trainCount = nTrain[vIdx];
      if (trainCount <= 0 || valCount <= 0) continue;
      const retained = trainCount + valCount + testCount;
      const err = Number(
        (
          Math.abs(trainCount / retained - pTrain) +
          Math.abs(valCount / retained - pVal) +
          Math.abs(testCount / retained - pTest)
        ).toFixed(12)
      );
      if (
        best === null ||
        err < best.err ||
        (err === best.err && retained > best.retained) ||
        (err === best.err && retained === best.retained && (vIdx < best.vIdx || (vIdx === best.vIdx && tIdx < best.tIdx)))
      ) {
        best = { err, retained, vIdx, tIdx };
      }
    }
  }

  if (best === null) {
    return {
      ok: false,
      totalPct: 100,
      error: "Không tìm được mốc chia thời gian tạo đủ 3 tập khác rỗng mà không rò rỉ kỳ nhãn.",
    };
  }

  const validationStart = uniqueDates[best.vIdx];
  const testStart = uniqueDates[best.tIdx];
  const accum = {
    train: { minDate: null, maxDate: null, samples: 0, positive: 0, negative: 0 },
    validation: { minDate: null, maxDate: null, samples: 0, positive: 0, negative: 0 },
    test: { minDate: null, maxDate: null, samples: 0, positive: 0, negative: 0 },
  };
  let totalWindows = 0;

  for (const [asOf, endDate, total, pos, neg] of entries) {
    if (endDate > observedThrough) continue;
    totalWindows += total;
    let target = null;
    if (asOf < validationStart) {
      if (endDate < validationStart) target = "train";
    } else if (asOf < testStart) {
      if (endDate < testStart) target = "validation";
    } else {
      target = "test";
    }
    if (target) {
      const slot = accum[target];
      if (slot.minDate === null || asOf < slot.minDate) slot.minDate = asOf;
      if (slot.maxDate === null || asOf > slot.maxDate) slot.maxDate = asOf;
      slot.samples += total;
      slot.positive += pos;
      slot.negative += neg;
    }
  }

  const retainedWindows = accum.train.samples + accum.validation.samples + accum.test.samples;
  const splits = {};
  const missingLabels = [];
  for (const key of ["train", "validation", "test"]) {
    const slot = accum[key];
    splits[key] = {
      startDate: slot.minDate,
      endDate: slot.maxDate,
      samples: slot.samples,
      actualPct: (100 * slot.samples) / retainedWindows,
      positive: slot.positive,
      negative: slot.negative,
    };
    if (slot.positive === 0 || slot.negative === 0) {
      missingLabels.push(`${SPLIT_TITLES[key]} (${slot.positive.toLocaleString("vi-VN")} dương, ${slot.negative.toLocaleString("vi-VN")} âm)`);
    }
  }

  const classWarning = missingLabels.length
    ? `Cảnh báo thiếu lớp nhãn: ${missingLabels.join("; ")}. Mỗi tập cần đủ cả nhãn dương (1) và nhãn âm (0) để huấn luyện và đánh giá.`
    : null;

  return {
    ok: true,
    cloudOnly: false,
    totalPct: 100,
    validationStart,
    testStart,
    observedThrough,
    totalWindows,
    retainedWindows,
    excludedWindows: totalWindows - retainedWindows,
    splits,
    classWarning,
  };
}

function previewTrainSampling(trainStats, experiment, negativeRatio) {
  const code = String(experiment || "E1").toUpperCase();
  const ratio = Number(negativeRatio) || 5;
  const positive = Number(trainStats && trainStats.positive) || 0;
  const negative = Number(trainStats && trainStats.negative) || 0;
  const before = { positive, negative, total: positive + negative };
  const undersampling = code === "E2" || code === "E4";
  const weightedBce = code === "E3" || code === "E4";
  const afterNegative = undersampling ? Math.min(negative, positive * ratio) : negative;
  const after = { positive, negative: afterNegative, total: positive + afterNegative };
  const removedNegatives = Math.max(0, negative - afterNegative);
  const missingClass = positive <= 0 || negative <= 0;
  const posWeight = weightedBce && positive > 0 ? afterNegative / positive : null;
  const maxTotal = Math.max(before.total, after.total, 1);
  const pct = (part, whole) => (whole > 0 ? (100 * part) / whole : 0);
  return {
    experiment: code,
    undersampling,
    weightedBce,
    negativeRatio: undersampling ? ratio : null,
    before,
    after,
    removedNegatives,
    missingClass,
    posWeight,
    chart: {
      beforePosPct: pct(before.positive, before.total),
      beforeNegPct: pct(before.negative, before.total),
      afterPosPct: pct(after.positive, after.total),
      afterNegPct: pct(after.negative, after.total),
      beforePosWidthPct: before.total > 0 ? pct(before.positive, maxTotal) : 0,
      beforeNegWidthPct: before.total > 0 ? pct(before.negative, maxTotal) : 0,
      afterPosWidthPct: after.total > 0 ? pct(after.positive, maxTotal) : 0,
      afterNegWidthPct: after.total > 0 ? pct(after.negative, maxTotal) : 0,
    },
  };
}

function attachSplitPreview(doc, win) {
  const fieldset = doc.getElementById("split-config");
  if (!fieldset || !fieldset.form) return null;
  const form = fieldset.form;
  const profiles = JSON.parse(fieldset.dataset.splitProfiles || "{}");
  const datasetId = fieldset.dataset.datasetId;
  const trainInput = form.querySelector('[name="train-pct"]');
  const valInput = form.querySelector('[name="val-pct"]');
  const testInput = form.querySelector('[name="test-pct"]');
  const windowInput = form.querySelector('[name="window"]');
  const taskSelect = form.querySelector('[name="v4-task"]');
  const maxCompaniesInput = form.querySelector('[name="max-companies"]');
  const experimentSelect =
    form.querySelector('select[name="experiment"], input[type="hidden"][name="experiment"]') ||
    form.querySelector('[name="experiment"]');
  const experimentRadios = typeof form.querySelectorAll === "function" ? [...form.querySelectorAll('input[type="radio"][name="experiment"]')] : [];
  const ratioSelect = form.querySelector('[name="negative-ratio"]');
  const samplingPreviewEl = doc.querySelector("[data-train-sampling-preview]");
  const samplingChartEl = doc.querySelector("[data-train-sampling-chart]");
  const samplingErrorEl = doc.querySelector("[data-sampling-error]");
  const basisBadgeEl = doc.querySelector("[data-preview-basis-badge]");
  const ratioStatusEl = doc.querySelector("[data-ratio-status]");
  const flowEl = doc.querySelector("[data-imbalance-flow]");
  const openImbalanceLink = typeof doc.getElementById === "function" ? doc.getElementById("open-imbalance-studio") : null;
  const cutoffNote = doc.getElementById("split-cutoff-note");
  const warningEl = doc.getElementById("split-warning");
  const pctFmt = new Intl.NumberFormat("vi-VN", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
  const shareFmt = new Intl.NumberFormat("vi-VN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const weightFmt = new Intl.NumberFormat("vi-VN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });

  function currentExperiment() {
    if (experimentRadios.length) {
      const checked = experimentRadios.find((r) => r.checked);
      return checked ? checked.value : "E1";
    }
    return experimentSelect ? experimentSelect.value : "E1";
  }

  function syncImbalanceLink() {
    if (!openImbalanceLink || !openImbalanceLink.dataset || !openImbalanceLink.dataset.baseHref) return;
    const params = new URLSearchParams();
    const fields = [
      ["experiment", currentExperiment()],
      ["negative-ratio", ratioSelect ? ratioSelect.value : "5"],
      ["window", windowInput ? windowInput.value : ""],
      ["train-pct", trainInput ? trainInput.value : ""],
      ["val-pct", valInput ? valInput.value : ""],
      ["test-pct", testInput ? testInput.value : ""],
      ["v4-task", taskSelect ? taskSelect.value : ""],
      ["max-companies", maxCompaniesInput ? maxCompaniesInput.value : ""],
    ];
    for (const [k, v] of fields) {
      if (v !== "" && v != null) params.set(k, v);
    }
    for (const extra of ["epochs", "provider", "device"]) {
      const el = form.querySelector(`[name="${extra}"]`);
      if (el && el.value) params.set(extra, el.value);
    }
    openImbalanceLink.href = `${openImbalanceLink.dataset.baseHref}?${params.toString()}`;
  }

  function setFlowText(sel, text) {
    if (!flowEl) return;
    const el = flowEl.querySelector(sel);
    if (el) el.textContent = text;
  }

  function setTableText(name, text) {
    if (!samplingChartEl) return;
    const el = samplingChartEl.querySelector(`[data-table="${name}"]`);
    if (el) el.textContent = text;
  }

    function setBarWidth(name, pctVal) {
      if (!samplingChartEl) return;
      const el = samplingChartEl.querySelector(`[data-sampling-bar="${name}"]`);
      if (el) el.style.width = `${Math.max(0, Math.min(100, pctVal))}%`;
    }

    function setChartText(name, text) {
      if (!samplingChartEl) return;
      const el = samplingChartEl.querySelector(`[data-sampling-meta="${name}"]`);
      if (el) el.textContent = text;
    }

    function updateSamplingPreview(result) {
      const exp = currentExperiment();
      const usesUndersampling = exp === "E2" || exp === "E4";
      const usesWeighted = exp === "E3" || exp === "E4";
      if (ratioSelect && ratioSelect.tagName !== "INPUT") {
        ratioSelect.disabled = !usesUndersampling;
      }
      if (ratioStatusEl) {
        ratioStatusEl.textContent = usesUndersampling
          ? `Đang bật cho ${exp}: giữ tối đa ${ratioSelect ? ratioSelect.value : 5} nhãn âm trên 1 nhãn dương (chỉ tập Train).`
          : `Không áp dụng cho ${exp} (giữ nguyên toàn bộ tập Train).`;
      }
      syncImbalanceLink();
      if (!samplingPreviewEl && !flowEl) return;

      if (!result.ok) {
        if (basisBadgeEl) basisBadgeEl.textContent = "Chờ cấu hình hợp lệ";
        if (samplingPreviewEl) samplingPreviewEl.textContent = "Chờ cấu hình chia tập hợp lệ để tính phân bố lớp tập Train trước/sau.";
        if (samplingErrorEl) {
          samplingErrorEl.hidden = false;
          samplingErrorEl.textContent = result.error;
        }
        if (samplingChartEl) samplingChartEl.hidden = true;
        setFlowText("[data-flow-split-summary]", "Cấu hình chia tập chưa hợp lệ.");
        return;
      }

      if (result.cloudOnly) {
        if (basisBadgeEl) basisBadgeEl.textContent = "Chạy trên Kaggle (chưa có Parquet cục bộ)";
        const suffix = usesUndersampling
          ? `Áp dụng Random Undersampling (tỷ lệ ${ratioSelect ? ratioSelect.value : 5}:1) chỉ trên tập Train.`
          : "Không giảm mẫu; giữ nguyên phân bố tập Train.";
        if (samplingPreviewEl) samplingPreviewEl.textContent = `Số mẫu Train trước/sau sẽ tính từ Parquet thực trên Kaggle khi chạy. ${suffix}`;
        if (samplingErrorEl) samplingErrorEl.hidden = true;
        if (samplingChartEl) samplingChartEl.hidden = true;
        setFlowText("[data-flow-split-summary]", "Tính trực tiếp từ Parquet trên Kaggle khi chạy.");
        setFlowText("[data-flow-train-before]", "Tính trên Kaggle");
        setFlowText("[data-flow-sampling-detail]", usesUndersampling ? `BẬT · Tỷ lệ ${ratioSelect ? ratioSelect.value : 5}:1 (seed=42)` : `BỎ QUA (${exp} giữ nguyên dữ liệu)`);
        setFlowText("[data-flow-train-after]", "Tính trên Kaggle");
        setFlowText("[data-flow-loss-detail]", usesWeighted ? "Weighted BCE (pos_weight tính từ Train khi chạy)" : "BCE gốc (pos_weight = 1,00)");
        setFlowText("[data-flow-val-counts]", "Giữ nguyên gốc (tính trên Kaggle)");
        setFlowText("[data-flow-test-counts]", "Giữ nguyên gốc (tính trên Kaggle)");
        return;
      }

      const ratio = ratioSelect ? Number(ratioSelect.value) : 5;
      const preview = previewTrainSampling(result.splits.train, exp, ratio);
      const b = preview.before;
      const a = preview.after;
      const valStats = result.splits.validation;
      const testStats = result.splits.test;
      const subsampled = maxCompaniesInput && Number(maxCompaniesInput.value) > 0;

      if (basisBadgeEl) {
        basisBadgeEl.textContent = subsampled
          ? `Ước tính (toàn tệp · trước giới hạn ${Number(maxCompaniesInput.value).toLocaleString("vi-VN")} DN)`
          : "Bản xem trước (từ cửa sổ & chia thời gian thực)";
      }

      const basisTag = subsampled
        ? `[Ước tính trên toàn bộ tệp trước khi giới hạn ${Number(maxCompaniesInput.value).toLocaleString("vi-VN")} DN]`
        : "[Tính từ cửa sổ & mốc chia thời gian thực tế]";
      const beforeText = `Trước: ${b.positive.toLocaleString("vi-VN")} dương / ${b.negative.toLocaleString("vi-VN")} âm (${b.total.toLocaleString("vi-VN")} cửa sổ)`;
      const afterText = `Sau: ${a.positive.toLocaleString("vi-VN")} dương / ${a.negative.toLocaleString("vi-VN")} âm (${a.total.toLocaleString("vi-VN")} cửa sổ, loại ${preview.removedNegatives.toLocaleString("vi-VN")} mẫu âm)`;
      const weightText = preview.posWeight !== null
        ? ` · Weighted BCE pos_weight ≈ ${weightFmt.format(preview.posWeight)}`
        : " · BCE gốc (không trọng số)";
      if (samplingPreviewEl) {
        samplingPreviewEl.textContent = `${basisTag} ${beforeText} → ${afterText}${weightText}. Validation và Testing giữ nguyên phân bố gốc.`;
      }

      setFlowText("[data-flow-split-summary]", `val ≥ ${result.validationStart} · test ≥ ${result.testStart} · loại ${result.excludedWindows.toLocaleString("vi-VN")} mẫu biên`);
      setFlowText("[data-flow-train-before]", `${b.positive.toLocaleString("vi-VN")} dương · ${b.negative.toLocaleString("vi-VN")} âm (tổng ${b.total.toLocaleString("vi-VN")})`);
      setFlowText("[data-flow-sampling-state]", usesUndersampling ? `BẬT Sampling (${exp})` : `BỎ QUA Sampling (${exp})`);
      setFlowText("[data-flow-sampling-detail]", usesUndersampling ? `Giữ 100% dương · giảm âm tỷ lệ ${ratio}:1 (loại ${preview.removedNegatives.toLocaleString("vi-VN")} mẫu âm, seed=42)` : "Không loại mẫu nào · giữ nguyên toàn bộ cửa sổ Train");
      setFlowText("[data-flow-train-after]", `${a.positive.toLocaleString("vi-VN")} dương · ${a.negative.toLocaleString("vi-VN")} âm (tổng ${a.total.toLocaleString("vi-VN")})`);
      setFlowText("[data-flow-loss-state]", usesWeighted ? `Weighted BCE (${exp})` : `BCE gốc (${exp})`);
      setFlowText("[data-flow-loss-detail]", preview.posWeight !== null ? `pos_weight = ${weightFmt.format(preview.posWeight)} (N_âm_sau / N_dương)` : "pos_weight = 1,00 (không nhân trọng số lớp)");
      setFlowText("[data-flow-val-counts]", `${valStats.positive.toLocaleString("vi-VN")} dương · ${valStats.negative.toLocaleString("vi-VN")} âm (tổng ${valStats.samples.toLocaleString("vi-VN")})`);
      setFlowText("[data-flow-test-counts]", `${testStats.positive.toLocaleString("vi-VN")} dương · ${testStats.negative.toLocaleString("vi-VN")} âm (tổng ${testStats.samples.toLocaleString("vi-VN")})`);

      if (preview.missingClass) {
        if (samplingErrorEl) {
          samplingErrorEl.hidden = false;
          samplingErrorEl.textContent = "Tập Train hiện thiếu nhãn dương (1) hoặc nhãn âm (0) — không thể tính tỷ lệ undersampling hoặc pos_weight. Hãy điều chỉnh tỷ lệ chia tập hoặc cửa sổ.";
        }
        if (samplingChartEl) samplingChartEl.hidden = true;
        return;
      }
      if (samplingErrorEl) samplingErrorEl.hidden = true;

      if (samplingChartEl) {
        samplingChartEl.hidden = false;
        const c = preview.chart;
        setBarWidth("before-pos", c.beforePosWidthPct);
        setBarWidth("before-neg", c.beforeNegWidthPct);
        setBarWidth("after-pos", c.afterPosWidthPct);
        setBarWidth("after-neg", c.afterNegWidthPct);
        setBarWidth("before-share-pos", c.beforePosPct);
        setBarWidth("before-share-neg", c.beforeNegPct);
        setBarWidth("after-share-pos", c.afterPosPct);
        setBarWidth("after-share-neg", c.afterNegPct);
        setChartText("before-count", `${b.total.toLocaleString("vi-VN")} cửa sổ (${b.positive.toLocaleString("vi-VN")} dương · ${b.negative.toLocaleString("vi-VN")} âm)`);
        setChartText("after-count", `${a.total.toLocaleString("vi-VN")} cửa sổ (${a.positive.toLocaleString("vi-VN")} dương · ${a.negative.toLocaleString("vi-VN")} âm)`);
        setChartText("before-share", `${shareFmt.format(c.beforePosPct)}% dương`);
        setChartText("after-share", `${shareFmt.format(c.afterPosPct)}% dương`);

        setTableText("exp-code", exp);
        setTableText("before-pos", b.positive.toLocaleString("vi-VN"));
        setTableText("before-neg", b.negative.toLocaleString("vi-VN"));
        setTableText("before-total", b.total.toLocaleString("vi-VN"));
        setTableText("before-pct", `${shareFmt.format(c.beforePosPct)}%`);
        setTableText("after-pos", a.positive.toLocaleString("vi-VN"));
        setTableText("after-neg", a.negative.toLocaleString("vi-VN"));
        setTableText("after-total", a.total.toLocaleString("vi-VN"));
        setTableText("after-pct", `${shareFmt.format(c.afterPosPct)}%`);
        setTableText("removed-neg", preview.removedNegatives.toLocaleString("vi-VN"));
        setTableText("method-note", usesUndersampling ? `seed=42 · ngẫu nhiên không lặp (${ratio}:1), giữ 100% dương & thứ tự gốc` : "Giữ nguyên 100% cửa sổ Train");
        setTableText("pos-weight", preview.posWeight !== null ? weightFmt.format(preview.posWeight) : "1,00 (Tắt)");
      }
    }

    function updateSplitPreview() {
      const ratios = [trainInput.value, valInput.value, testInput.value].map((v) => Number(v));
      const winSize = Number(windowInput ? windowInput.value : 3);
      const profileKey = datasetId === "v4finbench" && taskSelect ? taskSelect.value : "default";
      const profile = profiles[profileKey] || {};
      const result = resolveSplitPreview(profile.buckets ?? null, winSize, ratios, profile);

      const safeSum = ratios.reduce((acc, x) => acc + (Number.isFinite(x) && x > 0 ? x : 0), 0);
      for (const [idx, key] of ["train", "validation", "test"].entries()) {
        const bar = fieldset.querySelector(`[data-split-bar="${key}"]`);
        if (bar) {
          const w = result.ok && !result.cloudOnly
            ? result.splits[key].actualPct
            : safeSum > 0 && Number.isFinite(ratios[idx]) && ratios[idx] > 0
              ? (100 * ratios[idx]) / safeSum
              : 0;
          bar.style.width = `${w}%`;
        }
      }

      if (!result.ok) {
        warningEl.hidden = false;
        warningEl.textContent = result.error;
        cutoffNote.textContent = `Tổng tỷ lệ đã nhập: ${Number(result.totalPct.toFixed(2))}%.`;
        for (const [idx, key] of ["train", "validation", "test"].entries()) {
          const shareEl = fieldset.querySelector(`[data-split-share="${key}"]`);
          const rangeEl = fieldset.querySelector(`[data-split-range="${key}"]`);
          const sampEl = fieldset.querySelector(`[data-split-samples="${key}"]`);
          const lblEl = fieldset.querySelector(`[data-split-labels="${key}"]`);
          if (shareEl) shareEl.textContent = Number.isFinite(ratios[idx]) ? `${ratios[idx]}%` : "—";
          if (rangeEl) rangeEl.textContent = "Chờ cấu hình hợp lệ";
          if (sampEl) sampEl.textContent = "";
          if (lblEl) lblEl.textContent = "";
        }
        updateSamplingPreview(result);
        return;
      }

      if (result.cloudOnly) {
        warningEl.hidden = true;
        warningEl.textContent = "";
        cutoffNote.textContent = result.note;
        for (const [idx, key] of ["train", "validation", "test"].entries()) {
          const shareEl = fieldset.querySelector(`[data-split-share="${key}"]`);
          const rangeEl = fieldset.querySelector(`[data-split-range="${key}"]`);
          const sampEl = fieldset.querySelector(`[data-split-samples="${key}"]`);
          const lblEl = fieldset.querySelector(`[data-split-labels="${key}"]`);
          if (shareEl) shareEl.textContent = `${ratios[idx]}%`;
          if (rangeEl) rangeEl.textContent = result.estimatedRanges[key];
          if (sampEl) sampEl.textContent = "Tính trên Kaggle khi chạy";
          if (lblEl) lblEl.textContent = "";
        }
        updateSamplingPreview(result);
        return;
      }

      const subsampled = maxCompaniesInput && Number(maxCompaniesInput.value) > 0;
      for (const key of ["train", "validation", "test"]) {
        const stats = result.splits[key];
        const shareBadge = fieldset.querySelector(`[data-split-share="${key}"]`);
        const rangeEl = fieldset.querySelector(`[data-split-range="${key}"]`);
        const sampEl = fieldset.querySelector(`[data-split-samples="${key}"]`);
        const lblEl = fieldset.querySelector(`[data-split-labels="${key}"]`);
        if (shareBadge) {
          shareBadge.textContent = `${pctFmt.format(stats.actualPct)}%`;
          shareBadge.className = stats.positive > 0 && stats.negative > 0 ? "badge low" : "badge high";
        }
        if (rangeEl) rangeEl.textContent = `${stats.startDate} – ${stats.endDate}`;
        if (sampEl) sampEl.textContent = `${stats.samples.toLocaleString("vi-VN")} mẫu cửa sổ`;
        if (lblEl) lblEl.textContent = `${stats.positive.toLocaleString("vi-VN")} nhãn dương · ${stats.negative.toLocaleString("vi-VN")} nhãn âm`;
      }

      const subsampleNote = subsampled ? " (thống kê trên toàn bộ tệp trước khi giới hạn doanh nghiệp)" : "";
      cutoffNote.textContent =
        `Mốc bắt đầu validation: ${result.validationStart} · Mốc bắt đầu test: ${result.testStart} · ` +
        `Quan sát nhãn đến: ${result.observedThrough} · Đã loại ${result.excludedWindows.toLocaleString("vi-VN")} mẫu ở biên kỳ nhãn chống rò rỉ${subsampleNote}.`;

      if (result.classWarning) {
        warningEl.hidden = false;
        warningEl.textContent = result.classWarning;
      } else {
        warningEl.hidden = true;
        warningEl.textContent = "";
      }
      updateSamplingPreview(result);
    }

    const extraSyncControls = ["epochs", "provider", "device"].map((n) => form.querySelector(`[name="${n}"]`));
    for (const control of [trainInput, valInput, testInput, windowInput, taskSelect, maxCompaniesInput, experimentSelect, ratioSelect, ...experimentRadios, ...extraSyncControls]) {
      if (control) {
        control.addEventListener("input", updateSplitPreview);
        control.addEventListener("change", updateSplitPreview);
      }
    }
    const resync = () => {
      updateSplitPreview();
      if (win && typeof win.setTimeout === "function") {
        win.setTimeout(updateSplitPreview, 0);
      }
    };
    if (win && typeof win.addEventListener === "function") {
      win.addEventListener("pageshow", resync);
      win.addEventListener("load", updateSplitPreview);
    }
    resync();
    return updateSplitPreview;
}

function attachProviderToggle(doc, win) {
  const provider = doc.getElementById("provider");
  const options = doc.getElementById("cloud-options");
  if (!provider || !options) return null;
  const username = options.querySelector("[name=username]");
  const consent = options.querySelector("[name=consent]");

  function selectProvider() {
    const isKaggle = provider.value === "kaggle";
    options.disabled = !isKaggle;
    options.hidden = !isKaggle;
    if (username) username.required = isKaggle;
    if (consent) consent.required = isKaggle;
  }

  const resync = () => {
    selectProvider();
    if (win && typeof win.setTimeout === "function") {
      win.setTimeout(selectProvider, 0);
    }
  };

  provider.addEventListener("change", selectProvider);
  provider.addEventListener("input", selectProvider);
  if (win && typeof win.addEventListener === "function") {
    win.addEventListener("pageshow", resync);
    win.addEventListener("load", selectProvider);
  }
  resync();
  return selectProvider;
}

if (typeof module !== "undefined") {
  module.exports = { resolveSplitPreview, previewTrainSampling, attachSplitPreview, attachProviderToggle };
}

if (typeof document !== "undefined") {
  const win = typeof window !== "undefined" ? window : null;
  attachSplitPreview(document, win);
  attachProviderToggle(document, win);
}
