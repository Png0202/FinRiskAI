function confusionMetrics(tp, fp, fn, tn) {
  const counts = [tp, fp, fn, tn];
  const total = tp + fp + fn + tn;
  if (!counts.every(n => Number.isSafeInteger(n) && n >= 0) || !Number.isSafeInteger(total)) return null;
  const ratio = (n, d) => d === 0 ? null : n / d;
  const recall = ratio(tp, tp + fn);
  const specificity = ratio(tn, tn + fp);
  const balanced = recall === null || specificity === null ? null : (recall + specificity) / 2;
  return [ratio(tp + tn, total), ratio(tp, tp + fp), recall, ratio(tp, tp + (fp + fn) / 2), specificity, balanced];
}

if (typeof module !== "undefined") module.exports = { confusionMetrics };

if (typeof document !== "undefined") {
  const panel = document.querySelector("#confusion-calculator");
  const selector = panel.querySelector("#evaluation-run");
  const rows = [...panel.querySelectorAll(".metric-result")];
  const percent = new Intl.NumberFormat("vi-VN", { style: "percent", minimumFractionDigits: 2 });
  const decimal = new Intl.NumberFormat("vi-VN", { maximumSignificantDigits: 6 });
  function update() {
    const record = JSON.parse(selector.selectedOptions[0].dataset.result);
    const [[tn, fp], [fn, tp]] = record.matrix;
    const total = tn + fp + fn + tp;
    for (const [key, n] of Object.entries({ tp, fp, fn, tn, total })) {
      panel.querySelector(`[data-count="${key}"]`).textContent = n.toLocaleString("vi-VN");
    }
    const values = confusionMetrics(tp, fp, fn, tn);
    rows.forEach((row, index) => {
      const value = values[index];
      row.querySelector("output").textContent = value === null ? "—" : percent.format(value);
      const bar = row.querySelector("progress");
      bar.hidden = value === null;
      bar.value = value ?? 0;
    });
    for (const [field, value] of Object.entries({
      threshold: record.threshold, ap: record.average_precision, brier: record.brier_score
    })) {
      panel.querySelector(`[data-${field}]`).textContent = value == null ? "—" : decimal.format(value);
    }
  }
  selector.addEventListener("change", update);
  update();
}
