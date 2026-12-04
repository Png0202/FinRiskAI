// Keep the previous dashboard's responsive, pixel-scaled canvas.
const canvas = document.querySelector("#risk-trend");
const trendData = document.querySelector("#trend-data");

if (canvas && trendData) {
  const history = JSON.parse(trendData.textContent);
  const ctx = canvas.getContext("2d");

  function drawTrend() {
    const { width, height } = canvas.getBoundingClientRect();
    const ratio = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);

    const left = 35;
    const right = width - 25;
    const top = 15;
    const bottom = height - 30;
    const plotWidth = right - left;
    const plotHeight = bottom - top;
    const start = Date.parse(history[0].date);
    const span = Date.parse(history.at(-1).date) - start;

    ctx.font = "12px system-ui, sans-serif";
    ctx.fillStyle = "#506575";
    ctx.strokeStyle = "#dce5e9";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";

    for (const score of [0, 25, 50, 75, 100]) {
      const y = bottom - score / 100 * plotHeight;
      ctx.fillText(String(score), left - 8, y);
      ctx.beginPath();
      ctx.moveTo(left, y);
      ctx.lineTo(right, y);
      ctx.stroke();
    }

    const points = history.map(({ date, score }) => ({
      x: left + plotWidth * (span ? (Date.parse(date) - start) / span : 0.5),
      y: bottom - score / 100 * plotHeight,
      date,
    }));

    ctx.strokeStyle = "#136453";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(points[0].x, points[0].y);
    for (const point of points.slice(1)) ctx.lineTo(point.x, point.y);
    ctx.stroke();

    let previousLabelX = -Infinity;
    ctx.textAlign = "center";
    for (const [index, point] of points.entries()) {
      ctx.fillStyle = "#136453";
      ctx.beginPath();
      ctx.arc(point.x, point.y, 4, 0, Math.PI * 2);
      ctx.fill();

      const isLast = index === points.length - 1;
      if (!isLast && (point.x - previousLabelX < 47 || right - point.x < 47)) continue;
      ctx.fillStyle = "#506575";
      ctx.fillText(`${point.date.slice(8, 10)}/${point.date.slice(5, 7)}`, point.x, bottom + 16);
      previousLabelX = point.x;
    }
  }

  if (ctx && history.length) {
    new ResizeObserver(drawTrend).observe(canvas);
  }
}
