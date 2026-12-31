/**
 * Chart.js visualization helpers for ScamShield.
 * Destroys existing instances before re-rendering to avoid leaks and flicker.
 */

const chartRegistry = new Map();

function hasChartJs() {
  return typeof window.Chart !== "undefined";
}

function getBaseColors() {
  return {
    green: "#22c55e",
    amber: "#f59e0b",
    red: "#ef4444",
    blue: "#38bdf8",
    muted: "#6c7c8f",
    grid: "#1f2b3a",
    text: "#9aa8b8",
  };
}

function renderChart(canvasId, config) {
  if (!hasChartJs()) return;
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const existing = chartRegistry.get(canvasId);
  if (existing) {
    existing.destroy();
  }
  const instance = new window.Chart(canvas, config);
  chartRegistry.set(canvasId, instance);
}

export function renderRiskDistributionChart(canvasId, riskDist) {
  const c = getBaseColors();
  renderChart(canvasId, {
    type: "bar",
    data: {
      labels: ["Low Risk", "Medium Risk", "High Risk"],
      datasets: [
        {
          label: "Messages",
          data: [riskDist.Low || 0, riskDist.Medium || 0, riskDist.High || 0],
          backgroundColor: ["rgba(34,197,94,0.7)", "rgba(245,158,11,0.75)", "rgba(239,68,68,0.8)"],
          borderColor: [c.green, c.amber, c.red],
          borderWidth: 1,
          borderRadius: 6,
          maxBarThickness: 56,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: c.text }, grid: { display: false } },
        y: {
          beginAtZero: true,
          ticks: { color: c.text, precision: 0 },
          grid: { color: c.grid },
        },
      },
    },
  });
}

export function renderVerdictDoughnutChart(canvasId, scams, legit) {
  const c = getBaseColors();
  const hasData = scams + legit > 0;
  renderChart(canvasId, {
    type: "doughnut",
    data: {
      labels: hasData ? ["Scam", "Legitimate"] : ["No Data"],
      datasets: [
        {
          data: hasData ? [scams, legit] : [1],
          backgroundColor: hasData
            ? ["rgba(239,68,68,0.82)", "rgba(34,197,94,0.82)"]
            : ["#1f2b3a"],
          borderColor: "#121821",
          borderWidth: 2,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      cutout: "66%",
      plugins: {
        legend: {
          position: "bottom",
          labels: { color: c.text, padding: 14 },
        },
      },
    },
  });
}

export function renderVolumeChart(canvasId, dailyVolume) {
  const c = getBaseColors();
  const labels = dailyVolume.map((d) => d.date);
  renderChart(canvasId, {
    type: "line",
    data: {
      labels: labels.length ? labels : ["No data"],
      datasets: [
        {
          label: "Scam",
          data: labels.length ? dailyVolume.map((d) => d.scam) : [0],
          borderColor: c.red,
          backgroundColor: "rgba(239,68,68,0.14)",
          tension: 0.3,
          fill: true,
          pointRadius: 3,
        },
        {
          label: "Legitimate",
          data: labels.length ? dailyVolume.map((d) => d.legitimate) : [0],
          borderColor: c.green,
          backgroundColor: "rgba(34,197,94,0.12)",
          tension: 0.3,
          fill: true,
          pointRadius: 3,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { labels: { color: c.text } },
      },
      scales: {
        x: { ticks: { color: c.text }, grid: { display: false } },
        y: {
          beginAtZero: true,
          ticks: { color: c.text, precision: 0 },
          grid: { color: c.grid },
        },
      },
    },
  });
}

export function renderCurveChart(canvasId, points, xLabel, yLabel, color, showDiagonal = false) {
  const c = getBaseColors();
  const datasets = [
    {
      label: yLabel,
      data: points.map((p) => ({ x: p.x, y: p.y })),
      borderColor: color,
      backgroundColor: `${color}22`,
      borderWidth: 2,
      pointRadius: 0,
      fill: true,
      tension: 0.15,
    },
  ];
  if (showDiagonal) {
    datasets.push({
      label: "Random baseline",
      data: [{ x: 0, y: 0 }, { x: 1, y: 1 }],
      borderColor: c.muted,
      borderDash: [5, 5],
      borderWidth: 1,
      pointRadius: 0,
      fill: false,
    });
  }
  renderChart(canvasId, {
    type: "line",
    data: { datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { labels: { color: c.text, boxWidth: 12 } },
      },
      scales: {
        x: {
          type: "linear",
          min: 0,
          max: 1,
          title: { display: true, text: xLabel, color: c.text },
          ticks: { color: c.text },
          grid: { color: c.grid },
        },
        y: {
          min: 0,
          max: 1,
          title: { display: true, text: yLabel, color: c.text },
          ticks: { color: c.text },
          grid: { color: c.grid },
        },
      },
    },
  });
}
