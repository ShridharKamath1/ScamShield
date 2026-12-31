/**
 * ScamShield Frontend Controller (ES Module).
 * Strictly escapes all dynamic strings before inserting into HTML to prevent XSS.
 */

import { api } from "./api.js";
import {
  renderCurveChart,
  renderRiskDistributionChart,
  renderVerdictDoughnutChart,
  renderVolumeChart,
} from "./charts.js";

const SAMPLE_PRESETS = {
  smishing:
    "USPS: Your package #US928471 could not be delivered due to an incomplete address. Update details within 12 hours at http://usps-redelivery-help.xyz/track",
  bank:
    "HDFC Bank Alert: Your netbanking KYC expires today! Update PAN card immediately to avoid account suspension: http://hdfc-kyc-verify.top/login",
  otp_scam:
    "Security Alert: Someone requested a login to your bank. Share the 6-digit OTP sent to your phone with our agent immediately to block the attack.",
  obfuscated:
    "B @ n k Alert: Your d3bit card is frozen. V-e-r-i-f-y account urgently at http://192.168.45.12:8080/unblock",
  legit_otp:
    "Your GitHub two-factor authentication code is 849201. It expires in 10 minutes. Do not share this code with anyone.",
  legit:
    "Hey, are we still meeting for lunch around 12:30 today? I can grab a table near the window.",
};

const state = {
  currentView: "dashboard",
  historyPage: 1,
  historyPageSize: 12,
  historySearch: "",
  historyVerdict: "",
  historyRisk: "",
  modelInfo: null,
  dashboardStats: null,
  maxLength: 2000,
};

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function formatDate(isoStr) {
  if (!isoStr) return "—";
  const d = new Date(isoStr);
  if (Number.isNaN(d.getTime())) return isoStr;
  return d.toLocaleString(undefined, {
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function pct(val) {
  if (typeof val !== "number" || Number.isNaN(val)) return "—";
  return `${(val * 100).toFixed(1)}%`;
}

function showToast(message, type = "success") {
  const container = document.getElementById("toastContainer");
  const el = document.createElement("div");
  el.className = `toast ${type}`;
  el.textContent = message;
  container.appendChild(el);
  setTimeout(() => el.remove(), 3600);
}

function riskColor(level) {
  if (level === "High") return "#ef4444";
  if (level === "Medium") return "#f59e0b";
  return "#22c55e";
}

function switchView(viewName) {
  state.currentView = viewName;
  document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
  const target = document.getElementById(`view-${viewName}`);
  if (target) target.classList.add("active");

  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === viewName);
  });

  // Close mobile sidebar
  document.getElementById("sidebar").classList.remove("open");

  if (viewName === "dashboard") loadDashboard();
  if (viewName === "history") loadHistory();
  if (viewName === "analytics") loadAnalytics();
  if (viewName === "docs") loadHealth();
}

async function loadHealth() {
  const pulse = document.getElementById("sidebarPulse");
  const statusText = document.getElementById("sidebarStatusText");
  const modelMeta = document.getElementById("sidebarModelMeta");
  const mobileBadge = document.getElementById("mobileHealthBadge");
  const docsBox = document.getElementById("docsHealthBox");

  try {
    const health = await api.getHealth();
    const isOk = health.status === "ok";
    pulse.className = `pulse-dot ${isOk ? "online" : "error"}`;
    statusText.textContent = isOk ? "Engine Online" : "Engine Degraded";
    modelMeta.textContent = health.model_loaded
      ? `Model: ${health.model_label || "Loaded"}`
      : "Model: Not loaded";

    mobileBadge.textContent = isOk ? "Online" : "Degraded";
    mobileBadge.className = `status-pill ${isOk ? "status-ok" : "status-degraded"}`;

    if (docsBox) {
      docsBox.textContent =
        `status=${health.status} | model_loaded=${health.model_loaded} | ` +
        `db_connected=${health.database_connected} | store_raw=${health.privacy_store_raw} | ` +
        `version=${health.version}`;
    }
  } catch (err) {
    pulse.className = "pulse-dot error";
    statusText.textContent = "API Unreachable";
    mobileBadge.textContent = "Offline";
    mobileBadge.className = `status-pill status-degraded`;
    if (docsBox) docsBox.textContent = `Health check failed: ${err.message}`;
  }
}

async function loadModelInfo() {
  try {
    state.modelInfo = await api.getModelInfo();
    const meta = state.modelInfo?.metadata || {};
    const m = meta.selected_test_metrics || {};

    document.getElementById("snapModelName").textContent = meta.model_label || "Unavailable";
    document.getElementById("snapRecall").textContent = m.recall !== undefined ? pct(m.recall) : "—";
    document.getElementById("snapPrecision").textContent = m.precision !== undefined ? pct(m.precision) : "—";
    document.getElementById("snapRocAuc").textContent = m.roc_auc !== undefined ? m.roc_auc.toFixed(4) : "—";
    document.getElementById("snapPrAuc").textContent = m.pr_auc !== undefined ? m.pr_auc.toFixed(4) : "—";
    document.getElementById("snapThreshold").textContent =
      meta.decision_threshold !== undefined ? meta.decision_threshold.toFixed(2) : "—";
  } catch {
    // Non-fatal on initial load
  }
}

async function loadDashboard() {
  try {
    const stats = await api.getDashboardStats();
    state.dashboardStats = stats;

    document.getElementById("kpiTotal").textContent = String(stats.total_analyzed);
    document.getElementById("kpiScams").textContent = String(stats.scams_detected);
    document.getElementById("kpiLegit").textContent = String(stats.legitimate_count);
    document.getElementById("kpiHighRisk").textContent = String(stats.high_risk_count);
    document.getElementById("kpiRate").textContent = `Detection Rate: ${stats.detection_rate_pct.toFixed(1)}%`;
    document.getElementById("kpiAvgRisk").textContent = `Avg Risk: ${stats.avg_risk_score.toFixed(1)} / 100`;

    renderRiskDistributionChart("dashRiskChart", stats.risk_distribution);

    const listEl = document.getElementById("recentActivityList");
    if (!stats.recent_activity.length) {
      listEl.innerHTML = `<div class="empty-state">No messages analyzed yet. Open <strong>Message Analyzer</strong> to scan your first SMS.</div>`;
    } else {
      listEl.innerHTML = stats.recent_activity
        .map(
          (item) => `
          <div class="activity-item" data-inspect-id="${escapeHtml(item.id)}">
            <div class="activity-preview">${escapeHtml(item.message_preview)}</div>
            <div class="activity-meta">
              <span class="risk-pill ${escapeHtml(item.risk_level.toLowerCase())}">${escapeHtml(item.risk_level)} (${item.risk_score.toFixed(0)})</span>
              <span class="mono" style="font-size:11.5px;color:#6c7c8f;">${escapeHtml(formatDate(item.created_at))}</span>
            </div>
          </div>`
        )
        .join("");

      listEl.querySelectorAll("[data-inspect-id]").forEach((row) => {
        row.addEventListener("click", () => openDetailModal(Number(row.dataset.inspectId)));
      });
    }
  } catch (err) {
    showToast(`Failed to load dashboard stats: ${err.message}`, "error");
  }
}

function buildHighlightedHtml(rawMessage, spans) {
  if (!spans || !spans.length) {
    return escapeHtml(rawMessage);
  }
  const lower = rawMessage.toLowerCase();
  const ranges = [];
  const sevRank = { high: 3, medium: 2, low: 1 };

  for (const sp of spans) {
    if (!sp.text || sp.text.length < 2) continue;
    const needle = sp.text.toLowerCase();
    let idx = lower.indexOf(needle);
    while (idx !== -1) {
      ranges.push({
        start: idx,
        end: idx + needle.length,
        severity: sp.severity || "low",
        label: sp.label || sp.category,
        rank: sevRank[sp.severity] || 1,
      });
      idx = lower.indexOf(needle, idx + needle.length);
    }
  }

  ranges.sort((a, b) => a.start - b.start || b.rank - a.rank || (b.end - b.start) - (a.end - a.start));
  const merged = [];
  for (const r of ranges) {
    if (!merged.length || r.start >= merged[merged.length - 1].end) {
      merged.push(r);
    }
  }

  if (!merged.length) return escapeHtml(rawMessage);

  let html = "";
  let cursor = 0;
  for (const r of merged) {
    html += escapeHtml(rawMessage.slice(cursor, r.start));
    const slice = escapeHtml(rawMessage.slice(r.start, r.end));
    html += `<mark class="hl-${escapeHtml(r.severity)}" title="${escapeHtml(r.label)}">${slice}</mark>`;
    cursor = r.end;
  }
  html += escapeHtml(rawMessage.slice(cursor));
  return html;
}

function renderTermBars(containerEl, terms, direction) {
  if (!terms || !terms.length) {
    containerEl.innerHTML = `<div style="color:#6c7c8f;font-size:12px;">No notable ${escapeHtml(direction)} terms matched.</div>`;
    return;
  }
  const maxAbs = Math.max(...terms.map((t) => Math.abs(t.contribution)), 0.01);
  containerEl.innerHTML = terms
    .slice(0, 6)
    .map((t) => {
      const width = Math.max(8, Math.round((Math.abs(t.contribution) / maxAbs) * 100));
      const sign = t.contribution >= 0 ? "+" : "";
      return `
        <div class="term-bar-row">
          <span class="term-name" title="${escapeHtml(t.feature_type)}">${escapeHtml(t.term)}</span>
          <div class="term-track"><div class="term-fill ${direction === "scam" ? "scam" : "legit"}" style="width:${width}%"></div></div>
          <span class="term-val">${sign}${t.contribution.toFixed(2)}</span>
        </div>`;
    })
    .join("");
}

function renderAnalysisResult(res, rawMessage) {
  const section = document.getElementById("resultsSection");
  section.classList.remove("hidden");

  const verdictBadge = document.getElementById("resVerdictBadge");
  verdictBadge.textContent = res.prediction;
  verdictBadge.className = `verdict-badge ${res.is_scam ? "verdict-scam" : "verdict-legitimate"}`;

  const catBadge = document.getElementById("resCategoryBadge");
  if (res.scam_category) {
    catBadge.textContent = res.scam_category;
    catBadge.classList.remove("hidden");
  } else {
    catBadge.classList.add("hidden");
  }

  const riskPill = document.getElementById("resRiskPill");
  riskPill.textContent = `${res.risk_level} Risk`;
  riskPill.className = `risk-pill ${res.risk_level.toLowerCase()}`;

  const arcLen = 283;
  const offset = arcLen - (Math.max(0, Math.min(100, res.risk_score)) / 100) * arcLen;
  const gaugeArc = document.getElementById("gaugeArc");
  gaugeArc.style.strokeDashoffset = String(offset);
  gaugeArc.style.stroke = riskColor(res.risk_level);
  document.getElementById("gaugeScoreText").textContent = String(Math.round(res.risk_score));

  const mlPct = (res.ml_confidence * 100).toFixed(1);
  document.getElementById("resMlProb").textContent = `${mlPct}%`;
  const mlBar = document.getElementById("resMlBar");
  mlBar.style.width = `${mlPct}%`;
  mlBar.style.background = res.ml_confidence >= res.scoring_details.ml_threshold ? "#ef4444" : "#22c55e";
  document.getElementById("resThresholdMeta").textContent = `Threshold: ${(res.scoring_details.ml_threshold * 100).toFixed(1)}%`;
  document.getElementById("resLatencyMeta").textContent = `Latency: ${res.processing_time_ms.toFixed(1)} ms`;

  const sub = res.sub_scores;
  const rows = [
    { label: "Calibrated ML Score", value: sub.ml_score, color: "#38bdf8" },
    { label: "URL / Domain Risk Score", value: sub.url_score, color: sub.url_score >= 50 ? "#ef4444" : "#f59e0b" },
    { label: "Behavioral / Linguistic Score", value: sub.behavioral_score, color: sub.behavioral_score >= 50 ? "#ef4444" : "#f59e0b" },
    { label: "Obfuscation Score", value: sub.obfuscation_score, color: sub.obfuscation_score > 0 ? "#f59e0b" : "#22c55e" },
    { label: "Combined Heuristic Score", value: sub.heuristic_score, color: riskColor(sub.heuristic_score >= 65 ? "High" : sub.heuristic_score >= 35 ? "Medium" : "Low") },
  ];
  document.getElementById("subScoresContainer").innerHTML = rows
    .map(
      (r) => `
      <div class="subscore-item">
        <div class="subscore-top">
          <span>${escapeHtml(r.label)}</span>
          <strong>${r.value.toFixed(1)} / 100</strong>
        </div>
        <div class="progress-track">
          <div class="progress-fill" style="width:${Math.min(100, r.value)}%;background:${r.color}"></div>
        </div>
      </div>`
    )
    .join("");

  document.getElementById("resFormulaText").textContent = res.scoring_details.formula;

  const guardsEl = document.getElementById("guardrailsContainer");
  if (res.scoring_details.guardrails_applied?.length) {
    guardsEl.classList.remove("hidden");
    guardsEl.innerHTML = res.scoring_details.guardrails_applied
      .map((g) => `<div><strong>Guardrail:</strong> ${escapeHtml(g)}</div>`)
      .join("");
  } else {
    guardsEl.classList.add("hidden");
    guardsEl.innerHTML = "";
  }

  document.getElementById("resHashChip").textContent = `SHA-256: ${res.message_hash.slice(0, 12)}...`;
  document.getElementById("highlightedMessage").innerHTML = buildHighlightedHtml(rawMessage, res.suspicious_spans);

  const obfEl = document.getElementById("obfuscationBanner");
  if (res.obfuscation_cues?.length) {
    obfEl.classList.remove("hidden");
    obfEl.innerHTML = `<strong>De-obfuscation Alerts:</strong> ${escapeHtml(res.obfuscation_cues.join(" • "))}`;
  } else {
    obfEl.classList.add("hidden");
  }

  document.getElementById("mlAttributionMethod").textContent =
    `${res.ml_attribution.source_estimator} — ${res.ml_attribution.method}.`;
  renderTermBars(document.getElementById("scamTermsList"), res.suspicious_terms, "scam");
  renderTermBars(document.getElementById("legitTermsList"), res.legit_terms, "legit");

  document.getElementById("mlSummaryList").innerHTML = res.explanations.ml_summary
    .map((line) => `<li>${escapeHtml(line)}</li>`)
    .join("");
  document.getElementById("heuristicSummaryList").innerHTML = res.explanations.heuristic_summary
    .map((line) => `<li>${escapeHtml(line)}</li>`)
    .join("");

  document.getElementById("behavioralTags").innerHTML = (res.indicators || [])
    .map((ind) => `<span class="ind-chip">${escapeHtml(ind.label)} (+${ind.severity_points})</span>`)
    .join("");

  const urlWrap = document.getElementById("urlTableWrap");
  if (!res.url_findings?.length) {
    urlWrap.innerHTML = `<div class="empty-state" style="padding:12px;">No URLs detected in this message.</div>`;
  } else {
    urlWrap.innerHTML = `
      <table class="data-table data-table-compact">
        <thead>
          <tr><th>URL (Not Fetched)</th><th>Domain</th><th>Risk</th><th class="num-col">Score</th><th>Offline Flags</th></tr>
        </thead>
        <tbody>
          ${res.url_findings
            .map(
              (u) => `
              <tr>
                <td class="mono" style="max-width:240px;word-break:break-all;">${escapeHtml(u.url)}</td>
                <td class="mono">${escapeHtml(u.domain)}</td>
                <td><span class="risk-pill ${escapeHtml(u.risk_tag)}">${escapeHtml(u.risk_tag)}</span></td>
                <td class="num-col mono">${u.severity_score}</td>
                <td>${u.flags.length ? escapeHtml(u.flags.join("; ")) : "No lexical risk flags"}</td>
              </tr>`
            )
            .join("")}
        </tbody>
      </table>`;
  }

  const phoneWrap = document.getElementById("phoneIndicatorsWrap");
  phoneWrap.innerHTML = (res.phone_indicators || [])
    .map(
      (p) => `
      <div class="phone-chip">
        <strong class="mono">${escapeHtml(p.number)}</strong>
        <span style="color:#9aa8b8;"> — ${escapeHtml(p.notes.join("; "))}</span>
      </div>`
    )
    .join("");

  document.getElementById("safetyActionsList").innerHTML = res.safety_actions
    .map((a) => `<li>${escapeHtml(a)}</li>`)
    .join("");
  document.getElementById("resDisclaimer").textContent = res.disclaimer;

  section.scrollIntoView({ behavior: "smooth", block: "start" });
}

async function handleAnalyzeSubmit(evt) {
  evt.preventDefault();
  const input = document.getElementById("smsInput");
  const errEl = document.getElementById("validationMsg");
  const btn = document.getElementById("analyzeBtn");
  const spinner = document.getElementById("analyzeSpinner");
  const raw = input.value;

  errEl.textContent = "";
  if (!raw.trim()) {
    errEl.textContent = "Please enter an SMS message to analyze.";
    input.focus();
    return;
  }
  if (raw.length > state.maxLength) {
    errEl.textContent = `Message exceeds maximum length of ${state.maxLength} characters.`;
    return;
  }

  btn.disabled = true;
  spinner.classList.remove("hidden");

  try {
    const result = await api.analyzeMessage(raw);
    renderAnalysisResult(result, raw);
    showToast(`Analysis complete — ${result.prediction} (${result.risk_level} Risk)`, result.is_scam ? "error" : "success");
    loadDashboard();
  } catch (err) {
    errEl.textContent = err.message;
    showToast(err.message, "error");
  } finally {
    btn.disabled = false;
    spinner.classList.add("hidden");
  }
}

async function loadHistory() {
  const tbody = document.getElementById("historyTableBody");
  try {
    const data = await api.getHistory({
      page: state.historyPage,
      pageSize: state.historyPageSize,
      search: state.historySearch,
      verdict: state.historyVerdict,
      riskLevel: state.historyRisk,
    });

    document.getElementById("historyCountMeta").textContent = `${data.total} record${data.total === 1 ? "" : "s"}`;
    document.getElementById("pageIndicator").textContent = `Page ${data.page} / ${data.total_pages}`;
    document.getElementById("prevPageBtn").disabled = data.page <= 1;
    document.getElementById("nextPageBtn").disabled = data.page >= data.total_pages;

    if (!data.items.length) {
      tbody.innerHTML = `<tr><td colspan="8" class="empty-cell">No matching records found.</td></tr>`;
      return;
    }

    tbody.innerHTML = data.items
      .map(
        (item) => `
        <tr>
          <td class="mono">#${item.id}</td>
          <td style="white-space:nowrap;color:#9aa8b8;">${escapeHtml(formatDate(item.created_at))}</td>
          <td class="preview-cell" title="${escapeHtml(item.message_preview)}">${escapeHtml(item.message_preview)}</td>
          <td><span class="verdict-badge ${item.is_scam ? "verdict-scam" : "verdict-legitimate"}" style="font-size:11.5px;padding:3px 9px;">${escapeHtml(item.prediction)}</span></td>
          <td>${item.scam_category ? escapeHtml(item.scam_category) : "—"}</td>
          <td class="num-col mono">${pct(item.ml_confidence)}</td>
          <td class="num-col"><span class="risk-pill ${escapeHtml(item.risk_level.toLowerCase())}">${escapeHtml(item.risk_level)} ${item.risk_score.toFixed(0)}</span></td>
          <td style="white-space:nowrap;">
            <button class="btn btn-secondary btn-sm" data-inspect="${item.id}" type="button">Inspect</button>
            <button class="btn btn-danger btn-sm" data-delete="${item.id}" type="button">Delete</button>
          </td>
        </tr>`
      )
      .join("");

    tbody.querySelectorAll("[data-inspect]").forEach((btn) =>
      btn.addEventListener("click", () => openDetailModal(Number(btn.dataset.inspect)))
    );
    tbody.querySelectorAll("[data-delete]").forEach((btn) =>
      btn.addEventListener("click", () => handleDeleteRecord(Number(btn.dataset.delete)))
    );
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="8" class="empty-cell">Error: ${escapeHtml(err.message)}</td></tr>`;
  }
}

async function handleDeleteRecord(id) {
  if (!window.confirm(`Delete analysis record #${id}? This cannot be undone.`)) return;
  try {
    await api.deleteHistoryRecord(id);
    showToast(`Deleted record #${id}`, "success");
    loadHistory();
    loadDashboard();
  } catch (err) {
    showToast(err.message, "error");
  }
}

async function openDetailModal(id) {
  const modal = document.getElementById("detailModal");
  const body = document.getElementById("modalBody");
  document.getElementById("modalTitle").textContent = `Analysis Record #${id}`;
  body.innerHTML = `<div class="empty-state">Loading details...</div>`;
  modal.classList.remove("hidden");

  try {
    const rec = await api.getHistoryDetail(id);
    const mlLines = (rec.explanations?.ml_summary || []).map((l) => `<li>${escapeHtml(l)}</li>`).join("");
    const hLines = (rec.explanations?.heuristic_summary || []).map((l) => `<li>${escapeHtml(l)}</li>`).join("");
    const urlsHtml = (rec.url_findings || []).length
      ? rec.url_findings.map((u) => `<div class="ind-chip mono">${escapeHtml(u.domain)} — ${escapeHtml(u.flags.join("; ") || "OK")}</div>`).join(" ")
      : `<span style="color:#6c7c8f;">None detected</span>`;

    body.innerHTML = `
      <div class="modal-kv-grid">
        <div class="modal-kv"><span>Verdict</span><strong>${escapeHtml(rec.prediction)}</strong></div>
        <div class="modal-kv"><span>Risk Score</span><strong class="tabular">${rec.risk_score.toFixed(1)} (${escapeHtml(rec.risk_level)})</strong></div>
        <div class="modal-kv"><span>ML Probability</span><strong class="tabular">${pct(rec.ml_confidence)}</strong></div>
        <div class="modal-kv"><span>Category</span><strong>${escapeHtml(rec.scam_category || "None")}</strong></div>
        <div class="modal-kv"><span>Storage Mode</span><strong class="mono" style="font-size:12px;">${escapeHtml(rec.storage_mode)}</strong></div>
        <div class="modal-kv"><span>SHA-256 Prefix</span><strong class="mono" style="font-size:12px;">${escapeHtml(rec.message_hash.slice(0, 14))}...</strong></div>
      </div>
      <div>
        <div class="eyebrow">Redacted Preview</div>
        <div class="highlighted-box">${escapeHtml(rec.message_preview)}</div>
      </div>
      <div>
        <div class="eyebrow">ML Attribution Summary</div>
        <ul class="bullet-list">${mlLines || "<li>No ML summary available.</li>"}</ul>
      </div>
      <div>
        <div class="eyebrow">Heuristic & Rule Summary</div>
        <ul class="bullet-list">${hLines || "<li>No heuristic rules triggered.</li>"}</ul>
      </div>
      <div>
        <div class="eyebrow">Offline URL Findings</div>
        <div style="display:flex;flex-wrap:wrap;gap:6px;">${urlsHtml}</div>
      </div>
      <div class="disclaimer-box">${escapeHtml(rec.disclaimer)}</div>
    `;
  } catch (err) {
    body.innerHTML = `<div class="validation-error">Failed to load record: ${escapeHtml(err.message)}</div>`;
  }
}

function closeModal() {
  document.getElementById("detailModal").classList.add("hidden");
}

async function loadAnalytics() {
  try {
    const [stats, modelInfo] = await Promise.all([api.getDashboardStats(), api.getModelInfo()]);
    state.dashboardStats = stats;
    state.modelInfo = modelInfo;

    renderVerdictDoughnutChart("verdictChart", stats.scams_detected, stats.legitimate_count);
    renderRiskDistributionChart("riskDistChart", stats.risk_distribution);
    renderVolumeChart("volumeChart", stats.daily_volume);

    const evalData = modelInfo?.evaluation;
    if (!evalData?.models) {
      document.getElementById("modelComparisonBody").innerHTML =
        `<tr><td colspan="9" class="empty-cell">No evaluation metrics artifact found.</td></tr>`;
      return;
    }

    const ds = evalData.dataset_summary || {};
    document.getElementById("evalDatasetBadge").textContent = ds.augmented
      ? `UCI SMS (${ds.inspection?.rows_after_deduplication || 0} unique incl. modern aug)`
      : `UCI SMS (${ds.inspection?.rows_after_deduplication || 0} unique)`;

    const selectedKey = evalData.selected_model;
    const compBody = document.getElementById("modelComparisonBody");
    compBody.innerHTML = Object.entries(evalData.models)
      .map(([key, info]) => {
        const m = info.test_metrics_at_chosen_threshold || {};
        const isSel = key === selectedKey;
        return `
          <tr class="${isSel ? "highlight-row" : ""}">
            <td><strong>${escapeHtml(info.label)}</strong> ${isSel ? `<span class="tag-ml" style="margin-left:6px;">Deployed</span>` : ""}</td>
            <td class="num-col mono">${m.threshold?.toFixed(2) ?? "—"}</td>
            <td class="num-col">${pct(m.accuracy)}</td>
            <td class="num-col">${pct(m.precision)}</td>
            <td class="num-col text-accent"><strong>${pct(m.recall)}</strong></td>
            <td class="num-col">${pct(m.f1_score)}</td>
            <td class="num-col">${pct(m.f2_score)}</td>
            <td class="num-col mono">${m.roc_auc?.toFixed(4) ?? "—"}</td>
            <td class="num-col mono">${m.pr_auc?.toFixed(4) ?? "—"}</td>
          </tr>`;
      })
      .join("");

    document.getElementById("tradeoffNote").textContent = evalData.tradeoff_notes || "";

    const selEval = evalData.models[selectedKey];
    if (selEval) {
      document.getElementById("cmModelTag").textContent = selEval.label;
      const cm = selEval.test_metrics_at_chosen_threshold.confusion_matrix;
      document.getElementById("confusionMatrixGrid").innerHTML = `
        <div class="cm-cell good"><div class="cm-val">${cm.tn}</div><div class="cm-label">True Negatives (Legit)</div></div>
        <div class="cm-cell warn"><div class="cm-val">${cm.fp}</div><div class="cm-label">False Positives (Alerts)</div></div>
        <div class="cm-cell bad"><div class="cm-val">${cm.fn}</div><div class="cm-label">False Negatives (Missed)</div></div>
        <div class="cm-cell good"><div class="cm-val">${cm.tp}</div><div class="cm-label">True Positives (Caught)</div></div>
      `;

      renderCurveChart("rocChart", selEval.curves?.roc_curve || [], "False Positive Rate", "True Positive Rate", "#22c55e", true);
      renderCurveChart("prChart", selEval.curves?.pr_curve || [], "Recall", "Precision", "#38bdf8", false);

      document.getElementById("thresholdTradeoffBody").innerHTML = (selEval.threshold_tradeoff || [])
        .map(
          (row) => `
          <tr class="${Math.abs(row.threshold - selEval.chosen_threshold) < 0.01 ? "highlight-row" : ""}">
            <td class="num-col mono">${row.threshold.toFixed(2)}</td>
            <td class="num-col">${pct(row.precision)}</td>
            <td class="num-col">${pct(row.recall)}</td>
            <td class="num-col">${pct(row.f1_score)}</td>
            <td class="num-col">${row.fn}</td>
            <td class="num-col">${row.fp}</td>
          </tr>`
        )
        .join("");
    }
  } catch (err) {
    showToast(`Failed to load analytics: ${err.message}`, "error");
  }
}

function bindEvents() {
  document.querySelectorAll(".nav-item").forEach((btn) =>
    btn.addEventListener("click", () => switchView(btn.dataset.view))
  );
  document.querySelectorAll("[data-jump]").forEach((btn) =>
    btn.addEventListener("click", () => switchView(btn.dataset.jump))
  );

  document.getElementById("menuToggle").addEventListener("click", () => {
    document.getElementById("sidebar").classList.toggle("open");
  });

  const smsInput = document.getElementById("smsInput");
  const charCount = document.getElementById("charCount");
  const updateCount = () => {
    charCount.textContent = `${smsInput.value.length} / ${state.maxLength}`;
  };
  smsInput.addEventListener("input", updateCount);

  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      smsInput.value = SAMPLE_PRESETS[btn.dataset.preset] || "";
      document.getElementById("validationMsg").textContent = "";
      updateCount();
      smsInput.focus();
    });
  });

  document.getElementById("clearBtn").addEventListener("click", () => {
    smsInput.value = "";
    document.getElementById("validationMsg").textContent = "";
    document.getElementById("resultsSection").classList.add("hidden");
    updateCount();
  });

  document.getElementById("analyzeForm").addEventListener("submit", handleAnalyzeSubmit);

  let searchTimer = null;
  document.getElementById("historySearch").addEventListener("input", (e) => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => {
      state.historySearch = e.target.value;
      state.historyPage = 1;
      loadHistory();
    }, 250);
  });
  document.getElementById("historyVerdict").addEventListener("change", (e) => {
    state.historyVerdict = e.target.value;
    state.historyPage = 1;
    loadHistory();
  });
  document.getElementById("historyRisk").addEventListener("change", (e) => {
    state.historyRisk = e.target.value;
    state.historyPage = 1;
    loadHistory();
  });
  document.getElementById("refreshHistoryBtn").addEventListener("click", loadHistory);
  document.getElementById("prevPageBtn").addEventListener("click", () => {
    if (state.historyPage > 1) {
      state.historyPage -= 1;
      loadHistory();
    }
  });
  document.getElementById("nextPageBtn").addEventListener("click", () => {
    state.historyPage += 1;
    loadHistory();
  });

  document.getElementById("refreshAnalyticsBtn").addEventListener("click", loadAnalytics);

  document.getElementById("modalCloseBtn").addEventListener("click", closeModal);
  document.getElementById("modalBackdrop").addEventListener("click", closeModal);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeModal();
  });
}

async function init() {
  bindEvents();
  await Promise.all([loadHealth(), loadModelInfo(), loadDashboard()]);
}

document.addEventListener("DOMContentLoaded", init);
