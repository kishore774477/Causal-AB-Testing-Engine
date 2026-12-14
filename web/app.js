const API = "";

document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
  });
});

function metric(label, value, cls) {
  return `<div class="metric ${cls || ""}"><div class="v">${value}</div><div class="k">${label}</div></div>`;
}

function pct(x) { return (x * 100).toFixed(1) + "%"; }

// ---------- Sequential testing ----------
async function loadSequential(K) {
  const res = await fetch(`${API}/api/sequential/demo?K=${K}&n_trials=4000`);
  const data = await res.json();
  const el = document.getElementById("seq-metrics");
  el.innerHTML =
    metric("Naive peeking false-positive rate", pct(data.naive_false_positive_rate), "bad") +
    metric("O'Brien-Fleming corrected rate", pct(data.corrected_false_positive_rate), "good") +
    metric("Target alpha", pct(data.alpha), "") +
    metric("Calibrated boundary constant", data.obf_constant.toFixed(3), "");
  drawSeqChart(data.boundaries, data.K);
}

function drawSeqChart(boundaries, K) {
  const svg = document.getElementById("seq-chart");
  const W = 760, H = 320, pad = 40;
  const maxB = Math.max(...boundaries, 2.2);
  const x = k => pad + (k - 1) / (K - 1) * (W - 2 * pad);
  const y = v => H - pad - (v / maxB) * (H - 2 * pad);
  let path = boundaries.map((b, i) => `${i === 0 ? "M" : "L"}${x(i + 1)},${y(b)}`).join(" ");
  let flatPath = boundaries.map((_, i) => `${i === 0 ? "M" : "L"}${x(i + 1)},${y(1.96)}`).join(" ");
  svg.innerHTML = `
    <path d="${path}" fill="none" stroke="#5fd0a0" stroke-width="2"></path>
    <path d="${flatPath}" fill="none" stroke="#e8613d" stroke-width="2" stroke-dasharray="5,4"></path>
    ${boundaries.map((b, i) => `<circle cx="${x(i + 1)}" cy="${y(b)}" r="3" fill="#5fd0a0"></circle>`).join("")}
    <text x="${pad}" y="20" fill="#8a96a3" font-size="12">green = O'Brien-Fleming boundary, red dashed = fixed 1.96 threshold</text>
    <text x="${W / 2}" y="${H - 8}" fill="#8a96a3" font-size="12" text-anchor="middle">look number (1..K)</text>
  `;
}

document.getElementById("seq-run").addEventListener("click", () => {
  const K = parseInt(document.getElementById("seq-k").value, 10) || 10;
  loadSequential(K);
});

// ---------- CUPED ----------
async function loadCuped() {
  const res = await fetch(`${API}/api/cuped/demo`);
  const data = await res.json();
  const el = document.getElementById("cuped-metrics");
  el.innerHTML =
    metric("Measured variance reduction", pct(data.measured_variance_reduction), "good") +
    metric("Theoretical (1 - rho²)", pct(data.theoretical_variance_reduction), "") +
    metric("CI width: raw", data.ci_width_raw.toFixed(3), "bad") +
    metric("CI width: CUPED-adjusted", data.ci_width_adjusted.toFixed(3), "good") +
    metric("Samples needed: raw", Math.ceil(data.samples_needed_raw), "bad") +
    metric("Samples needed: adjusted", Math.ceil(data.samples_needed_adjusted), "good");
  drawCupedChart(data);
}

function drawCupedChart(data) {
  const svg = document.getElementById("cuped-chart");
  const W = 760, H = 160, padLeft = 130, padRight = 30;
  const maxW = Math.max(data.ci_width_raw, data.ci_width_adjusted) * 1.3;
  const plotWidth = W - padLeft - padRight;
  const scale = v => (v / maxW) * plotWidth;
  const rows = [
    { label: "Raw", diff: data.raw.diff, width: data.ci_width_raw, y: 50, color: "#e8613d" },
    { label: "CUPED-adjusted", diff: data.adjusted.diff, width: data.ci_width_adjusted, y: 110, color: "#5fd0a0" },
  ];
  const center = padLeft + plotWidth / 2;
  svg.innerHTML = rows.map(r => `
    <line x1="${center - scale(r.width) / 2}" y1="${r.y}" x2="${center + scale(r.width) / 2}" y2="${r.y}" stroke="${r.color}" stroke-width="4"></line>
    <circle cx="${center}" cy="${r.y}" r="4" fill="${r.color}"></circle>
    <text x="${padLeft - 12}" y="${r.y + 4}" fill="#e4e9ef" font-size="12" text-anchor="end">${r.label}</text>
  `).join("") + `<line x1="${center}" y1="20" x2="${center}" y2="140" stroke="#2d3846" stroke-dasharray="3,3"></line>`;
}

// ---------- Uplift ----------
async function loadUplift() {
  const res = await fetch(`${API}/api/uplift/demo`);
  const data = await res.json();
  const el = document.getElementById("uplift-metrics");
  el.innerHTML =
    metric("T-learner corr. with truth", data.t_learner_corr_with_truth.toFixed(4), "good") +
    metric("X-learner corr. with truth", data.x_learner_corr_with_truth.toFixed(4), "good") +
    metric("T-learner AUUC", data.t_learner_auuc.toFixed(3), "") +
    metric("X-learner AUUC", data.x_learner_auuc.toFixed(3), "") +
    metric("Max |T − X| difference", data.max_abs_diff_t_vs_x.toExponential(2), "mid");
  const table = document.getElementById("uplift-table");
  table.innerHTML = "<tr><th>True effect</th><th>T-learner</th><th>X-learner</th></tr>" +
    data.sample_predictions.map(r =>
      `<tr><td>${r.true_tau.toFixed(3)}</td><td>${r.t_learner.toFixed(3)}</td><td>${r.x_learner.toFixed(3)}</td></tr>`
    ).join("");
  document.getElementById("uplift-note").innerText =
    "With a linear base learner, the X-learner is algebraically identical to the T-learner (verified above, " +
    "and in tests/test_uplift.py) — subtracting one OLS fit's predictions before refitting another OLS model " +
    "just shifts its intercept/slope by the same amount. The X-learner's usual edge over the T-learner needs " +
    "a nonlinear base learner (trees, etc.) to break that identity.";
}

// ---------- DAG ----------
function renderDag(svgId, edges, treatment, outcome, adjustmentSet) {
  const svg = document.getElementById(svgId);
  const nodes = [...new Set(edges.flatMap(e => e))];
  const W = 700, H = svg.id === "dag-svg" ? 280 : 140;
  const cx = W / 2, cy = H / 2, r = Math.min(W, H) / 2 - 50;
  const pos = {};
  nodes.forEach((n, i) => {
    const angle = (2 * Math.PI * i) / nodes.length - Math.PI / 2;
    pos[n] = [cx + r * Math.cos(angle), cy + r * Math.sin(angle)];
  });
  const defs = svgId === "dag-svg" ? "" :
    `<defs><marker id="arrow${svgId}" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto">
      <path d="M0,0 L6,3 L0,6 Z" fill="#8a96a3"></path></marker></defs>`;
  const markerRef = svgId === "dag-svg" ? "url(#arrow)" : `url(#arrow${svgId})`;
  const edgeLines = edges.map(([a, b]) => {
    const [x1, y1] = pos[a], [x2, y2] = pos[b];
    const dx = x2 - x1, dy = y2 - y1, len = Math.hypot(dx, dy);
    const ux = dx / len, uy = dy / len;
    const x2s = x2 - ux * 22, y2s = y2 - uy * 22;
    const x1s = x1 + ux * 22, y1s = y1 + uy * 22;
    return `<line x1="${x1s}" y1="${y1s}" x2="${x2s}" y2="${y2s}" stroke="#8a96a3" stroke-width="1.5" marker-end="${markerRef}"></line>`;
  }).join("");
  const nodeCircles = nodes.map(n => {
    const [x, y] = pos[n];
    let cls = "dag-node";
    if (n === treatment) cls += " treatment";
    if (n === outcome) cls += " outcome";
    if (adjustmentSet.includes(n)) cls += " adjusted";
    return `<circle class="${cls}" cx="${x}" cy="${y}" r="22" stroke-width="2"></circle>
            <text class="dag-label" x="${x}" y="${y}">${n}</text>`;
  }).join("");
  svg.innerHTML = defs + edgeLines + nodeCircles;
}

async function loadDagExamples() {
  const res = await fetch(`${API}/api/dag/examples`);
  const examples = await res.json();
  const el = document.getElementById("dag-examples");
  el.innerHTML = Object.entries(examples).map(([name, ex]) => {
    const validRes = ex.valid_adjustment_result;
    const invalidRes = ex.invalid_adjustment_result;
    const svgId = `dag-ex-${name}`;
    return `
      <div style="margin-bottom:18px; border-bottom:1px solid var(--border); padding-bottom:14px;">
        <strong>${name.toUpperCase()}</strong> — <span class="hint">${ex.description}</span>
        <div>Adjustment ${JSON.stringify(ex.valid_adjustment)} →
          <span class="${validRes.valid ? "valid" : "invalid"}">${validRes.valid ? "VALID" : "INVALID"}</span>
          ${invalidRes ? ` &nbsp;|&nbsp; Adjustment ${JSON.stringify(ex.invalid_adjustment)} → <span class="${invalidRes.valid ? "valid" : "invalid"}">${invalidRes.valid ? "VALID" : "INVALID"}</span>` : ""}
        </div>
        <svg id="${svgId}" viewBox="0 0 700 140" width="100%" height="140"></svg>
      </div>`;
  }).join("");
  Object.entries(examples).forEach(([name, ex]) => {
    renderDag(`dag-ex-${name}`, ex.edges, ex.treatment, ex.outcome, ex.valid_adjustment);
  });
}

function parseEdges(text) {
  return text.split("\n").map(l => l.trim()).filter(Boolean).map(l => {
    const [p, c] = l.split(">").map(s => s.trim());
    return [p, c];
  });
}

function refreshDagCheckboxes() {
  const edges = parseEdges(document.getElementById("dag-edges").value);
  const treatment = document.getElementById("dag-treatment").value.trim();
  const outcome = document.getElementById("dag-outcome").value.trim();
  const nodes = [...new Set(edges.flatMap(e => e))].filter(n => n !== treatment && n !== outcome);
  document.getElementById("dag-checkboxes").innerHTML = nodes.map(n =>
    `<label class="chk"><input type="checkbox" value="${n}" class="dag-adj-chk"> ${n}</label>`
  ).join("");
  renderDag("dag-svg", edges, treatment, outcome, []);
}

async function checkDag() {
  const edges = parseEdges(document.getElementById("dag-edges").value);
  const treatment = document.getElementById("dag-treatment").value.trim();
  const outcome = document.getElementById("dag-outcome").value.trim();
  const adjustment_set = [...document.querySelectorAll(".dag-adj-chk:checked")].map(c => c.value);
  const res = await fetch(`${API}/api/dag/check`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      edges: edges.map(([parent, child]) => ({ parent, child })),
      treatment, outcome, adjustment_set,
    }),
  });
  const data = await res.json();
  const resultEl = document.getElementById("dag-result");
  if (res.status !== 200) {
    resultEl.innerHTML = `<span class="invalid">${data.detail}</span>`;
    return;
  }
  resultEl.innerHTML = `<span class="${data.valid ? "valid" : "invalid"}">${data.valid ? "VALID" : "INVALID"}</span> — ${data.reason}`;
  renderDag("dag-svg", edges, treatment, outcome, adjustment_set);
}

["dag-edges", "dag-treatment", "dag-outcome"].forEach(id =>
  document.getElementById(id).addEventListener("input", refreshDagCheckboxes)
);
document.getElementById("dag-check").addEventListener("click", checkDag);

// ---------- init ----------
loadSequential(10);
loadCuped();
loadUplift();
loadDagExamples();
refreshDagCheckboxes();
