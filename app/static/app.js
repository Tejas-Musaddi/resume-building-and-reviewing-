import { ClientRankingEngine } from "./engine.js";

const state = {
  jobs: [],
  resumes: [],
  learnedWeights: null,
  backendOnline: false,
  clientEngine: null,
};

const $ = (id) => document.getElementById(id);

function initTabs() {
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(`tab-${btn.dataset.tab}`).classList.add("active");
      if (btn.dataset.tab === "evaluation") {
        loadEvaluation();
      }
    });
  });
}

function bindWeightSliders() {
  const pairs = [
    ["wSkill", "wSkillVal"],
    ["wLsa", "wLsaVal"],
    ["wBm25", "wBm25Val"],
    ["wExp", "wExpVal"],
    ["wEdu", "wEduVal"],
  ];
  pairs.forEach(([inputId, valId]) => {
    $(inputId).addEventListener("input", () => {
      $(valId).textContent = Number($(inputId).value).toFixed(2);
    });
  });

  $("modeSelect").addEventListener("change", () => {
    const mode = $("modeSelect").value;
    $("weightControls").style.opacity = mode === "hybrid" ? "1" : "0.45";
  });
}

async function detectBackendOrInitStatic() {
  try {
    const res = await fetch("/api/health", { cache: "no-store" });
    if (res.ok && res.headers.get("content-type")?.includes("application/json")) {
      const healthRes = await res.json();
      state.backendOnline = true;
      return healthRes;
    }
  } catch {
    // Fallback to static browser engine (GitHub Pages mode)
  }

  state.backendOnline = false;
  if (!state.clientEngine) {
    const bundle = await fetch("./data/static_bundle.json").then((r) => r.json());
    state.clientEngine = new ClientRankingEngine(bundle);
  }
  return {
    status: "ok",
    jobs_count: state.clientEngine.jobs.length,
    resumes_count: state.clientEngine.resumes.length,
    learned_weights: state.clientEngine.learnedWeights,
  };
}

async function loadInitialData() {
  const healthRes = await detectBackendOrInitStatic();

  if (state.backendOnline) {
    const [jobsRes, resumesRes] = await Promise.all([
      fetch("/api/jobs").then((r) => r.json()),
      fetch("/api/resumes").then((r) => r.json()),
    ]);
    state.jobs = jobsRes.jobs || [];
    state.resumes = resumesRes.resumes || [];
  } else {
    state.jobs = state.clientEngine.jobs;
    state.resumes = state.clientEngine.resumes;
  }

  state.learnedWeights = healthRes.learned_weights;
  const runtimeBadge = state.backendOnline ? "FastAPI Live Backend" : "Browser DS Engine (GitHub Pages)";

  $("headerStats").innerHTML = `
    <span class="pill">${healthRes.jobs_count} Benchmark Jobs</span>
    <span class="pill">${healthRes.resumes_count} Indexed Resumes</span>
    <span class="pill">${runtimeBadge}</span>
  `;

  const sel = $("jobSelect");
  const prevVal = sel.value;
  sel.innerHTML = state.jobs
    .map((j) => `<option value="${j.id}">${j.id}: ${j.title} (${j.min_experience}+ yrs)</option>`)
    .join("");
  if (prevVal && state.jobs.some((j) => j.id === prevVal)) {
    sel.value = prevVal;
  }

  renderPool(state.resumes);
  await runRanking();
}

function renderJobSummary(job) {
  const reqChips = (job.required_skills || [])
    .map((s) => `<span class="chip req">${s}</span>`)
    .join("");
  const prefChips = (job.preferred_skills || [])
    .map((s) => `<span class="chip">${s}</span>`)
    .join("");

  $("jobSummaryCard").innerHTML = `
    <div class="card-header-row" style="margin-bottom:6px">
      <h3>${job.title}</h3>
      <span class="pill">${job.min_experience}+ yrs &middot; ${job.education_required}</span>
    </div>
    <p class="muted" style="margin:0 0 8px">${job.description}</p>
    <div style="font-size:0.78rem;color:var(--muted)">Required Skills:</div>
    <div class="chips">${reqChips || '<span class="chip">Auto-detected</span>'}</div>
    ${prefChips ? `<div style="font-size:0.78rem;color:var(--muted);margin-top:8px">Preferred Skills:</div><div class="chips">${prefChips}</div>` : ""}
  `;
}

async function runRanking() {
  const customDesc = $("customDesc").value.trim();
  const mode = $("modeSelect").value;
  const topK = Number($("topKInput").value) || 10;

  const payload = {
    mode,
    top_k: topK,
    weights: {
      skill_score: Number($("wSkill").value),
      semantic_lsa_score: Number($("wLsa").value),
      bm25_score: Number($("wBm25").value),
      experience_score: Number($("wExp").value),
      education_score: Number($("wEdu").value),
    },
  };

  if (customDesc) {
    payload.job_title = $("customTitle").value.trim() || "Custom Job Role";
    payload.job_description = customDesc;
    const minExp = $("customMinExp").value;
    if (minExp !== "") payload.min_experience = Number(minExp);
    const rawSkills = $("customSkills").value.trim();
    if (rawSkills) {
      payload.required_skills = rawSkills.split(",").map((s) => s.trim()).filter(Boolean);
    }
  } else {
    payload.job_id = $("jobSelect").value;
  }

  let data;
  if (state.backendOnline) {
    const res = await fetch("/api/rank", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    data = await res.json();
    if (!res.ok) {
      alert(data.detail || "Ranking failed");
      return;
    }
  } else {
    data = state.clientEngine.rank(payload);
  }

  renderJobSummary(data.job);
  renderRankedResults(data.results);
}

function renderRankedResults(results) {
  const list = $("rankedList");
  if (!results.length) {
    list.innerHTML = `<div class="card">No resumes matched.</div>`;
    return;
  }

  list.innerHTML = results
    .map((item) => {
      const pct = item.match_percentage;
      const scoreClass = pct >= 70 ? "" : pct >= 45 ? "mid" : "low";
      const f = item.features;
      const sa = item.skill_analysis;
      const matched = (sa.matched_required || []).map((s) => `<span class="chip match">${s}</span>`).join("");
      const partial = (sa.partial_required || []).map((s) => `<span class="chip partial">~${s}</span>`).join("");
      const missing = (sa.missing_required || []).map((s) => `<span class="chip miss">-${s}</span>`).join("");
      const gtBadge =
        item.ground_truth_relevance !== undefined
          ? `<span class="pill">GT Rel: ${item.ground_truth_relevance}/3</span>`
          : "";

      return `
        <article class="candidate-card">
          <div class="candidate-top">
            <div>
              <div class="candidate-title">
                <span class="rank-badge">#${item.rank}</span>
                <div>
                  <div class="candidate-name">${item.name} ${gtBadge}</div>
                  <div class="candidate-meta">${item.current_role} &middot; ${item.years_experience} yrs exp &middot; ${item.education}</div>
                </div>
              </div>
            </div>
            <div class="score-box">
              <div class="score-num ${scoreClass}">${pct.toFixed(1)}%</div>
              <div class="score-bar-track"><div class="score-bar-fill" style="width:${Math.min(100, pct)}%"></div></div>
            </div>
          </div>

          <div class="signals-grid">
            <div class="signal-pill"><span>Skill Fit</span><strong>${(f.skill_score * 100).toFixed(0)}%</strong></div>
            <div class="signal-pill"><span>LSA Semantic</span><strong>${(f.semantic_lsa_score * 100).toFixed(0)}%</strong></div>
            <div class="signal-pill"><span>BM25 Lexical</span><strong>${(f.bm25_score * 100).toFixed(0)}%</strong></div>
            <div class="signal-pill"><span>Experience</span><strong>${(f.experience_score * 100).toFixed(0)}%</strong></div>
            <div class="signal-pill"><span>Education</span><strong>${(f.education_score * 100).toFixed(0)}%</strong></div>
          </div>

          <p class="explanation">${item.explanation}</p>
          <div class="chips">${matched}${partial}${missing}</div>
        </article>
      `;
    })
    .join("");
}

async function loadEvaluation() {
  const data = state.backendOnline
    ? await fetch("/api/evaluate").then((r) => r.json())
    : state.clientEngine.benchmark;
  const models = data.models || {};
  const entries = Object.entries(models);

  const rowsHtml = entries
    .map(([name, m]) => {
      const hl = name.includes("Hybrid") || name.includes("Learned") ? 'class="highlight-row"' : "";
      return `
        <tr ${hl}>
          <td><strong>${name}</strong></td>
          <td>${m["P@3"].toFixed(4)}</td>
          <td>${m["P@5"].toFixed(4)}</td>
          <td>${m["R@5"].toFixed(4)}</td>
          <td>${m["NDCG@5"].toFixed(4)}</td>
          <td>${m["NDCG@10"].toFixed(4)}</td>
          <td>${m["MAP"].toFixed(4)}</td>
          <td>${m["MRR"].toFixed(4)}</td>
        </tr>
      `;
    })
    .join("");

  $("evalTableWrap").innerHTML = `
    <table>
      <thead>
        <tr>
          <th>Model</th>
          <th>P@3</th>
          <th>P@5</th>
          <th>R@5</th>
          <th>NDCG@5</th>
          <th>NDCG@10</th>
          <th>MAP</th>
          <th>MRR</th>
        </tr>
      </thead>
      <tbody>${rowsHtml}</tbody>
    </table>
  `;

  renderGroupedBarSvg("evalChartSvg", entries);
  renderWeightsSvg("learnedWeightsChart", data.learned_weights || {});
}

function renderGroupedBarSvg(containerId, entries) {
  const width = 560;
  const height = 270;
  const padL = 165;
  const padR = 30;
  const barAreaW = width - padL - padR;
  const rowH = 38;

  const bars = entries
    .map(([label, m], i) => {
      const y = 20 + i * rowH;
      const ndcgW = Math.round(m["NDCG@5"] * barAreaW);
      const mapW = Math.round(m["MAP"] * barAreaW);
      return `
        <text x="8" y="${y + 13}" fill="#cbd5f5" font-size="11">${label}</text>
        <rect x="${padL}" y="${y}" width="${ndcgW}" height="10" rx="4" fill="#4f8cff" />
        <text x="${padL + ndcgW + 6}" y="${y + 9}" fill="#93c5fd" font-size="10">${m["NDCG@5"].toFixed(3)}</text>
        <rect x="${padL}" y="${y + 13}" width="${mapW}" height="10" rx="4" fill="#22d3ee" />
        <text x="${padL + mapW + 6}" y="${y + 22}" fill="#67e8f9" font-size="10">${m["MAP"].toFixed(3)}</text>
      `;
    })
    .join("");

  $(containerId).innerHTML = `
    <svg viewBox="0 0 ${width} ${height}" width="100%" height="${height}">
      <rect x="${padL}" y="2" width="10" height="10" rx="2" fill="#4f8cff" />
      <text x="${padL + 15}" y="11" fill="#9aa8cc" font-size="11">NDCG@5</text>
      <rect x="${padL + 80}" y="2" width="10" height="10" rx="2" fill="#22d3ee" />
      <text x="${padL + 95}" y="11" fill="#9aa8cc" font-size="11">MAP</text>
      ${bars}
    </svg>
  `;
}

function renderWeightsSvg(containerId, weights) {
  const items = Object.entries(weights);
  const width = 480;
  const height = 240;
  const padL = 145;
  const barW = 270;

  const bars = items
    .map(([k, v], i) => {
      const y = 22 + i * 40;
      const w = Math.round(v * barW * 1.4);
      return `
        <text x="8" y="${y + 15}" fill="#cbd5f5" font-size="12">${k}</text>
        <rect x="${padL}" y="${y + 3}" width="${Math.min(barW, w)}" height="16" rx="5" fill="#22c55e" />
        <text x="${padL + Math.min(barW, w) + 8}" y="${y + 15}" fill="#86efac" font-size="11">${(v * 100).toFixed(1)}%</text>
      `;
    })
    .join("");

  $(containerId).innerHTML = `<svg viewBox="0 0 ${width} ${height}" width="100%" height="${height}">${bars}</svg>`;
}

function renderPool(resumes) {
  $("poolCount").textContent = resumes.length;
  $("candidatePoolList").innerHTML = resumes
    .map(
      (r) => `
      <div class="pool-item">
        <div class="card-header-row" style="margin-bottom:4px">
          <strong>${r.name} <span class="muted">(${r.id})</span></strong>
          <span class="pill">${r.years_experience} yrs &middot; ${r.education}</span>
        </div>
        <div class="muted" style="margin-bottom:6px">${r.current_role}</div>
        <div class="chips">${(r.skills || []).map((s) => `<span class="chip">${s}</span>`).join("")}</div>
      </div>
    `
    )
    .join("");
}

function bindPoolEvents() {
  $("poolSearch").addEventListener("input", () => {
    const q = $("poolSearch").value.trim().toLowerCase();
    const filtered = state.resumes.filter(
      (r) =>
        r.name.toLowerCase().includes(q) ||
        (r.current_role || "").toLowerCase().includes(q) ||
        (r.skills || []).some((s) => s.toLowerCase().includes(q))
    );
    renderPool(filtered);
  });

  $("uploadForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fileInput = $("uploadFile");
    if (!fileInput.files.length) return;
    const file = fileInput.files[0];

    if (state.backendOnline) {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("name", $("uploadName").value);
      fd.append("current_role", $("uploadRole").value);
      const res = await fetch("/api/resumes/upload", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) {
        $("uploadStatus").textContent = `Error: ${data.detail}`;
        return;
      }
      $("uploadStatus").textContent = `Uploaded & indexed ${data.resume.name} (${data.resume.skills.length} skills extracted).`;
    } else {
      const ext = file.name.split(".").pop().toLowerCase();
      if (!["txt", "md"].includes(ext)) {
        $("uploadStatus").textContent = "In static GitHub Pages mode, upload .txt/.md files or paste text below (run local FastAPI for .pdf/.docx).";
        return;
      }
      const text = await file.text();
      const inferredName = $("uploadName").value.trim() || file.name.replace(/\.[^.]+$/, "").replace(/[_-]+/g, " ");
      const added = state.clientEngine.addTextResume({
        name: inferredName,
        current_role: $("uploadRole").value,
        text,
      });
      $("uploadStatus").textContent = `Indexed ${added.name} in browser (${added.skills.length} skills extracted).`;
    }

    $("uploadForm").reset();
    await loadInitialData();
  });

  $("pasteForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (state.backendOnline) {
      const res = await fetch("/api/resumes/text", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: $("pasteName").value,
          current_role: $("pasteRole").value,
          text: $("pasteText").value,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        $("uploadStatus").textContent = `Error: ${data.detail}`;
        return;
      }
      $("uploadStatus").textContent = `Added & indexed ${data.resume.name} (${data.resume.skills.length} skills extracted).`;
    } else {
      const added = state.clientEngine.addTextResume({
        name: $("pasteName").value,
        current_role: $("pasteRole").value,
        text: $("pasteText").value,
      });
      $("uploadStatus").textContent = `Added & indexed ${added.name} in browser (${added.skills.length} skills extracted).`;
    }
    $("pasteForm").reset();
    await loadInitialData();
  });
}

document.addEventListener("DOMContentLoaded", () => {
  initTabs();
  bindWeightSliders();
  bindPoolEvents();
  $("runRankBtn").addEventListener("click", runRanking);
  $("jobSelect").addEventListener("change", () => {
    $("customDesc").value = "";
    runRanking();
  });
  $("refreshEvalBtn").addEventListener("click", loadEvaluation);
  loadInitialData();
});
