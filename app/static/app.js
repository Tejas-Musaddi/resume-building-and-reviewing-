import { ClientRankingEngine } from "./engine.js";

const $ = (id) => document.getElementById(id);

function esc(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

const state = {
  backendOnline: false,
  clientEngine: null,
  jobs: [],
  resumes: [],
  applications: [],
  taxonomySkills: [],
  learnedWeights: null,
  defaultWeights: null,
  session: null,
  authRole: "candidate",
  authMode: "login",
  activeView: "auth",
  activeCandTab: "cand-overview",
  activeHrTab: "hr-requests",
  selectedCompareIds: new Set(),
  demo: {
    role: "candidate",
    page: 0,
    candRole: "Machine Learning & NLP Engineer",
    candSummary: "Applied ML Engineer specializing in semantic search, document ranking, and production NLP microservices.",
    candSkills: ["python", "pytorch", "nlp", "transformers", "huggingface", "information retrieval", "fastapi", "docker"],
    candTestJobId: "JOB-002",
    candTestResult: null,
    candFinderResults: null,
    simulatedApps: [],
    hrRequests: [],
    hrCompareIds: new Set(),
    hrRankJobId: "JOB-002",
    hrRankMode: "hybrid",
    hrSkillWeight: 0.42,
    hrRankResults: null,
    evalData: null,
  },
  builder: {
    resume_id: null,
    name: "Priya Nair",
    current_role: "Machine Learning & NLP Engineer",
    email: "priya.nair@demo.ai",
    years_experience: 4,
    education: "masters",
    degree_detail: "M.Tech in Computer Science (AI Specialization)",
    summary: "Applied ML Engineer specializing in semantic search, document ranking, and production NLP microservices.",
    experiences: [
      {
        title: "ML Engineer",
        company: "QueryCraft",
        period: "2023-2026",
        bullets: "Fine-tuned BERT and sentence transformers with PyTorch and HuggingFace for information retrieval (+24% NDCG@5); deployed FastAPI microservices with Qdrant vector databases on AWS and Kubernetes.",
      },
      {
        title: "Junior ML Scientist",
        company: "DataWeave Labs",
        period: "2022-2023",
        bullets: "Built text classification and NER pipelines using Deep Learning, Python, and Docker.",
      },
    ],
    projects: "Built an end-to-end Hybrid BM25 + LSA Resume Ranking Engine achieving 0.99 NDCG@5.",
    skills: ["python", "pytorch", "nlp", "transformers", "huggingface", "information retrieval", "fastapi", "docker", "kubernetes", "aws", "vector databases", "deep learning"],
  },
};

function showToast(msg) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => el.classList.add("hidden"), 3200);
}

// ============================================================================
// BACKEND DETECTION & INITIALIZATION
// ============================================================================
async function initRuntime() {
  let healthRes = null;
  try {
    const res = await fetch("/api/health", { cache: "no-store" });
    if (res.ok && res.headers.get("content-type")?.includes("application/json")) {
      healthRes = await res.json();
      state.backendOnline = true;
    }
  } catch {
    state.backendOnline = false;
  }

  if (!state.backendOnline) {
    const bundle = await fetch("./data/static_bundle.json").then((r) => r.json());
    state.clientEngine = new ClientRankingEngine(bundle);
    healthRes = {
      jobs_count: state.clientEngine.jobs.length,
      resumes_count: state.clientEngine.resumes.length,
      default_weights: state.clientEngine.defaultWeights,
      learned_weights: state.clientEngine.learnedWeights,
    };
  }

  state.defaultWeights = healthRes.default_weights;
  state.learnedWeights = healthRes.learned_weights;
  $("runtimePill").textContent = state.backendOnline
    ? "FastAPI Live Backend"
    : "Static Browser DS Engine";

  await refreshData();
  initBuilderForm();

  // Regular login-first behavior: restore session only if logged in during this browser tab session
  const savedSession = sessionStorage.getItem("tp_session");
  if (savedSession) {
    try {
      const parsed = JSON.parse(savedSession);
      if (parsed?.user?.role) {
        await enterPortalWithSession(parsed, null, true);
        return;
      }
    } catch {
      sessionStorage.removeItem("tp_session");
    }
  }
  switchView("auth");
}

async function refreshData() {
  if (state.backendOnline) {
    const [jobsRes, resumesRes, appsRes, taxRes] = await Promise.all([
      fetch("/api/jobs").then((r) => r.json()),
      fetch("/api/resumes").then((r) => r.json()),
      fetch("/api/applications").then((r) => r.json()),
      fetch("/api/taxonomy").then((r) => r.json()),
    ]);
    state.jobs = jobsRes.jobs || [];
    state.resumes = resumesRes.resumes || [];
    state.applications = appsRes.applications || [];
    state.taxonomySkills = (taxRes.skills || []).map((s) => s.name);
  } else {
    state.jobs = state.clientEngine.jobs;
    state.resumes = state.clientEngine.resumes;
    state.applications = state.clientEngine.getApplications().applications;
    state.taxonomySkills = Object.keys(state.clientEngine.skillTaxonomy);
  }

  populateJobSelects();
  populateSkillSuggestions();
  renderPool(state.resumes);
  updateBadges();
}

function populateJobSelects() {
  const optionsHtml = state.jobs
    .map((j) => `<option value="${esc(j.id)}">${esc(j.id)}: ${esc(j.title)} (${esc(j.min_experience)}+ yrs)</option>`)
    .join("");

  ["jobSelect", "rtJobSelect", "dsaHeapJobSel", "dsaMergeJobSel"].forEach((id) => {
    const el = $(id);
    if (!el) return;
    const prev = el.value;
    el.innerHTML = optionsHtml;
    if (prev && state.jobs.some((j) => j.id === prev)) el.value = prev;
  });

  const filterHtml = `<option value="">All Open Roles</option>` + state.jobs
    .map((j) => `<option value="${esc(j.id)}">${esc(j.id)}: ${esc(j.title)}</option>`)
    .join("");
  ["hrReqJobFilter", "hrShortJobFilter"].forEach((id) => {
    const el = $(id);
    const prev = el.value;
    el.innerHTML = filterHtml;
    if (prev) el.value = prev;
  });
}

function populateSkillSuggestions() {
  const graphSel = $("dsaGraphSkillSel");
  if (graphSel && state.taxonomySkills.length) {
    const prev = graphSel.value || "python";
    graphSel.innerHTML = [...state.taxonomySkills]
      .sort()
      .map((s) => `<option value="${esc(s)}">${esc(s)}</option>`)
      .join("");
    if (state.taxonomySkills.includes(prev)) graphSel.value = prev;
  }

  const popular = [
    "python", "sql", "machine learning", "pytorch", "transformers", "llm",
    "nlp", "fastapi", "react", "typescript", "docker", "kubernetes", "aws",
    "apache spark", "tableau", "scikit-learn", "postgresql", "a/b testing",
  ];
  $("rbSuggestedSkills").innerHTML = popular
    .map((s) => `<button type="button" class="chip clickable" data-add-skill="${esc(s)}">+ ${esc(s)}</button>`)
    .join("");

  $("rbSuggestedSkills").querySelectorAll("[data-add-skill]").forEach((btn) => {
    btn.addEventListener("click", () => addBuilderSkill(btn.dataset.addSkill));
  });
}

function updateBadges() {
  const pending = state.applications.filter((a) => a.status === "pending").length;
  const shortCount = state.applications.filter((a) => a.status === "shortlisted" || a.status === "interview").length;
  $("hrReqCount").textContent = String(pending || state.applications.length);
  $("hrShortCount").textContent = String(shortCount);

  if (state.session?.user?.role === "candidate") {
    const mine = getCandidateApplications();
    $("candAppCount").textContent = String(mine.length);
  }
}

// ============================================================================
// NAVIGATION & LOGIN-FIRST ACCESS GUARD
// ============================================================================
function switchView(viewName) {
  // Enforce login-first for full Candidate / HR workspaces
  if ((viewName === "candidate" || viewName === "hr") && !state.session?.user) {
    viewName = "auth";
    showToast("Please sign in first to open the portal.");
  }

  state.activeView = viewName;
  document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
  $(`view-${viewName}`).classList.add("active");

  renderTopbarState();
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function renderTopbarState() {
  const publicNav = $("publicNav");
  const wrap = $("topbarActions");
  const runtimeHtml = `<span class="runtime-pill" id="runtimePill">${esc(
    state.backendOnline ? "FastAPI Live Backend" : "Static Browser DS Engine"
  )}</span>`;

  if (state.session?.user) {
    publicNav.classList.add("hidden");
    const u = state.session.user;
    const portalLabel = u.role === "hr" ? "HR Portal" : "Candidate Portal";
    wrap.innerHTML = `
      ${runtimeHtml}
      <button class="btn-glass btn-sm" id="topReplayDemoBtn" type="button">Interactive Demo</button>
      <button class="btn-glass btn-sm" id="switchPortalQuickBtn" type="button">${esc(portalLabel)}: ${esc(u.name)}</button>
      <button class="btn-ice btn-sm" id="logoutBtn" type="button">Sign Out</button>
    `;
    $("topReplayDemoBtn").addEventListener("click", () => startInteractiveDemo(u.role, 0));
    $("switchPortalQuickBtn").addEventListener("click", () => {
      switchView(u.role === "hr" ? "hr" : "candidate");
    });
    $("logoutBtn").addEventListener("click", () => {
      state.session = null;
      sessionStorage.removeItem("tp_session");
      switchView("auth");
      showToast("Signed out.");
    });
  } else {
    publicNav.classList.remove("hidden");
    $("navLoginBtn").classList.toggle("active", state.activeView === "auth");
    $("navCandDemoBtn").classList.toggle("active", state.activeView === "demo" && state.demo.role === "candidate");
    $("navHrDemoBtn").classList.toggle("active", state.activeView === "demo" && state.demo.role === "hr");
    wrap.innerHTML = runtimeHtml;
  }
}

// ============================================================================
// PAGE-BY-PAGE INTERACTIVE DEMO WIZARD
// ============================================================================
const DEMO_PAGES = {
  candidate: [
    { num: "Page 01", title: "AI Resume Builder", subtitle: "Edit skills & summary live and watch the ATS-formatted preview update instantly." },
    { num: "Page 02", title: "ATS Resume Tester", subtitle: "Score your demo resume against any real job description and inspect missing skills." },
    { num: "Page 03", title: "Best Job For You Finder", subtitle: "Rank all open roles for your profile and simulate a 1-click job application." },
    { num: "Page 04", title: "Applications & Portal Access", subtitle: "See your tracked application status and sign in to unlock your full workspace." },
  ],
  hr: [
    { num: "Page 01", title: "Candidate Requests Inbox", subtitle: "Triage incoming applicants with live Shortlist / Interview / Reject buttons." },
    { num: "Page 02", title: "Shortlisted & Compare", subtitle: "Filter finalists and compare 2-3 shortlisted candidates side-by-side." },
    { num: "Page 03", title: "AI Rank Studio", subtitle: "Switch models or adjust signal weight sliders to watch rankings adapt live." },
    { num: "Page 04", title: "IR Lab & Portal Access", subtitle: "Inspect precision/NDCG benchmarks and sign in to manage real hiring pipelines." },
  ],
};

function startInteractiveDemo(role, pageIdx = 0) {
  state.demo.role = role;
  state.demo.page = pageIdx;
  if (!state.demo.hrRequests.length) {
    state.demo.hrRequests = JSON.parse(JSON.stringify(state.applications));
  }
  switchView("demo");
  renderDemoWizard();
}

async function renderDemoWizard() {
  const { role, page } = state.demo;
  const pages = DEMO_PAGES[role];
  const cur = pages[page];

  $("demoPortalBadge").textContent = role === "hr" ? "Interactive Demo · HR / Company Portal" : "Interactive Demo · Candidate Portal";
  $("demoPortalBadge").className = role === "hr" ? "portal-badge accent-emerald" : "portal-badge";
  $("demoWizardTitle").textContent = `${cur.num}: ${cur.title}`;
  $("demoWizardSubtitle").textContent = cur.subtitle;
  $("demoSwitchRoleBtn").textContent = role === "hr" ? "Switch to Candidate Demo" : "Switch to HR Demo";
  $("demoEnterFullPortalBtn").textContent = role === "hr" ? "Sign In to Full HR Portal" : "Sign In to Full Candidate Portal";

  $("demoStepper").innerHTML = pages
    .map(
      (p, idx) => `
      <button type="button" class="demo-step-pill ${idx === page ? "active" : idx < page ? "done" : ""}" data-demo-step="${idx}">
        <strong>${p.num}</strong>
        <span>${esc(p.title)}</span>
      </button>
    `
    )
    .join("");

  $("demoStepper").querySelectorAll("[data-demo-step]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.demo.page = Number(btn.dataset.demoStep);
      renderDemoWizard();
    });
  });

  const pct = ((page + 1) / pages.length) * 100;
  $("demoProgressFill").style.width = `${pct}%`;
  $("demoPageCounter").textContent = `Page ${page + 1} of ${pages.length}`;
  $("demoPrevPageBtn").disabled = page === 0;
  $("demoPrevPageBtn").style.opacity = page === 0 ? "0.45" : "1";
  $("demoNextPageBtn").textContent = page === pages.length - 1 ? "Sign In to Full Portal \u2192" : "Next Page \u2192";

  if (role === "candidate") {
    await renderCandidateDemoPage(page);
  } else {
    await renderHrDemoPage(page);
  }
}

function getDemoCandidateResumeText() {
  const d = state.demo;
  return [
    `Priya Nair | ${d.candRole} | 4 years experience`,
    "Education: M.Tech in Computer Science (AI Specialization)",
    `Summary: ${d.candSummary}`,
    "Experience:",
    "- ML Engineer at QueryCraft (2023-2026): Fine-tuned BERT & sentence transformers (+24% NDCG@5) and deployed FastAPI microservices.",
    `Skills: ${d.candSkills.join(", ")}`,
  ].join("\n");
}

async function renderCandidateDemoPage(page) {
  const stage = $("demoPageStage");
  const d = state.demo;

  if (page === 0) {
    const quickSkills = ["vector databases", "kubernetes", "aws", "llm", "a/b testing", "sql", "scikit-learn"];
    stage.innerHTML = `
      <div class="builder-grid">
        <div class="glass-card">
          <h3>Try Editing Demo Candidate: Priya Nair</h3>
          <p class="muted">Modify the role, summary, or click skills below to see the ATS resume preview update live.</p>
          <div class="field">
            <label for="demoCandRoleInput">Target Role</label>
            <input id="demoCandRoleInput" type="text" value="${esc(d.candRole)}" />
          </div>
          <div class="field">
            <label for="demoCandSumInput">Professional Summary</label>
            <textarea id="demoCandSumInput" rows="3">${esc(d.candSummary)}</textarea>
          </div>
          <div class="field">
            <label>Active Skills (click &times; to remove)</label>
            <div class="chips" id="demoCandSkillChips">
              ${d.candSkills.map((s, i) => `<span class="chip match">${esc(s)} <button type="button" data-demo-rm-skill="${i}" style="background:none;border:none;color:inherit;cursor:pointer">&times;</button></span>`).join("")}
            </div>
          </div>
          <div class="field">
            <label>Try Adding Skills to Boost Match Score:</label>
            <div class="chips">
              ${quickSkills.map((s) => `<button type="button" class="chip clickable" data-demo-add-skill="${esc(s)}">+ ${esc(s)}</button>`).join("")}
            </div>
          </div>
        </div>
        <div class="glass-card">
          <div class="card-header-row"><h3>Live ATS Preview</h3><span class="pill">${d.candSkills.length} skills</span></div>
          <div class="resume-paper" id="demoResumePaper"></div>
        </div>
      </div>
    `;

    const refreshPreview = () => {
      $("demoResumePaper").innerHTML = `
        <h1>Priya Nair</h1>
        <div class="rp-sub">${esc(d.candRole)} &middot; priya.nair@demo.ai &middot; 4 yrs experience</div>
        <h4>Summary</h4><p>${esc(d.candSummary)}</p>
        <h4>Experience</h4><p><strong>ML Engineer</strong> &mdash; QueryCraft (2023-2026)<br/>Fine-tuned BERT &amp; sentence transformers (+24% NDCG@5) and deployed FastAPI microservices.</p>
        <h4>Education</h4><p>M.Tech in Computer Science (AI Specialization)</p>
        <h4>Technical Skills</h4><p>${esc(d.candSkills.join(" • "))}</p>
      `;
    };
    refreshPreview();

    $("demoCandRoleInput").addEventListener("input", (e) => {
      d.candRole = e.target.value;
      refreshPreview();
    });
    $("demoCandSumInput").addEventListener("input", (e) => {
      d.candSummary = e.target.value;
      refreshPreview();
    });
    stage.querySelectorAll("[data-demo-add-skill]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const s = btn.dataset.demoAddSkill;
        if (!d.candSkills.includes(s)) {
          d.candSkills.push(s);
          renderCandidateDemoPage(0);
        }
      });
    });
    stage.querySelectorAll("[data-demo-rm-skill]").forEach((btn) => {
      btn.addEventListener("click", () => {
        d.candSkills.splice(Number(btn.dataset.demoRmSkill), 1);
        renderCandidateDemoPage(0);
      });
    });
    return;
  }

  if (page === 1) {
    const runDemoTest = async () => {
      const text = getDemoCandidateResumeText();
      if (state.backendOnline) {
        const res = await fetch("/api/candidate/test-resume", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            resume_text: text,
            candidate_name: "Priya Nair",
            skills: d.candSkills,
            years_experience: 4,
            education: "masters",
            job_id: d.candTestJobId,
          }),
        });
        d.candTestResult = await res.json();
      } else {
        d.candTestResult = state.clientEngine.scoreResumeAgainstJob({
          resume_text: text,
          job: { job_id: d.candTestJobId },
          skills: d.candSkills,
          years_experience: 4,
          education: "masters",
          candidate_name: "Priya Nair",
        });
      }
    };

    if (!d.candTestResult || d.candTestResult.job.id !== d.candTestJobId) {
      await runDemoTest();
    }
    const r = d.candTestResult;
    const f = r.features;
    const sa = r.skill_analysis;
    stage.innerHTML = `
      <div class="studio-grid">
        <div class="glass-card">
          <h3>Test Demo Resume Against Any Role</h3>
          <p class="muted">Pick a benchmark role to see how your Page 1 edits affect your live ATS score.</p>
          <div class="field">
            <label for="demoTestJobSel">Target Job Role</label>
            <select id="demoTestJobSel">
              ${state.jobs.map((j) => `<option value="${esc(j.id)}" ${j.id === d.candTestJobId ? "selected" : ""}>${esc(j.id)}: ${esc(j.title)}</option>`).join("")}
            </select>
          </div>
          <button class="btn-ice" id="demoRunTestBtn" type="button">Run Live ATS Audit</button>
        </div>
        <div class="glass-card">
          <div class="candidate-top">
            <div>
              <span class="portal-badge">Live ATS Result</span>
              <h3 style="margin-top:8px">${esc(r.job.title)}</h3>
              <p class="muted">${esc(r.explanation)}</p>
            </div>
            <div class="score-box">
              <div class="score-num ${r.match_percentage >= 70 ? "" : r.match_percentage >= 45 ? "mid" : "low"}">${r.match_percentage.toFixed(1)}%</div>
              <div class="score-bar-track"><div class="score-bar-fill" style="width:${Math.min(100, r.match_percentage)}%"></div></div>
            </div>
          </div>
          <div class="signals-grid">
            <div class="signal-pill"><span>Skill Fit</span><strong>${(f.skill_score * 100).toFixed(0)}%</strong></div>
            <div class="signal-pill"><span>LSA Semantic</span><strong>${(f.semantic_lsa_score * 100).toFixed(0)}%</strong></div>
            <div class="signal-pill"><span>BM25 Lexical</span><strong>${(f.bm25_score * 100).toFixed(0)}%</strong></div>
            <div class="signal-pill"><span>Experience</span><strong>${(f.experience_score * 100).toFixed(0)}%</strong></div>
            <div class="signal-pill"><span>Education</span><strong>${(f.education_score * 100).toFixed(0)}%</strong></div>
          </div>
          <div class="chips" style="margin-top:10px">
            ${(sa.matched_required || []).map((s) => `<span class="chip match">${esc(s)}</span>`).join("")}
            ${(sa.missing_required || []).map((s) => `<span class="chip miss">-${esc(s)}</span>`).join("")}
          </div>
          ${r.recommendations.length ? `<ul class="clean-list" style="margin-top:12px">${r.recommendations.map((t) => `<li>${esc(t)}</li>`).join("")}</ul>` : ""}
        </div>
      </div>
    `;
    $("demoTestJobSel").addEventListener("change", async (e) => {
      d.candTestJobId = e.target.value;
      await runDemoTest();
      renderCandidateDemoPage(1);
    });
    $("demoRunTestBtn").addEventListener("click", async () => {
      await runDemoTest();
      renderCandidateDemoPage(1);
      showToast("ATS Audit refreshed!");
    });
    return;
  }

  if (page === 2) {
    const res = await callFindBestJobs(getDemoCandidateResumeText(), d.candSkills, 4, "masters", "hybrid", 4);
    d.candFinderResults = res.results;
    const simApplied = new Set(d.simulatedApps.map((a) => a.job_id));

    stage.innerHTML = `
      <div class="glass-card" style="margin-bottom:14px">
        <h3>Top Matched Jobs for Priya Nair</h3>
        <p class="muted">Our Hybrid engine ranked all ${state.jobs.length} roles. Click <strong>Simulate Apply</strong> to test sending an application request.</p>
      </div>
      <div class="stack-list">
        ${d.candFinderResults
          .map((item) => {
            const j = item.job;
            const applied = simApplied.has(j.id);
            return `
              <article class="candidate-card">
                <div class="candidate-top">
                  <div class="candidate-title">
                    <span class="rank-badge">#${item.rank}</span>
                    <div>
                      <div class="candidate-name">${esc(j.title)}</div>
                      <div class="candidate-meta">${esc(j.department)} &middot; ${esc(j.location)}</div>
                    </div>
                  </div>
                  <div class="score-box">
                    <div class="score-num">${item.match_percentage.toFixed(1)}%</div>
                  </div>
                </div>
                <div class="chips">
                  ${(item.skill_analysis.matched_required || []).map((s) => `<span class="chip match">${esc(s)}</span>`).join("")}
                  ${(item.skill_analysis.missing_required || []).map((s) => `<span class="chip miss">-${esc(s)}</span>`).join("")}
                </div>
                <div style="margin-top:10px">
                  <button type="button" class="${applied ? "btn-glass" : "btn-ice"} btn-xs demo-sim-apply-btn" data-job-id="${esc(j.id)}" ${applied ? "disabled" : ""}>
                    ${applied ? "Simulated Application Sent" : "Simulate 1-Click Apply"}
                  </button>
                </div>
              </article>
            `;
          })
          .join("")}
      </div>
    `;
    stage.querySelectorAll(".demo-sim-apply-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const match = d.candFinderResults.find((x) => x.job.id === btn.dataset.jobId);
        if (match) {
          d.simulatedApps.push({
            job_id: match.job.id,
            job_title: match.job.title,
            match_percentage: match.match_percentage,
            status: "pending",
          });
          showToast(`Simulated application sent for ${match.job.title}!`);
          renderCandidateDemoPage(2);
        }
      });
    });
    return;
  }

  // Page 3: Application tracker + CTA to login
  const priyaApps = [
    ...d.simulatedApps,
    ...state.applications.filter((a) => a.resume_id === "RES-002"),
  ];
  stage.innerHTML = `
    <div class="glass-card">
      <h3>Application Tracker Preview</h3>
      <p class="muted">Candidates see live status updates whenever HR shortlists or schedules an interview. Sign in to use this with real persistent data!</p>
      <div class="stack-list" style="margin:14px 0">
        ${priyaApps
          .map(
            (a) => `
            <div class="pool-item">
              <div class="card-header-row" style="margin:0">
                <div><strong>${esc(a.job_title)}</strong> <span class="muted">(${esc(a.job_id)}) &middot; ${a.match_percentage.toFixed(1)}% Match</span></div>
                <span class="status-pill status-${esc(a.status)}">${esc(a.status)}</span>
              </div>
              ${a.hr_notes ? `<div class="muted" style="margin-top:6px">HR Note: ${esc(a.hr_notes)}</div>` : ""}
            </div>
          `
          )
          .join("")}
      </div>
      <div class="card-btn-row">
        <button class="btn-ice" id="demoFinishCandLoginBtn" type="button">Sign In as Priya Nair (Full Candidate Portal)</button>
        <button class="btn-glass" id="demoSwitchToHrTourBtn" type="button">Try HR Interactive Demo Next</button>
      </div>
    </div>
  `;
  $("demoFinishCandLoginBtn").addEventListener("click", () => launchDemo("candidate"));
  $("demoSwitchToHrTourBtn").addEventListener("click", () => startInteractiveDemo("hr", 0));
}

async function renderHrDemoPage(page) {
  const stage = $("demoPageStage");
  const d = state.demo;

  if (page === 0) {
    const reqs = d.hrRequests.slice(0, 4);
    stage.innerHTML = `
      <div class="glass-card" style="margin-bottom:14px">
        <div class="card-header-row" style="margin:0">
          <div>
            <h3>Interactive Candidate Requests Triage</h3>
            <p class="muted">Click <strong>Shortlist</strong>, <strong>Interview</strong>, or <strong>Reject</strong> on any applicant to see the pipeline update live.</p>
          </div>
          <div class="chips" style="margin:0">
            <span class="pill">Pending: ${d.hrRequests.filter((a) => a.status === "pending").length}</span>
            <span class="pill">Shortlisted: ${d.hrRequests.filter((a) => a.status === "shortlisted").length}</span>
            <span class="pill">Interview: ${d.hrRequests.filter((a) => a.status === "interview").length}</span>
          </div>
        </div>
      </div>
      <div class="stack-list">
        ${reqs
          .map(
            (a) => `
            <article class="candidate-card">
              <div class="candidate-top">
                <div>
                  <div class="candidate-name">${esc(a.candidate_name)} <span class="status-pill status-${esc(a.status)}">${esc(a.status)}</span></div>
                  <div class="candidate-meta">${esc(a.job_title)} &middot; ${esc(a.years_experience)} yrs &middot; ${esc(a.education)}</div>
                </div>
                <div class="score-box"><div class="score-num">${a.match_percentage.toFixed(1)}%</div></div>
              </div>
              <p class="explanation">${esc(a.explanation)}</p>
              <div class="hr-action-row">
                <button type="button" class="btn-ice btn-xs demo-hr-status" data-id="${esc(a.id)}" data-st="shortlisted">Shortlist</button>
                <button type="button" class="btn-glass btn-xs demo-hr-status" data-id="${esc(a.id)}" data-st="interview">Interview</button>
                <button type="button" class="btn-glass btn-xs demo-hr-status" data-id="${esc(a.id)}" data-st="rejected">Reject</button>
              </div>
            </article>
          `
          )
          .join("")}
      </div>
    `;
    stage.querySelectorAll(".demo-hr-status").forEach((btn) => {
      btn.addEventListener("click", () => {
        const rec = d.hrRequests.find((x) => x.id === btn.dataset.id);
        if (rec) {
          rec.status = btn.dataset.st;
          showToast(`Demo: ${rec.candidate_name} moved to ${rec.status}`);
          renderHrDemoPage(0);
        }
      });
    });
    return;
  }

  if (page === 1) {
    const shortlisted = d.hrRequests.filter((a) => a.status === "shortlisted" || a.status === "interview");
    const selected = shortlisted.filter((a) => d.hrCompareIds.has(a.id));
    stage.innerHTML = `
      <div class="glass-card">
        <div class="card-header-row">
          <div>
            <h3>Shortlisted Pipeline &amp; Side-by-Side Compare</h3>
            <p class="muted">Toggle any 2 candidates below to compare their NLP signals side-by-side.</p>
          </div>
          <span class="pill">${shortlisted.length} Finalists</span>
        </div>
        ${
          selected.length >= 2
            ? `<div class="compare-panel"><div class="compare-grid">${selected
                .map(
                  (a) => `
                  <div class="pool-item">
                    <strong>${esc(a.candidate_name)}</strong>
                    <div class="muted">${esc(a.job_title)}</div>
                    <div style="font-size:1.25rem;font-weight:800;color:var(--good);margin:4px 0">${a.match_percentage.toFixed(1)}%</div>
                    <div class="muted">Skill: ${(a.features.skill_score * 100).toFixed(0)}% &middot; LSA: ${(a.features.semantic_lsa_score * 100).toFixed(0)}% &middot; BM25: ${(a.features.bm25_score * 100).toFixed(0)}%</div>
                  </div>
                `
                )
                .join("")}</div></div>`
            : ""
        }
        <div class="stack-list">
          ${shortlisted
            .map(
              (a) => `
              <div class="pool-item" style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap">
                <label style="display:flex;align-items:center;gap:10px;cursor:pointer;margin:0">
                  <input type="checkbox" class="demo-cmp-chk" data-id="${esc(a.id)}" style="width:auto" ${d.hrCompareIds.has(a.id) ? "checked" : ""} />
                  <span><strong>${esc(a.candidate_name)}</strong> &mdash; <span class="muted">${esc(a.job_title)}</span></span>
                </label>
                <div><span class="status-pill status-${esc(a.status)}">${esc(a.status)}</span> <strong style="margin-left:8px;color:var(--good)">${a.match_percentage.toFixed(1)}%</strong></div>
              </div>
            `
            )
            .join("")}
        </div>
      </div>
    `;
    stage.querySelectorAll(".demo-cmp-chk").forEach((chk) => {
      chk.addEventListener("change", () => {
        if (chk.checked) d.hrCompareIds.add(chk.dataset.id);
        else d.hrCompareIds.delete(chk.dataset.id);
        renderHrDemoPage(1);
      });
    });
    return;
  }

  if (page === 2) {
    const runDemoRank = async () => {
      const payload = {
        job_id: d.hrRankJobId,
        mode: d.hrRankMode,
        top_k: 4,
        weights: {
          skill_score: d.hrSkillWeight,
          semantic_lsa_score: 0.22,
          bm25_score: 0.16,
          experience_score: 0.12,
          education_score: 0.08,
        },
      };
      if (state.backendOnline) {
        const res = await fetch("/api/rank", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        d.hrRankResults = await res.json();
      } else {
        d.hrRankResults = state.clientEngine.rank(payload);
      }
    };
    if (!d.hrRankResults) await runDemoRank();

    stage.innerHTML = `
      <div class="studio-grid">
        <div class="glass-card">
          <h3>Live AI Rank Studio</h3>
          <div class="field">
            <label for="demoHrJobSel">Target Role</label>
            <select id="demoHrJobSel">
              ${state.jobs.map((j) => `<option value="${esc(j.id)}" ${j.id === d.hrRankJobId ? "selected" : ""}>${esc(j.id)}: ${esc(j.title)}</option>`).join("")}
            </select>
          </div>
          <div class="field">
            <label for="demoHrModeSel">Scoring Model</label>
            <select id="demoHrModeSel">
              <option value="hybrid" ${d.hrRankMode === "hybrid" ? "selected" : ""}>Hybrid Multi-Signal</option>
              <option value="learned" ${d.hrRankMode === "learned" ? "selected" : ""}>Learned LTR</option>
              <option value="bm25" ${d.hrRankMode === "bm25" ? "selected" : ""}>Okapi BM25</option>
              <option value="lsa" ${d.hrRankMode === "lsa" ? "selected" : ""}>LSA Semantic</option>
            </select>
          </div>
          <div class="slider-row">
            <span>Skill Weight <strong id="demoSkillWVal">${d.hrSkillWeight.toFixed(2)}</strong></span>
            <input id="demoSkillWSlider" type="range" min="0" max="1" step="0.04" value="${d.hrSkillWeight}" />
          </div>
          <button class="btn-ice" id="demoRunHrRankBtn" type="button" style="margin-top:12px">Re-Rank Candidates</button>
        </div>
        <div class="stack-list">
          ${d.hrRankResults.results
            .map(
              (r) => `
              <article class="candidate-card">
                <div class="candidate-top">
                  <div class="candidate-title">
                    <span class="rank-badge">#${r.rank}</span>
                    <div>
                      <div class="candidate-name">${esc(r.name)}</div>
                      <div class="candidate-meta">${esc(r.current_role)} &middot; ${esc(r.years_experience)} yrs</div>
                    </div>
                  </div>
                  <div class="score-box"><div class="score-num">${r.match_percentage.toFixed(1)}%</div></div>
                </div>
                <p class="explanation">${esc(r.explanation)}</p>
              </article>
            `
            )
            .join("")}
        </div>
      </div>
    `;
    $("demoHrJobSel").addEventListener("change", async (e) => {
      d.hrRankJobId = e.target.value;
      await runDemoRank();
      renderHrDemoPage(2);
    });
    $("demoHrModeSel").addEventListener("change", async (e) => {
      d.hrRankMode = e.target.value;
      await runDemoRank();
      renderHrDemoPage(2);
    });
    $("demoSkillWSlider").addEventListener("input", (e) => {
      d.hrSkillWeight = Number(e.target.value);
      $("demoSkillWVal").textContent = d.hrSkillWeight.toFixed(2);
    });
    $("demoRunHrRankBtn").addEventListener("click", async () => {
      await runDemoRank();
      renderHrDemoPage(2);
    });
    return;
  }

  // Page 3: IR Evaluation summary + finish tour
  if (!d.evalData) {
    d.evalData = state.backendOnline
      ? await fetch("/api/evaluate").then((r) => r.json())
      : state.clientEngine.benchmark;
  }
  const entries = Object.entries(d.evalData.models || {});
  stage.innerHTML = `
    <div class="glass-card">
      <h3>Information Retrieval Benchmark &amp; Ablation Summary</h3>
      <p class="muted">Every ranking strategy is verified using Leave-One-Job-Out CV across graded relevance judgments.</p>
      <div class="table-wrap" style="margin:14px 0">
        <table>
          <thead><tr><th>Model</th><th>P@3</th><th>P@5</th><th>NDCG@5</th><th>MAP</th><th>MRR</th></tr></thead>
          <tbody>
            ${entries
              .map(
                ([name, m]) => `
                <tr class="${name.includes("Hybrid") ? "highlight-row" : ""}">
                  <td><strong>${esc(name)}</strong></td>
                  <td>${m["P@3"].toFixed(4)}</td>
                  <td>${m["P@5"].toFixed(4)}</td>
                  <td>${m["NDCG@5"].toFixed(4)}</td>
                  <td>${m["MAP"].toFixed(4)}</td>
                  <td>${m["MRR"].toFixed(4)}</td>
                </tr>
              `
              )
              .join("")}
          </tbody>
        </table>
      </div>
      <div class="card-btn-row">
        <button class="btn-ice" id="demoFinishHrLoginBtn" type="button">Sign In as HR Demo (Full HR Portal)</button>
        <button class="btn-glass" id="demoSwitchToCandTourBtn" type="button">Try Candidate Interactive Demo</button>
      </div>
    </div>
  `;
  $("demoFinishHrLoginBtn").addEventListener("click", () => launchDemo("hr"));
  $("demoSwitchToCandTourBtn").addEventListener("click", () => startInteractiveDemo("candidate", 0));
}

// ============================================================================
// AUTHENTICATION
// ============================================================================
function setAuthRole(role) {
  state.authRole = role;
  $("authRoleCandidateBtn").classList.toggle("active", role === "candidate");
  $("authRoleHrBtn").classList.toggle("active", role === "hr");
  $("authCompanyWrap").classList.toggle("hidden", !(role === "hr" && state.authMode === "register"));
  updateAuthLabels();
}

function setAuthMode(mode) {
  state.authMode = mode;
  $("authModeLoginBtn").classList.toggle("active", mode === "login");
  $("authModeRegisterBtn").classList.toggle("active", mode === "register");
  $("registerFields").classList.toggle("hidden", mode === "login");
  $("authCompanyWrap").classList.toggle("hidden", !(state.authRole === "hr" && mode === "register"));
  updateAuthLabels();
}

function updateAuthLabels() {
  const roleLabel = state.authRole === "hr" ? "HR / Company Portal" : "Candidate Portal";
  const verb = state.authMode === "login" ? "Sign In to" : "Register for";
  $("authSubmitBtn").textContent = `${verb} ${roleLabel}`;
  $("authEmail").placeholder = state.authRole === "hr" ? "hr@talentpulse.ai" : "priya.nair@demo.ai";

  if (state.authRole === "hr") {
    $("demoCredsTitle").textContent = "HR / Company Demo Account";
    $("demoCredsDetail").innerHTML = `hr@talentpulse.ai &middot; password: <code>demo123</code>`;
  } else {
    $("demoCredsTitle").textContent = "Candidate Demo Account";
    $("demoCredsDetail").innerHTML = `priya.nair@demo.ai &middot; password: <code>demo123</code>`;
  }
}

async function performLogin(email, password, role) {
  if (state.backendOnline) {
    const res = await fetch("/api/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email, password, role }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Login failed");
    return data;
  }
  return state.clientEngine.login({ email, password, role });
}

async function performRegister(payload) {
  if (state.backendOnline) {
    const res = await fetch("/api/auth/register", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Registration failed");
    return data;
  }
  return state.clientEngine.register(payload);
}

async function enterPortalWithSession(sessionData, targetSubTab = null, silent = false) {
  state.session = sessionData;
  sessionStorage.setItem("tp_session", JSON.stringify(sessionData));
  const user = sessionData.user;
  if (user.role === "candidate") {
    loadUserIntoBuilder(user);
    switchView("candidate");
    await refreshCandidateWorkspace();
    if (targetSubTab) switchCandTab(targetSubTab);
  } else {
    switchView("hr");
    await refreshHrWorkspace();
    if (targetSubTab) switchHrTab(targetSubTab);
  }
  if (!silent) showToast(`Signed in as ${user.name}`);
}

async function launchDemo(role, targetSubTab = null) {
  const email = role === "hr" ? "hr@talentpulse.ai" : "priya.nair@demo.ai";
  const session = await performLogin(email, "demo123", role);
  await enterPortalWithSession(session, targetSubTab);
}

// ============================================================================
// CANDIDATE PORTAL: RESUME BUILDER, TESTER, JOB FINDER, APPLICATIONS
// ============================================================================
function switchCandTab(tabId) {
  state.activeCandTab = tabId;
  document.querySelectorAll("#candTabs .ptab").forEach((b) => {
    b.classList.toggle("active", b.dataset.ctab === tabId);
  });
  document.querySelectorAll(".ctab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === tabId);
  });
  if (tabId === "cand-finder") runBestJobFinder();
  if (tabId === "cand-apps") renderCandidateApplications();
  if (tabId === "cand-overview") refreshCandidateOverview();
}

function loadUserIntoBuilder(user) {
  const linked = user.resume_id
    ? state.resumes.find((r) => r.id === user.resume_id)
    : null;

  if (linked) {
    state.builder.resume_id = linked.id;
    state.builder.name = linked.name;
    state.builder.current_role = linked.current_role || user.headline || "Candidate";
    state.builder.email = user.email;
    state.builder.years_experience = linked.years_experience ?? 3;
    state.builder.education = linked.education || "bachelors";
    state.builder.skills = [...(linked.skills || [])];
    if (linked.id !== "RES-002") {
      state.builder.summary = linked.text.split("\n").slice(0, 3).join(" ");
      state.builder.experiences = [
        { title: linked.current_role || "Specialist", company: "Previous Company", period: "2022-Present", bullets: linked.text },
      ];
      state.builder.projects = "";
    }
  } else {
    state.builder.resume_id = null;
    state.builder.name = user.name;
    state.builder.current_role = user.headline || "Job Seeker";
    state.builder.email = user.email;
    state.builder.skills = state.builder.skills.length ? state.builder.skills : ["python", "sql"];
  }
  syncBuilderInputsFromState();
}

function initBuilderForm() {
  syncBuilderInputsFromState();

  const liveFields = ["rbName", "rbRole", "rbEmail", "rbYears", "rbEdu", "rbDegreeDetail", "rbSummary", "rbProjects"];
  liveFields.forEach((id) => {
    $(id).addEventListener("input", () => {
      readBuilderInputsIntoState();
      renderBuilderPreview();
    });
  });

  $("rbAddExpBtn").addEventListener("click", () => {
    state.builder.experiences.push({ title: "", company: "", period: "", bullets: "" });
    renderExpInputs();
    renderBuilderPreview();
  });

  $("rbAddSkillBtn").addEventListener("click", () => {
    const val = $("rbSkillInput").value.trim();
    if (val) addBuilderSkill(val);
    $("rbSkillInput").value = "";
    $("rbTrieDropdown").classList.add("hidden");
  });

  $("rbSkillInput").addEventListener("input", async () => {
    const prefix = $("rbSkillInput").value.trim();
    const dd = $("rbTrieDropdown");
    const meta = $("rbTrieMeta");
    if (!prefix) {
      dd.classList.add("hidden");
      meta.textContent = "";
      return;
    }
    const res = await queryTrieAutocomplete(prefix, 8);
    meta.textContent = `Trie lookup: ${res.matches.length} suggestions in ${res.operations} char steps (O(L + m))`;
    if (!res.matches.length) {
      dd.classList.add("hidden");
      return;
    }
    dd.innerHTML = res.matches
      .map(
        (m) => `<button type="button" class="trie-item" data-pick="${esc(m.skill)}"><span>${esc(m.skill)}</span><span class="muted">${esc(m.category)}</span></button>`
      )
      .join("");
    dd.classList.remove("hidden");
    dd.querySelectorAll("[data-pick]").forEach((btn) => {
      btn.addEventListener("click", () => {
        addBuilderSkill(btn.dataset.pick);
        $("rbSkillInput").value = "";
        dd.classList.add("hidden");
      });
    });
  });

  $("rbSkillInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      const val = $("rbSkillInput").value.trim();
      if (val) addBuilderSkill(val);
      $("rbSkillInput").value = "";
      $("rbTrieDropdown").classList.add("hidden");
    }
  });
}

function syncBuilderInputsFromState() {
  const b = state.builder;
  $("rbName").value = b.name;
  $("rbRole").value = b.current_role;
  $("rbEmail").value = b.email;
  $("rbYears").value = b.years_experience;
  $("rbEdu").value = b.education;
  $("rbDegreeDetail").value = b.degree_detail;
  $("rbSummary").value = b.summary;
  $("rbProjects").value = b.projects;
  renderExpInputs();
  renderBuilderSkills();
  renderBuilderPreview();
}

function readBuilderInputsIntoState() {
  const b = state.builder;
  b.name = $("rbName").value;
  b.current_role = $("rbRole").value;
  b.email = $("rbEmail").value;
  b.years_experience = Number($("rbYears").value) || 0;
  b.education = $("rbEdu").value;
  b.degree_detail = $("rbDegreeDetail").value;
  b.summary = $("rbSummary").value;
  b.projects = $("rbProjects").value;
}

function renderExpInputs() {
  const wrap = $("rbExpList");
  wrap.innerHTML = state.builder.experiences
    .map(
      (exp, idx) => `
      <div class="exp-row-card" data-exp-idx="${idx}">
        <div class="row-3" style="margin-bottom:6px">
          <input type="text" class="exp-title" placeholder="Role Title" value="${esc(exp.title)}" />
          <input type="text" class="exp-company" placeholder="Company" value="${esc(exp.company)}" />
          <input type="text" class="exp-period" placeholder="2023-2026" value="${esc(exp.period)}" />
        </div>
        <div style="display:flex;gap:8px;align-items:flex-start">
          <textarea class="exp-bullets" rows="2" placeholder="Quantified impact and tech stack...">${esc(exp.bullets)}</textarea>
          <button type="button" class="btn-glass btn-xs exp-del-btn" data-idx="${idx}">Remove</button>
        </div>
      </div>
    `
    )
    .join("");

  wrap.querySelectorAll(".exp-row-card").forEach((card) => {
    const idx = Number(card.dataset.expIdx);
    const update = () => {
      state.builder.experiences[idx] = {
        title: card.querySelector(".exp-title").value,
        company: card.querySelector(".exp-company").value,
        period: card.querySelector(".exp-period").value,
        bullets: card.querySelector(".exp-bullets").value,
      };
      renderBuilderPreview();
    };
    card.querySelectorAll("input, textarea").forEach((el) => el.addEventListener("input", update));
  });

  wrap.querySelectorAll(".exp-del-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.builder.experiences.splice(Number(btn.dataset.idx), 1);
      renderExpInputs();
      renderBuilderPreview();
    });
  });
}

function addBuilderSkill(raw) {
  const norm = raw.trim().toLowerCase();
  if (!norm) return;
  if (!state.builder.skills.includes(norm)) {
    state.builder.skills.push(norm);
    renderBuilderSkills();
    renderBuilderPreview();
  }
}

function renderBuilderSkills() {
  $("builderSkillCountPill").textContent = `${state.builder.skills.length} skills`;
  $("rbSelectedSkills").innerHTML = state.builder.skills
    .map(
      (s, i) => `<span class="chip match">${esc(s)} <button type="button" data-rm-skill="${i}" style="background:none;border:none;color:inherit;cursor:pointer;padding:0 0 0 4px">&times;</button></span>`
    )
    .join("");

  $("rbSelectedSkills").querySelectorAll("[data-rm-skill]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.builder.skills.splice(Number(btn.dataset.rmSkill), 1);
      renderBuilderSkills();
      renderBuilderPreview();
    });
  });
}

function compileBuilderPlainText() {
  readBuilderInputsIntoState();
  const b = state.builder;
  const expLines = b.experiences
    .filter((e) => e.title || e.company || e.bullets)
    .map((e) => `- ${e.title || "Role"} at ${e.company || "Company"} (${e.period || "Present"}): ${e.bullets || ""}`);
  return [
    `${b.name} | ${b.current_role} | ${b.years_experience} years experience`,
    b.email ? `Email: ${b.email}` : "",
    `Education: ${b.degree_detail || b.education}`,
    b.summary ? `Summary: ${b.summary}` : "",
    expLines.length ? `Experience:\n${expLines.join("\n")}` : "",
    b.projects ? `Projects: ${b.projects}` : "",
    `Skills: ${b.skills.join(", ")}`,
  ]
    .filter(Boolean)
    .join("\n");
}

function renderBuilderPreview() {
  const b = state.builder;
  const expHtml = b.experiences
    .filter((e) => e.title || e.company || e.bullets)
    .map(
      (e) => `<p><strong>${esc(e.title)}</strong> &mdash; ${esc(e.company)} <span style="color:#64748b">(${esc(e.period)})</span><br/>${esc(e.bullets)}</p>`
    )
    .join("");

  $("rbPreviewPaper").innerHTML = `
    <h1>${esc(b.name || "Your Name")}</h1>
    <div class="rp-sub">${esc(b.current_role)} &middot; ${esc(b.email)} &middot; ${esc(b.years_experience)} yrs experience</div>
    ${b.summary ? `<h4>Summary</h4><p>${esc(b.summary)}</p>` : ""}
    ${expHtml ? `<h4>Experience</h4>${expHtml}` : ""}
    <h4>Education</h4>
    <p>${esc(b.degree_detail || b.education)} (${esc(b.education)})</p>
    ${b.projects ? `<h4>Projects &amp; Certifications</h4><p>${esc(b.projects)}</p>` : ""}
    <h4>Technical Skills</h4>
    <p>${esc(b.skills.join(" • "))}</p>
  `;
}

async function saveBuiltResume() {
  const text = compileBuilderPlainText();
  const b = state.builder;
  if (!b.name.trim() || !text.trim()) {
    showToast("Please fill in your name and resume content.");
    return null;
  }

  let saved;
  if (state.backendOnline) {
    const res = await fetch("/api/candidate/save-resume", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        resume_id: b.resume_id,
        name: b.name,
        current_role: b.current_role,
        text,
        years_experience: b.years_experience,
        education: b.education,
        skills: b.skills,
        email: state.session?.user?.email || b.email,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      $("rbStatusMsg").textContent = `Error: ${data.detail}`;
      return null;
    }
    saved = data.resume;
  } else {
    saved = state.clientEngine.addTextResume({
      resume_id: b.resume_id,
      name: b.name,
      current_role: b.current_role,
      text,
      years_experience: b.years_experience,
      education: b.education,
      skills: b.skills,
    });
  }

  state.builder.resume_id = saved.id;
  if (state.session?.user) {
    state.session.user.resume_id = saved.id;
    state.session.user.name = saved.name;
    state.session.user.headline = saved.current_role;
    sessionStorage.setItem("tp_session", JSON.stringify(state.session));
  }
  await refreshData();
  await refreshCandidateOverview();
  $("rbStatusMsg").textContent = `Saved & indexed as ${saved.id} (${saved.skills.length} skills synced).`;
  showToast("Resume saved & synced across ATS Tester and Job Finder!");
  return saved;
}

async function refreshCandidateWorkspace() {
  const u = state.session?.user;
  if (!u) return;
  $("candWelcomeTitle").textContent = `Welcome, ${u.name}`;
  $("candWelcomeSub").textContent = `${u.headline || "Candidate"} · ${u.email}`;
  await refreshCandidateOverview();
  renderCandidateApplications();
}

async function refreshCandidateOverview() {
  const b = state.builder;
  const text = compileBuilderPlainText();
  const finder = await callFindBestJobs(text, b.skills, b.years_experience, b.education, "hybrid", 3);
  const topPct = finder.results.length ? finder.results[0].match_percentage : 0;
  const mine = getCandidateApplications();
  const shortCnt = mine.filter((a) => a.status === "shortlisted" || a.status === "interview").length;

  $("candKpiSkills").textContent = String(b.skills.length);
  $("candKpiTopMatch").textContent = `${topPct.toFixed(1)}%`;
  $("candKpiApps").textContent = String(mine.length);
  $("candKpiShortlisted").textContent = String(shortCnt);
  $("candAppCount").textContent = String(mine.length);

  $("candOverviewProfile").innerHTML = `
    <p><strong>${esc(b.name)}</strong> &mdash; <span class="muted">${esc(b.current_role)}</span></p>
    <p class="muted">${esc(b.years_experience)} yrs experience &middot; ${esc(b.education)} &middot; ${esc(b.degree_detail || "")}</p>
    <div class="chips">${b.skills.map((s) => `<span class="chip match">${esc(s)}</span>`).join("")}</div>
  `;

  $("candOverviewTopJobs").innerHTML = finder.results
    .map(
      (item) => `
      <div class="pool-item">
        <div class="card-header-row" style="margin-bottom:4px">
          <strong>#${item.rank} ${esc(item.job.title)}</strong>
          <span class="pill">${item.match_percentage.toFixed(1)}% Match</span>
        </div>
        <div class="muted">${esc(item.job.department)} &middot; ${esc(item.job.location)}</div>
      </div>
    `
    )
    .join("");
}

async function runResumeTester() {
  const source = $("rtSourceSelect").value;
  const customDesc = $("rtCustomJobDesc").value.trim();
  const jobId = customDesc ? null : $("rtJobSelect").value;
  const customTitle = $("rtCustomJobTitle").value.trim() || "Target Role";

  let result;
  if (source === "upload") {
    const file = $("rtFileInput").files[0];
    if (!file) {
      showToast("Please select a resume file to test.");
      return;
    }
    if (state.backendOnline) {
      const fd = new FormData();
      fd.append("file", file);
      if (jobId) fd.append("job_id", jobId);
      fd.append("job_title", customTitle);
      fd.append("job_description", customDesc);
      fd.append("candidate_name", state.builder.name || "Candidate");
      const res = await fetch("/api/candidate/test-resume-file", { method: "POST", body: fd });
      result = await res.json();
      if (!res.ok) {
        showToast(result.detail || "File test failed");
        return;
      }
    } else {
      const ext = file.name.split(".").pop().toLowerCase();
      if (!["txt", "md"].includes(ext)) {
        showToast("Static mode supports .txt/.md upload; run local FastAPI for .pdf/.docx.");
        return;
      }
      const txt = await file.text();
      result = state.clientEngine.scoreResumeAgainstJob({
        resume_text: txt,
        job: jobId ? { job_id: jobId } : { job_title: customTitle, job_description: customDesc },
        candidate_name: state.builder.name || "Candidate",
      });
    }
  } else {
    const resumeText = source === "paste" ? $("rtPasteText").value.trim() : compileBuilderPlainText();
    if (!resumeText) {
      showToast("Resume text cannot be empty.");
      return;
    }
    const payload = {
      resume_text: resumeText,
      candidate_name: state.builder.name || "Candidate",
      skills: source === "builder" ? state.builder.skills : [],
      years_experience: source === "builder" ? state.builder.years_experience : null,
      education: source === "builder" ? state.builder.education : null,
      job_id: jobId,
      job_title: customDesc ? customTitle : null,
      job_description: customDesc || null,
    };
    if (state.backendOnline) {
      const res = await fetch("/api/candidate/test-resume", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      result = await res.json();
      if (!res.ok) {
        showToast(result.detail || "Test failed");
        return;
      }
    } else {
      result = state.clientEngine.scoreResumeAgainstJob({
        resume_text: resumeText,
        job: jobId ? { job_id: jobId } : { job_title: customTitle, job_description: customDesc },
        skills: payload.skills,
        years_experience: payload.years_experience,
        education: payload.education,
        candidate_name: payload.candidate_name,
      });
    }
  }

  renderResumeTesterResult(result);
}

function renderResumeTesterResult(r) {
  const pct = r.match_percentage;
  const cls = pct >= 70 ? "" : pct >= 45 ? "mid" : "low";
  const f = r.features;
  const sa = r.skill_analysis;
  const pp = r.parsed_profile;

  $("rtResultArea").innerHTML = `
    <div class="glass-card">
      <div class="candidate-top">
        <div>
          <span class="portal-badge">ATS Match Report</span>
          <h3 style="margin-top:8px">${esc(r.job.title)}</h3>
          <p class="muted">${esc(r.explanation)}</p>
        </div>
        <div class="score-box">
          <div class="score-num ${cls}">${pct.toFixed(1)}%</div>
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

      <div class="chips" style="margin-top:12px">
        ${(sa.matched_required || []).map((s) => `<span class="chip match">${esc(s)}</span>`).join("")}
        ${(sa.partial_required || []).map((s) => `<span class="chip partial">~${esc(s)}</span>`).join("")}
        ${(sa.missing_required || []).map((s) => `<span class="chip miss">-${esc(s)}</span>`).join("")}
      </div>
      ${
        (r.transferable_skills || []).length
          ? `<div style="margin-top:12px;font-size:0.86rem;color:var(--ice-bright)"><strong>Graph Transferable Skills:</strong> ${r.transferable_skills
              .map((t) => `${esc(t.candidate_has)} &rarr; ${esc(t.missing_skill)} (${t.hops} hop, ${(t.transfer_score * 100).toFixed(0)}%)`)
              .join(" &middot; ")}</div>`
          : ""
      }
    </div>

    <div class="glass-card">
      <h3>ATS Structural Audit &amp; Actionable Tips</h3>
      <div class="audit-checklist">
        <div class="audit-item"><strong>Detected Experience:</strong> ${esc(pp.years_experience)} yrs</div>
        <div class="audit-item"><strong>Detected Education:</strong> ${esc(pp.education)}</div>
        <div class="audit-item"><strong>Word Count:</strong> ${esc(pp.word_count)} words</div>
        <div class="audit-item"><strong>Quantified Metrics:</strong> ${pp.has_quantified_metrics ? "Yes (Strong)" : "Missing"}</div>
      </div>
      <div style="margin-top:14px">
        <strong>Recommendations:</strong>
        ${
          r.recommendations.length
            ? `<ul class="clean-list">${r.recommendations.map((tip) => `<li>${esc(tip)}</li>`).join("")}</ul>`
            : `<p class="muted" style="color:var(--good);margin-top:6px">Excellent ATS alignment! All required skills and core sections are well covered.</p>`
        }
      </div>
    </div>
  `;
}

async function callFindBestJobs(resumeText, skills, yearsExp, edu, mode = "hybrid", topK = 20) {
  if (state.backendOnline) {
    const res = await fetch("/api/candidate/find-jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        resume_text: resumeText,
        skills,
        years_experience: yearsExp,
        education: edu,
        mode,
        top_k: topK,
      }),
    });
    return res.json();
  }
  return state.clientEngine.findBestJobs({
    resume_text: resumeText,
    skills,
    years_experience: yearsExp,
    education: edu,
    mode,
    top_k: topK,
  });
}

async function runBestJobFinder() {
  const b = state.builder;
  const text = compileBuilderPlainText();
  const mode = $("finderModeSelect").value;
  const data = await callFindBestJobs(text, b.skills, b.years_experience, b.education, mode, 30);
  const mine = getCandidateApplications();
  const appliedIds = new Set(mine.map((a) => a.job_id));

  $("jobFinderResults").innerHTML = data.results
    .map((item) => {
      const j = item.job;
      const pct = item.match_percentage;
      const cls = pct >= 70 ? "" : pct >= 45 ? "mid" : "low";
      const sa = item.skill_analysis;
      const alreadyApplied = appliedIds.has(j.id);
      return `
        <article class="candidate-card">
          <div class="candidate-top">
            <div>
              <div class="candidate-title">
                <span class="rank-badge">#${item.rank}</span>
                <div>
                  <div class="candidate-name">${esc(j.title)}</div>
                  <div class="candidate-meta">${esc(j.department)} &middot; ${esc(j.location)} &middot; ${esc(j.min_experience)}+ yrs &middot; ${esc(j.education_required)}</div>
                </div>
              </div>
            </div>
            <div class="score-box">
              <div class="score-num ${cls}">${pct.toFixed(1)}%</div>
              <div class="score-bar-track"><div class="score-bar-fill" style="width:${Math.min(100, pct)}%"></div></div>
            </div>
          </div>
          <p class="explanation">${esc(j.description)}</p>
          <div class="chips">
            ${(sa.matched_required || []).map((s) => `<span class="chip match">${esc(s)}</span>`).join("")}
            ${(sa.partial_required || []).map((s) => `<span class="chip partial">~${esc(s)}</span>`).join("")}
            ${(sa.missing_required || []).map((s) => `<span class="chip miss">-${esc(s)}</span>`).join("")}
          </div>
          ${
            (item.transferable_skills || []).length
              ? `<div style="margin-top:8px;font-size:0.82rem;color:var(--ice-bright)"><strong>Graph Transferable:</strong> ${item.transferable_skills
                  .slice(0, 3)
                  .map((t) => `${esc(t.candidate_has)} &rarr; ${esc(t.missing_skill)} (${t.hops} hop)`)
                  .join(" &middot; ")}</div>`
              : ""
          }
          <div class="hr-action-row">
            <input type="text" class="hr-note-input apply-note-input" data-job-id="${esc(j.id)}" placeholder="Optional cover note for HR..." ${alreadyApplied ? "disabled" : ""} />
            <button type="button" class="${alreadyApplied ? "btn-glass" : "btn-ice"} btn-sm apply-job-btn" data-job-id="${esc(j.id)}" ${alreadyApplied ? "disabled" : ""}>
              ${alreadyApplied ? "Applied" : "1-Click Apply"}
            </button>
          </div>
        </article>
      `;
    })
    .join("");

  $("jobFinderResults").querySelectorAll(".apply-job-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const jobId = btn.dataset.jobId;
      const noteInput = $("jobFinderResults").querySelector(`.apply-note-input[data-job-id="${CSS.escape(jobId)}"]`);
      await submitJobApplication(jobId, noteInput ? noteInput.value : "");
    });
  });
}

async function submitJobApplication(jobId, coverNote) {
  const b = state.builder;
  const text = compileBuilderPlainText();
  const email = state.session?.user?.email || b.email || "candidate@demo.ai";
  const payload = {
    job_id: jobId,
    resume_id: b.resume_id,
    candidate_name: b.name,
    candidate_email: email,
    current_role: b.current_role,
    resume_text: text,
    skills: b.skills,
    years_experience: b.years_experience,
    education: b.education,
    cover_note: coverNote,
  };

  if (state.backendOnline) {
    const res = await fetch("/api/applications", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      showToast(data.detail || "Application failed");
      return;
    }
  } else {
    try {
      state.clientEngine.submitApplication(payload);
    } catch (err) {
      showToast(err.message);
      return;
    }
  }

  await refreshData();
  await refreshCandidateOverview();
  runBestJobFinder();
  showToast("Application sent! HR can now review your request.");
}

function getCandidateApplications() {
  const u = state.session?.user;
  if (!u) return [];
  return state.applications.filter(
    (a) =>
      (u.resume_id && a.resume_id === u.resume_id) ||
      (a.candidate_email || "").toLowerCase() === (u.email || "").toLowerCase()
  );
}

function renderCandidateApplications() {
  const mine = getCandidateApplications();
  const wrap = $("candAppsList");
  if (!mine.length) {
    wrap.innerHTML = `<div class="empty-state muted">No applications yet. Visit <strong>Best Job For You</strong> to apply in one click!</div>`;
    return;
  }
  wrap.innerHTML = mine
    .map(
      (a) => `
      <div class="pool-item">
        <div class="card-header-row" style="margin-bottom:6px">
          <div>
            <strong>${esc(a.job_title)}</strong> <span class="muted">(${esc(a.job_id)})</span>
            <div class="muted">Match Score: <strong>${a.match_percentage.toFixed(1)}%</strong></div>
          </div>
          <span class="status-pill status-${esc(a.status)}">${esc(a.status)}</span>
        </div>
        ${a.cover_note ? `<div class="muted">Your note: ${esc(a.cover_note)}</div>` : ""}
        ${a.hr_notes ? `<div style="margin-top:6px;font-size:0.83rem;color:var(--ice-bright)">HR Feedback: ${esc(a.hr_notes)}</div>` : ""}
      </div>
    `
    )
    .join("");
}

// ============================================================================
// HR / COMPANY PORTAL: REQUESTS, SHORTLIST, RANK STUDIO, JOBS, EVAL LAB
// ============================================================================
function switchHrTab(tabId) {
  state.activeHrTab = tabId;
  document.querySelectorAll("#hrTabs .ptab").forEach((b) => {
    b.classList.toggle("active", b.dataset.htab === tabId);
  });
  document.querySelectorAll(".htab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === tabId);
  });
  if (tabId === "hr-requests") renderHrRequests();
  if (tabId === "hr-shortlist") renderHrShortlist();
  if (tabId === "hr-studio") runRanking();
  if (tabId === "hr-jobs") renderPoolQueueBanner();
  if (tabId === "hr-eval") loadEvaluation();
  if (tabId === "hr-dsa") loadDsaLab();
}

async function refreshHrWorkspace() {
  const u = state.session?.user;
  if (u) {
    $("hrWelcomeTitle").textContent = `${u.company || "Company"} Recruiting Center`;
    $("hrWelcomeSub").textContent = `Signed in as ${u.name} (${u.headline || "Recruiter"})`;
  }
  renderHrRequests();
  renderHrShortlist();
  await runRanking();
}

function renderHrRequests() {
  const all = state.applications;
  $("hrKpiTotal").textContent = String(all.length);
  $("hrKpiPending").textContent = String(all.filter((a) => a.status === "pending").length);
  $("hrKpiShort").textContent = String(all.filter((a) => a.status === "shortlisted").length);
  $("hrKpiInterview").textContent = String(all.filter((a) => a.status === "interview").length);

  const jobF = $("hrReqJobFilter").value;
  const statusF = $("hrReqStatusFilter").value;
  const filtered = all.filter(
    (a) => (!jobF || a.job_id === jobF) && (!statusF || a.status === statusF)
  );

  const wrap = $("hrRequestsList");
  if (!filtered.length) {
    wrap.innerHTML = `<div class="muted">No candidate requests match the current filter.</div>`;
    return;
  }

  wrap.innerHTML = filtered
    .map(
      (a) => `
      <article class="candidate-card" data-app-id="${esc(a.id)}">
        <div class="candidate-top">
          <div>
            <div class="candidate-name">${esc(a.candidate_name)} <span class="status-pill status-${esc(a.status)}">${esc(a.status)}</span></div>
            <div class="candidate-meta">Applied for <strong>${esc(a.job_title)}</strong> (${esc(a.job_id)}) &middot; ${esc(a.current_role)} &middot; ${esc(a.years_experience)} yrs &middot; ${esc(a.education)}</div>
          </div>
          <div class="score-box">
            <div class="score-num ${a.match_percentage >= 70 ? "" : a.match_percentage >= 45 ? "mid" : "low"}">${a.match_percentage.toFixed(1)}%</div>
            <div class="score-bar-track"><div class="score-bar-fill" style="width:${Math.min(100, a.match_percentage)}%"></div></div>
          </div>
        </div>
        <p class="explanation">${esc(a.explanation)}</p>
        ${a.cover_note ? `<p class="muted">Cover note: "${esc(a.cover_note)}"</p>` : ""}
        <div class="chips">
          ${(a.skill_analysis?.matched_required || []).map((s) => `<span class="chip match">${esc(s)}</span>`).join("")}
          ${(a.skill_analysis?.missing_required || []).map((s) => `<span class="chip miss">-${esc(s)}</span>`).join("")}
        </div>
        <div class="hr-action-row">
          <input type="text" class="hr-note-input req-note-input" value="${esc(a.hr_notes || "")}" placeholder="Recruiter feedback / interview notes..." />
          <button type="button" class="btn-ice btn-xs req-status-btn" data-status="shortlisted">Shortlist</button>
          <button type="button" class="btn-glass btn-xs req-status-btn" data-status="interview">Interview</button>
          <button type="button" class="btn-glass btn-xs req-status-btn" data-status="rejected">Reject</button>
          <button type="button" class="btn-glass btn-xs inspect-resume-btn" data-resume-id="${esc(a.resume_id)}">View Resume</button>
        </div>
      </article>
    `
    )
    .join("");

  wrap.querySelectorAll(".req-status-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const card = btn.closest("[data-app-id]");
      const appId = card.dataset.appId;
      const notes = card.querySelector(".req-note-input").value;
      await updateApplicationStatus(appId, btn.dataset.status, notes);
    });
  });

  wrap.querySelectorAll(".inspect-resume-btn").forEach((btn) => {
    btn.addEventListener("click", () => openResumeModal(btn.dataset.resumeId));
  });
}

async function updateApplicationStatus(appId, status, hrNotes) {
  if (state.backendOnline) {
    const res = await fetch(`/api/applications/${encodeURIComponent(appId)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ status, hr_notes: hrNotes }),
    });
    if (!res.ok) {
      const d = await res.json();
      showToast(d.detail || "Update failed");
      return;
    }
  } else {
    state.clientEngine.updateApplication(appId, { status, hr_notes: hrNotes });
  }
  await refreshData();
  renderHrRequests();
  renderHrShortlist();
  showToast(`Updated candidate status to ${status}.`);
}

function renderHrShortlist() {
  const jobF = $("hrShortJobFilter").value;
  const items = state.applications.filter(
    (a) => (a.status === "shortlisted" || a.status === "interview") && (!jobF || a.job_id === jobF)
  );
  const wrap = $("hrShortlistList");
  if (!items.length) {
    wrap.innerHTML = `<div class="muted">No shortlisted candidates yet. Shortlist applicants from Candidate Requests or AI Rank Studio.</div>`;
    return;
  }

  wrap.innerHTML = items
    .map(
      (a) => `
      <article class="candidate-card" data-app-id="${esc(a.id)}">
        <div class="candidate-top">
          <div style="display:flex;align-items:flex-start;gap:10px">
            <input type="checkbox" class="compare-chk" data-app-id="${esc(a.id)}" style="width:auto;margin-top:5px" ${state.selectedCompareIds.has(a.id) ? "checked" : ""} />
            <div>
              <div class="candidate-name">${esc(a.candidate_name)} <span class="status-pill status-${esc(a.status)}">${esc(a.status)}</span></div>
              <div class="candidate-meta">${esc(a.job_title)} (${esc(a.job_id)}) &middot; ${esc(a.current_role)} &middot; ${esc(a.years_experience)} yrs &middot; ${esc(a.education)}</div>
            </div>
          </div>
          <div class="score-box">
            <div class="score-num">${a.match_percentage.toFixed(1)}%</div>
          </div>
        </div>
        ${a.hr_notes ? `<p style="margin-top:8px;font-size:0.83rem;color:var(--ice-bright)">Recruiter Notes: ${esc(a.hr_notes)}</p>` : ""}
        <div class="hr-action-row">
          <button type="button" class="btn-glass btn-xs short-move-btn" data-status="interview">Move to Interview</button>
          <button type="button" class="btn-glass btn-xs short-move-btn" data-status="pending">Return to Pending</button>
          <button type="button" class="btn-glass btn-xs inspect-resume-btn" data-resume-id="${esc(a.resume_id)}">View Resume</button>
        </div>
      </article>
    `
    )
    .join("");

  wrap.querySelectorAll(".compare-chk").forEach((chk) => {
    chk.addEventListener("change", () => {
      if (chk.checked) {
        if (state.selectedCompareIds.size >= 3) {
          chk.checked = false;
          showToast("Select up to 3 candidates to compare.");
          return;
        }
        state.selectedCompareIds.add(chk.dataset.appId);
      } else {
        state.selectedCompareIds.delete(chk.dataset.appId);
      }
      $("hrCompareBtn").textContent = `Compare Selected (${state.selectedCompareIds.size})`;
    });
  });

  wrap.querySelectorAll(".short-move-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const appId = btn.closest("[data-app-id]").dataset.appId;
      await updateApplicationStatus(appId, btn.dataset.status, undefined);
    });
  });

  wrap.querySelectorAll(".inspect-resume-btn").forEach((btn) => {
    btn.addEventListener("click", () => openResumeModal(btn.dataset.resumeId));
  });
  $("hrCompareBtn").textContent = `Compare Selected (${state.selectedCompareIds.size})`;
}

function renderSideBySideComparison() {
  const box = $("hrCompareBox");
  const selected = state.applications.filter((a) => state.selectedCompareIds.has(a.id));
  if (selected.length < 2) {
    box.classList.add("hidden");
    showToast("Select 2 or 3 shortlisted candidates to compare.");
    return;
  }
  box.classList.remove("hidden");
  box.innerHTML = `
    <div class="card-header-row" style="margin-bottom:10px">
      <h3>Side-by-Side Finalist Comparison</h3>
      <button class="btn-glass btn-xs" id="closeCompareBtn" type="button">Clear</button>
    </div>
    <div class="compare-grid">
      ${selected
        .map(
          (a) => `
          <div class="pool-item">
            <strong>${esc(a.candidate_name)}</strong>
            <div class="muted">${esc(a.job_title)}</div>
            <div style="font-size:1.25rem;font-weight:800;color:var(--good);margin:6px 0">${a.match_percentage.toFixed(1)}%</div>
            <div class="muted">Exp: ${esc(a.years_experience)} yrs &middot; Edu: ${esc(a.education)}</div>
            <div class="muted">Skill Fit: ${(a.features.skill_score * 100).toFixed(0)}% &middot; LSA: ${(a.features.semantic_lsa_score * 100).toFixed(0)}% &middot; BM25: ${(a.features.bm25_score * 100).toFixed(0)}%</div>
            <div class="chips">${(a.skill_analysis?.matched_required || []).map((s) => `<span class="chip match">${esc(s)}</span>`).join("")}</div>
          </div>
        `
        )
        .join("")}
    </div>
  `;
  $("closeCompareBtn").addEventListener("click", () => {
    state.selectedCompareIds.clear();
    box.classList.add("hidden");
    renderHrShortlist();
  });
}

function exportShortlistCsv() {
  const items = state.applications.filter((a) => a.status === "shortlisted" || a.status === "interview");
  if (!items.length) {
    showToast("No shortlisted candidates to export.");
    return;
  }
  const rows = [
    ["Application ID", "Job ID", "Job Title", "Candidate Name", "Email", "Status", "Match %", "Experience (yrs)", "Education", "HR Notes"],
    ...items.map((a) => [
      a.id, a.job_id, a.job_title, a.candidate_name, a.candidate_email,
      a.status, a.match_percentage, a.years_experience, a.education, a.hr_notes || "",
    ]),
  ];
  const csv = rows.map((r) => r.map((v) => `"${String(v).replace(/"/g, '""')}"`).join(",")).join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "shortlisted_candidates.csv";
  a.click();
}

// ============================================================================
// HR AI RANK STUDIO & WEIGHT SLIDERS
// ============================================================================
function updateSliderReadouts() {
  const ids = [
    ["wSkill", "wSkillVal"],
    ["wLsa", "wLsaVal"],
    ["wBm25", "wBm25Val"],
    ["wExp", "wExpVal"],
    ["wEdu", "wEduVal"],
  ];
  const vals = ids.map(([id]) => Number($(id).value));
  const total = vals.reduce((a, b) => a + b, 0) || 1;
  ids.forEach(([, valId], i) => {
    const pct = ((vals[i] / total) * 100).toFixed(0);
    $(valId).textContent = `${vals[i].toFixed(2)} (${pct}%)`;
  });
}

function bindWeightSliders() {
  ["wSkill", "wLsa", "wBm25", "wExp", "wEdu"].forEach((id) => {
    $(id).addEventListener("input", updateSliderReadouts);
  });
  $("modeSelect").addEventListener("change", () => {
    const mode = $("modeSelect").value;
    if (mode === "learned" && state.learnedWeights) {
      $("wSkill").value = state.learnedWeights.skill_score;
      $("wLsa").value = state.learnedWeights.semantic_lsa_score;
      $("wBm25").value = state.learnedWeights.bm25_score;
      $("wExp").value = state.learnedWeights.experience_score;
      $("wEdu").value = state.learnedWeights.education_score;
      updateSliderReadouts();
    }
    $("weightControls").style.opacity = mode === "hybrid" ? "1" : "0.5";
  });
  updateSliderReadouts();
}

async function runRanking() {
  if (!state.jobs.length) return;
  const customDesc = $("customDesc").value.trim();
  const mode = $("modeSelect").value;
  const sortBy = $("sortBySelect") ? $("sortBySelect").value : "raw_score";
  const topK = Math.max(1, Number($("topKInput").value) || 10);

  const payload = {
    mode,
    sort_by: sortBy,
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
    if (rawSkills) payload.required_skills = rawSkills.split(",").map((s) => s.trim()).filter(Boolean);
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
      showToast(data.detail || "Ranking failed");
      return;
    }
  } else {
    data = state.clientEngine.rank(payload);
  }

  renderJobSummary(data.job, data.dsa_meta);
  renderRankedResults(data.results, data.job);
}

function renderJobSummary(job, dsaMeta = null) {
  const reqChips = (job.required_skills || []).map((s) => `<span class="chip req">${esc(s)}</span>`).join("");
  const prefChips = (job.preferred_skills || []).map((s) => `<span class="chip">${esc(s)}</span>`).join("");
  const dsaBadge = dsaMeta && dsaMeta.method
    ? `<span class="pill">DSA: ${esc(dsaMeta.method === "min_heap_top_k" ? "Min Heap Top-K O(n log k)" : "Manual Merge Sort O(n log n)")} &middot; ${esc(dsaMeta.operations)} ops &middot; ${esc(dsaMeta.time_ms)} ms</span>`
    : "";
  $("jobSummaryCard").innerHTML = `
    <div class="card-header-row" style="margin-bottom:6px">
      <h3>${esc(job.title)}</h3>
      <div class="chips" style="margin:0">${dsaBadge}<span class="pill">${esc(job.min_experience)}+ yrs &middot; ${esc(job.education_required)}</span></div>
    </div>
    <p class="muted" style="margin:0 0 8px">${esc(job.description)}</p>
    <div style="font-size:0.78rem;color:var(--muted)">Required Skills:</div>
    <div class="chips">${reqChips || '<span class="chip">Auto-detected</span>'}</div>
    ${prefChips ? `<div style="font-size:0.78rem;color:var(--muted);margin-top:8px">Preferred Skills:</div><div class="chips">${prefChips}</div>` : ""}
  `;
}

function renderRankedResults(results, job) {
  const list = $("rankedList");
  if (!results.length) {
    list.innerHTML = `<div class="glass-card">No resumes matched.</div>`;
    return;
  }

  list.innerHTML = results
    .map((item) => {
      const pct = item.match_percentage;
      const cls = pct >= 70 ? "" : pct >= 45 ? "mid" : "low";
      const f = item.features;
      const sa = item.skill_analysis;
      const gtBadge = item.ground_truth_relevance !== undefined
        ? `<span class="pill">GT Rel: ${esc(item.ground_truth_relevance)}/3</span>`
        : "";
      const canShortlist = job.id && job.id !== "AD-HOC";

      return `
        <article class="candidate-card">
          <div class="candidate-top">
            <div>
              <div class="candidate-title">
                <span class="rank-badge">#${item.rank}</span>
                <div>
                  <div class="candidate-name">${esc(item.name)} ${gtBadge}</div>
                  <div class="candidate-meta">${esc(item.current_role)} &middot; ${esc(item.years_experience)} yrs exp &middot; ${esc(item.education)}</div>
                </div>
              </div>
            </div>
            <div class="score-box">
              <div class="score-num ${cls}">${pct.toFixed(1)}%</div>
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
          <p class="explanation">${esc(item.explanation)}</p>
          <div class="chips">
            ${(sa.matched_required || []).map((s) => `<span class="chip match">${esc(s)}</span>`).join("")}
            ${(sa.partial_required || []).map((s) => `<span class="chip partial">~${esc(s)}</span>`).join("")}
            ${(sa.missing_required || []).map((s) => `<span class="chip miss">-${esc(s)}</span>`).join("")}
          </div>
          ${
            (item.transferable_skills || []).length
              ? `<div style="margin-top:8px;font-size:0.82rem;color:var(--ice-bright)"><strong>Graph Transferable:</strong> ${item.transferable_skills
                  .slice(0, 3)
                  .map((t) => `${esc(t.candidate_has)} &rarr; ${esc(t.missing_skill)} (${t.hops} hop)`)
                  .join(" &middot; ")}</div>`
              : ""
          }
          <div class="hr-action-row">
            <button type="button" class="btn-glass btn-xs inspect-resume-btn" data-resume-id="${esc(item.resume_id)}">Inspect Full Resume</button>
            ${canShortlist ? `<button type="button" class="btn-ice btn-xs studio-shortlist-btn" data-job-id="${esc(job.id)}" data-resume-id="${esc(item.resume_id)}">Shortlist for ${esc(job.id)}</button>` : ""}
          </div>
        </article>
      `;
    })
    .join("");

  list.querySelectorAll(".inspect-resume-btn").forEach((btn) => {
    btn.addEventListener("click", () => openResumeModal(btn.dataset.resumeId));
  });
  list.querySelectorAll(".studio-shortlist-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await shortlistFromRanker(btn.dataset.jobId, btn.dataset.resumeId);
    });
  });
}

async function shortlistFromRanker(jobId, resumeId) {
  if (state.backendOnline) {
    const res = await fetch("/api/hr/shortlist", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ job_id: jobId, resume_id: resumeId, status: "shortlisted" }),
    });
    if (!res.ok) {
      const d = await res.json();
      showToast(d.detail || "Could not shortlist");
      return;
    }
  } else {
    state.clientEngine.shortlistFromRanker({ job_id: jobId, resume_id: resumeId, status: "shortlisted" });
  }
  await refreshData();
  renderHrRequests();
  renderHrShortlist();
  showToast("Candidate added to Shortlisted pipeline!");
}

async function openResumeModal(resumeId) {
  let r = null;
  let lookupNote = "";
  if (state.backendOnline) {
    try {
      const res = await fetch(`/api/resumes/${encodeURIComponent(resumeId)}`);
      if (res.ok) {
        const d = await res.json();
        r = d.resume;
        lookupNote = ` · HashTable O(1) lookup (${d.lookup_operations} ops)`;
      }
    } catch {
      // fallback below
    }
  }
  if (!r) r = state.resumes.find((x) => x.id === resumeId);
  if (!r) return;
  $("modalTitle").textContent = `${r.name} (${r.id})`;
  $("modalBody").innerHTML = `
    <p class="muted">${esc(r.current_role)} &middot; ${esc(r.years_experience)} yrs &middot; ${esc(r.education)}${esc(lookupNote)}</p>
    <div class="chips" style="margin-bottom:12px">${(r.skills || []).map((s) => `<span class="chip match">${esc(s)}</span>`).join("")}</div>
    <pre class="modal-pre">${esc(r.text)}</pre>
  `;
  $("resumeModal").classList.remove("hidden");
}

async function renderPoolQueueBanner() {
  const banner = $("poolQueueBanner");
  if (!banner) return;
  if (!state.backendOnline) {
    banner.innerHTML = `<strong>FIFO Processing Queue:</strong> <span class="muted">Active in FastAPI backend mode.</span>`;
    return;
  }
  try {
    const q = await fetch("/api/dsa/queue").then((r) => r.json());
    banner.innerHTML = `
      <div class="card-header-row" style="margin:0">
        <div><strong>FIFO Resume Processing Queue</strong> <span class="muted">(Linked-List O(1) Enqueue / Dequeue)</span></div>
        <div class="chips" style="margin:0">
          <span class="pill">Pending: ${q.pending_count}</span>
          <span class="pill">Completed: ${q.completed_count}</span>
          <span class="pill">Duplicates Blocked: ${q.duplicate_rejections}</span>
        </div>
      </div>
    `;
  } catch {
    // ignore
  }
}

function renderPool(resumes) {
  $("poolCount").textContent = String(resumes.length);
  $("candidatePoolList").innerHTML = resumes
    .map(
      (r) => `
      <div class="pool-item">
        <div class="card-header-row" style="margin-bottom:4px">
          <strong>${esc(r.name)} <span class="muted">(${esc(r.id)})</span></strong>
          <span class="pill">${esc(r.years_experience)} yrs &middot; ${esc(r.education)}</span>
        </div>
        <div class="muted" style="margin-bottom:6px">${esc(r.current_role)}</div>
        <div class="chips">${(r.skills || []).map((s) => `<span class="chip">${esc(s)}</span>`).join("")}</div>
        <div style="margin-top:8px"><button type="button" class="btn-glass btn-xs inspect-resume-btn" data-resume-id="${esc(r.id)}">View Full Resume</button></div>
      </div>
    `
    )
    .join("");

  $("candidatePoolList").querySelectorAll(".inspect-resume-btn").forEach((btn) => {
    btn.addEventListener("click", () => openResumeModal(btn.dataset.resumeId));
  });
}

// ============================================================================
// IR EVALUATION LAB
// ============================================================================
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
          <td><strong>${esc(name)}</strong></td>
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
          <th>Model</th><th>P@3</th><th>P@5</th><th>R@5</th>
          <th>NDCG@5</th><th>NDCG@10</th><th>MAP</th><th>MRR</th>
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
  const padL = 170;
  const padR = 36;
  const barAreaW = width - padL - padR;
  const rowH = 38;

  const bars = entries
    .map(([label, m], i) => {
      const y = 22 + i * rowH;
      const ndcgW = Math.round(m["NDCG@5"] * barAreaW);
      const mapW = Math.round(m["MAP"] * barAreaW);
      return `
        <text x="8" y="${y + 13}" fill="#cbd5e1" font-size="11">${esc(label)}</text>
        <rect x="${padL}" y="${y}" width="${ndcgW}" height="10" rx="4" fill="#8ab4e8" />
        <text x="${padL + ndcgW + 6}" y="${y + 9}" fill="#b9d7f7" font-size="10">${m["NDCG@5"].toFixed(3)}</text>
        <rect x="${padL}" y="${y + 13}" width="${mapW}" height="10" rx="4" fill="#34d399" />
        <text x="${padL + mapW + 6}" y="${y + 22}" fill="#6ee7b7" font-size="10">${m["MAP"].toFixed(3)}</text>
      `;
    })
    .join("");

  $(containerId).innerHTML = `
    <svg viewBox="0 0 ${width} ${height}" width="100%" height="${height}">
      <rect x="${padL}" y="2" width="10" height="10" rx="2" fill="#8ab4e8" />
      <text x="${padL + 15}" y="11" fill="#8a9bb5" font-size="11">NDCG@5</text>
      <rect x="${padL + 84}" y="2" width="10" height="10" rx="2" fill="#34d399" />
      <text x="${padL + 99}" y="11" fill="#8a9bb5" font-size="11">MAP</text>
      ${bars}
    </svg>
  `;
}

function renderWeightsSvg(containerId, weights) {
  const items = Object.entries(weights);
  const width = 480;
  const height = 240;
  const padL = 150;
  const barW = 260;

  const bars = items
    .map(([k, v], i) => {
      const y = 22 + i * 40;
      const w = Math.min(barW, Math.round(v * barW * 1.4));
      return `
        <text x="8" y="${y + 15}" fill="#cbd5e1" font-size="12">${esc(k)}</text>
        <rect x="${padL}" y="${y + 3}" width="${w}" height="16" rx="5" fill="#8ab4e8" />
        <text x="${padL + w + 8}" y="${y + 15}" fill="#b9d7f7" font-size="11">${(v * 100).toFixed(1)}%</text>
      `;
    })
    .join("");

  $(containerId).innerHTML = `<svg viewBox="0 0 ${width} ${height}" width="100%" height="${height}">${bars}</svg>`;
}

// ============================================================================
// EVENT WIRING
// ============================================================================
document.addEventListener("DOMContentLoaded", () => {
  // Brand & Pre-login Nav
  $("brandHomeBtn").addEventListener("click", () => {
    if (state.session?.user) {
      switchView(state.session.user.role === "hr" ? "hr" : "candidate");
    } else {
      switchView("auth");
    }
  });
  $("navLoginBtn").addEventListener("click", () => switchView("auth"));
  $("navCandDemoBtn").addEventListener("click", () => startInteractiveDemo("candidate", 0));
  $("navHrDemoBtn").addEventListener("click", () => startInteractiveDemo("hr", 0));
  $("gateStartCandDemoBtn").addEventListener("click", () => startInteractiveDemo("candidate", 0));
  $("gateStartHrDemoBtn").addEventListener("click", () => startInteractiveDemo("hr", 0));

  // Page-by-Page Demo Wizard Controls
  $("demoSwitchRoleBtn").addEventListener("click", () => {
    startInteractiveDemo(state.demo.role === "hr" ? "candidate" : "hr", 0);
  });
  $("demoBackToLoginBtn").addEventListener("click", () => {
    if (state.session?.user) {
      switchView(state.session.user.role === "hr" ? "hr" : "candidate");
    } else {
      setAuthRole(state.demo.role);
      switchView("auth");
    }
  });
  $("demoEnterFullPortalBtn").addEventListener("click", () => launchDemo(state.demo.role));
  $("demoPrevPageBtn").addEventListener("click", () => {
    if (state.demo.page > 0) {
      state.demo.page -= 1;
      renderDemoWizard();
    }
  });
  $("demoNextPageBtn").addEventListener("click", () => {
    const maxIdx = DEMO_PAGES[state.demo.role].length - 1;
    if (state.demo.page < maxIdx) {
      state.demo.page += 1;
      renderDemoWizard();
    } else {
      launchDemo(state.demo.role);
    }
  });

  // Auth Portal
  $("authRoleCandidateBtn").addEventListener("click", () => setAuthRole("candidate"));
  $("authRoleHrBtn").addEventListener("click", () => setAuthRole("hr"));
  $("authModeLoginBtn").addEventListener("click", () => setAuthMode("login"));
  $("authModeRegisterBtn").addEventListener("click", () => setAuthMode("register"));
  $("quickDemoFillBtn").addEventListener("click", () => launchDemo(state.authRole));

  $("authForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    $("authError").classList.add("hidden");
    try {
      let session;
      if (state.authMode === "login") {
        session = await performLogin($("authEmail").value, $("authPassword").value, state.authRole);
      } else {
        session = await performRegister({
          name: $("authName").value,
          email: $("authEmail").value,
          password: $("authPassword").value,
          role: state.authRole,
          company: $("authCompany").value,
          headline: $("authHeadline").value,
        });
      }
      await enterPortalWithSession(session);
    } catch (err) {
      $("authError").textContent = err.message;
      $("authError").classList.remove("hidden");
    }
  });

  // Candidate Portal navigation & actions
  document.querySelectorAll("#candTabs .ptab").forEach((btn) => {
    btn.addEventListener("click", () => switchCandTab(btn.dataset.ctab));
  });
  $("ovEditResumeBtn").addEventListener("click", () => switchCandTab("cand-builder"));
  $("ovViewAllJobsBtn").addEventListener("click", () => switchCandTab("cand-finder"));
  $("rbSaveBtn").addEventListener("click", saveBuiltResume);
  $("rbTestBtn").addEventListener("click", () => {
    $("rtSourceSelect").value = "builder";
    $("rtPasteWrap").classList.add("hidden");
    $("rtUploadWrap").classList.add("hidden");
    switchCandTab("cand-tester");
    runResumeTester();
  });
  $("rbFindJobsBtn").addEventListener("click", () => switchCandTab("cand-finder"));
  $("rbDownloadTxtBtn").addEventListener("click", () => {
    const txt = compileBuilderPlainText();
    const blob = new Blob([txt], { type: "text/plain;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${(state.builder.name || "resume").toLowerCase().replace(/\s+/g, "_")}.txt`;
    a.click();
  });
  $("rbPrintPdfBtn").addEventListener("click", () => window.print());

  $("rtSourceSelect").addEventListener("change", () => {
    const val = $("rtSourceSelect").value;
    $("rtPasteWrap").classList.toggle("hidden", val !== "paste");
    $("rtUploadWrap").classList.toggle("hidden", val !== "upload");
  });
  $("rtRunTestBtn").addEventListener("click", runResumeTester);
  $("runJobFinderBtn").addEventListener("click", runBestJobFinder);
  $("finderModeSelect").addEventListener("change", runBestJobFinder);
  $("refreshCandAppsBtn").addEventListener("click", async () => {
    await refreshData();
    renderCandidateApplications();
    showToast("Application statuses refreshed.");
  });

  // HR Portal navigation & actions
  document.querySelectorAll("#hrTabs .ptab").forEach((btn) => {
    btn.addEventListener("click", () => switchHrTab(btn.dataset.htab));
  });
  $("hrReqJobFilter").addEventListener("change", renderHrRequests);
  $("hrReqStatusFilter").addEventListener("change", renderHrRequests);
  $("hrShortJobFilter").addEventListener("change", renderHrShortlist);
  $("hrCompareBtn").addEventListener("click", renderSideBySideComparison);
  $("hrExportCsvBtn").addEventListener("click", exportShortlistCsv);

  bindWeightSliders();
  $("runRankBtn").addEventListener("click", runRanking);
  $("jobSelect").addEventListener("change", () => {
    $("customDesc").value = "";
    runRanking();
  });
  $("refreshEvalBtn").addEventListener("click", loadEvaluation);

  $("createJobForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const reqSkills = $("newJobReqSkills").value
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    const payload = {
      title: $("newJobTitle").value,
      department: $("newJobDept").value,
      location: $("newJobLoc").value,
      min_experience: Number($("newJobExp").value) || 0,
      education_required: $("newJobEdu").value,
      required_skills: reqSkills,
      description: $("newJobDesc").value,
    };
    let job;
    if (state.backendOnline) {
      const res = await fetch("/api/jobs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        $("createJobStatus").textContent = `Error: ${data.detail}`;
        return;
      }
      job = data.job;
    } else {
      job = state.clientEngine.createJob(payload);
    }
    $("createJobForm").reset();
    await refreshData();
    $("createJobStatus").textContent = `Published ${job.id}: ${job.title}`;
    showToast(`Job ${job.id} published!`);
  });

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
    const file = $("uploadFile").files[0];
    if (!file) return;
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
      $("uploadStatus").textContent = `Uploaded & indexed ${data.resume.name}.`;
    } else {
      const ext = file.name.split(".").pop().toLowerCase();
      if (!["txt", "md"].includes(ext)) {
        $("uploadStatus").textContent = "Static mode supports .txt/.md files; run local FastAPI for .pdf/.docx.";
        return;
      }
      const text = await file.text();
      const inferredName = $("uploadName").value.trim() || file.name.replace(/\.[^.]+$/, "").replace(/[_-]+/g, " ");
      const added = state.clientEngine.addTextResume({ name: inferredName, current_role: $("uploadRole").value, text });
      $("uploadStatus").textContent = `Indexed ${added.name} in browser.`;
    }
    $("uploadForm").reset();
    await refreshData();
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
      $("uploadStatus").textContent = `Added & indexed ${data.resume.name}.`;
    } else {
      const added = state.clientEngine.addTextResume({
        name: $("pasteName").value,
        current_role: $("pasteRole").value,
        text: $("pasteText").value,
      });
      $("uploadStatus").textContent = `Added & indexed ${added.name} in browser.`;
    }
    $("pasteForm").reset();
    await refreshData();
  });

  $("modalCloseBtn").addEventListener("click", () => $("resumeModal").classList.add("hidden"));
  $("resumeModal").addEventListener("click", (e) => {
    if (e.target === $("resumeModal")) $("resumeModal").classList.add("hidden");
  });

  // Rank Studio Top-K Presets & Sort Criterion
  document.querySelectorAll(".topk-preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("topKInput").value = btn.dataset.k;
      runRanking();
    });
  });
  if ($("sortBySelect")) {
    $("sortBySelect").addEventListener("change", runRanking);
  }

  // HR Talent Pool Trie Autocomplete on Search
  $("poolSearch").addEventListener("input", async () => {
    const q = $("poolSearch").value.trim();
    const dd = $("poolTrieDropdown");
    if (!q || !dd) {
      if (dd) dd.classList.add("hidden");
      return;
    }
    const res = await queryTrieAutocomplete(q, 6);
    if (!res.matches.length) {
      dd.classList.add("hidden");
      return;
    }
    dd.innerHTML = res.matches
      .map(
        (m) => `<button type="button" class="trie-item" data-pick="${esc(m.skill)}"><span>Trie skill: <strong>${esc(m.skill)}</strong></span><span class="muted">${esc(m.category)}</span></button>`
      )
      .join("");
    dd.classList.remove("hidden");
    dd.querySelectorAll("[data-pick]").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("poolSearch").value = btn.dataset.pick;
        dd.classList.add("hidden");
        $("poolSearch").dispatchEvent(new Event("input"));
      });
    });
  });

  bindDsaLabEvents();
  initRuntime();
});

// ============================================================================
// DSA PERFORMANCE LAB & TRIE AUTOCOMPLETE HELPERS
// ============================================================================
const dsaState = {
  activeSubTab: "dsa-heap",
  mergeData: null,
  mergeStepIdx: 0,
  mergeTimer: null,
};

async function queryTrieAutocomplete(prefix, limit = 8) {
  const norm = String(prefix || "").trim().toLowerCase();
  if (!norm) return { prefix: "", matches: [], operations: 0, path: [] };
  if (state.backendOnline) {
    const res = await fetch(`/api/dsa/trie/autocomplete?prefix=${encodeURIComponent(norm)}&limit=${limit}`);
    return res.json();
  }
  const matches = state.taxonomySkills
    .filter((s) => s.toLowerCase().startsWith(norm))
    .slice(0, limit)
    .map((s) => ({ skill: s, matched_form: s, category: "taxonomy" }));
  return { prefix: norm, matches, operations: norm.length + matches.length, path: norm.split("") };
}

function bindDsaLabEvents() {
  document.querySelectorAll("#dsaLabTabs .ptab").forEach((btn) => {
    btn.addEventListener("click", () => switchDsaSubTab(btn.dataset.dtab));
  });
  $("dsaBenchRunBtn")?.addEventListener("click", runDsaBenchmark);
  $("dsaHeapRunBtn")?.addEventListener("click", runHeapVisualizer);
  $("dsaTriePrefixInput")?.addEventListener("input", runTrieVisualizer);
  $("dsaTrieInsertBtn")?.addEventListener("click", insertSkillIntoTrie);
  $("dsaGraphRunBtn")?.addEventListener("click", runGraphVisualizer);
  $("dsaHashGetBtn")?.addEventListener("click", () => runHashOp("get"));
  $("dsaHashInsertBtn")?.addEventListener("click", () => runHashOp("insert"));
  $("dsaHashDeleteBtn")?.addEventListener("click", () => runHashOp("delete"));
  $("dsaHashResetBtn")?.addEventListener("click", () => runHashOp("reset_demo"));
  $("dsaMergeRunBtn")?.addEventListener("click", runMergeVisualizer);
  $("dsaMergePrevBtn")?.addEventListener("click", () => stepMergeViz(-1));
  $("dsaMergeNextBtn")?.addEventListener("click", () => stepMergeViz(1));
  $("dsaMergePlayBtn")?.addEventListener("click", toggleMergePlay);
  $("dsaQEnqueueBtn")?.addEventListener("click", enqueueDemoResume);
  $("dsaQProcessNextBtn")?.addEventListener("click", () => processQueue("next"));
  $("dsaQProcessAllBtn")?.addEventListener("click", () => processQueue("all"));
}

function switchDsaSubTab(tabId) {
  dsaState.activeSubTab = tabId;
  document.querySelectorAll("#dsaLabTabs .ptab").forEach((b) => {
    b.classList.toggle("active", b.dataset.dtab === tabId);
  });
  document.querySelectorAll(".dtab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === tabId);
  });
  if (tabId === "dsa-heap") runHeapVisualizer();
  if (tabId === "dsa-trie") runTrieVisualizer();
  if (tabId === "dsa-graph") runGraphVisualizer();
  if (tabId === "dsa-hash") runHashVisualizer();
  if (tabId === "dsa-merge") runMergeVisualizer();
  if (tabId === "dsa-queue") runQueueVisualizer();
}

async function loadDsaLab() {
  if (!state.backendOnline) {
    $("dsaBenchTableWrap").innerHTML = `<div class="muted">Live Python DSA Performance Lab endpoints require the FastAPI backend (<code>uvicorn app.main:app</code>).</div>`;
    return;
  }
  await runDsaBenchmark();
  switchDsaSubTab(dsaState.activeSubTab);
}

async function runDsaBenchmark() {
  if (!state.backendOnline) return;
  const scaleN = Number($("dsaBenchScale").value) || 1000;
  const topK = Number($("dsaBenchTopK").value) || 10;
  const data = await fetch(`/api/dsa/benchmark?scale_n=${scaleN}&top_k=${topK}`).then((r) => r.json());
  const rows = (data.benchmarks || [])
    .map(
      (b) => `
      <tr>
        <td><strong>${esc(b.name)}</strong></td>
        <td>${esc(b.dataset_size)}</td>
        <td>${esc(b.operations)}</td>
        <td><strong>${b.execution_time_ms.toFixed(4)} ms</strong></td>
        <td><code>${esc(b.complexity)}</code></td>
        <td>${esc(b.alternative)}</td>
        <td>${b.alternative_time_ms.toFixed(4)} ms</td>
        <td><code>${esc(b.alternative_complexity)}</code></td>
      </tr>
    `
    )
    .join("");
  $("dsaBenchTableWrap").innerHTML = `
    <table>
      <thead>
        <tr>
          <th>DSA Module</th><th>Dataset Size</th><th>Operations</th><th>DSA Time</th>
          <th>DSA Complexity</th><th>Alternative Approach</th><th>Alt Time</th><th>Alt Complexity</th>
        </tr>
      </thead>
      <tbody>${rows}</tbody>
    </table>
  `;
}

async function runHeapVisualizer() {
  if (!state.backendOnline) return;
  const jobId = $("dsaHeapJobSel").value || "JOB-001";
  const k = Math.max(1, Math.min(32, Number($("dsaHeapKInput").value) || 5));
  const data = await fetch(`/api/dsa/heap/trace?job_id=${encodeURIComponent(jobId)}&k=${k}`).then((r) => r.json());

  $("dsaHeapMetrics").innerHTML = `
    <div class="glass-card kpi-card"><span class="muted">Dataset Size (N)</span><strong>${data.dataset_size}</strong></div>
    <div class="glass-card kpi-card"><span class="muted">Heap Operations</span><strong>${data.operations}</strong></div>
    <div class="glass-card kpi-card"><span class="muted">Min Heap Time</span><strong>${data.heap_time_ms.toFixed(4)} ms</strong></div>
    <div class="glass-card kpi-card"><span class="muted">Full Sort Time</span><strong>${data.full_sort_time_ms.toFixed(4)} ms</strong></div>
  `;

  // Render Binary Heap SVG Tree for up to 15 nodes
  const nodes = (data.heap_nodes || []).slice(0, 15);
  const w = 560;
  const h = 240;
  let edgesSvg = "";
  let nodesSvg = "";
  const coords = nodes.map((_, i) => {
    const level = Math.floor(Math.log2(i + 1));
    const idxInLevel = i - (2 ** level - 1);
    const totalInLevel = 2 ** level;
    const x = ((idxInLevel + 0.5) / totalInLevel) * (w - 40) + 20;
    const y = 34 + level * 58;
    return { x, y };
  });
  nodes.forEach((n, i) => {
    const p = coords[i];
    const left = 2 * i + 1;
    const right = 2 * i + 2;
    if (left < nodes.length) edgesSvg += `<line x1="${p.x}" y1="${p.y}" x2="${coords[left].x}" y2="${coords[left].y}" stroke="rgba(138,180,232,0.45)" stroke-width="1.5" />`;
    if (right < nodes.length) edgesSvg += `<line x1="${p.x}" y1="${p.y}" x2="${coords[right].x}" y2="${coords[right].y}" stroke="rgba(138,180,232,0.45)" stroke-width="1.5" />`;
    nodesSvg += `
      <circle cx="${p.x}" cy="${p.y}" r="20" fill="${i === 0 ? "#1f3a5c" : "#0b1220"}" stroke="${i === 0 ? "#34d399" : "#8ab4e8"}" stroke-width="1.8" />
      <text x="${p.x}" y="${p.y - 2}" text-anchor="middle" fill="#f1f5fb" font-size="9.5" font-weight="700">${esc(n.score)}%</text>
      <text x="${p.x}" y="${p.y + 9}" text-anchor="middle" fill="#93a4be" font-size="8">${esc(n.id)}</text>
    `;
  });
  $("dsaHeapSvg").innerHTML = `<svg viewBox="0 0 ${w} ${h}" width="100%" height="${h}">${edgesSvg}${nodesSvg}</svg>`;

  const traceRows = (data.trace || []).filter((t) => t.action !== "skip").slice(0, 8);
  $("dsaHeapTrace").innerHTML = `
    <div class="chips" style="margin-top:0">
      ${(data.top_k || []).map((x) => `<span class="chip match">#${x.rank} ${esc(x.name)} (${x.match_percentage}%)</span>`).join("")}
    </div>
    ${traceRows
      .map(
        (t) => `<div class="audit-item">Step ${t.step}: <strong>${esc(t.action)}</strong> &mdash; ${esc(t.candidate)} (${(t.score[0] * 100).toFixed(1)}%)${t.evicted ? `, evicted ${esc(t.evicted)}` : ""}</div>`
      )
      .join("")}
  `;
}

async function runTrieVisualizer() {
  if (!state.backendOnline) return;
  const prefix = $("dsaTriePrefixInput").value.trim();
  const data = await queryTrieAutocomplete(prefix, 12);
  $("dsaTrieStats").textContent = `Nodes: ${data.node_count || "-"} | Unique Skills: ${data.unique_skills || "-"} | Ops for "${data.prefix}": ${data.operations}`;
  $("dsaTrieOutput").innerHTML = `
    <div class="muted" style="margin-bottom:8px">Traversed path: <code>ROOT ${(data.path || []).map((c) => "&rarr; " + esc(c)).join(" ")}</code></div>
    <div class="chips">${(data.matches || []).map((m) => `<span class="chip match">${esc(m.skill)} <small style="opacity:0.7">(${esc(m.category)})</small></span>`).join("") || '<span class="muted">No matching skills</span>'}</div>
    <div class="divider"><span>Subtree Snapshot</span></div>
    <div class="chips">${(data.subtree || []).slice(0, 12).map((n) => `<span class="chip">${esc(n.prefix)}${n.is_end ? " *" : ""}</span>`).join("")}</div>
  `;
}

async function insertSkillIntoTrie() {
  if (!state.backendOnline) return;
  const term = $("dsaTrieInsertTerm").value.trim();
  const cat = $("dsaTrieInsertCat").value.trim() || "custom";
  if (!term) return;
  const res = await fetch("/api/dsa/trie/insert", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ term, category: cat }),
  }).then((r) => r.json());
  $("dsaTriePrefixInput").value = term.slice(0, Math.min(3, term.length));
  showToast(res.duplicate ? `"${term}" already in Trie (deduplicated).` : `Inserted "${term}" in ${res.operations} O(L) steps!`);
  await runTrieVisualizer();
}

async function runGraphVisualizer() {
  if (!state.backendOnline) return;
  const skill = $("dsaGraphSkillSel").value || "python";
  const method = $("dsaGraphMethodSel").value || "bfs";
  const depth = Number($("dsaGraphDepthSel").value) || 2;
  const data = await fetch(`/api/dsa/graph/explore?skill=${encodeURIComponent(skill)}&method=${method}&depth=${depth}`).then((r) => r.json());

  const visited = (data.visited || []).slice(0, 16);
  const w = 540;
  const h = 300;
  const cx = w / 2;
  const cy = h / 2;
  const pos = {};
  visited.forEach((n, idx) => {
    if (idx === 0) {
      pos[n.skill] = { x: cx, y: cy };
    } else {
      const ring = n.depth === 1 ? 82 : 132;
      const angle = ((idx - 1) / Math.max(1, visited.length - 1)) * Math.PI * 2;
      pos[n.skill] = { x: cx + Math.cos(angle) * ring * 1.35, y: cy + Math.sin(angle) * ring };
    }
  });

  let edgesSvg = "";
  (data.subgraph_edges || []).forEach((e) => {
    const a = pos[e.source];
    const b = pos[e.target];
    if (a && b) {
      edgesSvg += `<line x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}" stroke="rgba(138,180,232,0.38)" stroke-width="1.5" />`;
    }
  });
  let nodesSvg = "";
  visited.forEach((n, idx) => {
    const p = pos[n.skill];
    nodesSvg += `
      <circle cx="${p.x}" cy="${p.y}" r="${idx === 0 ? 22 : 15}" fill="${idx === 0 ? "#1f3a5c" : "#0b1220"}" stroke="${idx === 0 ? "#34d399" : "#8ab4e8"}" stroke-width="1.8" />
      <text x="${p.x}" y="${p.y + 4}" text-anchor="middle" fill="#f1f5fb" font-size="9.5" font-weight="650">${esc(n.skill)}</text>
    `;
  });
  $("dsaGraphSvg").innerHTML = `<svg viewBox="0 0 ${w} ${h}" width="100%" height="${h}">${edgesSvg}${nodesSvg}</svg>`;

  $("dsaGraphTrace").innerHTML = `
    <div class="audit-item"><strong>${esc(method.toUpperCase())} Operations:</strong> ${data.operations} &middot; Graph Size: ${data.total_nodes} nodes / ${data.total_edges} edges</div>
    <div class="chips">${visited.map((n, i) => `<span class="chip ${i === 0 ? "match" : ""}">${i + 1}. ${esc(n.skill)} (d=${n.depth})</span>`).join("")}</div>
  `;
}

async function runHashVisualizer() {
  if (!state.backendOnline) return;
  const data = await fetch("/api/dsa/hash-table").then((r) => r.json());
  renderHashState(data);
}

async function runHashOp(action) {
  if (!state.backendOnline) return;
  const key = $("dsaHashKeyInput").value.trim();
  const value = $("dsaHashValInput").value.trim();
  const res = await fetch("/api/dsa/hash-table/op", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action, key, value: value || null }),
  });
  const data = await res.json();
  if (!res.ok) {
    showToast(data.detail || "HashTable operation failed");
    return;
  }
  $("dsaHashOpResult").textContent = `HashTable ${action}: ${JSON.stringify(data.result)}`;
  renderHashState(data);
}

function renderHashState(data) {
  const s = data.stats || {};
  $("dsaHashStats").innerHTML = `
    <div class="glass-card kpi-card"><span class="muted">Keys Stored</span><strong>${s.size}</strong></div>
    <div class="glass-card kpi-card"><span class="muted">Bucket Capacity</span><strong>${s.capacity}</strong></div>
    <div class="glass-card kpi-card"><span class="muted">Load Factor</span><strong>${s.load_factor}</strong></div>
    <div class="glass-card kpi-card"><span class="muted">Collisions / Resizes</span><strong>${s.collision_count} / ${s.resize_count}</strong></div>
  `;
  $("dsaHashBuckets").innerHTML = (data.buckets || [])
    .filter((b) => b.length > 0)
    .slice(0, 24)
    .map(
      (b) => `
      <div class="hash-bucket-card ${b.length > 1 ? "collision" : ""}">
        <strong>Bucket #${b.bucket}</strong> <span class="muted">(${b.length} ${b.length > 1 ? "chained!" : "node"})</span>
        <div class="chips" style="margin-top:6px">${b.keys.map((k) => `<span class="chip">${esc(k)}</span>`).join(" &rarr; ")}</div>
      </div>
    `
    )
    .join("");
}

async function runMergeVisualizer() {
  if (!state.backendOnline) return;
  clearInterval(dsaState.mergeTimer);
  dsaState.mergeTimer = null;
  $("dsaMergePlayBtn").textContent = "Play Animation";

  const jobId = $("dsaMergeJobSel").value || "JOB-001";
  const sortBy = $("dsaMergeSortBy").value || "raw_score";
  const data = await fetch(`/api/dsa/merge-sort/trace?job_id=${encodeURIComponent(jobId)}&sort_by=${sortBy}`).then((r) => r.json());
  dsaState.mergeData = data;
  dsaState.mergeStepIdx = 0;

  $("dsaMergeMetrics").innerHTML = `
    <div class="glass-card kpi-card"><span class="muted">Dataset Size (N)</span><strong>${data.dataset_size}</strong></div>
    <div class="glass-card kpi-card"><span class="muted">Comparisons / Writes</span><strong>${data.comparisons} / ${data.writes}</strong></div>
    <div class="glass-card kpi-card"><span class="muted">Merge Sort Time</span><strong>${data.merge_sort_time_ms.toFixed(4)} ms</strong></div>
    <div class="glass-card kpi-card"><span class="muted">Python Timsort Time</span><strong>${data.builtin_sort_time_ms.toFixed(4)} ms</strong></div>
  `;
  renderMergeStep();
}

function renderMergeStep() {
  const data = dsaState.mergeData;
  if (!data || !data.steps.length) return;
  const step = data.steps[dsaState.mergeStepIdx];
  $("dsaMergeStepTitle").textContent = `Merge Step ${dsaState.mergeStepIdx + 1} of ${data.steps.length} (Depth ${step.depth}, Range [${step.range[0]}..${step.range[1]}])`;
  const maxVal = Math.max(...step.merged_preview.map((x) => x.value), 0.01);
  $("dsaMergeBars").innerHTML = step.merged_preview
    .map((item) => {
      const h = Math.max(18, Math.round((item.value / maxVal) * 165));
      return `
        <div class="merge-bar-col">
          <strong style="font-size:0.78rem">${(item.value * 100).toFixed(0)}%</strong>
          <div class="merge-bar-fill" style="height:${h}px"></div>
          <div class="merge-bar-label" title="${esc(item.name)}">${esc(item.name)}</div>
        </div>
      `;
    })
    .join("");
}

function stepMergeViz(delta) {
  const steps = dsaState.mergeData?.steps || [];
  if (!steps.length) return;
  dsaState.mergeStepIdx = Math.max(0, Math.min(steps.length - 1, dsaState.mergeStepIdx + delta));
  renderMergeStep();
}

function toggleMergePlay() {
  if (dsaState.mergeTimer) {
    clearInterval(dsaState.mergeTimer);
    dsaState.mergeTimer = null;
    $("dsaMergePlayBtn").textContent = "Play Animation";
    return;
  }
  $("dsaMergePlayBtn").textContent = "Pause";
  dsaState.mergeTimer = setInterval(() => {
    const steps = dsaState.mergeData?.steps || [];
    if (dsaState.mergeStepIdx >= steps.length - 1) {
      clearInterval(dsaState.mergeTimer);
      dsaState.mergeTimer = null;
      $("dsaMergePlayBtn").textContent = "Play Animation";
      return;
    }
    stepMergeViz(1);
  }, 500);
}

async function runQueueVisualizer() {
  if (!state.backendOnline) return;
  const snap = await fetch("/api/dsa/queue").then((r) => r.json());
  renderQueueSnapshot(snap);
}

async function enqueueDemoResume() {
  if (!state.backendOnline) return;
  const res = await fetch("/api/dsa/queue/enqueue", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      candidate_name: $("dsaQName").value,
      filename: $("dsaQFile").value,
      text: $("dsaQText").value,
    }),
  }).then((r) => r.json());
  $("dsaQMsg").textContent = res.duplicate
    ? "Duplicate prevented! Exact filename + content hash already queued or processed."
    : `Enqueued ${res.item.queue_id} (${res.item.candidate_name}) at tail in O(1).`;
  renderQueueSnapshot(res.snapshot);
}

async function processQueue(mode) {
  if (!state.backendOnline) return;
  const url = mode === "all" ? "/api/dsa/queue/process-all" : "/api/dsa/queue/process-next";
  const res = await fetch(url, { method: "POST" }).then((r) => r.json());
  renderQueueSnapshot(res.snapshot);
  await refreshData();
  renderPoolQueueBanner();
  showToast(mode === "all" ? `Processed ${res.processed_count} queued resumes.` : "Dequeued & processed next resume in FIFO order.");
}

function renderQueueSnapshot(snap) {
  const fifo = snap.fifo_order || [];
  $("dsaQueueView").innerHTML = `
    <div class="chips" style="margin-top:0;margin-bottom:12px">
      <span class="pill">Pending: ${snap.pending_count}</span>
      <span class="pill">Completed: ${snap.completed_count}</span>
      <span class="pill">Duplicates Blocked: ${snap.duplicate_rejections}</span>
      <span class="pill">Queue Ops: ${snap.operations}</span>
    </div>
    <div class="queue-chain">
      ${fifo.length ? fifo.map((id) => `<div class="queue-node-box">${esc(id)} (pending)</div>`).join("<span>&rarr;</span>") : '<span class="muted">Pending FIFO queue is empty.</span>'}
    </div>
    <div class="stack-list">
      ${(snap.items || []).slice(0, 8).map((item) => `
        <div class="audit-item" style="display:flex;justify-content:space-between;align-items:center">
          <span><strong>${esc(item.queue_id)}</strong> &middot; ${esc(item.candidate_name)} (${esc(item.filename)})</span>
          <span class="status-pill status-${item.status === "completed" ? "shortlisted" : item.status === "failed" ? "rejected" : "pending"}">${esc(item.status)}</span>
        </div>
      `).join("")}
    </div>
  `;
}
