/**
 * Pure-browser NLP, Skill Ontology, TF-IDF, Okapi BM25, LSA SVD, Hybrid Ranker & Portal State
 * Mirrors the Python DS pipeline so the app runs 100% client-side on GitHub Pages.
 */

const STOPWORDS = new Set([
  "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
  "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
  "will", "with", "you", "your", "we", "our", "they", "their", "this", "these",
  "those", "into", "over", "using", "used", "use", "build", "built", "work",
  "working", "strong", "plus", "required", "preferred", "experience", "years",
  "year", "team", "teams", "role", "looking", "seeking", "join"
]);

const EDU_LEVELS = { high_school: 0, bachelors: 1, masters: 2, phd: 3 };

const SECTION_ALIASES = {
  summary: ["summary", "profile", "objective", "about", "professional summary"],
  education: ["education", "academic background", "academics", "qualifications"],
  experience: ["experience", "work experience", "professional experience", "employment"],
  skills: ["skills", "technical skills", "core skills", "competencies", "tech stack"],
  projects: ["projects", "key projects", "selected projects"],
  certifications: ["certifications", "certificates", "awards", "licenses"],
};

function simpleLemmatize(token) {
  if (token.length <= 4) return token;
  const rules = [
    ["ization", "ize"], ["ational", "ate"], ["fulness", "ful"], ["iveness", "ive"],
    ["ements", "e"], ["ment", ""], ["ings", ""], ["ing", ""], ["ies", "y"],
    ["ied", "y"], ["ers", "er"], ["ed", ""], ["es", ""]
  ];
  for (const [suf, rep] of rules) {
    if (token.endsWith(suf) && token.length - suf.length >= 3) {
      return token.slice(0, token.length - suf.length) + rep;
    }
  }
  if (token.endsWith("s") && !token.endsWith("ss") && token.length > 4) {
    return token.slice(0, -1);
  }
  return token;
}

function cleanText(text) {
  return String(text || "")
    .replace(/\r\n/g, "\n")
    .replace(/\r/g, "\n")
    .toLowerCase()
    .replace(/[^a-z0-9\+\#\.\-/&\s]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function tokenize(text) {
  const cleaned = cleanText(text);
  const raw = cleaned.match(/[a-z0-9][a-z0-9\+\#\.\-/]*/g) || [];
  const out = [];
  for (let tok of raw) {
    tok = tok.replace(/^[.\-/]+|[.\-/]+$/g, "");
    if (!tok || STOPWORDS.has(tok)) continue;
    tok = simpleLemmatize(tok);
    if (tok.length >= 2 || tok === "r" || tok === "c") out.push(tok);
  }
  return out;
}

function generateNgrams(tokens) {
  const grams = [...tokens];
  for (let i = 0; i < tokens.length - 1; i++) {
    grams.push(`${tokens[i]} ${tokens[i + 1]}`);
  }
  return grams;
}

function extractYearsExperience(text) {
  const low = String(text || "").toLowerCase();
  const explicit = [...low.matchAll(/(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s*(?:of\s*)?(?:industry\s+|hands-on\s+|applied\s+)?(?:experience)?/g)]
    .map((m) => parseFloat(m[1]))
    .filter((v) => v <= 45);
  if (explicit.length) return Math.max(...explicit);
  const ranges = [...low.matchAll(/((?:19|20)\d{2})\s*[-–]\s*((?:19|20)\d{2}|present|current)/g)];
  if (ranges.length) {
    const curYear = new Date().getFullYear();
    const starts = ranges.map((r) => parseInt(r[1], 10));
    const ends = ranges.map((r) => (r[2] === "present" || r[2] === "current" ? curYear : parseInt(r[2], 10)));
    return Math.max(0, Math.max(...ends) - Math.min(...starts));
  }
  return 0;
}

function extractEducationLevel(text) {
  const low = String(text || "").toLowerCase();
  if (/\b(ph\.?\s*d\.?|doctorate|doctoral)\b/.test(low)) return "phd";
  if (/\b(m\.?\s*s\.?|m\.?\s*tech|m\.?\s*stat|mba|master'?s|masters)\b/.test(low)) return "masters";
  if (/\b(b\.?\s*tech|b\.?\s*e\.?|b\.?\s*sc|b\.?\s*s\.?|b\.?\s*a\.?|b\.?\s*com|b\.?\s*des|bachelor'?s|bachelors)\b/.test(low)) return "bachelors";
  if (/\b(high\s*school|secondary\s*school|diploma|ged|12th)\b/.test(low)) return "high_school";
  return "bachelors";
}

function extractSections(text) {
  const aliasLookup = {};
  for (const [key, aliases] of Object.entries(SECTION_ALIASES)) {
    for (const a of aliases) aliasLookup[a] = key;
  }
  const sortedAliases = Object.keys(aliasLookup).sort((a, b) => b.length - a.length);
  const sections = { header: [] };
  let current = "header";
  for (const line of String(text || "").split(/\r?\n/)) {
    const stripped = line.trim();
    if (!stripped) continue;
    const low = stripped.toLowerCase().replace(/:$/, "");
    const matched = sortedAliases.find((a) => low === a || low.startsWith(`${a}:`));
    if (matched) {
      current = aliasLookup[matched];
      if (!sections[current]) sections[current] = [];
      const colonIdx = stripped.indexOf(":");
      const rest = colonIdx >= 0 ? stripped.slice(colonIdx + 1).trim() : "";
      if (rest) sections[current].push(rest);
    } else {
      if (!sections[current]) sections[current] = [];
      sections[current].push(stripped);
    }
  }
  const out = {};
  for (const [k, lines] of Object.entries(sections)) {
    if (lines.length) out[k] = lines.join("\n");
  }
  return out;
}

export class ClientRankingEngine {
  constructor(bundle) {
    this.bundle = bundle;
    this.jobs = JSON.parse(JSON.stringify(bundle.jobs));
    this.resumes = JSON.parse(JSON.stringify(bundle.resumes));
    this.labels = bundle.relevance_labels || {};
    this.benchmark = bundle.benchmark;
    this.defaultWeights = bundle.default_weights;
    this.learnedWeights = bundle.benchmark?.learned_weights || bundle.default_weights;
    this.relatedSkills = bundle.related_skills || {};
    this.skillTaxonomy = bundle.skill_taxonomy || {};
    this.lsaModel = bundle.lsa_model;

    this.aliasMap = new Map();
    for (const [canonical, meta] of Object.entries(this.skillTaxonomy)) {
      this.aliasMap.set(canonical.toLowerCase(), canonical);
      for (const alias of meta.aliases || []) {
        this.aliasMap.set(String(alias).toLowerCase(), canonical);
      }
    }
    this.sortedForms = [...this.aliasMap.keys()].sort((a, b) => b.length - a.length);

    this.users = this._seedUsers();
    this.rebuildIndex();
    this.applications = this._seedApplications();
  }

  _seedUsers() {
    return [
      {
        id: "USR-CAND-DEMO",
        name: "Priya Nair",
        email: "priya.nair@demo.ai",
        password: "demo123",
        role: "candidate",
        headline: "Machine Learning & NLP Engineer",
        resume_id: "RES-002",
      },
      {
        id: "USR-CAND-DS",
        name: "Aarav Mehta",
        email: "aarav.mehta@demo.ai",
        password: "demo123",
        role: "candidate",
        headline: "Senior Data Scientist",
        resume_id: "RES-001",
      },
      {
        id: "USR-HR-DEMO",
        name: "Anjali Rao",
        email: "hr@talentpulse.ai",
        password: "demo123",
        role: "hr",
        company: "TalentPulse AI Labs",
        headline: "Head of Technical Recruiting",
      },
    ];
  }

  _seedApplications() {
    const specs = [
      ["JOB-002", "RES-002", "shortlisted", "priya.nair@demo.ai", "Strong PyTorch + semantic search alignment; schedule technical screen.", "Applied via Best Match Finder — 4 yrs fine-tuning BERT & Qdrant retrieval."],
      ["JOB-002", "RES-011", "interview", "siddharth.rao@demo.ai", "Panel scheduled for Friday 11:00 AM IST.", "Built hybrid BM25 + neural ranking microservices at DocuFind."],
      ["JOB-001", "RES-001", "shortlisted", "aarav.mehta@demo.ai", "Top DS match (XGBoost, PySpark, Bayesian A/B testing).", "Excited to lead experimentation & predictive modeling initiatives."],
      ["JOB-001", "RES-003", "pending", "rohan.kulkarni@demo.ai", "", "5+ yrs credit risk modeling & statistical hypothesis testing."],
      ["JOB-004", "RES-005", "pending", "vikram.singh@demo.ai", "", "High-throughput FastAPI, Postgres, Redis & Kubernetes experience."],
      ["JOB-005", "RES-006", "shortlisted", "ananya.gupta@demo.ai", "Great Spark + Kafka + Snowflake pipeline background.", "Interested in streaming ETL architecture role."],
      ["JOB-003", "RES-004", "pending", "sneha.verma@demo.ai", "", "4 yrs BigQuery, dbt, Tableau & Growth experimentation."],
      ["JOB-007", "RES-008", "interview", "meera.krishnan@demo.ai", "PhD Computer Vision + ONNX/CUDA optimization.", "Published vision perception scientist seeking applied research role."],
    ];
    const jobsMap = Object.fromEntries(this.jobs.map((j) => [j.id, j]));
    const resMap = Object.fromEntries(this.resumes.map((r) => [r.id, r]));
    const out = [];
    let idx = 1;
    for (const [jobId, resId, status, email, notes, cover] of specs) {
      const job = jobsMap[jobId];
      const r = resMap[resId];
      if (!job || !r) continue;
      const analysis = this.scoreResumeAgainstJob({
        resume_text: r.text,
        job,
        skills: r.skills,
        years_experience: r.years_experience,
        education: r.education,
        candidate_name: r.name,
      });
      out.push({
        id: `APP-${String(idx++).padStart(3, "0")}`,
        job_id: job.id,
        job_title: job.title,
        resume_id: r.id,
        candidate_name: r.name,
        candidate_email: email,
        current_role: r.current_role || "Candidate",
        years_experience: r.years_experience || 0,
        education: r.education || "bachelors",
        skills: r.skills || [],
        match_percentage: analysis.match_percentage,
        features: analysis.features,
        skill_analysis: analysis.skill_analysis,
        explanation: analysis.explanation,
        cover_note: cover,
        status,
        hr_notes: notes,
        created_at: new Date().toISOString(),
        updated_at: new Date().toISOString(),
      });
    }
    return out;
  }

  login({ email, password, role }) {
    const em = String(email || "").trim().toLowerCase();
    const u = this.users.find((x) => x.email.toLowerCase() === em && x.role === role);
    if (!u || u.password !== password) {
      throw new Error("Invalid email, password, or portal role.");
    }
    const { password: _, ...pub } = u;
    return { token: `static-${Date.now()}`, user: pub };
  }

  register({ name, email, password, role, company, headline }) {
    const em = String(email || "").trim().toLowerCase();
    if (!name.trim() || !em || password.length < 4) {
      throw new Error("Name, valid email, and password (4+ chars) are required.");
    }
    if (this.users.some((x) => x.email.toLowerCase() === em && x.role === role)) {
      throw new Error("Account already exists in this portal.");
    }
    const u = {
      id: `USR-${Date.now().toString(36).toUpperCase()}`,
      name: name.trim(),
      email: em,
      password,
      role,
      company: role === "hr" ? (company || "Partner Company").trim() : undefined,
      headline: (headline || (role === "candidate" ? "Job Seeker" : "Talent Recruiter")).trim(),
    };
    this.users.push(u);
    const { password: _, ...pub } = u;
    return { token: `static-${Date.now()}`, user: pub };
  }

  normalizeSkill(s) {
    const cleaned = String(s || "").trim().toLowerCase().replace(/\s+/g, " ");
    return this.aliasMap.get(cleaned) || cleaned;
  }

  normalizeSkills(list) {
    const seen = new Set();
    const out = [];
    for (const s of list || []) {
      const norm = this.normalizeSkill(s);
      if (norm && !seen.has(norm)) {
        seen.add(norm);
        out.push(norm);
      }
    }
    return out;
  }

  extractSkills(text) {
    const raw = String(text || "");
    const lowered = raw.toLowerCase();
    const found = new Set();
    for (const form of this.sortedForms) {
      if (form === "r") {
        if (/(?<![A-Za-z0-9])R(?![A-Za-z0-9&\.])/.test(raw)) found.add("r");
        continue;
      }
      const escaped = form.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      const re = new RegExp(`(?<![a-z0-9])${escaped}(?![a-z0-9])`);
      if (re.test(lowered)) {
        found.add(this.aliasMap.get(form));
      }
    }
    return [...found].sort();
  }

  computeSkillAlignment(reqSkills, prefSkills, candSkills) {
    const req = this.normalizeSkills(reqSkills);
    const pref = this.normalizeSkills(prefSkills);
    const cand = new Set(this.normalizeSkills(candSkills));

    const matchedReq = [];
    const partialReq = [];
    const missingReq = [];
    let reqScoreSum = 0;

    for (const skill of req) {
      if (cand.has(skill)) {
        matchedReq.push(skill);
        reqScoreSum += 1.0;
      } else {
        const neighbors = this.relatedSkills[skill] || {};
        let bestPartial = 0;
        for (const [n, w] of Object.entries(neighbors)) {
          if (cand.has(n) && w > bestPartial) bestPartial = w;
        }
        if (bestPartial > 0) {
          partialReq.push(skill);
          reqScoreSum += 0.55 * bestPartial;
        } else {
          missingReq.push(skill);
        }
      }
    }

    const matchedPref = pref.filter((s) => cand.has(s));
    const missingPref = pref.filter((s) => !cand.has(s));
    const reqCov = req.length ? reqScoreSum / req.length : 1.0;
    const prefCov = pref.length ? matchedPref.length / pref.length : 1.0;
    let score = 1.0;
    if (req.length && pref.length) score = 0.78 * reqCov + 0.22 * prefCov;
    else if (req.length) score = reqCov;
    else if (pref.length) score = prefCov;
    score = Math.min(1.0, score);

    return {
      score: Number(score.toFixed(4)),
      required_coverage: Number(reqCov.toFixed(4)),
      preferred_coverage: Number(prefCov.toFixed(4)),
      matched_required: matchedReq,
      partial_required: partialReq,
      missing_required: missingReq,
      matched_preferred: matchedPref,
      missing_preferred: missingPref,
      all_candidate_skills: [...cand].sort(),
    };
  }

  vectorizeTfidf(text) {
    const vocab = this.lsaModel.vocab;
    const idf = this.lsaModel.idf;
    const terms = generateNgrams(tokenize(text));
    const counts = new Map();
    for (const t of terms) {
      if (t in vocab) counts.set(t, (counts.get(t) || 0) + 1);
    }
    const vec = new Float64Array(idf.length);
    let normSq = 0;
    for (const [t, tf] of counts.entries()) {
      const idx = vocab[t];
      const val = (1.0 + Math.log(tf)) * idf[idx];
      vec[idx] = val;
      normSq += val * val;
    }
    const norm = Math.sqrt(normSq) || 1.0;
    for (let i = 0; i < vec.length; i++) vec[i] /= norm;
    return vec;
  }

  projectLsa(tfidfVec) {
    const basis = this.lsaModel.lsa_basis;
    const out = new Float64Array(basis.length);
    let normSq = 0;
    for (let r = 0; r < basis.length; r++) {
      const row = basis[r];
      let sum = 0;
      for (let c = 0; c < row.length; c++) {
        if (tfidfVec[c] !== 0) sum += tfidfVec[c] * row[c];
      }
      out[r] = sum;
      normSq += sum * sum;
    }
    const norm = Math.sqrt(normSq) || 1.0;
    for (let r = 0; r < out.length; r++) out[r] /= norm;
    return out;
  }

  dot(a, b) {
    let s = 0;
    for (let i = 0; i < a.length; i++) s += a[i] * b[i];
    return s;
  }

  rebuildIndex() {
    this.docCounts = [];
    this.docLengths = [];
    const docFreqs = new Map();
    this.resumeTfidf = [];
    this.resumeLsa = [];

    for (const r of this.resumes) {
      const terms = generateNgrams(tokenize(r.text));
      this.docLengths.push(terms.length);
      const counts = new Map();
      for (const t of terms) counts.set(t, (counts.get(t) || 0) + 1);
      this.docCounts.push(counts);
      for (const t of counts.keys()) docFreqs.set(t, (docFreqs.get(t) || 0) + 1);

      const tfidf = this.vectorizeTfidf(r.text);
      this.resumeTfidf.push(tfidf);
      this.resumeLsa.push(this.projectLsa(tfidf));
    }

    const N = Math.max(1, this.resumes.length);
    this.avgDocLen = this.docLengths.reduce((a, b) => a + b, 0) / N;
    this.bm25Idf = new Map();
    for (const [t, df] of docFreqs.entries()) {
      this.bm25Idf.set(t, Math.log((N - df + 0.5) / (df + 0.5) + 1.0));
    }
  }

  bm25Normalized(queryText) {
    const qTerms = generateNgrams(tokenize(queryText));
    const k1 = 1.5;
    const b = 0.75;
    const raw = this.resumes.map((_, i) => {
      const dl = this.docLengths[i];
      const counts = this.docCounts[i];
      const normFactor = 1.0 - b + b * (dl / Math.max(1.0, this.avgDocLen));
      let total = 0;
      for (const t of qTerms) {
        const tf = counts.get(t);
        if (!tf) continue;
        const idf = this.bm25Idf.get(t) || 0;
        total += idf * ((tf * (k1 + 1.0)) / (tf + k1 * normFactor));
      }
      return total;
    });
    const maxVal = Math.max(...raw, 0);
    return maxVal <= 1e-12 ? raw.map(() => 0) : raw.map((v) => v / maxVal);
  }

  _resolveJob(payload) {
    if (payload.job_id) {
      const found = this.jobs.find((j) => j.id === payload.job_id);
      if (!found) throw new Error(`Job ${payload.job_id} not found`);
      return found;
    }
    const title = (payload.job_title || "Custom Role").trim();
    const desc = (payload.job_description || "").trim();
    const fullText = `${title}\n${desc}`;
    const extracted = this.extractSkills(fullText);
    return {
      id: "AD-HOC",
      title,
      department: "Ad-hoc Query",
      location: "Custom",
      min_experience:
        payload.min_experience !== undefined && payload.min_experience !== null
          ? Number(payload.min_experience)
          : extractYearsExperience(fullText),
      education_required: (payload.education_required || extractEducationLevel(fullText)).toLowerCase(),
      required_skills: payload.required_skills?.length
        ? this.normalizeSkills(payload.required_skills)
        : extracted,
      preferred_skills: this.normalizeSkills(payload.preferred_skills || []),
      description: desc,
    };
  }

  createJob(payload) {
    const title = (payload.title || "").trim();
    const desc = (payload.description || "").trim();
    if (!title || !desc) throw new Error("Job title and description are required.");
    const fullText = `${title}\n${desc}`;
    const job = {
      id: `JOB-CUSTOM-${String(this.jobs.length + 1).padStart(3, "0")}`,
      title,
      department: (payload.department || "Custom").trim(),
      location: (payload.location || "Remote").trim(),
      min_experience:
        payload.min_experience !== undefined && payload.min_experience !== null
          ? Number(payload.min_experience)
          : extractYearsExperience(fullText),
      education_required: (payload.education_required || extractEducationLevel(fullText)).toLowerCase(),
      required_skills: payload.required_skills?.length
        ? this.normalizeSkills(payload.required_skills)
        : this.extractSkills(fullText),
      preferred_skills: this.normalizeSkills(payload.preferred_skills || []),
      description: desc,
    };
    this.jobs.push(job);
    return job;
  }

  addTextResume({ name, current_role, text, years_experience, education, skills, resume_id }) {
    const existingIdx = resume_id ? this.resumes.findIndex((r) => r.id === resume_id) : -1;
    const id = existingIdx >= 0 ? resume_id : `RES-U${String(this.resumes.length + 1).padStart(3, "0")}`;
    const extracted = this.extractSkills(text);
    const mergedSkills = skills?.length ? this.normalizeSkills([...skills, ...extracted]) : extracted;
    const resume = {
      id,
      name: (name || id).trim(),
      current_role: (current_role || "Uploaded Candidate").trim(),
      years_experience:
        years_experience !== undefined && years_experience !== null
          ? Number(years_experience)
          : extractYearsExperience(text),
      education: (education || extractEducationLevel(text)).toLowerCase(),
      skills: mergedSkills,
      text: text.trim(),
    };
    if (existingIdx >= 0) this.resumes[existingIdx] = resume;
    else this.resumes.push(resume);
    this.rebuildIndex();
    return resume;
  }

  _normalizeWeights(rawW) {
    const wSum = Object.values(rawW).reduce((a, b) => a + Math.max(0, b), 0) || 1;
    return Object.fromEntries(
      Object.entries(rawW).map(([k, v]) => [k, Number((Math.max(0, v) / wSum).toFixed(4))])
    );
  }

  _buildExplanation(name, candYears, minExp, skillInfo, features) {
    const reqTotal =
      skillInfo.matched_required.length +
      skillInfo.partial_required.length +
      skillInfo.missing_required.length;
    const parts = [];
    if (reqTotal > 0) {
      parts.push(`Matched ${skillInfo.matched_required.length}/${reqTotal} required skills`);
      if (skillInfo.partial_required.length) {
        parts.push(`related coverage for ${skillInfo.partial_required.join(", ")}`);
      }
    }
    if (skillInfo.missing_required.length) {
      const slice = skillInfo.missing_required.slice(0, 4).join(", ");
      parts.push(`missing: ${slice}${skillInfo.missing_required.length > 4 ? "..." : ""}`);
    }
    parts.push(
      candYears >= minExp
        ? `meets experience (${candYears}y >= ${minExp}y)`
        : `below target experience (${candYears}y vs ${minExp}y)`
    );
    parts.push(
      `semantic similarity ${(features.semantic_lsa_score * 100).toFixed(0)}%, BM25 ${(features.bm25_score * 100).toFixed(0)}%`
    );
    return `${name}: ${parts.join("; ")}.`;
  }

  scoreResumeAgainstJob({
    resume_text,
    job,
    skills,
    years_experience,
    education,
    candidate_name = "Candidate",
    mode = "hybrid",
  }) {
    const resolvedJob = job.id ? job : this._resolveJob(job);
    const extracted = this.extractSkills(resume_text);
    const candSkills = skills?.length ? this.normalizeSkills([...skills, ...extracted]) : extracted;
    const candYears =
      years_experience !== undefined && years_experience !== null
        ? Number(years_experience)
        : extractYearsExperience(resume_text);
    const candEdu = (education || extractEducationLevel(resume_text)).toLowerCase();

    const jobText = `${resolvedJob.title}\n${resolvedJob.description}`;
    const reqSkills = resolvedJob.required_skills?.length
      ? resolvedJob.required_skills
      : this.extractSkills(jobText);
    const prefSkills = resolvedJob.preferred_skills || [];
    const minExp = Number(resolvedJob.min_experience || 0);
    const reqEduRank = EDU_LEVELS[resolvedJob.education_required || "bachelors"] ?? 1;

    const candTfidf = this.vectorizeTfidf(resume_text);
    const candLsa = this.projectLsa(candTfidf);
    const jobTfidf = this.vectorizeTfidf(jobText);
    const jobLsa = this.projectLsa(jobTfidf);

    const tfidfScore = Math.max(0, Math.min(1, this.dot(candTfidf, jobTfidf)));
    const lsaScore = Math.max(0, Math.min(1, this.dot(candLsa, jobLsa)));

    // Single-doc BM25 normalized consistently against fitted corpus scale
    const candTerms = generateNgrams(tokenize(resume_text));
    const jobTerms = generateNgrams(tokenize(jobText));
    const counts = new Map();
    for (const t of candTerms) counts.set(t, (counts.get(t) || 0) + 1);
    const k1 = 1.5;
    const b = 0.75;
    const dl = Math.max(1, candTerms.length);
    const normFactor = 1.0 - b + b * (dl / Math.max(1.0, this.avgDocLen));
    let rawBm25 = 0;
    for (const t of jobTerms) {
      const tf = counts.get(t) || 0;
      if (tf > 0) {
        const idf = this.bm25Idf.get(t) || 0;
        rawBm25 += idf * ((tf * (k1 + 1.0)) / (tf + k1 * normFactor));
      }
    }
    const corpusRaw = this.resumes.map((_, i) => {
      const cDl = this.docLengths[i];
      const cCounts = this.docCounts[i];
      const cNorm = 1.0 - b + b * (cDl / Math.max(1.0, this.avgDocLen));
      let total = 0;
      for (const t of jobTerms) {
        const tf = cCounts.get(t);
        if (!tf) continue;
        total += (this.bm25Idf.get(t) || 0) * ((tf * (k1 + 1.0)) / (tf + k1 * cNorm));
      }
      return total;
    });
    const corpusMax = Math.max(...corpusRaw, 0);
    const bm25Score = Math.max(0, Math.min(1, rawBm25 / Math.max(corpusMax, rawBm25, 1e-6)));

    const skillInfo = this.computeSkillAlignment(reqSkills, prefSkills, candSkills);
    const expScore =
      minExp <= 0
        ? 1.0
        : candYears >= minExp
        ? 0.88 + 0.12 * Math.min(1.0, (candYears - minExp) / 3.0)
        : Math.max(0.15, Math.pow(Math.max(0, candYears / minExp), 1.25));
    const eduDiff = (EDU_LEVELS[candEdu] ?? 1) - reqEduRank;
    const eduScore = eduDiff >= 0 ? 1.0 : eduDiff === -1 ? 0.6 : 0.3;

    const features = {
      skill_score: Number(skillInfo.score.toFixed(4)),
      semantic_lsa_score: Number(lsaScore.toFixed(4)),
      bm25_score: Number(bm25Score.toFixed(4)),
      tfidf_score: Number(tfidfScore.toFixed(4)),
      experience_score: Number(expScore.toFixed(4)),
      education_score: Number(eduScore.toFixed(4)),
    };

    const w = this._normalizeWeights(mode === "learned" ? this.learnedWeights : this.defaultWeights);
    const composite =
      w.skill_score * features.skill_score +
      w.semantic_lsa_score * features.semantic_lsa_score +
      w.bm25_score * features.bm25_score +
      w.experience_score * features.experience_score +
      w.education_score * features.education_score;

    const sections = extractSections(resume_text);
    const expectedSections = ["summary", "experience", "education", "skills"];
    const sectionsFound = expectedSections.filter((s) => s in sections);
    const missingSections = expectedSections.filter((s) => !(s in sections));
    const wordCount = (resume_text.match(/\b\w+\b/g) || []).length;
    const hasMetrics = /\b\d+(?:\.\d+)?%|\b\d+\+|\$\d+/.test(resume_text);

    const recommendations = [];
    if (skillInfo.missing_required.length) {
      recommendations.push(`Add or demonstrate missing required skills: ${skillInfo.missing_required.slice(0, 6).join(", ")}.`);
    }
    if (skillInfo.partial_required.length) {
      recommendations.push(`You have related experience for ${skillInfo.partial_required.join(", ")}; mention exact target tools if applicable.`);
    }
    if (skillInfo.missing_preferred.length) {
      recommendations.push(`Bonus skills that can boost your rank: ${skillInfo.missing_preferred.slice(0, 4).join(", ")}.`);
    }
    if (candYears < minExp) {
      recommendations.push(`Role asks for ${minExp}+ yrs (detected ${candYears} yrs). Emphasize impactful project ownership.`);
    }
    if (missingSections.length) {
      recommendations.push(`Include clear ATS section headings for: ${missingSections.join(", ")}.`);
    }
    if (!hasMetrics) {
      recommendations.push("Quantify impact with numbers/metrics (e.g., '+18% accuracy', '10k+ req/s', '3x faster').");
    }
    if (wordCount < 90) {
      recommendations.push("Resume text is brief (<90 words); expand bullet points with concrete tools and outcomes.");
    }

    return {
      job: resolvedJob,
      raw_score: Number(composite.toFixed(4)),
      match_percentage: Number((composite * 100).toFixed(1)),
      features,
      skill_analysis: skillInfo,
      parsed_profile: {
        years_experience: candYears,
        education: candEdu,
        skills: candSkills,
        sections_found: sectionsFound,
        missing_sections: missingSections,
        word_count: wordCount,
        has_quantified_metrics: hasMetrics,
      },
      explanation: this._buildExplanation(candidate_name, candYears, minExp, skillInfo, features),
      recommendations,
    };
  }

  findBestJobs({ resume_text, skills, years_experience, education, top_k = 10, mode = "hybrid" }) {
    const scored = this.jobs.map((job) =>
      this.scoreResumeAgainstJob({ resume_text, job, skills, years_experience, education, mode })
    );
    scored.sort((a, b) => b.raw_score - a.raw_score || b.features.skill_score - a.features.skill_score);
    const sliced = top_k > 0 ? scored.slice(0, top_k) : scored;
    sliced.forEach((item, i) => {
      item.rank = i + 1;
    });
    return { total_jobs_evaluated: this.jobs.length, results: sliced };
  }

  getApplications({ job_id, status, candidate_email, resume_id } = {}) {
    let items = [...this.applications];
    if (job_id) items = items.filter((a) => a.job_id === job_id);
    if (status) items = items.filter((a) => a.status === status);
    if (candidate_email) {
      const em = candidate_email.trim().toLowerCase();
      items = items.filter((a) => (a.candidate_email || "").toLowerCase() === em);
    }
    if (resume_id) items = items.filter((a) => a.resume_id === resume_id);
    items.sort((a, b) => b.match_percentage - a.match_percentage);
    const counts = {
      total: this.applications.length,
      pending: this.applications.filter((a) => a.status === "pending").length,
      shortlisted: this.applications.filter((a) => a.status === "shortlisted").length,
      interview: this.applications.filter((a) => a.status === "interview").length,
      rejected: this.applications.filter((a) => a.status === "rejected").length,
    };
    return { applications: items, counts };
  }

  submitApplication(payload) {
    const job = this.jobs.find((j) => j.id === payload.job_id);
    if (!job) throw new Error("Job not found.");
    let resumeObj = payload.resume_id ? this.resumes.find((r) => r.id === payload.resume_id) : null;
    const text = (payload.resume_text || resumeObj?.text || "").trim();
    if (!text) throw new Error("Resume text is required to apply.");
    if (!resumeObj) {
      resumeObj = this.addTextResume({
        name: payload.candidate_name,
        current_role: payload.current_role,
        text,
        years_experience: payload.years_experience,
        education: payload.education,
        skills: payload.skills,
      });
    }
    const email = (payload.candidate_email || "candidate@demo.ai").trim().toLowerCase();
    if (this.applications.some((a) => a.job_id === job.id && (a.resume_id === resumeObj.id || a.candidate_email === email))) {
      throw new Error("You have already applied to this role.");
    }
    const analysis = this.scoreResumeAgainstJob({
      resume_text: resumeObj.text,
      job,
      skills: resumeObj.skills,
      years_experience: resumeObj.years_experience,
      education: resumeObj.education,
      candidate_name: resumeObj.name,
    });
    const now = new Date().toISOString();
    const record = {
      id: `APP-${String(this.applications.length + 1).padStart(3, "0")}`,
      job_id: job.id,
      job_title: job.title,
      resume_id: resumeObj.id,
      candidate_name: resumeObj.name,
      candidate_email: email,
      current_role: resumeObj.current_role || "Candidate",
      years_experience: resumeObj.years_experience || 0,
      education: resumeObj.education || "bachelors",
      skills: resumeObj.skills || [],
      match_percentage: analysis.match_percentage,
      features: analysis.features,
      skill_analysis: analysis.skill_analysis,
      explanation: analysis.explanation,
      cover_note: (payload.cover_note || "").trim(),
      status: "pending",
      hr_notes: "",
      created_at: now,
      updated_at: now,
    };
    this.applications.push(record);
    return record;
  }

  updateApplication(appId, { status, hr_notes }) {
    const rec = this.applications.find((a) => a.id === appId);
    if (!rec) throw new Error("Application not found.");
    if (status) rec.status = status;
    if (hr_notes !== undefined) rec.hr_notes = hr_notes.trim();
    rec.updated_at = new Date().toISOString();
    return rec;
  }

  shortlistFromRanker({ job_id, resume_id, status = "shortlisted", hr_notes = "" }) {
    const job = this.jobs.find((j) => j.id === job_id);
    const resume = this.resumes.find((r) => r.id === resume_id);
    if (!job || !resume) throw new Error("Job or resume not found.");
    const existing = this.applications.find((a) => a.job_id === job_id && a.resume_id === resume_id);
    const now = new Date().toISOString();
    if (existing) {
      existing.status = status;
      if (hr_notes) existing.hr_notes = hr_notes.trim();
      existing.updated_at = now;
      return existing;
    }
    const analysis = this.scoreResumeAgainstJob({
      resume_text: resume.text,
      job,
      skills: resume.skills,
      years_experience: resume.years_experience,
      education: resume.education,
      candidate_name: resume.name,
    });
    const rec = {
      id: `APP-${String(this.applications.length + 1).padStart(3, "0")}`,
      job_id: job.id,
      job_title: job.title,
      resume_id: resume.id,
      candidate_name: resume.name,
      candidate_email: `${resume.id.toLowerCase()}@pool.local`,
      current_role: resume.current_role || "Candidate",
      years_experience: resume.years_experience || 0,
      education: resume.education || "bachelors",
      skills: resume.skills || [],
      match_percentage: analysis.match_percentage,
      features: analysis.features,
      skill_analysis: analysis.skill_analysis,
      explanation: analysis.explanation,
      cover_note: "Shortlisted directly by HR from AI Rank Studio.",
      status,
      hr_notes: hr_notes.trim(),
      created_at: now,
      updated_at: now,
    };
    this.applications.push(rec);
    return rec;
  }

  rank(payload) {
    const job = this._resolveJob(payload);
    const mode = (payload.mode || "hybrid").toLowerCase();
    const rawW = mode === "learned" ? this.learnedWeights : payload.weights || this.defaultWeights;
    const w = this._normalizeWeights(rawW);

    const jobText = `${job.title}\n${job.description}`;
    const jobTfidf = this.vectorizeTfidf(jobText);
    const jobLsa = this.projectLsa(jobTfidf);
    const bm25Scores = this.bm25Normalized(jobText);
    const minExp = Number(job.min_experience || 0);
    const reqEduRank = EDU_LEVELS[job.education_required || "bachelors"] ?? 1;
    const gt = this.labels[job.id] || {};

    const results = this.resumes.map((r, idx) => {
      const skillInfo = this.computeSkillAlignment(
        job.required_skills || [],
        job.preferred_skills || [],
        r.skills || this.extractSkills(r.text)
      );
      const tfidfScore = Math.max(0, Math.min(1, this.dot(this.resumeTfidf[idx], jobTfidf)));
      const lsaScore = Math.max(0, Math.min(1, this.dot(this.resumeLsa[idx], jobLsa)));
      const bm25Score = bm25Scores[idx];
      const candYears = Number(r.years_experience || 0);
      const expScore =
        minExp <= 0
          ? 1.0
          : candYears >= minExp
          ? 0.88 + 0.12 * Math.min(1.0, (candYears - minExp) / 3.0)
          : Math.max(0.15, Math.pow(Math.max(0, candYears / minExp), 1.25));
      const eduDiff = (EDU_LEVELS[r.education || "bachelors"] ?? 1) - reqEduRank;
      const eduScore = eduDiff >= 0 ? 1.0 : eduDiff === -1 ? 0.6 : 0.3;

      const features = {
        skill_score: Number(skillInfo.score.toFixed(4)),
        semantic_lsa_score: Number(lsaScore.toFixed(4)),
        bm25_score: Number(bm25Score.toFixed(4)),
        tfidf_score: Number(tfidfScore.toFixed(4)),
        experience_score: Number(expScore.toFixed(4)),
        education_score: Number(eduScore.toFixed(4)),
      };

      let composite = 0;
      if (mode === "tfidf") composite = features.tfidf_score;
      else if (mode === "bm25") composite = features.bm25_score;
      else if (mode === "lsa") composite = features.semantic_lsa_score;
      else if (mode === "skill") composite = features.skill_score;
      else {
        composite =
          w.skill_score * features.skill_score +
          w.semantic_lsa_score * features.semantic_lsa_score +
          w.bm25_score * features.bm25_score +
          w.experience_score * features.experience_score +
          w.education_score * features.education_score;
      }

      const explanation = this._buildExplanation(r.name, candYears, minExp, skillInfo, features);
      const out = {
        resume_id: r.id,
        name: r.name,
        current_role: r.current_role || "Candidate",
        years_experience: candYears,
        education: r.education || "bachelors",
        features,
        skill_analysis: skillInfo,
        explanation,
        raw_score: Number(composite.toFixed(4)),
        match_percentage: Number((composite * 100).toFixed(1)),
      };
      if (r.id in gt) out.ground_truth_relevance = gt[r.id];
      return out;
    });

    const sortBy = payload.sort_by || "raw_score";
    const keyMap = {
      raw_score: (x) => x.raw_score,
      overall: (x) => x.raw_score,
      skill_score: (x) => x.features.skill_score,
      experience_score: (x) => x.features.experience_score,
      education_score: (x) => x.features.education_score,
    };
    const keyFn = keyMap[sortBy] || keyMap.raw_score;
    results.sort((a, b) => keyFn(b) - keyFn(a) || b.features.skill_score - a.features.skill_score);
    const topK = payload.top_k && payload.top_k > 0 ? results.slice(0, payload.top_k) : results;
    topK.forEach((item, i) => {
      item.rank = i + 1;
    });

    return {
      job,
      mode,
      sort_by: sortBy,
      weights_used: w,
      total_resumes_evaluated: this.resumes.length,
      results: topK,
    };
  }
}
