/**
 * Pure-browser NLP, Skill Ontology, TF-IDF, Okapi BM25, LSA SVD & Hybrid Ranker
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
  const ranges = [...low.matchAll(/(20\d{2})\s*[-–]\s*(20\d{2}|present|current)/g)];
  if (ranges.length) {
    const starts = ranges.map((r) => parseInt(r[1], 10));
    const ends = ranges.map((r) => (r[2] === "present" || r[2] === "current" ? 2026 : parseInt(r[2], 10)));
    return Math.max(0, Math.max(...ends) - Math.min(...starts));
  }
  return 0;
}

function extractEducationLevel(text) {
  const low = String(text || "").toLowerCase();
  if (/\b(ph\.?\s*d\.?|doctorate|doctoral)\b/.test(low)) return "phd";
  if (/\b(m\.?\s*s\.?|m\.?\s*tech|m\.?\s*stat|mba|master'?s|masters)\b/.test(low)) return "masters";
  return "bachelors";
}

export class ClientRankingEngine {
  constructor(bundle) {
    this.jobs = JSON.parse(JSON.stringify(bundle.jobs));
    this.resumes = JSON.parse(JSON.stringify(bundle.resumes));
    this.labels = bundle.relevance_labels || {};
    this.benchmark = bundle.benchmark;
    this.defaultWeights = bundle.default_weights;
    this.learnedWeights = bundle.benchmark?.learned_weights || bundle.default_weights;
    this.relatedSkills = bundle.related_skills || {};
    this.lsaModel = bundle.lsa_model;

    this.aliasMap = new Map();
    for (const [canonical, meta] of Object.entries(bundle.skill_taxonomy || {})) {
      this.aliasMap.set(canonical.toLowerCase(), canonical);
      for (const alias of meta.aliases || []) {
        this.aliasMap.set(String(alias).toLowerCase(), canonical);
      }
    }
    this.sortedForms = [...this.aliasMap.keys()].sort((a, b) => b.length - a.length);
    this.rebuildIndex();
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
    const lowered = String(text || "").toLowerCase();
    const found = new Set();
    for (const form of this.sortedForms) {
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
    const prefCov = pref.length ? matchedPref.length / pref.length : 0.5;
    const score = Math.min(1.0, 0.78 * reqCov + 0.22 * prefCov);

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

  addTextResume({ name, current_role, text }) {
    const id = `RES-U${String(this.resumes.length + 1).padStart(3, "0")}`;
    const resume = {
      id,
      name: (name || id).trim(),
      current_role: (current_role || "Uploaded Candidate").trim(),
      years_experience: extractYearsExperience(text),
      education: extractEducationLevel(text),
      skills: this.extractSkills(text),
      text: text.trim(),
    };
    this.resumes.push(resume);
    this.rebuildIndex();
    return resume;
  }

  rank(payload) {
    let job;
    if (payload.job_id) {
      job = this.jobs.find((j) => j.id === payload.job_id);
      if (!job) throw new Error(`Job ${payload.job_id} not found`);
    } else {
      const title = (payload.job_title || "Custom Role").trim();
      const desc = (payload.job_description || "").trim();
      const extracted = this.extractSkills(`${title}\n${desc}`);
      job = {
        id: "AD-HOC",
        title,
        department: "Ad-hoc Query",
        location: "Custom",
        min_experience:
          payload.min_experience !== undefined && payload.min_experience !== null
            ? Number(payload.min_experience)
            : extractYearsExperience(`${title}\n${desc}`),
        education_required: extractEducationLevel(desc),
        required_skills: payload.required_skills?.length
          ? this.normalizeSkills(payload.required_skills)
          : extracted,
        preferred_skills: [],
        description: desc,
      };
    }

    const mode = (payload.mode || "hybrid").toLowerCase();
    const rawW = mode === "learned" ? this.learnedWeights : payload.weights || this.defaultWeights;
    const wSum = Object.values(rawW).reduce((a, b) => a + Math.max(0, b), 0) || 1;
    const w = Object.fromEntries(
      Object.entries(rawW).map(([k, v]) => [k, Number((Math.max(0, v) / wSum).toFixed(4))])
    );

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
      const lsaScore = Math.max(0, Math.min(1, (this.dot(this.resumeLsa[idx], jobLsa) + 1) / 2));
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

      const reqTotal =
        skillInfo.matched_required.length +
        skillInfo.partial_required.length +
        skillInfo.missing_required.length;
      const expNote =
        candYears >= minExp
          ? `meets experience (${candYears}y >= ${minExp}y)`
          : `below target experience (${candYears}y vs ${minExp}y)`;
      const missNote = skillInfo.missing_required.length
        ? `; missing: ${skillInfo.missing_required.slice(0, 4).join(", ")}`
        : "";
      const explanation = `${r.name}: Matched ${skillInfo.matched_required.length}/${reqTotal} required skills${missNote}; ${expNote}; semantic similarity ${(lsaScore * 100).toFixed(0)}%, BM25 ${(bm25Score * 100).toFixed(0)}%.`;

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

    results.sort((a, b) => b.raw_score - a.raw_score || b.features.skill_score - a.features.skill_score);
    const topK = payload.top_k ? results.slice(0, payload.top_k) : results;
    topK.forEach((item, i) => {
      item.rank = i + 1;
    });

    return {
      job,
      mode,
      weights_used: w,
      total_resumes_evaluated: this.resumes.length,
      results: topK,
    };
  }
}
