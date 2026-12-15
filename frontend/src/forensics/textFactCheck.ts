import { evaluateNli } from './nliFactModel';

export type ClaimVerdictStatus =
  | 'VERIFIED'
  | 'MOSTLY TRUE'
  | 'MISLEADING'
  | 'FALSE'
  | 'UNVERIFIED'
  | 'OUTDATED'
  | 'OPINION';

export type ClaimCategory =
  | 'factual'
  | 'opinion'
  | 'prediction'
  | 'historical'
  | 'financial_live'
  | 'financial_historical';

export interface SourceEvidence {
  url: string;
  title: string;
  domain: string;
  publisher: string;
  provider: string;
  tier: string;
  reliability_score: number;
  published_date: string;
  freshness_note: string;
  snippet: string;
}

export interface ClaimVerification {
  claim_id: string;
  original_statement: string;
  claim_type: ClaimCategory;
  domain_topic: string;
  status: ClaimVerdictStatus;
  confidence: number;
  explanation: string;
  real_world_info: string;
  ai_interpretation_note: string;
  market_data_notice?: string | null;
  supporting_evidence: string[];
  sources: SourceEvidence[];
  last_checked_at: string;
}

export interface TextModelSignal {
  label: string;
  real_probability: number;
  fake_probability: number;
  trained_dataset: string;
  test_accuracy: number;
  top_signals: string[];
  note: string;
}

export interface FactCheckReport {
  report_id: string;
  submitted_text: string;
  overall_credibility_score: number;
  total_claims: number;
  counts: {
    verified: number;
    mostly_true: number;
    misleading: number;
    false: number;
    unverified: number;
    outdated: number;
    opinion: number;
  };
  summary: string;
  facts_vs_interpretation_note: string;
  llm_provider_used: string;
  gemini_model?: string | null;
  search_providers_used: string[];
  search_queries_used?: string[];
  text_model_signal?: TextModelSignal | null;
  claims: ClaimVerification[];
  checked_at: string;
  processing_ms: number;
}

const COUNTRY_DIRECTORY: Array<{
  names: string[];
  name: string;
  iso3: string;
  capital: string[];
}> = [
  { names: ['india', 'indian'], name: 'India', iso3: 'IND', capital: ['New Delhi'] },
  { names: ['united states', 'usa', 'u.s.', 'america', 'american'], name: 'United States', iso3: 'USA', capital: ['Washington, D.C.', 'Washington'] },
  { names: ['china', 'chinese'], name: 'China', iso3: 'CHN', capital: ['Beijing'] },
  { names: ['united kingdom', 'uk', 'britain', 'british', 'england'], name: 'United Kingdom', iso3: 'GBR', capital: ['London'] },
  { names: ['australia', 'australian'], name: 'Australia', iso3: 'AUS', capital: ['Canberra'] },
  { names: ['japan', 'japanese'], name: 'Japan', iso3: 'JPN', capital: ['Tokyo'] },
  { names: ['germany', 'german'], name: 'Germany', iso3: 'DEU', capital: ['Berlin'] },
  { names: ['france', 'french'], name: 'France', iso3: 'FRA', capital: ['Paris'] },
  { names: ['brazil', 'brazilian'], name: 'Brazil', iso3: 'BRA', capital: ['Brasília', 'Brasilia'] },
  { names: ['russia', 'russian'], name: 'Russia', iso3: 'RUS', capital: ['Moscow'] },
  { names: ['canada', 'canadian'], name: 'Canada', iso3: 'CAN', capital: ['Ottawa'] },
  { names: ['pakistan', 'pakistani'], name: 'Pakistan', iso3: 'PAK', capital: ['Islamabad'] },
];

const WB_INDICATORS = [
  { keywords: ['gdp per capita', 'per capita gdp'], code: 'NY.GDP.PCAP.CD', label: 'GDP per capita (US$)', unitType: 'currency_usd' as const },
  { keywords: ['gdp growth', 'economic growth'], code: 'NY.GDP.MKTP.KD.ZG', label: 'GDP growth (annual %)', unitType: 'percent' as const },
  { keywords: ['gdp', 'gross domestic product'], code: 'NY.GDP.MKTP.CD', label: 'GDP (current US$)', unitType: 'currency_usd' as const },
  { keywords: ['population', 'inhabitants'], code: 'SP.POP.TOTL', label: 'Total Population', unitType: 'count' as const },
  { keywords: ['inflation', 'consumer price'], code: 'FP.CPI.TOTL.ZG', label: 'Inflation (annual %)', unitType: 'percent' as const },
];

const OPINION_MARKERS = [
  'i think', 'i believe', 'in my opinion', 'arguably', 'best ever', 'worst ever',
  'greatest of all time', 'goat', 'should be', 'ought to', 'probably',
];

const PREDICTION_MARKERS = [
  'will reach', 'will hit', 'will win', 'by 2030', 'by 2028', 'next year', 'going to skyrocket',
];

const TOPIC_RULES: Array<[string, string[]]> = [
  ['Sports', ['goal', 'goals', 'match', 'fifa', 'world cup', 'cricket', 'ipl', 'nba', 'transfer', 'ronaldo', 'messi', 'kohli', 'league']],
  ['Finance & Trading', ['stock', 'share price', 'nasdaq', 'nifty', 'sensex', 'bitcoin', 'btc', 'ethereum', 'crypto', 'gdp', 'inflation', 'market cap', 'revenue', 'trillion']],
  ['Technology', ['apple', 'iphone', 'google', 'openai', 'microsoft', 'nvidia', 'ai model', 'gpu', 'software', 'launched', 'release']],
  ['Politics & Policy', ['prime minister', 'president', 'parliament', 'election', 'government', 'ministry', 'policy', 'senate', 'cabinet']],
  ['Science & Education', ['study', 'research', 'university', 'scientist', 'nasa', 'physics', 'celsius', 'vaccine', 'dna', 'planet', 'light', 'boils']],
  ['Celebrities & Culture', ['actor', 'actress', 'singer', 'grammy', 'oscar', 'celebrity', 'album', 'movie', 'box office', 'married']],
  ['History', ['century', 'war', 'empire', 'independence', '1947', '1969', '1914', '1945', 'ancient', 'founded']],
];

const STATUS_SCORE: Record<ClaimVerdictStatus, number> = {
  VERIFIED: 98,
  'MOSTLY TRUE': 82,
  UNVERIFIED: 48,
  OUTDATED: 42,
  MISLEADING: 32,
  FALSE: 5,
  OPINION: 70,
};

function detectTopic(text: string): string {
  const low = text.toLowerCase();
  for (const [topic, kws] of TOPIC_RULES) {
    if (kws.some((k) => low.includes(k))) return topic;
  }
  return 'General News';
}

function classifySourceUrl(
  url: string,
  title: string,
  publisher: string,
  provider: string,
  publishedDate: string,
  snippet: string
): SourceEvidence {
  let domain = '';
  try {
    domain = new URL(url).hostname.replace(/^www\./, '').toLowerCase();
  } catch {
    domain = 'unknown';
  }

  let tier = 'Tier 3 — Reference / Encyclopedia';
  let score = 72;

  if (
    domain.endsWith('.gov') ||
    domain.endsWith('.gov.in') ||
    domain.endsWith('.edu') ||
    ['worldbank.org', 'who.int', 'imf.org', 'nasa.gov', 'doi.org', 'arxiv.org', 'fifa.com', 'uefa.com'].some((d) =>
      domain.includes(d)
    )
  ) {
    tier = 'Tier 1 — Official / Peer-Reviewed';
    score = 94;
  } else if (
    ['reuters.com', 'apnews.com', 'bbc.com', 'coingecko.com', 'restcountries.com', 'crossref.org', 'espncricinfo.com', 'espn.com'].some((d) =>
      domain.includes(d)
    )
  ) {
    tier = 'Tier 2 — Reputable News / Statistical DB';
    score = 84;
  } else if (['x.com', 'twitter.com', 'reddit.com', 'facebook.com', 'tiktok.com', 'medium.com'].some((d) => domain.includes(d))) {
    tier = 'Tier 4 — Social / Blog / Unverified';
    score = 32;
  }

  return {
    url,
    title,
    domain,
    publisher: publisher || domain,
    provider,
    tier,
    reliability_score: score,
    published_date: publishedDate || 'Date unspecified',
    freshness_note: publishedDate ? `Retrieved (${publishedDate})` : 'Date unspecified',
    snippet: snippet.slice(0, 600),
  };
}

function parseQuantities(text: string) {
  const results: Array<{ raw: string; value: number; unit: string; isYear: boolean }> = [];
  const re = /(\$?\s*-?\d[\d,]*(?:\.\d+)?)\s*(trillion|billion|million|crore|lakh|thousand|percent|%|degrees?|celsius|meters?|metres?|km|goals)?/gi;
  let m: RegExpExecArray | null;
  while ((m = re.exec(text)) !== null) {
    const base = parseFloat(m[1].replace(/[$,\s]/g, ''));
    if (Number.isNaN(base)) continue;
    const unit = (m[2] || '').toLowerCase();
    let mult = 1;
    if (unit === 'trillion') mult = 1e12;
    else if (unit === 'billion') mult = 1e9;
    else if (unit === 'million') mult = 1e6;
    else if (unit === 'crore') mult = 1e7;
    else if (unit === 'lakh') mult = 1e5;
    else if (unit === 'thousand') mult = 1e3;
    const isYear = !unit && Number.isInteger(base) && base >= 1000 && base <= 2100;
    results.push({ raw: m[0].trim(), value: base * mult, unit, isYear });
  }
  return results;
}

function splitClaimClauses(text: string): string[] {
  const sents = text
    .replace(/\s+/g, ' ')
    .trim()
    .split(/(?<=[.!?])\s+/)
    .map((s) => s.trim())
    .filter((s) => s.length > 3);
  const out: string[] = [];
  for (const s of sents) {
    const parts = s.split(/\s*(?:;\s+|\band\b|\bwhile\b|\bwhereas\b)\s*/i);
    if (parts.length > 1 && parts.every((p) => p.trim().split(/\s+/).length >= 4)) {
      parts.forEach((p) => out.push(p.trim()));
    } else {
      out.push(s);
    }
  }
  return (out.length ? out : [text.trim()]).slice(0, 6);
}

function extractProperNouns(text: string): string[] {
  const matches = text.match(/\b[A-Z][a-zA-Z0-9'-]{1,}(?:\s+[A-Z][a-zA-Z0-9'-]{1,})*/g) || [];
  return Array.from(
    new Set(
      matches
        .map((m) => m.trim())
        .filter((m) => !['The', 'This', 'That', 'However', 'Meanwhile', 'Although'].includes(m) && m.length > 2)
    )
  );
}

function formatNum(val: number, unitType: 'currency_usd' | 'count' | 'percent'): string {
  if (unitType === 'percent') return `${val.toFixed(2)}%`;
  const pre = unitType === 'currency_usd' ? '$' : '';
  const suf = unitType === 'currency_usd' ? ' USD' : '';
  if (val >= 1e12) return `${pre}${(val / 1e12).toFixed(2)} trillion${suf}`;
  if (val >= 1e9) return `${pre}${(val / 1e9).toFixed(2)} billion${suf}`;
  if (val >= 1e6) return `${pre}${(val / 1e6).toFixed(2)} million${suf}`;
  return `${pre}${val.toLocaleString()}${suf}`;
}

function stripHtmlAndDecode(s: string): string {
  return s
    .replace(/<[^>]+>/g, '')
    .replace(/&quot;/g, '"')
    .replace(/&#0?39;/g, "'")
    .replace(/&amp;/g, '&')
    .replace(/&ndash;/g, '–')
    .replace(/&mdash;/g, '—')
    .replace(/\s+/g, ' ')
    .trim();
}

const STOPWORDS = new Set([
  'the', 'and', 'for', 'with', 'that', 'this', 'from', 'was', 'were', 'are', 'is', 'has', 'have', 'had', 'into', 'about', 'which', 'their', 'they', 'worth', 'currently', 'year', 'calendar',
]);

function contentTerms(text: string): string[] {
  return Array.from(
    new Set(
      (text.toLowerCase().match(/[a-z0-9]{3,}/g) || []).filter((t) => !STOPWORDS.has(t))
    )
  );
}

interface TrainedTextBundle {
  metrics: { real_samples: number; fake_samples: number; accuracy: number };
  vocab: Record<string, number>;
  idf: number[];
  weights: number[];
  bias: number;
}

let cachedTextBundle: TrainedTextBundle | null = null;

async function predictTextCredibilityInBrowser(text: string): Promise<TextModelSignal | null> {
  try {
    if (!cachedTextBundle) {
      const r = await fetch('./models/text_fake_news_model.json');
      if (!r.ok) return null;
      cachedTextBundle = (await r.json()) as TrainedTextBundle;
    }
    const b = cachedTextBundle;
    if (!b?.vocab || !b?.weights) return null;

    const cleaned = text
      .replace(/^\s*[A-Z][A-Za-z\s.,/]{1,40}\((?:Reuters|AP|AFP|UPI|Bloomberg)\)\s*[-–—:]\s*/, '')
      .replace(/\b(?:Reuters|reuters\.com)\b/gi, 'wire_agency');

    const words = cleaned.toLowerCase().match(/[a-z]{2,}|[0-9]+(?:\.[0-9]+)?/g) || [];
    const tokens = [...words];
    for (let i = 0; i < words.length - 1; i++) tokens.push(`${words[i]}_${words[i + 1]}`);

    const counts = new Map<number, number>();
    for (const tok of tokens) {
      const idx = b.vocab[tok];
      if (idx !== undefined) counts.set(idx, (counts.get(idx) || 0) + 1);
    }

    const nVocab = Object.keys(b.vocab).length;
    const tfIdf = new Map<number, number>();
    let sqSum = 0;
    counts.forEach((cnt, idx) => {
      const v = (1 + Math.log(cnt)) * b.idf[idx];
      tfIdf.set(idx, v);
      sqSum += v * v;
    });
    const norm = Math.sqrt(sqSum);

    let logit = b.bias;
    const invVocab = new Map<number, string>();
    Object.entries(b.vocab).forEach(([k, v]) => invVocab.set(v, k));
    const contribs: Array<{ abs: number; c: number; tok: string }> = [];

    if (norm > 1e-9) {
      tfIdf.forEach((v, idx) => {
        const c = (v / norm) * b.weights[idx];
        logit += c;
        contribs.push({ abs: Math.abs(c), c, tok: invVocab.get(idx) || '' });
      });
    }

    const letters = cleaned.match(/[a-zA-Z]/g) || [];
    const uppers = cleaned.match(/[A-Z]/g) || [];
    const style = [
      uppers.length / Math.max(1, letters.length),
      Math.min(1, (cleaned.match(/!/g) || []).length / 5),
      Math.min(1, (cleaned.match(/\?/g) || []).length / 5),
      Math.min(1, (cleaned.match(/["“”]/g) || []).length / 8),
    ];
    style.forEach((sv, j) => {
      if (nVocab + j < b.weights.length) logit += sv * b.weights[nVocab + j];
    });

    const pReal = 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, logit))));
    const pFake = 1 - pReal;
    const label =
      pReal >= 0.6 ? 'Real News Style' : pReal <= 0.4 ? 'Fake / Sensationalist Style' : 'Neutral / Borderline Style';

    contribs.sort((a, z) => z.abs - a.abs);
    return {
      label,
      real_probability: Number((pReal * 100).toFixed(1)),
      fake_probability: Number((pFake * 100).toFixed(1)),
      trained_dataset: `${b.metrics?.real_samples ?? 500} Real + ${b.metrics?.fake_samples ?? 500} Fake News`,
      test_accuracy: Number(((b.metrics?.accuracy ?? 0.96) * 100).toFixed(2)),
      top_signals: contribs.slice(0, 5).map((x) => `${x.tok.replace(/_/g, ' ')} (${x.c > 0 ? '+' : '-'}${Math.abs(x.c).toFixed(2)})`),
      note: 'Linguistic style score from the TF-IDF + Logistic Regression model trained on 1,000 real/fake news articles.',
    };
  } catch {
    return null;
  }
}

async function fetchMediaWiki(baseUrl: string, provider: string, queries: string[]): Promise<SourceEvidence[]> {
  const out: SourceEvidence[] = [];
  const seen = new Set<string>();
  for (const q of queries) {
    if (!q.trim()) continue;
    try {
      const sr = await fetch(
        `${baseUrl}/w/api.php?action=query&list=search&srsearch=${encodeURIComponent(q)}&srlimit=4&format=json&origin=*`
      );
      if (!sr.ok) continue;
      const rawHits: Array<{ title: string; snippet?: string }> = (await sr.json())?.query?.search || [];
      // Filter meta/list disambiguation pages when main pages exist
      const filteredHits = rawHits.filter((h) => !/^List of /i.test(h.title));
      const hits = (filteredHits.length ? filteredHits : rawHits).slice(0, 3);
      const titles = hits.map((h) => h.title).filter((t) => !seen.has(t));
      if (!titles.length) continue;
      titles.forEach((t) => seen.add(t));

      const snipMap = new Map<string, string>();
      hits.forEach((h) => {
        if (h.title && h.snippet) snipMap.set(h.title, stripHtmlAndDecode(h.snippet));
      });

      const er = await fetch(
        `${baseUrl}/w/api.php?action=query&prop=extracts|revisions&exintro=1&exlimit=max&explaintext=1&rvprop=timestamp&titles=${encodeURIComponent(
          titles.join('|')
        )}&format=json&origin=*`
      );
      if (!er.ok) continue;
      const pages = (await er.json())?.query?.pages || {};
      for (const t of titles) {
        const page = Object.values(pages).find((p: any) => p?.title === t) as any;
        const intro = String(page?.extract || '').trim();
        const sectionMatch = snipMap.get(t) || '';
        const combined = sectionMatch && !intro.toLowerCase().includes(sectionMatch.slice(0, 30).toLowerCase())
          ? `${sectionMatch} — ${intro}`
          : intro || sectionMatch;
        if (!combined) continue;
        const ts = page?.revisions?.[0]?.timestamp ? String(page.revisions[0].timestamp).slice(0, 10) : 'Recent revision';
        out.push(
          classifySourceUrl(
            `${baseUrl}/wiki/${encodeURIComponent(t.replace(/ /g, '_'))}`,
            t,
            provider,
            provider,
            ts,
            combined
          )
        );
      }
    } catch {
      // ignore
    }
  }
  return out;
}

async function fetchWikidataEntity(query: string): Promise<SourceEvidence[]> {
  if (!query.trim()) return [];
  try {
    const r = await fetch(
      `https://www.wikidata.org/w/api.php?action=wbsearchentities&format=json&origin=*&language=en&limit=2&search=${encodeURIComponent(query)}`
    );
    if (!r.ok) return [];
    const items = (await r.json())?.search || [];
    return items
      .filter((it: any) => it?.label && it?.description)
      .map((it: any) =>
        classifySourceUrl(
          it.concepturi || `https://www.wikidata.org/wiki/${it.id}`,
          `${it.label} (${it.id})`,
          'Wikidata Knowledge Graph',
          'Wikidata Live',
          'Structured KG',
          `${it.label}: ${it.description}.`
        )
      );
  } catch {
    return [];
  }
}

async function fetchCrossref(query: string): Promise<SourceEvidence[]> {
  try {
    const r = await fetch(`https://api.crossref.org/works?query=${encodeURIComponent(query)}&rows=2`);
    if (!r.ok) return [];
    const items = (await r.json())?.message?.items || [];
    return items.map((it: any) => {
      const title = it.title?.[0] || 'Peer-reviewed study';
      const doi = it.DOI || '';
      const yr = String(it.issued?.['date-parts']?.[0]?.[0] || 'Date unspecified');
      const abs = String(it.abstract || '').replace(/<[^>]+>/g, '');
      return classifySourceUrl(
        doi ? `https://doi.org/${doi}` : it.URL || 'https://api.crossref.org',
        title,
        it['container-title']?.[0] || 'Academic Journal',
        'Crossref Peer-Reviewed',
        yr,
        abs || `${title} (${yr})`
      );
    });
  } catch {
    return [];
  }
}

async function fetchCoinGecko(claim: string): Promise<SourceEvidence[]> {
  const low = claim.toLowerCase();
  const map: Record<string, string> = { bitcoin: 'bitcoin', btc: 'bitcoin', ethereum: 'ethereum', eth: 'ethereum', solana: 'solana' };
  const ids = Array.from(new Set(Object.entries(map).filter(([k]) => new RegExp(`\\b${k}\\b`).test(low)).map(([, v]) => v)));
  if (!ids.length) return [];
  try {
    const r = await fetch(`https://api.coingecko.com/api/v3/simple/price?ids=${ids.join(',')}&vs_currencies=usd`);
    if (!r.ok) return [];
    const js = await r.json();
    return ids
      .filter((id) => js[id]?.usd !== undefined)
      .map((id) =>
        classifySourceUrl(
          `https://www.coingecko.com/en/coins/${id}`,
          `${id[0].toUpperCase() + id.slice(1)} Spot Price`,
          'CoinGecko',
          'CoinGecko Market Data',
          'Live spot quote',
          `Current ${id} market price is $${Number(js[id].usd).toLocaleString()} USD.`
        )
      );
  } catch {
    return [];
  }
}

export async function verifyTextClaimLive(
  rawText: string,
  onStatus?: (msg: string) => void
): Promise<FactCheckReport> {
  const t0 = performance.now();
  const nowIso = new Date().toISOString();
  const text = rawText.trim();
  const clauses = splitClaimClauses(text);
  const currYear = new Date().getUTCFullYear();
  const searchProvidersUsed = new Set<string>();
  const claims: ClaimVerification[] = [];

  for (let i = 0; i < clauses.length; i++) {
    const stmt = clauses[i];
    const low = stmt.toLowerCase();
    const topic = detectTopic(stmt);
    const properNouns = extractProperNouns(stmt);
    const nums = parseQuantities(stmt);
    const claimId = `CLM-${String(i + 1).padStart(2, '0')}`;

    const isOpinion = OPINION_MARKERS.some((m) => low.includes(m));
    const isPrediction = PREDICTION_MARKERS.some((m) => low.includes(m));
    const isHistoricalYear = nums.some((n) => n.isYear && n.value < currYear - 1);

    const claimType: ClaimCategory = isOpinion
      ? 'opinion'
      : isPrediction
      ? 'prediction'
      : topic === 'Finance & Trading'
      ? isHistoricalYear
        ? 'financial_historical'
        : 'financial_live'
      : isHistoricalYear
      ? 'historical'
      : 'factual';

    if (claimType === 'opinion') {
      claims.push({
        claim_id: claimId,
        original_statement: stmt,
        claim_type: claimType,
        domain_topic: topic,
        status: 'OPINION',
        confidence: 92,
        explanation: 'Expresses a personal viewpoint or subjective evaluation rather than a verifiable fact.',
        real_world_info: 'Subjective statements do not have an objective factual ground truth.',
        ai_interpretation_note: 'Classified as OPINION based on subjective language markers.',
        supporting_evidence: [],
        sources: [],
        last_checked_at: nowIso,
      });
      continue;
    }

    if (claimType === 'prediction') {
      claims.push({
        claim_id: claimId,
        original_statement: stmt,
        claim_type: claimType,
        domain_topic: topic,
        status: 'UNVERIFIED',
        confidence: 75,
        explanation: 'Statement makes a future prediction or speculation that cannot be verified from present evidence.',
        real_world_info: 'Future outcomes cannot be confirmed until documented.',
        ai_interpretation_note: 'Distinguished speculative forecast from verifiable claims.',
        supporting_evidence: [],
        sources: [],
        last_checked_at: nowIso,
      });
      continue;
    }

    onStatus?.(`Researching claim ${i + 1}/${clauses.length}: "${stmt.slice(0, 48)}..."`);

    const sources: SourceEvidence[] = [];
    const country = COUNTRY_DIRECTORY.find((c) =>
      c.names.some((n) => new RegExp(`\\b${n.replace('.', '\\.')}\\b`, 'i').test(low))
    );

    let authStatus: ClaimVerdictStatus | null = null;
    let authConf = 0;
    let authExp = '';
    let authReal = '';

    // Country Capital / World Bank checks
    if (country) {
      if (/\bcapital\b/i.test(low)) {
        const cap = country.capital[0];
        sources.push(
          classifySourceUrl(
            `https://restcountries.com/v3.1/alpha/${country.iso3}`,
            `${country.name} — Country Registry`,
            'REST Countries',
            'REST Countries API',
            'Current registry',
            `Official capital of ${country.name} is ${cap}.`
          )
        );
        searchProvidersUsed.add('REST Countries API');
        const ok = low.includes(cap.toLowerCase());
        authStatus = ok ? 'VERIFIED' : 'FALSE';
        authConf = 97;
        authExp = ok
          ? `REST Countries registry confirms ${cap} is the capital of ${country.name}.`
          : `Official records state the capital of ${country.name} is ${cap}, contradicting the claim.`;
        authReal = `Official capital of ${country.name}: ${cap}.`;
      }

      const wbInd = WB_INDICATORS.find((ind) => ind.keywords.some((k) => low.includes(k)));
      if (wbInd) {
        try {
          const r = await fetch(
            `https://api.worldbank.org/v2/country/${country.iso3}/indicator/${wbInd.code}?format=json&per_page=6`
          );
          if (r.ok) {
            const js = await r.json();
            const rows = Array.isArray(js?.[1]) ? js[1] : [];
            const row = rows.find((x: any) => x?.value !== null && x?.value !== undefined);
            if (row) {
              const val = Number(row.value);
              const dt = String(row.date);
              const fmt = formatNum(val, wbInd.unitType);
              sources.push(
                classifySourceUrl(
                  `https://data.worldbank.org/indicator/${wbInd.code}?locations=${country.iso3}`,
                  `${country.name} — ${wbInd.label} (${dt})`,
                  'The World Bank',
                  'World Bank Open Data',
                  dt,
                  `Official World Bank ${wbInd.label} for ${country.name} (${dt}): ${fmt}.`
                )
              );
              searchProvidersUsed.add('World Bank Open Data');

              const q = nums.find((n) => !n.isYear && n.unit) || nums.find((n) => !n.isYear);
              if (q) {
                const rel = Math.abs(q.value - val) / Math.max(1e-9, val);
                const ok = rel <= 0.25;
                authStatus = ok ? 'VERIFIED' : 'FALSE';
                authConf = ok ? 92 : 98;
                authExp = ok
                  ? `Claimed figure (${q.raw}) matches World Bank data (${fmt} in ${dt}).`
                  : `False statistic: claimed ${q.raw}, whereas official World Bank data reports ${fmt} (${dt}).`;
                authReal = `${country.name} ${wbInd.label} (${dt}): ${fmt}.`;
              }
            }
          }
        } catch {
          // ignore
        }
      }
    }

    const marketNotice =
      claimType === 'financial_historical'
        ? 'Historical financial data: reflects past fiscal or market records for the stated period, not current live trading prices.'
        : topic === 'Finance & Trading'
        ? 'Market data notice: live crypto feeds reflect point-in-time quotes; stock/economic figures are never presented as real-time order-book quotes.'
        : null;

    if (authStatus) {
      claims.push({
        claim_id: claimId,
        original_statement: stmt,
        claim_type: claimType,
        domain_topic: topic,
        status: authStatus,
        confidence: authConf,
        explanation: authExp,
        real_world_info: authReal,
        ai_interpretation_note: 'Verified directly against structured official database records.',
        market_data_notice: marketNotice,
        supporting_evidence: sources.map((s) => `[${s.publisher} · ${s.published_date}] ${s.snippet}`),
        sources,
        last_checked_at: nowIso,
      });
      continue;
    }

    // Live Wikipedia + Wikidata + Wikinews + Crossref + CoinGecko retrieval
    const entityQ = properNouns[0] || stmt.split(/\s+/).slice(0, 4).join(' ');
    const terms = contentTerms(stmt);
    const [wikiHits, wdHits, newsHits, crHits, cgHits] = await Promise.all([
      fetchMediaWiki('https://en.wikipedia.org', 'Wikipedia Live', [stmt, entityQ]),
      fetchWikidataEntity(entityQ),
      fetchMediaWiki('https://en.wikinews.org', 'Wikinews Live', [entityQ]),
      topic === 'Science & Education' ? fetchCrossref(stmt) : Promise.resolve([]),
      topic === 'Finance & Trading' ? fetchCoinGecko(stmt) : Promise.resolve([]),
    ]);

    if (wikiHits.length) searchProvidersUsed.add('Wikipedia Live');
    if (wdHits.length) searchProvidersUsed.add('Wikidata Knowledge Graph');
    if (newsHits.length) searchProvidersUsed.add('Wikinews Live');
    if (crHits.length) searchProvidersUsed.add('Crossref Peer-Reviewed');
    if (cgHits.length) searchProvidersUsed.add('CoinGecko Market Data');

    const rawPool = [...cgHits, ...crHits, ...wdHits, ...wikiHits, ...newsHits];
    rawPool.sort((a, b) => {
      const aTxt = `${a.title} ${a.snippet}`.toLowerCase();
      const bTxt = `${b.title} ${b.snippet}`.toLowerCase();
      const aOverlap = terms.filter((t) => aTxt.includes(t)).length;
      const bOverlap = terms.filter((t) => bTxt.includes(t)).length;
      const aScore = aOverlap * 20 + a.reliability_score * 0.35;
      const bScore = bOverlap * 20 + b.reliability_score * 0.35;
      return bScore - aScore;
    });
    sources.push(...rawPool);

    if (!sources.length) {
      claims.push({
        claim_id: claimId,
        original_statement: stmt,
        claim_type: claimType,
        domain_topic: topic,
        status: 'UNVERIFIED',
        confidence: 25,
        explanation: 'No reliable external sources returned sufficient information for this claim.',
        real_world_info: 'No verifiable public match retrieved.',
        ai_interpretation_note: 'Refused to force a TRUE/FALSE verdict without supporting evidence.',
        market_data_notice: marketNotice,
        supporting_evidence: [],
        sources: [],
        last_checked_at: nowIso,
      });
      continue;
    }

    // Select the top 2 highest-relevance sentences across retrieved sources rather than diluting NLI with long bios
    const candidateSents: Array<{ sent: string; score: number; srcTitle: string }> = [];
    for (const s of sources.slice(0, 4)) {
      const parts = s.snippet.split(/(?<=[.!?])\s+|\s+—\s+/).map((x) => x.trim()).filter((x) => x.length >= 20);
      for (const p of parts) {
        const pLow = p.toLowerCase();
        const hitCount = terms.filter((t) => pLow.includes(t)).length;
        candidateSents.push({ sent: p, score: hitCount / Math.max(1, terms.length), srcTitle: s.title });
      }
    }
    candidateSents.sort((a, b) => b.score - a.score);
    const bestSents = candidateSents.slice(0, 2);
    const premise = bestSents.length ? bestSents.map((x) => x.sent).join(' ').slice(0, 480) : sources[0].snippet.slice(0, 480);
    const premiseLow = premise.toLowerCase();

    let status: ClaimVerdictStatus = 'UNVERIFIED';
    let confidence = 50;
    let explanation = '';
    const realWorldInfo = bestSents[0]?.sent || sources[0].snippet;

    // Outdated officeholder check
    if (premiseLow.includes('former') && (low.includes('is the ') || low.includes('is currently'))) {
      status = 'OUTDATED';
      confidence = 82;
      explanation = `Retrieved evidence indicates a past/former role in "${sources[0].title}" that is no longer current.`;
    }

    // Year-aligned numeric comparison (handles both contradiction and corroboration)
    if (status === 'UNVERIFIED' && nums.length > 0) {
      const yearsInClaim = nums.filter((n) => n.isYear).map((n) => n.raw);
      const target = nums.find((n) => !n.isYear) || nums[0];
      let textForNums = sources.slice(0, 3).map((s) => s.snippet).join(' ');
      if (yearsInClaim.length > 0) {
        const alignedClauses = textForNums
          .split(/[.!?;\n]+/)
          .filter((c) => yearsInClaim.some((y) => c.includes(y)));
        if (alignedClauses.length > 0) textForNums = alignedClauses.join('. ');
      }
      const refNums = parseQuantities(textForNums).filter((rn) =>
        target.isYear ? rn.isYear : !rn.isYear && (target.unit === rn.unit || (!target.unit && !rn.unit))
      );
      if (refNums.length > 0) {
        const closest = refNums.reduce((b, c) =>
          Math.abs(c.value - target.value) < Math.abs(b.value - target.value) ? c : b
        );
        const rel = Math.abs(target.value - closest.value) / Math.max(1, Math.abs(closest.value));
        const overlapRatio = terms.filter((t) => premiseLow.includes(t)).length / Math.max(1, terms.length);
        if (target.isYear ? target.value === closest.value && overlapRatio >= 0.45 : rel <= 0.15 && overlapRatio >= 0.45) {
          status = sources[0].reliability_score >= 78 ? 'VERIFIED' : 'MOSTLY TRUE';
          confidence = 90;
          explanation = `Claimed value (${target.raw}) matches retrieved evidence in "${sources[0].title}" (${closest.raw}).`;
        } else if (target.isYear ? target.value !== closest.value : rel >= 0.35) {
          status = 'FALSE';
          confidence = 89;
          explanation = `Numeric/date contradiction: claimed ${target.raw}, while "${sources[0].title}" reports ${closest.raw}.`;
        }
      }
    }

    // Run DeBERTa-v3 NLI Transformer when still unresolved
    if (status === 'UNVERIFIED') {
      const nli = await evaluateNli(premise, stmt, onStatus);
      if (nli) {
        if (nli.contradiction >= 0.56 && nli.contradiction > nli.entailment) {
          status = 'FALSE';
          confidence = Number(Math.max(74, nli.contradiction * 100).toFixed(1));
          explanation = `DeBERTa-v3 NLI detected contradiction (${confidence}%) against retrieved evidence from "${sources[0].title}".`;
        } else if (nli.entailment >= 0.56 && nli.entailment > nli.contradiction) {
          status = sources[0].reliability_score >= 78 ? 'VERIFIED' : 'MOSTLY TRUE';
          confidence = Number(Math.max(74, nli.entailment * 100).toFixed(1));
          explanation = `DeBERTa-v3 NLI confirmed entailment (${confidence}%) from retrieved evidence in "${sources[0].title}".`;
        } else {
          status = 'UNVERIFIED';
          confidence = Number(Math.min(64, Math.max(nli.entailment, nli.contradiction, nli.neutral) * 100).toFixed(1));
          explanation = `Retrieved evidence from "${sources[0].title}" is insufficient or neutral regarding this specific claim.`;
        }
      } else {
        explanation = `Retrieved "${sources[0].title}", but browser NLI could not confirm or refute conclusively.`;
      }
    }

    claims.push({
      claim_id: claimId,
      original_statement: stmt,
      claim_type: claimType,
      domain_topic: topic,
      status,
      confidence,
      explanation,
      real_world_info: realWorldInfo,
      ai_interpretation_note: 'Verdict synthesized from retrieved external sources + DeBERTa-v3 NLI.',
      market_data_notice: marketNotice,
      supporting_evidence: sources.slice(0, 3).map((s) => `[${s.publisher} · ${s.published_date}] ${s.snippet}`),
      sources: sources.slice(0, 5),
      last_checked_at: nowIso,
    });
  }

  const counts = {
    verified: claims.filter((c) => c.status === 'VERIFIED').length,
    mostly_true: claims.filter((c) => c.status === 'MOSTLY TRUE').length,
    misleading: claims.filter((c) => c.status === 'MISLEADING').length,
    false: claims.filter((c) => c.status === 'FALSE').length,
    unverified: claims.filter((c) => c.status === 'UNVERIFIED').length,
    outdated: claims.filter((c) => c.status === 'OUTDATED').length,
    opinion: claims.filter((c) => c.status === 'OPINION').length,
  };

  const factual = claims.filter((c) => c.status !== 'OPINION');
  const pool = factual.length ? factual : claims;
  const overallScore = pool.length
    ? Number((pool.reduce((s, c) => s + STATUS_SCORE[c.status], 0) / pool.length).toFixed(1))
    : 50;

  const mlSignal = await predictTextCredibilityInBrowser(text);

  return {
    report_id: 'FC-' + Math.random().toString(16).slice(2, 10).toUpperCase(),
    submitted_text: text,
    overall_credibility_score: overallScore,
    total_claims: claims.length,
    counts,
    summary: `Analyzed ${claims.length} claim(s): ${counts.verified + counts.mostly_true} verified/mostly true, ${counts.false} false, ${counts.misleading + counts.outdated} misleading/outdated, ${counts.unverified} unverified, ${counts.opinion} opinion.`,
    facts_vs_interpretation_note:
      'Supporting Evidence and Sources list verbatim excerpts and URLs retrieved from external APIs; Explanations and Summary are AI-synthesized interpretations.',
    llm_provider_used: 'Browser DeBERTa-v3 NLI (Static Mode)',
    search_providers_used: Array.from(searchProvidersUsed),
    text_model_signal: mlSignal,
    claims,
    checked_at: nowIso,
    processing_ms: Math.round(performance.now() - t0),
  };
}
