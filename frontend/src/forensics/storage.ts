import type { AnalysisSummary, ForensicAnalysis } from '../api';

const STORAGE_KEY = 'truthcode_v2_analyses';

export function saveLocalAnalysis(record: ForensicAnalysis): void {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    const list: ForensicAnalysis[] = raw ? JSON.parse(raw) : [];
    const filtered = [record, ...list.filter((x) => x.analysis_id !== record.analysis_id)].slice(0, 15);
    localStorage.setItem(STORAGE_KEY, JSON.stringify(filtered));
  } catch {
    // ignore storage quota errors on large base64 payloads
  }
}

export function listLocalAnalyses(): AnalysisSummary[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    const list: ForensicAnalysis[] = raw ? JSON.parse(raw) : [];
    return list.map((r) => ({
      analysis_id: r.analysis_id,
      filename: r.filename,
      verdict: r.verdict,
      confidence: r.confidence,
      model_mode: r.model_mode,
      created_at: r.created_at,
    }));
  } catch {
    return [];
  }
}

export function getLocalAnalysis(id: string): ForensicAnalysis | null {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    const list: ForensicAnalysis[] = raw ? JSON.parse(raw) : [];
    return list.find((x) => x.analysis_id === id) || null;
  } catch {
    return null;
  }
}
