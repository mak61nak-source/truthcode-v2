const API_BASE = '/api/v1';

export interface ForensicAnalysis {
  analysis_id: string;
  filename: string;
  verdict: 'Authentic' | 'Morphed / Tampered' | 'AI-Generated';
  confidence: number;
  probabilities: Record<string, number>;
  model_mode: 'onnx_trained_model' | 'signal_ensemble_baseline';
  reasoning: string[];
  processing_ms: number;
  created_at: string;
  original_image_b64: string;
  ela_image_b64: string;
  localization_image_b64: string;
  bounding_boxes: Array<{
    x: number;
    y: number;
    width: number;
    height: number;
    ela_intensity: number;
    label: string;
  }>;
  signals: {
    width: number;
    height: number;
    img_format: string;
    sha256: string;
    ela_mean: number;
    ela_max: number;
    ela_spatial_disparity: number;
    noise_disparity: number;
    high_freq_ratio: number;
    color_correlation: number;
    metadata_flags: string[];
    exif_summary: Record<string, string>;
  };
}

export interface SampleSpec {
  id: string;
  label: string;
  filename: string;
  mime: string;
  description: string;
}

export interface AnalysisSummary {
  analysis_id: string;
  filename: string;
  verdict: string;
  confidence: number;
  model_mode: string;
  created_at: string;
}

async function apiFetch<T>(path: string, init: RequestInit = {}): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, init);
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const err = await res.json();
      if (err?.detail) msg = String(err.detail);
    } catch {
      // ignore
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export const api = {
  modelInfo: () => apiFetch<any>('/model-info'),
  listSamples: () => apiFetch<{ samples: SampleSpec[] }>('/samples'),
  analyzeSample: (id: string) =>
    apiFetch<{ analysis: ForensicAnalysis }>(`/samples/${id}/analyze`, { method: 'POST' }),
  analyzeFile: (file: File) => {
    const fd = new FormData();
    fd.append('file', file);
    return apiFetch<{ analysis: ForensicAnalysis }>('/analyze', { method: 'POST', body: fd });
  },
  listAnalyses: () => apiFetch<{ items: AnalysisSummary[] }>('/analyses'),
  getAnalysis: (id: string) => apiFetch<{ analysis: ForensicAnalysis }>(`/analyses/${id}`),
};
