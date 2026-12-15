import {
  analyzeBlobInBrowser,
  generateSampleBlob,
  getBrowserModelInfo,
  STATIC_SAMPLES,
} from './forensics/onnxEngine';
import {
  getLocalAnalysis,
  listLocalAnalyses,
  saveLocalAnalysis,
} from './forensics/storage';
import { FactCheckReport, verifyTextClaimLive } from './forensics/textFactCheck';

export interface ForensicAnalysis {
  analysis_id: string;
  filename: string;
  verdict: 'Authentic' | 'AI-Generated / Fake' | 'Inconclusive — Not Confident';
  confidence: number;
  guidance_message?: string;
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
    sharpness_score: number;
    brightness_mean: number;
    contrast_std: number;
    quality_passed: boolean;
    quality_issues: string[];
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

export const api = {
  modelInfo: async () => getBrowserModelInfo(),

  listSamples: async () => ({ samples: STATIC_SAMPLES }),

  analyzeSample: async (id: string) => {
    const { blob, filename } = await generateSampleBlob(id);
    const analysis = await analyzeBlobInBrowser(blob, filename);
    saveLocalAnalysis(analysis);
    return { analysis };
  },

  analyzeFile: async (file: File) => {
    const analysis = await analyzeBlobInBrowser(file, file.name);
    saveLocalAnalysis(analysis);
    return { analysis };
  },

  listAnalyses: async () => ({ items: listLocalAnalyses() }),

  getAnalysis: async (id: string) => {
    const local = getLocalAnalysis(id);
    if (local) return { analysis: local };
    throw new Error('Analysis not found in browser archive.');
  },

  factCheckProviders: async (): Promise<{
    llm_provider: string;
    gemini_configured: boolean;
    gemini_model: string;
    google_search_grounding: boolean;
    search_providers: string[];
  } | null> => {
    try {
      const apiBase = ((import.meta as any).env?.VITE_API_BASE_URL || '').replace(/\/+$/, '');
      const res = await fetch(`${apiBase}/api/v1/factcheck/providers`);
      const contentType = res.headers.get('content-type') || '';
      if (res.ok && contentType.includes('application/json')) {
        return await res.json();
      }
    } catch {
      // Static hosting without backend
    }
    return null;
  },

  factCheck: async (text: string, onStatus?: (msg: string) => void): Promise<FactCheckReport> => {
    const apiBase = ((import.meta as any).env?.VITE_API_BASE_URL || '').replace(/\/+$/, '');
    try {
      onStatus?.('Sending claims to Gemini + Google Search grounding backend...');
      const res = await fetch(`${apiBase}/api/v1/factcheck`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text }),
      });
      const contentType = res.headers.get('content-type') || '';
      if (res.ok && contentType.includes('application/json')) {
        const data = await res.json();
        if (data?.report) return data.report as FactCheckReport;
      }
      // Surface genuine backend / Gemini API errors (invalid key, quota, unavailable model) rather than masking them
      if (res.status !== 404 && res.status !== 405 && contentType.includes('application/json')) {
        const errData = await res.json().catch(() => null);
        if (errData?.detail) {
          throw new Error(String(errData.detail));
        }
      }
    } catch (err: any) {
      if (err instanceof Error && !(err instanceof TypeError)) {
        throw err;
      }
      // Static hosting without Python backend falls back to browser WebAssembly + public APIs
    }
    return verifyTextClaimLive(text, onStatus);
  },
};
