import {
  AutoModelForSequenceClassification,
  AutoTokenizer,
  env,
} from '@huggingface/transformers';

export interface NLIScores {
  contradiction: number;
  entailment: number;
  neutral: number;
}

const NLI_MODEL_ID = 'Xenova/nli-deberta-v3-xsmall';

let nliBundlePromise: Promise<{ tokenizer: any; model: any } | null> | null = null;

function configureTransformersEnv(): void {
  const basePath = window.location.pathname.endsWith('/')
    ? window.location.pathname
    : window.location.pathname.replace(/[^/]*$/, '');
  env.allowLocalModels = false;
  env.useBrowserCache = true;
  if (env.backends?.onnx?.wasm) {
    env.backends.onnx.wasm.wasmPaths = `${window.location.origin}${basePath}ort/`;
    env.backends.onnx.wasm.numThreads = 1;
  }
}

export async function getNliModel(
  onStatus?: (msg: string) => void
): Promise<{ tokenizer: any; model: any } | null> {
  if (!nliBundlePromise) {
    nliBundlePromise = (async () => {
      try {
        configureTransformersEnv();
        onStatus?.('Loading DeBERTa-v3 NLI tokenizer...');
        const tokenizer = await AutoTokenizer.from_pretrained(NLI_MODEL_ID);
        onStatus?.('Downloading DeBERTa-v3 NLI ONNX weights (cached after first use)...');
        const model = await AutoModelForSequenceClassification.from_pretrained(NLI_MODEL_ID, {
          dtype: 'q8',
          progress_callback: (info: any) => {
            if (info?.status === 'progress' && typeof info.progress === 'number') {
              onStatus?.(`Loading DeBERTa-v3 NLI model (${Math.round(info.progress)}%)...`);
            }
          },
        });
        return { tokenizer, model };
      } catch (err: any) {
        console.warn('NLI Transformer unavailable, falling back to rule checks:', err);
        onStatus?.(`NLI fallback (${err?.message || 'load failed'})`);
        nliBundlePromise = null;
        return null;
      }
    })();
  }
  return nliBundlePromise;
}

function softmax(arr: number[]): number[] {
  const m = Math.max(...arr);
  const exps = arr.map((x) => Math.exp(x - m));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((e) => e / sum);
}

export async function evaluateNli(
  premise: string,
  hypothesis: string,
  onStatus?: (msg: string) => void
): Promise<NLIScores | null> {
  const bundle = await getNliModel(onStatus);
  if (!bundle) return null;

  try {
    const inputs = bundle.tokenizer([premise.slice(0, 1200)], {
      text_pair: [hypothesis.slice(0, 400)],
      padding: true,
      truncation: true,
    });
    const output = await bundle.model(inputs);
    const logits = Array.from(output.logits.data as Float32Array).slice(0, 3);
    const probs = softmax(logits);

    const id2label: Record<string, string> = bundle.model?.config?.id2label || {
      '0': 'contradiction',
      '1': 'entailment',
      '2': 'neutral',
    };

    const scores: NLIScores = { contradiction: 0, entailment: 0, neutral: 0 };
    probs.forEach((p, idx) => {
      const lbl = String(id2label[String(idx)] || '').toLowerCase();
      if (lbl.includes('contradict')) scores.contradiction = p;
      else if (lbl.includes('entail')) scores.entailment = p;
      else scores.neutral = p;
    });

    return scores;
  } catch (err) {
    console.warn('NLI forward pass failed:', err);
    return null;
  }
}
