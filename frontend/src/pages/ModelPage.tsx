import React, { useEffect, useState } from 'react';
import { api } from '../api';

export const ModelPage: React.FC = () => {
  const [info, setInfo] = useState<any>(null);

  useEffect(() => {
    api.modelInfo().then(setInfo).catch(() => {});
  }, []);

  const metrics = info?.metrics;

  return (
    <div className="max-w-[1320px] mx-auto px-5 md:px-8 py-12 space-y-10">
      <div className="pb-8 border-b border-[var(--rule)]">
        <h1 className="font-serif-display text-4xl md:text-5xl mb-3">
          Trained AI Architecture &amp; Evaluation
        </h1>
        <p className="text-sm md:text-base text-[var(--ink-soft)] max-w-3xl">
          TruthCode v2 trains a Dual-Branch EfficientNet-B0 classifier fusing spatial RGB
          features with JPEG Error Level Analysis (ELA) residuals across CASIA v2.0 and
          CIFAKE, exported to ONNX for fast CPU deployment on Hugging Face Spaces.
        </p>
      </div>

      {/* Status & Architecture */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="p-6 border border-[var(--rule)] bg-[var(--paper-sheet)]">
          <div className="tc-label">Architecture</div>
          <div className="font-serif-display text-2xl mb-2">
            {info?.model_architecture || 'Dual-Branch EfficientNet-B0'}
          </div>
          <p className="text-xs text-[var(--ink-soft)]">
            Two parallel EfficientNet-B0 encoders extract 1280-dim RGB + 1280-dim ELA
            embeddings, fused into a 3-class softmax head.
          </p>
        </div>

        <div className="p-6 border border-[var(--rule)] bg-[var(--paper-sheet)]">
          <div className="tc-label">Runtime Inference Status</div>
          <div className="font-mono-code text-sm font-semibold mb-2">
            {info?.onnx_weights_loaded ? (
              <span className="text-[var(--success)]">ONNX TRAINED WEIGHTS ACTIVE</span>
            ) : (
              <span className="text-[var(--warn)]">SIGNAL ENSEMBLE BASELINE</span>
            )}
          </div>
          <p className="text-xs text-[var(--ink-soft)]">
            {info?.onnx_weights_loaded
              ? 'Running inference directly from truthcode_forensic_v2.onnx.'
              : 'Drop truthcode_forensic_v2.onnx and metrics.json from the Colab notebook into v2/ml/artifacts/ to activate ONNX weights.'}
          </p>
        </div>

        <div className="p-6 border border-[var(--rule)] bg-[var(--paper-sheet)]">
          <div className="tc-label">Training Datasets</div>
          <ul className="space-y-2 text-xs">
            {(info?.training_datasets || []).map((d: any) => (
              <li key={d.name} className="border-b border-[var(--rule-subtle)] pb-1.5 last:border-b-0">
                <strong>{d.name}</strong> — {d.role}
              </li>
            ))}
          </ul>
        </div>
      </div>

      {/* Colab Training & Deployment Steps */}
      <div className="border border-[var(--rule)] bg-[var(--paper-deep)] p-6 md:p-8">
        <div className="tc-label mb-3">Training &amp; Hugging Face Deployment Pipeline</div>
        <ol className="space-y-2.5 text-sm font-mono-code">
          <li>1. Open v2/ml/train_truthcode_forensics.ipynb in Google Colab (T4 GPU) or Kaggle.</li>
          <li>2. Download CASIA v2.0 + CIFAKE via kagglehub and train DualBranchForensicNet (8 epochs).</li>
          <li>3. Download truthcode_forensic_v2.onnx and metrics.json into v2/ml/artifacts/.</li>
          <li>4. Push v2/ to a Docker Hugging Face Space (app_port: 7860) for a live HTTPS URL.</li>
        </ol>
      </div>

      {/* Evaluation Metrics (populated from metrics.json) */}
      <div className="border border-[var(--rule)] bg-[var(--paper-sheet)] p-6 md:p-8">
        <div className="tc-label mb-4">Held-Out Test Evaluation (metrics.json)</div>
        {!metrics ? (
          <p className="text-sm text-[var(--ink-muted)]">
            No exported <code>metrics.json</code> found yet in <code>v2/ml/artifacts/</code>. Run{' '}
            <code>v2/ml/train_truthcode_forensics.ipynb</code> to populate Accuracy, Macro-F1,
            per-class scores, and the 3×3 Confusion Matrix here.
          </p>
        ) : (
          <div className="space-y-6">
            <div className="grid grid-cols-3 gap-4">
              <div className="p-4 border border-[var(--rule)] bg-[var(--paper)]">
                <div className="tc-label">Test Accuracy</div>
                <div className="font-serif-display text-4xl">
                  {(metrics.accuracy * 100).toFixed(2)}%
                </div>
              </div>
              <div className="p-4 border border-[var(--rule)] bg-[var(--paper)]">
                <div className="tc-label">Macro F1</div>
                <div className="font-serif-display text-4xl">
                  {(metrics.macro_f1 * 100).toFixed(2)}%
                </div>
              </div>
              <div className="p-4 border border-[var(--rule)] bg-[var(--paper)]">
                <div className="tc-label">Test Samples</div>
                <div className="font-serif-display text-4xl">{metrics.test_samples}</div>
              </div>
            </div>

            {metrics.confusion_matrix && (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs font-mono-code border border-[var(--rule)]">
                  <thead>
                    <tr className="bg-[var(--paper-deep)] border-b border-[var(--rule)]">
                      <th className="p-3">True \ Predicted</th>
                      {metrics.classes.map((c: string) => (
                        <th key={c} className="p-3">
                          {c}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {metrics.confusion_matrix.map((row: number[], rIdx: number) => (
                      <tr key={rIdx} className="border-b border-[var(--rule-subtle)]">
                        <td className="p-3 font-semibold">{metrics.classes[rIdx]}</td>
                        {row.map((val, cIdx) => (
                          <td key={cIdx} className="p-3">
                            {val}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
