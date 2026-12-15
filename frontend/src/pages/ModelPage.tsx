import React, { useEffect, useState } from 'react';
import { api } from '../api';

export const ModelPage: React.FC = () => {
  const [info, setInfo] = useState<any>(null);
  const [textMetrics, setTextMetrics] = useState<any>(null);

  useEffect(() => {
    api.modelInfo().then(setInfo).catch(() => {});
    fetch('./models/text_metrics.json')
      .then((r) => (r.ok ? r.json() : null))
      .then((tm) => {
        if (tm) setTextMetrics(tm);
      })
      .catch(() => {});
  }, []);

  const metrics = info?.metrics;

  // Collapse 3x3 raw matrix (Authentic, Fake-1, Fake-2) into binary Authentic vs AI-Generated / Fake
  const binaryConfusion = (() => {
    const cm: number[][] | undefined = metrics?.confusion_matrix;
    if (!cm || cm.length < 2) return null;
    if (cm.length === 2) return cm;
    const tpAuth = cm[0][0];
    const fnAuth = cm[0].slice(1).reduce((a, b) => a + b, 0);
    const fpFake = cm.slice(1).reduce((sum, row) => sum + row[0], 0);
    const tpFake = cm
      .slice(1)
      .reduce((sum, row) => sum + row.slice(1).reduce((a, b) => a + b, 0), 0);
    return [
      [tpAuth, fnAuth],
      [fpFake, tpFake],
    ];
  })();

  const binaryAcc = binaryConfusion
    ? (binaryConfusion[0][0] + binaryConfusion[1][1]) /
      Math.max(
        1,
        binaryConfusion[0][0] +
          binaryConfusion[0][1] +
          binaryConfusion[1][0] +
          binaryConfusion[1][1]
      )
    : metrics?.accuracy || 0;

  return (
    <div className="max-w-[1320px] mx-auto px-5 md:px-8 py-12 space-y-10">
      <div className="pb-8 border-b border-[var(--rule)]">
        <h1 className="font-serif-display text-4xl md:text-5xl mb-3">
          Trained AI Architecture &amp; Evaluation
        </h1>
        <p className="text-sm md:text-base text-[var(--ink-soft)] max-w-3xl">
          TruthCode v2 uses a Dual-Branch EfficientNet-B0 classifier fusing spatial RGB
          features with JPEG Error Level Analysis (ELA) residuals across CASIA v2.0 and
          CIFAKE, exported to ONNX for client-side WebAssembly inference.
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
            embeddings to classify images as Authentic or AI-Generated / Fake.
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
              ? 'Running inference directly in WebAssembly from truthcode_forensic_v2.onnx.'
              : 'Loading truthcode_forensic_v2.onnx...'}
          </p>
        </div>

        <div className="p-6 border border-[var(--rule)] bg-[var(--paper-sheet)]">
          <div className="tc-label">Training Datasets</div>
          <ul className="space-y-2 text-xs">
            {(info?.training_datasets || []).map((d: any) => (
              <li
                key={d.name}
                className="border-b border-[var(--rule-subtle)] pb-1.5 last:border-b-0"
              >
                <strong>{d.name}</strong> — {d.role}
              </li>
            ))}
          </ul>
        </div>
      </div>

      {/* Evaluation Metrics */}
      <div className="border border-[var(--rule)] bg-[var(--paper-sheet)] p-6 md:p-8">
        <div className="tc-label mb-4">Held-Out Test Evaluation (metrics.json)</div>
        {!metrics ? (
          <p className="text-sm text-[var(--ink-muted)]">
            Loading evaluation metrics...
          </p>
        ) : (
          <div className="space-y-6">
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
              <div className="p-4 border border-[var(--rule)] bg-[var(--paper)]">
                <div className="tc-label">Binary Test Accuracy</div>
                <div className="font-serif-display text-4xl">
                  {(binaryAcc * 100).toFixed(2)}%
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

            {binaryConfusion && (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs font-mono-code border border-[var(--rule)]">
                  <thead>
                    <tr className="bg-[var(--paper-deep)] border-b border-[var(--rule)]">
                      <th className="p-3">True \ Predicted</th>
                      <th className="p-3">Authentic</th>
                      <th className="p-3">AI-Generated / Fake</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr className="border-b border-[var(--rule-subtle)]">
                      <td className="p-3 font-semibold">Authentic</td>
                      <td className="p-3">{binaryConfusion[0][0]}</td>
                      <td className="p-3">{binaryConfusion[0][1]}</td>
                    </tr>
                    <tr>
                      <td className="p-3 font-semibold">AI-Generated / Fake</td>
                      <td className="p-3">{binaryConfusion[1][0]}</td>
                      <td className="p-3">{binaryConfusion[1][1]}</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Trained Text Model Evaluation (500 Real + 500 Fake News) */}
      {textMetrics && (
        <div className="border border-[var(--rule)] bg-[var(--paper-sheet)] p-6 md:p-8 space-y-6">
          <div className="flex flex-wrap justify-between items-start gap-4 border-b border-[var(--rule)] pb-4">
            <div>
              <div className="tc-label">Trained Text Credibility Model · text_metrics.json</div>
              <h2 className="font-serif-display text-3xl mt-1">
                {textMetrics.model_name || 'TruthCode Text Credibility Classifier'}
              </h2>
              <p className="text-xs text-[var(--ink-soft)] mt-1">
                {textMetrics.architecture} trained on {textMetrics.real_samples} Real +{' '}
                {textMetrics.fake_samples} Fake News articles ({textMetrics.total_samples} total,
                dateline-sanitized {textMetrics.dataset}).
              </p>
            </div>
            <span className="font-mono-code text-[10px] uppercase px-2.5 py-1 border border-[var(--success)] bg-[var(--success-soft)] text-[var(--success)]">
              {textMetrics.real_samples} Real + {textMetrics.fake_samples} Fake Trained
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-4 gap-4">
            <div className="p-4 border border-[var(--rule)] bg-[var(--paper)]">
              <div className="tc-label">Test Accuracy</div>
              <div className="font-serif-display text-4xl">
                {(textMetrics.accuracy * 100).toFixed(2)}%
              </div>
            </div>
            <div className="p-4 border border-[var(--rule)] bg-[var(--paper)]">
              <div className="tc-label">Macro F1</div>
              <div className="font-serif-display text-4xl">
                {(textMetrics.macro_f1 * 100).toFixed(2)}%
              </div>
            </div>
            <div className="p-4 border border-[var(--rule)] bg-[var(--paper)]">
              <div className="tc-label">ROC-AUC</div>
              <div className="font-serif-display text-4xl">
                {Number(textMetrics.roc_auc || 0).toFixed(4)}
              </div>
            </div>
            <div className="p-4 border border-[var(--rule)] bg-[var(--paper)]">
              <div className="tc-label">Split (Train / Test)</div>
              <div className="font-serif-display text-3xl">
                {textMetrics.train_samples} / {textMetrics.test_samples}
              </div>
            </div>
          </div>

          {textMetrics.confusion_matrix && (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs font-mono-code border border-[var(--rule)]">
                <thead>
                  <tr className="bg-[var(--paper-deep)] border-b border-[var(--rule)]">
                    <th className="p-3">True \ Predicted</th>
                    <th className="p-3">Fake / Sensationalist</th>
                    <th className="p-3">Real News Style</th>
                  </tr>
                </thead>
                <tbody>
                  <tr className="border-b border-[var(--rule-subtle)]">
                    <td className="p-3 font-semibold">Fake News ({Math.round(textMetrics.test_samples / 2)} test)</td>
                    <td className="p-3">{textMetrics.confusion_matrix[0][0]}</td>
                    <td className="p-3">{textMetrics.confusion_matrix[0][1]}</td>
                  </tr>
                  <tr>
                    <td className="p-3 font-semibold">Real News ({Math.round(textMetrics.test_samples / 2)} test)</td>
                    <td className="p-3">{textMetrics.confusion_matrix[1][0]}</td>
                    <td className="p-3">{textMetrics.confusion_matrix[1][1]}</td>
                  </tr>
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
