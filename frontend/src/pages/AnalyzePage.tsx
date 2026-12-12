import React, { useEffect, useState } from 'react';
import { useParams } from 'react-router-dom';
import { Download, Eye, FileUp, Layers, ScanSearch } from 'lucide-react';
import { api, ForensicAnalysis, SampleSpec } from '../api';

export const AnalyzePage: React.FC = () => {
  const { analysisId } = useParams<{ analysisId?: string }>();

  const [samples, setSamples] = useState<SampleSpec[]>([]);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [analysis, setAnalysis] = useState<ForensicAnalysis | null>(null);
  const [layer, setLayer] = useState<'localization' | 'ela' | 'original'>('localization');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [dragOver, setDragOver] = useState(false);

  useEffect(() => {
    api.listSamples().then((r) => setSamples(r.samples)).catch(() => {});
  }, []);

  useEffect(() => {
    if (analysisId) {
      setLoading(true);
      api
        .getAnalysis(analysisId)
        .then((r) => setAnalysis(r.analysis))
        .catch((err) => setError(err.message))
        .finally(() => setLoading(false));
    }
  }, [analysisId]);

  const runFileAnalysis = async (file: File) => {
    setSelectedFile(file);
    setLoading(true);
    setError('');
    try {
      const res = await api.analyzeFile(file);
      setAnalysis(res.analysis);
    } catch (err: any) {
      setError(err.message || 'Could not analyze image.');
    } finally {
      setLoading(false);
    }
  };

  const runSample = async (id: string) => {
    setLoading(true);
    setError('');
    try {
      const res = await api.analyzeSample(id);
      setAnalysis(res.analysis);
    } catch (err: any) {
      setError(err.message || 'Sample analysis failed.');
    } finally {
      setLoading(false);
    }
  };

  const verdictStyle = (verdict: ForensicAnalysis['verdict']) => {
    if (verdict === 'Authentic') {
      return {
        border: 'border-[var(--success)]',
        bg: 'bg-[var(--success-soft)]',
        text: 'text-[var(--success)]',
      };
    }
    if (verdict === 'Morphed / Tampered') {
      return {
        border: 'border-[var(--warn)]',
        bg: 'bg-[var(--warn-soft)]',
        text: 'text-[var(--warn)]',
      };
    }
    return {
      border: 'border-[var(--stamp)]',
      bg: 'bg-[var(--stamp-soft)]',
      text: 'text-[var(--stamp)]',
    };
  };

  return (
    <div className="max-w-[1320px] mx-auto px-5 md:px-8 py-12">
      {/* Editorial Hero */}
      <section className="pb-12 border-b border-[var(--rule)] mb-10 grid grid-cols-1 lg:grid-cols-[1.2fr_0.8fr] gap-10 items-end">
        <div>
          <h1 className="font-serif-display text-[clamp(42px,5.6vw,78px)] leading-[0.97] tracking-[-0.025em] mb-5">
            Upload one image.
            <br />
            Detect <span className="italic text-[var(--stamp)]">morphing,</span>{' '}
            tampering, or AI synthesis.
          </h1>
          <p className="text-base md:text-lg text-[var(--ink-soft)] max-w-2xl">
            No reference file or publisher lookup required. TruthCode v2 inspects JPEG Error
            Level Analysis (ELA) residuals, spatial noise disparity, 2D FFT spectral falloff,
            EXIF provenance, and Dual-Branch EfficientNet-B0 ONNX features on a single image.
          </p>
        </div>

        <div className="grid grid-cols-3 border border-[var(--rule)] bg-[var(--paper-deep)] text-center">
          <div className="p-4 border-r border-[var(--rule)]">
            <div className="font-serif-display text-3xl">1 File</div>
            <div className="font-mono-code text-[9.5px] uppercase tracking-wider text-[var(--ink-muted)] mt-1">
              Single Upload
            </div>
          </div>
          <div className="p-4 border-r border-[var(--rule)]">
            <div className="font-serif-display text-3xl">3 Classes</div>
            <div className="font-mono-code text-[9.5px] uppercase tracking-wider text-[var(--ink-muted)] mt-1">
              Real / Morph / AI
            </div>
          </div>
          <div className="p-4">
            <div className="font-serif-display text-3xl">ELA + CNN</div>
            <div className="font-mono-code text-[9.5px] uppercase tracking-wider text-[var(--ink-muted)] mt-1">
              ONNX Pipeline
            </div>
          </div>
        </div>
      </section>

      {/* Single-Image Upload + Sample Selector */}
      <section className="grid grid-cols-1 lg:grid-cols-[1fr_380px] gap-8 mb-12 items-start">
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragOver(true);
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragOver(false);
            const f = e.dataTransfer.files?.[0];
            if (f) runFileAnalysis(f);
          }}
          className={`border border-[var(--rule)] p-8 md:p-12 transition-colors ${
            dragOver ? 'bg-[var(--paper-deep)]' : 'bg-[var(--paper-sheet)]'
          }`}
        >
          <label className="block text-center cursor-pointer">
            <input
              type="file"
              accept=".png,.jpg,.jpeg,.webp,.bmp"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) runFileAnalysis(f);
              }}
            />
            <div className="w-14 h-14 mx-auto border border-[var(--rule)] bg-[var(--paper)] flex items-center justify-center mb-5">
              <FileUp className="w-6 h-6" />
            </div>
            <div className="font-serif-display text-3xl mb-2">
              {loading
                ? 'Analyzing forensic signals...'
                : selectedFile
                ? selectedFile.name
                : 'Drop a single image here, or click to browse'}
            </div>
            <p className="font-mono-code text-[11px] uppercase tracking-wider text-[var(--ink-muted)]">
              PNG · JPG · JPEG · WEBP · BMP · MAX 25MB
            </p>
          </label>
        </div>

        <aside className="border border-[var(--rule)] bg-[var(--paper-deep)] p-6">
          <div className="tc-label mb-3">Quick Forensic Test Cases</div>
          <div className="space-y-2.5">
            {samples.map((s) => (
              <button
                key={s.id}
                type="button"
                disabled={loading}
                onClick={() => runSample(s.id)}
                className="w-full text-left p-3.5 border border-[var(--rule)] bg-[var(--paper-sheet)] hover:bg-[var(--ink)] hover:text-[var(--paper)] transition-colors cursor-pointer group"
              >
                <div className="font-mono-code text-[11px] font-semibold mb-1">{s.label}</div>
                <div className="text-xs opacity-80 leading-snug">{s.description}</div>
              </button>
            ))}
          </div>
        </aside>
      </section>

      {error && (
        <div className="mb-8 p-4 border border-[var(--stamp)] bg-[var(--stamp-soft)] font-mono-code text-xs text-[var(--stamp)]">
          {error}
        </div>
      )}

      {/* Forensic Results Dossier */}
      {analysis && (
        <section className="border border-[var(--rule)] bg-[var(--paper-sheet)]">
          {/* Header */}
          <div className="p-6 md:p-8 border-b border-[var(--rule)] bg-[var(--paper)] flex flex-wrap justify-between items-start gap-4">
            <div>
              <div className="font-mono-code text-[10px] tracking-[0.14em] uppercase text-[var(--ink-muted)]">
                SINGLE-IMAGE FORENSIC DOSSIER · {analysis.analysis_id}
              </div>
              <h2 className="font-serif-display text-3xl mt-1">{analysis.filename}</h2>
              <div className="font-mono-code text-[11px] text-[var(--ink-muted)] mt-1">
                {analysis.signals.width} × {analysis.signals.height}px · {analysis.signals.img_format} ·{' '}
                {analysis.processing_ms} ms
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-3">
              <span className="font-mono-code text-[10px] uppercase px-2.5 py-1.5 border border-[var(--rule)] bg-[var(--paper-deep)]">
                {analysis.model_mode === 'onnx_trained_model'
                  ? 'Engine: Trained ONNX Model'
                  : 'Engine: Signal Ensemble Baseline'}
              </span>
              <a
                href={`/api/v1/analyses/${analysis.analysis_id}/pdf`}
                target="_blank"
                rel="noopener noreferrer"
                className="tc-btn tc-btn-primary text-xs"
              >
                <Download className="w-3.5 h-3.5" />
                Download PDF Dossier
              </a>
            </div>
          </div>

          {/* 3-Class Verdict Banner + Probability Bars */}
          {(() => {
            const tone = verdictStyle(analysis.verdict);
            return (
              <div className={`p-6 md:p-8 border-b border-[var(--rule)] ${tone.bg}`}>
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-8 items-center">
                  <div>
                    <div className="font-mono-code text-[10px] tracking-[0.15em] uppercase text-[var(--ink-muted)] mb-1">
                      CLASSIFICATION VERDICT
                    </div>
                    <div className={`font-serif-display italic text-4xl md:text-5xl ${tone.text}`}>
                      {analysis.verdict}
                    </div>
                    <div className="font-mono-code text-xs mt-2">
                      Top Confidence: <strong>{analysis.confidence.toFixed(1)}%</strong>
                    </div>
                  </div>

                  <div className="space-y-3 bg-[var(--paper-sheet)] border border-[var(--rule)] p-5">
                    <div className="tc-label mb-2">3-Class Probability Breakdown</div>
                    {Object.entries(analysis.probabilities).map(([cls, pct]) => (
                      <div key={cls}>
                        <div className="flex justify-between font-mono-code text-xs mb-1">
                          <span>{cls}</span>
                          <span>{pct.toFixed(1)}%</span>
                        </div>
                        <div className="h-2.5 bg-[var(--paper-deep)] border border-[var(--rule)]">
                          <div
                            className={`h-full ${
                              cls === analysis.verdict ? 'bg-[var(--stamp)]' : 'bg-[var(--ink)]'
                            }`}
                            style={{ width: `${Math.min(100, Math.max(2, pct))}%` }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            );
          })()}

          {/* Interactive Forensic Visual Inspector */}
          <div className="p-6 md:p-8 border-b border-[var(--rule)]">
            <div className="flex flex-wrap justify-between items-center gap-4 mb-5">
              <div>
                <div className="tc-label mb-1">Visual Forensics &amp; Localization</div>
                <p className="text-xs text-[var(--ink-soft)]">
                  Compare the uploaded image against its JPEG Error Level Analysis (ELA) residual
                  and spatial compression anomaly bounding boxes.
                </p>
              </div>
              <div className="flex border border-[var(--rule)] bg-[var(--paper-deep)]">
                {[
                  { id: 'localization' as const, label: 'Tamper Overlay', icon: ScanSearch },
                  { id: 'ela' as const, label: 'ELA Heatmap', icon: Layers },
                  { id: 'original' as const, label: 'Original Upload', icon: Eye },
                ].map((b) => {
                  const Icon = b.icon;
                  return (
                    <button
                      key={b.id}
                      type="button"
                      onClick={() => setLayer(b.id)}
                      className={`flex items-center gap-1.5 px-3.5 py-2 font-mono-code text-[10.5px] uppercase tracking-wider border-r last:border-r-0 border-[var(--rule)] cursor-pointer ${
                        layer === b.id
                          ? 'bg-[var(--ink)] text-[var(--paper)]'
                          : 'text-[var(--ink)] hover:bg-[var(--paper)]'
                      }`}
                    >
                      <Icon className="w-3.5 h-3.5" />
                      {b.label}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 items-start">
              <div className="border border-[var(--rule)] bg-[var(--paper)] p-3">
                <div className="font-mono-code text-[10px] uppercase text-[var(--ink-muted)] mb-2">
                  UPLOADED IMAGE
                </div>
                <img
                  src={analysis.original_image_b64}
                  alt="Uploaded target"
                  className="w-full h-auto max-h-[380px] object-contain mx-auto block"
                />
              </div>
              <div className="border border-[var(--rule)] bg-[var(--paper)] p-3">
                <div className="font-mono-code text-[10px] uppercase text-[var(--stamp)] mb-2">
                  {layer === 'ela'
                    ? 'ERROR LEVEL ANALYSIS (JPEG Q90 RESIDUAL)'
                    : layer === 'localization'
                    ? `LOCALIZATION OVERLAY (${analysis.bounding_boxes.length} ANOMALY BLOCKS)`
                    : 'ORIGINAL IMAGE VIEW'}
                </div>
                <img
                  src={
                    layer === 'ela'
                      ? analysis.ela_image_b64
                      : layer === 'localization'
                      ? analysis.localization_image_b64
                      : analysis.original_image_b64
                  }
                  alt="Forensic inspection layer"
                  className="w-full h-auto max-h-[380px] object-contain mx-auto block"
                />
              </div>
            </div>
          </div>

          {/* Reasoning, Telemetry & EXIF Metadata */}
          <div className="grid grid-cols-1 lg:grid-cols-2">
            <div className="p-6 md:p-8 border-b lg:border-b-0 lg:border-r border-[var(--rule)]">
              <div className="tc-label mb-4">Forensic Findings &amp; Reasoning</div>
              <ul className="space-y-2.5 mb-6">
                {analysis.reasoning.map((r, i) => (
                  <li
                    key={i}
                    className="p-3 border border-[var(--rule-subtle)] bg-[var(--paper)] text-sm leading-relaxed"
                  >
                    <span className="font-mono-code text-[10px] text-[var(--stamp)] mr-2">
                      0{i + 1}
                    </span>
                    {r}
                  </li>
                ))}
              </ul>

              <div className="tc-label mb-2">EXIF &amp; Header Metadata Flags</div>
              <div className="space-y-1.5 text-xs font-mono-code">
                {analysis.signals.metadata_flags.map((f, i) => (
                  <div key={i} className="p-2 border border-[var(--rule-subtle)] bg-[var(--paper-deep)]">
                    {f}
                  </div>
                ))}
                {Object.entries(analysis.signals.exif_summary).map(([k, v]) => (
                  <div key={k} className="flex justify-between gap-4 py-1 border-b border-[var(--rule-subtle)]">
                    <span className="text-[var(--ink-muted)]">{k}</span>
                    <span className="text-right break-all">{v}</span>
                  </div>
                ))}
              </div>
            </div>

            <div className="p-6 md:p-8 bg-[var(--paper-deep)]">
              <div className="tc-label mb-4">Signal Measurements &amp; Fingerprint</div>
              <dl className="font-mono-code text-xs space-y-2.5 mb-6">
                <div className="flex justify-between py-1.5 border-b border-[var(--rule-subtle)]">
                  <dt className="text-[var(--ink-muted)]">ELA Mean / Max Intensity</dt>
                  <dd>
                    {analysis.signals.ela_mean} / {analysis.signals.ela_max}
                  </dd>
                </div>
                <div className="flex justify-between py-1.5 border-b border-[var(--rule-subtle)]">
                  <dt className="text-[var(--ink-muted)]">ELA Spatial Disparity</dt>
                  <dd>{analysis.signals.ela_spatial_disparity}</dd>
                </div>
                <div className="flex justify-between py-1.5 border-b border-[var(--rule-subtle)]">
                  <dt className="text-[var(--ink-muted)]">Sensor Noise Disparity</dt>
                  <dd>{analysis.signals.noise_disparity}</dd>
                </div>
                <div className="flex justify-between py-1.5 border-b border-[var(--rule-subtle)]">
                  <dt className="text-[var(--ink-muted)]">2D FFT High-Freq Ratio</dt>
                  <dd>{analysis.signals.high_freq_ratio}</dd>
                </div>
                <div className="flex justify-between py-1.5 border-b border-[var(--rule-subtle)]">
                  <dt className="text-[var(--ink-muted)]">RGB Channel Correlation</dt>
                  <dd>{analysis.signals.color_correlation}</dd>
                </div>
                <div className="pt-2">
                  <dt className="text-[var(--ink-muted)] mb-1">SHA-256 Digest</dt>
                  <dd className="text-[10px] break-all p-2 border border-[var(--rule)] bg-[var(--paper-sheet)]">
                    {analysis.signals.sha256}
                  </dd>
                </div>
              </dl>
            </div>
          </div>
        </section>
      )}
    </div>
  );
};
