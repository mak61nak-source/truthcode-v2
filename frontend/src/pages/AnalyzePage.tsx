import React, { useEffect, useState } from 'react';
import { useParams } from 'react-router-dom';
import {
  AlertCircle,
  Camera,
  Download,
  Eye,
  FileText,
  FileUp,
  Layers,
  ScanSearch,
} from 'lucide-react';
import { api, ForensicAnalysis, SampleSpec } from '../api';
import { CameraCaptureCropper } from '../components/CameraCaptureCropper';
import { FactCheckDashboard } from '../components/FactCheckDashboard';
import { downloadForensicPdf } from '../forensics/pdfExport';
import { FactCheckReport } from '../forensics/textFactCheck';

const TEXT_SAMPLE_CLAIMS = [
  {
    id: 'sports_goals',
    label: 'Sports · Goal Record Check',
    claim: 'Cristiano Ronaldo scored 60 goals in the 2024 calendar year.',
    desc: 'Extracts player statistics and cross-references official records & news.',
  },
  {
    id: 'finance_gdp',
    label: 'Finance · Macroeconomic Claim',
    claim: 'Indian GDP is worth 100 trillion dollars',
    desc: 'Checks live World Bank GDP series against numerical magnitudes.',
  },
  {
    id: 'politics_role',
    label: 'Politics · Title & Office Check',
    claim: 'Narendra Modi is the President of India',
    desc: 'Separates Prime Minister vs. President using DeBERTa-v3 NLI & encyclopedic sources.',
  },
  {
    id: 'tech_launch',
    label: 'Technology & History · Product Launch',
    claim: 'Apple launched the first iPhone in 2007.',
    desc: 'Verifies historical product release dates and distinguishes older events.',
  },
  {
    id: 'mixed_multi',
    label: 'Mixed Paragraph · Claims vs. Opinion',
    claim:
      'Water boils at 100 degrees Celsius at standard atmospheric pressure. Bitcoin is currently worth 500000 dollars. Test cricket is the best sport in the world.',
    desc: 'Breaks paragraphs into separate facts, live market notices, and subjective opinions.',
  },
];

export const AnalyzePage: React.FC = () => {
  const { analysisId } = useParams<{ analysisId?: string }>();

  const [inputMode, setInputMode] = useState<'upload' | 'camera' | 'text'>('upload');
  const [samples, setSamples] = useState<SampleSpec[]>([]);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [analysis, setAnalysis] = useState<ForensicAnalysis | null>(null);
  const [textInput, setTextInput] = useState('');
  const [textStatus, setTextStatus] = useState('');
  const [textResult, setTextResult] = useState<FactCheckReport | null>(null);
  const [providerBanner, setProviderBanner] = useState(
    'Universal AI Fact Verification · Multi-Source Reliability & Freshness Check'
  );
  const [layer, setLayer] = useState<'localization' | 'ela' | 'original'>('localization');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [dragOver, setDragOver] = useState(false);

  useEffect(() => {
    api.listSamples().then((r) => setSamples(r.samples)).catch(() => {});
    api.factCheckProviders().then((p) => {
      if (p?.gemini_configured) {
        setProviderBanner(`Engine: Google Gemini (${p.gemini_model}) + Live Google Search Grounding`);
      } else if (p) {
        setProviderBanner(
          `Backend Fallback Active (${p.llm_provider}) — add GEMINI_API_KEY in v2/backend/.env for Google Search Grounding`
        );
      } else {
        setProviderBanner('Static Browser Mode · DeBERTa-v3 NLI + Live Open Data APIs');
      }
    });
  }, []);

  useEffect(() => {
    if (analysisId) {
      setLoading(true);
      api
        .getAnalysis(analysisId)
        .then((r) => {
          setAnalysis(r.analysis);
          setTextResult(null);
        })
        .catch((err) => setError(err.message))
        .finally(() => setLoading(false));
    }
  }, [analysisId]);

  const runFileAnalysis = async (file: File) => {
    setSelectedFile(file);
    setLoading(true);
    setError('');
    setTextResult(null);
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
    setTextResult(null);
    try {
      const res = await api.analyzeSample(id);
      setAnalysis(res.analysis);
    } catch (err: any) {
      setError(err.message || 'Sample analysis failed.');
    } finally {
      setLoading(false);
    }
  };

  const runTextCheck = async (claimToVerify: string) => {
    if (!claimToVerify.trim()) return;
    setLoading(true);
    setError('');
    setAnalysis(null);
    setTextStatus('Decomposing text into verifiable claims and querying live web sources...');
    try {
      const res = await api.factCheck(claimToVerify, (msg) => setTextStatus(msg));
      setTextResult(res);
    } catch (err: any) {
      setError(err.message || 'Universal fact verification failed.');
    } finally {
      setLoading(false);
      setTextStatus('');
    }
  };

  const verdictStyle = (verdict: string) => {
    if (verdict === 'Authentic' || verdict === 'Verified / Supported') {
      return {
        border: 'border-[var(--success)]',
        bg: 'bg-[var(--success-soft)]',
        text: 'text-[var(--success)]',
      };
    }
    if (verdict.startsWith('Inconclusive') || verdict.startsWith('Unverified')) {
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
          <h1 className="font-serif-display text-[clamp(40px,5.4vw,76px)] leading-[0.97] tracking-[-0.025em] mb-5">
            Verify images and claims.
            <br />
            Detect <span className="italic text-[var(--stamp)]">AI-generated</span> or false data.
          </h1>
          <p className="text-base md:text-lg text-[var(--ink-soft)] max-w-2xl">
            Upload an image, scan with your camera (auto-cropped), or paste a factual text
            claim to check it live against World Bank Open Data and Wikipedia. When evidence
            is unclear, TruthCode says it is not confident rather than guessing.
          </p>
        </div>

        <div className="grid grid-cols-3 border border-[var(--rule)] bg-[var(--paper-deep)] text-center">
          <div className="p-4 border-r border-[var(--rule)]">
            <div className="font-serif-display text-3xl">Auto-Crop</div>
            <div className="font-mono-code text-[9.5px] uppercase tracking-wider text-[var(--ink-muted)] mt-1">
              Camera &amp; Upload
            </div>
          </div>
          <div className="p-4 border-r border-[var(--rule)]">
            <div className="font-serif-display text-3xl">Live Data</div>
            <div className="font-mono-code text-[9.5px] uppercase tracking-wider text-[var(--ink-muted)] mt-1">
              Text Fact Check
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

      {/* Input Mode Switcher + Samples */}
      <section className="grid grid-cols-1 lg:grid-cols-[1fr_360px] gap-8 mb-12 items-start">
        <div className="border border-[var(--rule)] bg-[var(--paper-sheet)]">
          <div className="grid grid-cols-3 border-b border-[var(--rule)] bg-[var(--paper-deep)]">
            <button
              type="button"
              onClick={() => setInputMode('upload')}
              className={`flex items-center justify-center gap-2 py-3.5 px-2 font-mono-code text-[11px] uppercase tracking-wider border-r border-[var(--rule)] cursor-pointer transition-colors ${
                inputMode === 'upload'
                  ? 'bg-[var(--ink)] text-[var(--paper)]'
                  : 'text-[var(--ink)] hover:bg-[var(--paper)]'
              }`}
            >
              <FileUp className="w-4 h-4 shrink-0" />
              <span>Upload Image</span>
            </button>
            <button
              type="button"
              onClick={() => setInputMode('camera')}
              className={`flex items-center justify-center gap-2 py-3.5 px-2 font-mono-code text-[11px] uppercase tracking-wider border-r border-[var(--rule)] cursor-pointer transition-colors ${
                inputMode === 'camera'
                  ? 'bg-[var(--ink)] text-[var(--paper)]'
                  : 'text-[var(--ink)] hover:bg-[var(--paper)]'
              }`}
            >
              <Camera className="w-4 h-4 shrink-0" />
              <span>Camera Scan</span>
            </button>
            <button
              type="button"
              onClick={() => setInputMode('text')}
              className={`flex items-center justify-center gap-2 py-3.5 px-2 font-mono-code text-[11px] uppercase tracking-wider cursor-pointer transition-colors ${
                inputMode === 'text'
                  ? 'bg-[var(--ink)] text-[var(--paper)]'
                  : 'text-[var(--ink)] hover:bg-[var(--paper)]'
              }`}
            >
              <FileText className="w-4 h-4 shrink-0" />
              <span>Check Text</span>
            </button>
          </div>

          <div className="p-6 md:p-10">
            {inputMode === 'upload' && (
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
                className={`border border-dashed border-[var(--rule)] p-8 md:p-12 transition-colors ${
                  dragOver ? 'bg-[var(--paper-deep)]' : 'bg-[var(--paper)]'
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
                  <div className="w-14 h-14 mx-auto border border-[var(--rule)] bg-[var(--paper-sheet)] flex items-center justify-center mb-5">
                    <FileUp className="w-6 h-6" />
                  </div>
                  <div className="font-serif-display text-3xl mb-2">
                    {loading
                      ? 'Analyzing forensic signals...'
                      : selectedFile
                      ? selectedFile.name
                      : 'Drop an image here, or click to browse'}
                  </div>
                  <p className="font-mono-code text-[11px] uppercase tracking-wider text-[var(--ink-muted)]">
                    PNG · JPG · JPEG · WEBP · BMP · MAX 25MB
                  </p>
                </label>
              </div>
            )}

            {inputMode === 'camera' && (
              <CameraCaptureCropper
                loading={loading}
                onAutoCroppedCapture={(file) => runFileAnalysis(file)}
              />
            )}

            {inputMode === 'text' && (
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  runTextCheck(textInput);
                }}
                className="space-y-4"
              >
                <div>
                  <div className="flex items-center justify-between gap-2 mb-1">
                    <label className="tc-label mb-0">
                      Paste an article, social post, paragraph, or claim across any topic
                    </label>
                    {textInput && !loading && (
                      <button
                        type="button"
                        onClick={() => {
                          setTextInput('');
                          setTextResult(null);
                          setError('');
                        }}
                        className="font-mono-code text-[10px] uppercase tracking-wider text-[var(--ink-muted)] hover:text-[var(--stamp)] cursor-pointer"
                      >
                        Clear
                      </button>
                    )}
                  </div>
                  <textarea
                    rows={5}
                    required
                    value={textInput}
                    onChange={(e) => setTextInput(e.target.value)}
                    placeholder='Paste anything — sports stats, financial/crypto claims, celebrity quotes, tech launches, politics, science, or history. e.g. "Cristiano Ronaldo scored 60 goals in the 2024 calendar year."'
                    className="w-full p-3.5 border border-[var(--rule)] bg-[var(--paper)] text-[var(--ink)] text-sm focus:outline-none focus:border-[var(--stamp)]"
                  />
                </div>
                {loading && (
                  <div className="p-3.5 border border-[var(--rule)] bg-[var(--paper-deep)] space-y-2">
                    <div className="flex items-center justify-between gap-2 font-mono-code text-[10px] uppercase tracking-wider text-[var(--ink)]">
                      <span className="inline-flex items-center gap-2">
                        <span className="inline-block w-2 h-2 bg-[var(--stamp)] animate-pulse" />
                        Researching & Verifying Claims
                      </span>
                      <span className="text-[var(--ink-muted)]">Independent Evidence Check</span>
                    </div>
                    <div className="h-1 w-full bg-[var(--paper-sheet)] border border-[var(--rule-subtle)] overflow-hidden">
                      <div className="h-full w-2/3 bg-[var(--stamp)] animate-pulse" />
                    </div>
                    <div className="font-mono-code text-[11px] text-[var(--ink-soft)]">
                      {textStatus || 'Extracting claims and retrieving multi-source evidence...'}
                    </div>
                  </div>
                )}
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <span className="font-mono-code text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
                    {providerBanner}
                  </span>
                  <button
                    type="submit"
                    disabled={loading || !textInput.trim()}
                    className="tc-btn tc-btn-primary py-2.5 px-6"
                  >
                    {loading ? 'Investigating Claims...' : 'Run Fact Investigation →'}
                  </button>
                </div>
              </form>
            )}
          </div>
        </div>

        {/* Context-Aware Sidebar Quick Samples */}
        <aside className="border border-[var(--rule)] bg-[var(--paper-deep)] p-6">
          <div className="tc-label mb-3">
            {inputMode === 'text' ? 'Quick Text Claim Tests' : 'Quick Image Test Samples'}
          </div>
          {inputMode === 'text' ? (
            <div className="space-y-2.5">
              {TEXT_SAMPLE_CLAIMS.map((tc) => (
                <button
                  key={tc.id}
                  type="button"
                  disabled={loading}
                  onClick={() => {
                    setTextInput(tc.claim);
                    runTextCheck(tc.claim);
                  }}
                  className="w-full text-left p-3.5 border border-[var(--rule)] bg-[var(--paper-sheet)] hover:bg-[var(--ink)] hover:text-[var(--paper)] transition-colors cursor-pointer"
                >
                  <div className="font-mono-code text-[11px] font-semibold mb-1">{tc.label}</div>
                  <div className="text-xs font-medium mb-1">“{tc.claim}”</div>
                  <div className="text-[11px] opacity-75 leading-snug">{tc.desc}</div>
                </button>
              ))}
            </div>
          ) : (
            <div className="space-y-2.5">
              {samples.map((s) => (
                <button
                  key={s.id}
                  type="button"
                  disabled={loading}
                  onClick={() => runSample(s.id)}
                  className="w-full text-left p-3.5 border border-[var(--rule)] bg-[var(--paper-sheet)] hover:bg-[var(--ink)] hover:text-[var(--paper)] transition-colors cursor-pointer"
                >
                  <div className="font-mono-code text-[11px] font-semibold mb-1">{s.label}</div>
                  <div className="text-xs opacity-80 leading-snug">{s.description}</div>
                </button>
              ))}
            </div>
          )}
        </aside>
      </section>

      {error && (
        <div className="mb-8 p-4 border border-[var(--stamp)] bg-[var(--stamp-soft)] font-mono-code text-xs text-[var(--stamp)]">
          {error}
        </div>
      )}

      {/* UNIVERSAL AI FACT VERIFICATION DASHBOARD */}
      {textResult && <FactCheckDashboard report={textResult} />}

      {/* IMAGE FORENSIC RESULTS DOSSIER */}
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
              <button
                type="button"
                onClick={() => downloadForensicPdf(analysis)}
                className="tc-btn tc-btn-primary text-xs"
              >
                <Download className="w-3.5 h-3.5" />
                Download PDF Dossier
              </button>
            </div>
          </div>

          {/* Verdict Banner + Probability Bars */}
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
                      Confidence: <strong>{analysis.confidence.toFixed(1)}%</strong>
                    </div>
                  </div>

                  <div className="space-y-3 bg-[var(--paper-sheet)] border border-[var(--rule)] p-5">
                    <div className="tc-label mb-2">Class Probability Breakdown</div>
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

                {analysis.guidance_message && (
                  <div className="mt-6 p-4 border border-[var(--warn)] bg-[var(--paper-sheet)] flex items-start gap-3">
                    <AlertCircle className="w-5 h-5 text-[var(--warn)] shrink-0 mt-0.5" />
                    <div className="text-sm leading-relaxed text-[var(--ink)]">
                      <strong className="font-mono-code text-xs uppercase tracking-wider text-[var(--warn)] block mb-1">
                        Clearer Picture Needed
                      </strong>
                      {analysis.guidance_message}
                    </div>
                  </div>
                )}
              </div>
            );
          })()}

          {/* Interactive Forensic Visual Inspector */}
          <div className="p-6 md:p-8 border-b border-[var(--rule)]">
            <div className="flex flex-wrap justify-between items-center gap-4 mb-5">
              <div>
                <div className="tc-label mb-1">Visual Forensics &amp; Localization</div>
                <p className="text-xs text-[var(--ink-soft)]">
                  Compare the analyzed image against its JPEG Error Level Analysis (ELA) residual
                  and localized anomaly bounding boxes.
                </p>
              </div>
              <div className="flex border border-[var(--rule)] bg-[var(--paper-deep)]">
                {[
                  { id: 'localization' as const, label: 'Anomaly Overlay', icon: ScanSearch },
                  { id: 'ela' as const, label: 'ELA Heatmap', icon: Layers },
                  { id: 'original' as const, label: 'Analyzed Image', icon: Eye },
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
                  ANALYZED IMAGE
                </div>
                <img
                  src={analysis.original_image_b64}
                  alt="Analyzed target"
                  className="w-full h-auto max-h-[380px] object-contain mx-auto block"
                />
              </div>
              <div className="border border-[var(--rule)] bg-[var(--paper)] p-3">
                <div className="font-mono-code text-[10px] uppercase text-[var(--stamp)] mb-2">
                  {layer === 'ela'
                    ? 'ERROR LEVEL ANALYSIS (JPEG Q90 RESIDUAL)'
                    : layer === 'localization'
                    ? `ANOMALY OVERLAY (${analysis.bounding_boxes.length} DETECTED BLOCKS)`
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
              <div className="tc-label mb-4">Image Quality &amp; Signal Measurements</div>
              <dl className="font-mono-code text-xs space-y-2.5 mb-6">
                <div className="flex justify-between py-1.5 border-b border-[var(--rule-subtle)]">
                  <dt className="text-[var(--ink-muted)]">Quality Gate</dt>
                  <dd className={analysis.signals.quality_passed ? 'text-[var(--success)]' : 'text-[var(--warn)]'}>
                    {analysis.signals.quality_passed ? 'PASSED' : 'LOW QUALITY / UNCLEAR'}
                  </dd>
                </div>
                <div className="flex justify-between py-1.5 border-b border-[var(--rule-subtle)]">
                  <dt className="text-[var(--ink-muted)]">Sharpness / Brightness / Contrast</dt>
                  <dd>
                    {analysis.signals.sharpness_score} / {analysis.signals.brightness_mean} / {analysis.signals.contrast_std}
                  </dd>
                </div>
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
                  <dt className="text-[var(--ink-muted)]">High-Freq Ratio</dt>
                  <dd>{analysis.signals.high_freq_ratio}</dd>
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
