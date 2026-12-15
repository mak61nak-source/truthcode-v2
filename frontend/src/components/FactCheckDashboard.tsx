import React, { useState } from 'react';
import { ChevronDown, ChevronUp, ExternalLink, Info } from 'lucide-react';
import type { ClaimVerdictStatus, FactCheckReport } from '../forensics/textFactCheck';

interface Props {
  report: FactCheckReport;
}

function statusColors(status: ClaimVerdictStatus) {
  if (status === 'VERIFIED' || status === 'MOSTLY TRUE') {
    return {
      badge: 'border-[var(--success)] bg-[var(--success-soft)] text-[var(--success)]',
      bar: 'bg-[var(--success)]',
    };
  }
  if (status === 'FALSE') {
    return {
      badge: 'border-[var(--stamp)] bg-[var(--stamp-soft)] text-[var(--stamp)]',
      bar: 'bg-[var(--stamp)]',
    };
  }
  if (status === 'MISLEADING' || status === 'OUTDATED') {
    return {
      badge: 'border-[var(--warn)] bg-[var(--warn-soft)] text-[var(--warn)]',
      bar: 'bg-[var(--warn)]',
    };
  }
  return {
    badge: 'border-[var(--rule)] bg-[var(--paper-deep)] text-[var(--ink-soft)]',
    bar: 'bg-[var(--ink-muted)]',
  };
}

export const FactCheckDashboard: React.FC<Props> = ({ report }) => {
  const [expandedClaims, setExpandedClaims] = useState<Record<string, boolean>>({});

  const toggleEvidence = (id: string) => {
    setExpandedClaims((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  const scoreColor =
    report.overall_credibility_score >= 75
      ? 'text-[var(--success)]'
      : report.overall_credibility_score >= 45
      ? 'text-[var(--warn)]'
      : 'text-[var(--stamp)]';

  return (
    <section className="border border-[var(--rule)] bg-[var(--paper-sheet)] mb-10">
      {/* Masthead */}
      <div className="p-6 md:p-8 border-b border-[var(--rule)] bg-[var(--paper)] flex flex-wrap justify-between items-start gap-6">
        <div className="max-w-2xl">
          <div className="font-mono-code text-[10px] tracking-[0.14em] uppercase text-[var(--ink-muted)]">
            UNIVERSAL FACT VERIFICATION DOSSIER · {report.report_id}
          </div>
          <h2 className="font-serif-display text-3xl mt-1">Verification Results Dashboard</h2>
          <p className="text-sm text-[var(--ink-soft)] mt-2 leading-relaxed">{report.summary}</p>
        </div>

        <div className="border border-[var(--rule)] bg-[var(--paper-sheet)] px-6 py-4 text-right min-w-[190px]">
          <div className="font-mono-code text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
            CREDIBILITY SCORE
          </div>
          <div className={`font-serif-display italic text-5xl tabular-nums ${scoreColor}`}>
            {report.overall_credibility_score.toFixed(0)}
            <span className="text-xl not-italic text-[var(--ink-muted)]">/100</span>
          </div>
        </div>
      </div>

      {/* Counts & Metadata Strip */}
      <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 border-b border-[var(--rule)] bg-[var(--paper-deep)] text-center">
        {[
          { label: 'Analyzed', val: report.total_claims },
          { label: 'Verified', val: report.counts.verified + report.counts.mostly_true },
          { label: 'False', val: report.counts.false },
          { label: 'Misleading', val: report.counts.misleading },
          { label: 'Outdated', val: report.counts.outdated },
          { label: 'Unverified', val: report.counts.unverified },
          { label: 'Opinion', val: report.counts.opinion },
        ].map((item, idx) => (
          <div
            key={item.label}
            className={`p-3.5 ${idx < 6 ? 'border-r border-b lg:border-b-0 border-[var(--rule)]' : ''}`}
          >
            <div className="font-serif-display text-2xl tabular-nums">{item.val}</div>
            <div className="font-mono-code text-[9.5px] uppercase tracking-wider text-[var(--ink-muted)]">
              {item.label}
            </div>
          </div>
        ))}
      </div>

      {/* Provenance & Facts vs AI Interpretation */}
      <div className="px-6 md:px-8 py-4 border-b border-[var(--rule)] bg-[var(--paper)] flex flex-wrap justify-between items-center gap-4 text-xs">
        <div className="flex items-start gap-2.5 max-w-3xl text-[var(--ink-soft)]">
          <Info className="w-4 h-4 text-[var(--stamp)] shrink-0 mt-0.5" />
          <span>{report.facts_vs_interpretation_note}</span>
        </div>
        <div className="font-mono-code text-[10.5px] text-[var(--ink-muted)] text-right">
          <div>
            Engine: {report.llm_provider_used} · {report.processing_ms} ms
          </div>
          <div>Last checked: {new Date(report.checked_at).toUTCString()}</div>
        </div>
      </div>

      {report.search_queries_used && report.search_queries_used.length > 0 && (
        <div className="px-6 md:px-8 py-3 border-b border-[var(--rule)] bg-[var(--paper-deep)] flex flex-wrap items-center gap-2">
          <span className="font-mono-code text-[10px] uppercase tracking-wider text-[var(--ink-muted)] mr-1">
            Google Search Grounding Queries:
          </span>
          {report.search_queries_used.map((q, qIdx) => (
            <span
              key={qIdx}
              className="font-mono-code text-[10.5px] px-2 py-0.5 border border-[var(--rule)] bg-[var(--paper-sheet)] text-[var(--ink)]"
            >
              “{q}”
            </span>
          ))}
        </div>
      )}

      {report.text_model_signal && (
        <div className="px-6 md:px-8 py-3.5 border-b border-[var(--rule)] bg-[var(--paper)] flex flex-wrap items-center justify-between gap-4 text-xs">
          <div className="space-y-0.5">
            <div className="font-mono-code text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
              Trained Text ML Style Signal · {report.text_model_signal.trained_dataset} ({report.text_model_signal.test_accuracy}% held-out acc.)
            </div>
            <div className="font-medium text-[var(--ink)]">
              {report.text_model_signal.label} — Real News Style:{' '}
              <span className="font-mono-code">{report.text_model_signal.real_probability.toFixed(1)}%</span> ·
              Fake / Sensationalist:{' '}
              <span className="font-mono-code">{report.text_model_signal.fake_probability.toFixed(1)}%</span>
            </div>
          </div>
          {report.text_model_signal.top_signals.length > 0 && (
            <div className="font-mono-code text-[10px] text-[var(--ink-soft)]">
              Top cues: {report.text_model_signal.top_signals.slice(0, 4).join(' · ')}
            </div>
          )}
        </div>
      )}

      {/* Individual Claim Cards */}
      <div className="divide-y divide-[var(--rule)]">
        {report.claims.map((c, idx) => {
          const colors = statusColors(c.status);
          const isOpen = Boolean(expandedClaims[c.claim_id]);
          return (
            <article key={c.claim_id} className="p-6 md:p-8 space-y-4">
              <div className="flex flex-wrap justify-between items-start gap-4">
                <div className="space-y-1.5 max-w-3xl">
                  <div className="flex flex-wrap items-center gap-2 font-mono-code text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
                    <span>CLAIM {String(idx + 1).padStart(2, '0')}</span>
                    <span>·</span>
                    <span>{c.domain_topic}</span>
                    <span>·</span>
                    <span>{c.claim_type.replace('_', ' ')}</span>
                  </div>
                  <h3 className="font-serif-display text-2xl md:text-3xl leading-snug">
                    “{c.original_statement}”
                  </h3>
                </div>

                <div className="flex items-center gap-3 shrink-0">
                  <span className="font-mono-code text-xs text-[var(--ink-muted)]">
                    {c.confidence.toFixed(0)}% conf.
                  </span>
                  <span
                    className={`font-mono-code text-xs font-semibold uppercase tracking-wider px-3 py-1.5 border ${colors.badge}`}
                  >
                    {c.status}
                  </span>
                </div>
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                <div className="p-4 border border-[var(--rule-subtle)] bg-[var(--paper)]">
                  <div className="tc-label mb-1">Verdict Explanation (AI Synthesis)</div>
                  <p className="text-sm leading-relaxed text-[var(--ink)]">{c.explanation}</p>
                </div>
                <div className="p-4 border border-[var(--rule-subtle)] bg-[var(--paper-deep)]">
                  <div className="tc-label mb-1">What Real-World Evidence Says</div>
                  <p className="text-sm leading-relaxed text-[var(--ink-soft)]">
                    {c.real_world_info}
                  </p>
                </div>
              </div>

              {c.market_data_notice && (
                <div className="p-3 border border-[var(--warn)] bg-[var(--warn-soft)] text-xs font-mono-code text-[var(--warn)]">
                  {c.market_data_notice}
                </div>
              )}

              {/* Expandable Supporting Evidence & Sources */}
              {c.sources.length > 0 && (
                <div>
                  <button
                    type="button"
                    onClick={() => toggleEvidence(c.claim_id)}
                    className="tc-btn text-xs py-1.5 px-3"
                  >
                    {isOpen ? (
                      <>
                        <ChevronUp className="w-3.5 h-3.5" /> Hide Supporting Evidence &amp; Sources (
                        {c.sources.length})
                      </>
                    ) : (
                      <>
                        <ChevronDown className="w-3.5 h-3.5" /> View Supporting Evidence &amp; Sources (
                        {c.sources.length})
                      </>
                    )}
                  </button>

                  {isOpen && (
                    <div className="mt-4 grid grid-cols-1 md:grid-cols-2 gap-3">
                      {c.sources.map((src, sIdx) => (
                        <div
                          key={sIdx}
                          className="p-4 border border-[var(--rule)] bg-[var(--paper)] space-y-2"
                        >
                          <div className="flex flex-wrap justify-between items-start gap-2">
                            <span className="font-mono-code text-[10px] uppercase tracking-wider px-2 py-0.5 border border-[var(--rule)] bg-[var(--paper-deep)]">
                              {src.tier} · {src.reliability_score}/100
                            </span>
                            <a
                              href={src.url}
                              target="_blank"
                              rel="noopener noreferrer"
                              className="inline-flex items-center gap-1 font-mono-code text-[10px] underline hover:text-[var(--stamp)]"
                            >
                              {src.domain} <ExternalLink className="w-3 h-3" />
                            </a>
                          </div>
                          <div className="font-medium text-sm">{src.title}</div>
                          <div className="font-mono-code text-[10px] text-[var(--ink-muted)]">
                            {src.publisher} · Published: {src.published_date}
                          </div>
                          <p className="text-xs text-[var(--ink-soft)] leading-relaxed">
                            {src.snippet}
                          </p>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </article>
          );
        })}
      </div>
    </section>
  );
};
