import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { AnalysisSummary, api } from '../api';
import { downloadForensicPdf } from '../forensics/pdfExport';
import { getLocalAnalysis } from '../forensics/storage';

export const HistoryPage: React.FC = () => {
  const [items, setItems] = useState<AnalysisSummary[]>([]);

  useEffect(() => {
    api.listAnalyses().then((r) => setItems(r.items)).catch(() => {});
  }, []);

  return (
    <div className="max-w-[1320px] mx-auto px-5 md:px-8 py-12">
      <div className="pb-8 border-b border-[var(--rule)] mb-8 flex flex-wrap justify-between items-end gap-4">
        <div>
          <h1 className="font-serif-display text-4xl md:text-5xl mb-2">Analysis Archive</h1>
          <p className="text-sm text-[var(--ink-soft)]">
            Recent single-image forensic inspections stored in your browser session.
          </p>
        </div>
        <Link to="/" className="tc-btn tc-btn-primary text-xs">
          Analyze New Image →
        </Link>
      </div>

      <div className="border border-[var(--rule)] bg-[var(--paper-sheet)] overflow-x-auto">
        {items.length === 0 ? (
          <div className="p-10 text-center text-sm text-[var(--ink-muted)]">
            No images analyzed yet. Upload an image or run a sample case on the Analyze tab.
          </div>
        ) : (
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-[var(--rule)] bg-[var(--paper-deep)] font-mono-code text-[10px] uppercase tracking-wider">
                <th className="p-3.5">Analysis ID</th>
                <th className="p-3.5">Filename</th>
                <th className="p-3.5">Verdict</th>
                <th className="p-3.5">Confidence</th>
                <th className="p-3.5">Engine Mode</th>
                <th className="p-3.5">Timestamp</th>
                <th className="p-3.5">Actions</th>
              </tr>
            </thead>
            <tbody>
              {items.map((it) => (
                <tr key={it.analysis_id} className="border-b border-[var(--rule-subtle)] last:border-b-0">
                  <td className="p-3.5 font-mono-code font-semibold">{it.analysis_id}</td>
                  <td className="p-3.5">{it.filename}</td>
                  <td className="p-3.5 font-mono-code">{it.verdict}</td>
                  <td className="p-3.5 font-mono-code">{it.confidence.toFixed(1)}%</td>
                  <td className="p-3.5 font-mono-code text-[11px] text-[var(--ink-muted)]">
                    {it.model_mode}
                  </td>
                  <td className="p-3.5 font-mono-code text-[var(--ink-muted)]">
                    {new Date(it.created_at).toLocaleString()}
                  </td>
                  <td className="p-3.5 space-x-3 whitespace-nowrap">
                    <Link to={`/analysis/${it.analysis_id}`} className="underline font-medium">
                      Inspect
                    </Link>
                    <button
                      type="button"
                      onClick={() => {
                        const rec = getLocalAnalysis(it.analysis_id);
                        if (rec) downloadForensicPdf(rec);
                      }}
                      className="underline text-[var(--stamp)] cursor-pointer"
                    >
                      PDF
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
};
