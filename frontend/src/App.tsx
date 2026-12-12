import React from 'react';
import { BrowserRouter, Link, Route, Routes, useLocation } from 'react-router-dom';
import { AnalyzePage } from './pages/AnalyzePage';
import { ModelPage } from './pages/ModelPage';
import { HistoryPage } from './pages/HistoryPage';

const Nav: React.FC = () => {
  const loc = useLocation();
  const links = [
    { to: '/', label: 'Analyze Image' },
    { to: '/model', label: 'AI Model & Metrics' },
    { to: '/history', label: 'Archive History' },
  ];

  return (
    <header className="sticky top-0 z-40 bg-[var(--paper)] border-b border-[var(--rule)]">
      <div className="max-w-[1320px] mx-auto px-5 md:px-8 h-16 flex items-center justify-between gap-6">
        <Link to="/" className="flex items-center gap-2.5 text-[var(--ink)] no-underline">
          <span
            className="w-7 h-7 border-[1.5px] border-[var(--ink)] flex items-center justify-center shrink-0"
            aria-hidden="true"
          >
            <span className="w-2.5 h-2.5 bg-[var(--stamp)] block" />
          </span>
          <span className="font-serif-display text-[23px] leading-none">TruthCode</span>
          <span className="font-mono-code text-[10px] uppercase tracking-wider px-1.5 py-0.5 border border-[var(--rule)] bg-[var(--paper-deep)]">
            v2 AI
          </span>
        </Link>

        <nav className="flex items-center gap-6" aria-label="Primary Navigation">
          {links.map((l) => {
            const active = l.to === '/' ? loc.pathname === '/' : loc.pathname.startsWith(l.to);
            return (
              <Link
                key={l.to}
                to={l.to}
                className={`text-[13.5px] font-medium py-1 border-b transition-colors ${
                  active
                    ? 'border-[var(--stamp)] text-[var(--ink)]'
                    : 'border-transparent text-[var(--ink-soft)] hover:text-[var(--ink)]'
                }`}
              >
                {l.label}
              </Link>
            );
          })}
        </nav>
      </div>
    </header>
  );
};

export const App: React.FC = () => {
  return (
    <BrowserRouter>
      <div className="min-h-screen flex flex-col bg-[var(--paper)] text-[var(--ink)]">
        <Nav />
        <main className="flex-1">
          <Routes>
            <Route path="/" element={<AnalyzePage />} />
            <Route path="/analysis/:analysisId" element={<AnalyzePage />} />
            <Route path="/model" element={<ModelPage />} />
            <Route path="/history" element={<HistoryPage />} />
          </Routes>
        </main>
        <footer className="border-t border-[var(--rule)] py-8 bg-[var(--paper)]">
          <div className="max-w-[1320px] mx-auto px-5 md:px-8 flex flex-wrap justify-between gap-4 font-mono-code text-[10px] tracking-[0.12em] uppercase text-[var(--ink-muted)]">
            <span>TRUTHCODE V2 · SINGLE-IMAGE AI &amp; TAMPER FORENSICS</span>
            <span>DUAL-BRANCH EFFICIENTNET-B0 + ELA + FFT + EXIF</span>
          </div>
        </footer>
      </div>
    </BrowserRouter>
  );
};

export default App;
