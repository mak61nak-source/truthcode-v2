import { jsPDF } from 'jspdf';
import type { ForensicAnalysis } from '../api';

export function downloadForensicPdf(record: ForensicAnalysis): void {
  const doc = new jsPDF({ unit: 'pt', format: 'a4' });
  let y = 48;
  const lineHeight = 15;
  const addLine = (text: string, bold = false) => {
    doc.setFont('courier', bold ? 'bold' : 'normal');
    doc.setFontSize(9.5);
    const wrapped = doc.splitTextToSize(text, 505);
    for (const w of wrapped) {
      if (y > 780) {
        doc.addPage();
        y = 48;
      }
      doc.text(w, 44, y);
      y += lineHeight;
    }
  };

  addLine('TRUTHCODE V2 - SINGLE-IMAGE AI FORENSIC DOSSIER', true);
  addLine('================================================================');
  addLine(`Analysis ID:     ${record.analysis_id}`);
  addLine(`Filename:        ${record.filename}`);
  addLine(`Dimensions:      ${record.signals.width} x ${record.signals.height} (${record.signals.img_format})`);
  addLine(`SHA-256:         ${record.signals.sha256}`);
  addLine(`Verdict:         ${record.verdict} (${record.confidence.toFixed(1)}%)`, true);
  if (record.guidance_message) {
    addLine(`Note:            ${record.guidance_message}`);
  }
  addLine(`Engine Mode:     ${record.model_mode}`);
  addLine(`Analyzed At:     ${record.created_at}`);
  y += 10;

  addLine('CLASS PROBABILITIES', true);
  addLine('----------------------------------------------------------------');
  for (const [cls, pct] of Object.entries(record.probabilities)) {
    addLine(`${cls.padEnd(22)} ${pct.toFixed(1)}%`);
  }
  y += 10;

  addLine('FORENSIC SIGNAL MEASUREMENTS', true);
  addLine('----------------------------------------------------------------');
  addLine(`ELA Mean / Max:     ${record.signals.ela_mean} / ${record.signals.ela_max}`);
  addLine(`ELA Spatial Disp.:  ${record.signals.ela_spatial_disparity}`);
  addLine(`Noise Disparity:    ${record.signals.noise_disparity}`);
  addLine(`High-Freq Ratio:    ${record.signals.high_freq_ratio}`);
  addLine(`Anomaly Regions:    ${record.bounding_boxes.length}`);
  y += 10;

  addLine('EVIDENCE & REASONING', true);
  addLine('----------------------------------------------------------------');
  record.reasoning.forEach((r, i) => addLine(`${i + 1}. ${r}`));

  doc.save(`TruthCode-v2-${record.analysis_id}.pdf`);
}
