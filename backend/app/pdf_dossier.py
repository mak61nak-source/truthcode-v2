import textwrap
from typing import Any, Dict, List


def _esc(val: str) -> str:
    safe = val.encode("latin-1", errors="replace").decode("latin-1")
    return safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_single_image_pdf(record: Dict[str, Any]) -> bytes:
    probs = record.get("probabilities", {})
    sigs = record.get("signals", {})
    lines: List[str] = [
        "TRUTHCODE V2 - SINGLE-IMAGE AI FORENSIC DOSSIER",
        "================================================================",
        f"Analysis ID:     {record.get('analysis_id', '')}",
        f"Filename:        {record.get('filename', '')}",
        f"Dimensions:      {sigs.get('width', 0)} x {sigs.get('height', 0)} ({sigs.get('img_format', '')})",
        f"SHA-256:         {sigs.get('sha256', '')}",
        f"Verdict:         {record.get('verdict', '')} ({record.get('confidence', 0)}%)",
        f"Model Mode:      {record.get('model_mode', '')}",
        f"Analyzed At:     {record.get('created_at', '')}",
        "",
        "CLASS PROBABILITIES",
        "----------------------------------------------------------------",
        f"Authentic:          {probs.get('Authentic', 0)}%",
        f"Morphed / Tampered: {probs.get('Morphed / Tampered', 0)}%",
        f"AI-Generated:       {probs.get('AI-Generated', 0)}%",
        "",
        "FORENSIC SIGNAL MEASUREMENTS",
        "----------------------------------------------------------------",
        f"ELA Mean / Max:     {sigs.get('ela_mean', 0)} / {sigs.get('ela_max', 0)}",
        f"ELA Spatial Disp.:  {sigs.get('ela_spatial_disparity', 0)}",
        f"Noise Disparity:    {sigs.get('noise_disparity', 0)}",
        f"High-Freq Ratio:    {sigs.get('high_freq_ratio', 0)}",
        f"Anomaly Regions:    {len(record.get('bounding_boxes', []))}",
        "",
        "EVIDENCE & REASONING",
        "----------------------------------------------------------------",
    ]
    for i, r in enumerate(record.get("reasoning", []), start=1):
        lines.extend(textwrap.wrap(f"{i}. {r}", width=76))

    stream_cmds = ["BT", "/F1 9 Tf", "42 790 Td", "13 TL"]
    for idx, line in enumerate(lines[:56]):
        esc = _esc(line)
        stream_cmds.append(f"({esc}) Tj" if idx == 0 else f"T* ({esc}) Tj")
    stream_cmds.append("ET")
    stream_data = "\n".join(stream_cmds).encode("latin-1")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n",
        f"4 0 obj\n<< /Length {len(stream_data)} >>\nstream\n".encode("ascii")
        + stream_data
        + b"\nendstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>\nendobj\n",
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)
    xref = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    pdf.extend(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii"))
    return bytes(pdf)
