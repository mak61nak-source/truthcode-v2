import exifr from 'exifr';

export interface BoundingBox {
  x: number;
  y: number;
  width: number;
  height: number;
  ela_intensity: number;
  label: string;
}

export interface BrowserSignals {
  width: number;
  height: number;
  img_format: string;
  sha256: string;
  sharpness_score: number;
  brightness_mean: number;
  contrast_std: number;
  quality_passed: boolean;
  quality_issues: string[];
  ela_mean: number;
  ela_max: number;
  ela_spatial_disparity: number;
  noise_disparity: number;
  high_freq_ratio: number;
  color_correlation: number;
  metadata_flags: string[];
  exif_summary: Record<string, string>;
  original_image_b64: string;
  ela_image_b64: string;
  localization_image_b64: string;
  bounding_boxes: BoundingBox[];
  rgbTensor: Float32Array;
  elaTensor: Float32Array;
}

const EDITING_KEYWORDS = [
  'photoshop',
  'gimp',
  'lightroom',
  'picsart',
  'snapseed',
  'canva',
  'affinity',
  'pixelmator',
];

const AI_KEYWORDS = [
  'stable diffusion',
  'midjourney',
  'dall-e',
  'dalle',
  'comfyui',
  'automatic1111',
  'novelai',
  'firefly',
  'imagen',
  'flux',
  'parameters',
];

async function sha256Hex(buf: ArrayBuffer): Promise<string> {
  const hash = await crypto.subtle.digest('SHA-256', buf);
  return Array.from(new Uint8Array(hash))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
}

function loadImageFromBlob(blob: Blob): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(blob);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve(img);
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error('Could not decode image file.'));
    };
    img.src = url;
  });
}

function loadImageFromDataUrl(dataUrl: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Could not decode recompressed JPEG.'));
    img.src = dataUrl;
  });
}

function parsePngTextChunks(bytes: Uint8Array): Record<string, string> {
  const out: Record<string, string> = {};
  // PNG signature: 89 50 4E 47 0D 0A 1A 0A
  if (bytes.length < 16 || bytes[0] !== 0x89 || bytes[1] !== 0x50) return out;
  let offset = 8;
  const dec = new TextDecoder('latin1');
  while (offset + 12 <= bytes.length) {
    const len =
      (bytes[offset] << 24) |
      (bytes[offset + 1] << 16) |
      (bytes[offset + 2] << 8) |
      bytes[offset + 3];
    const type = dec.decode(bytes.subarray(offset + 4, offset + 8));
    if (len < 0 || offset + 12 + len > bytes.length) break;
    if (type === 'tEXt') {
      const chunk = bytes.subarray(offset + 8, offset + 8 + len);
      const nul = chunk.indexOf(0);
      if (nul > 0) {
        const k = dec.decode(chunk.subarray(0, nul));
        const v = dec.decode(chunk.subarray(nul + 1));
        out[k] = v.slice(0, 180);
      }
    }
    offset += 12 + len;
    if (type === 'IEND') break;
  }
  return out;
}

async function extractMetadata(blob: Blob, bytes: Uint8Array): Promise<{
  exif_summary: Record<string, string>;
  metadata_flags: string[];
}> {
  const summary: Record<string, string> = {};
  const flags: string[] = [];

  const pngChunks = parsePngTextChunks(bytes);
  for (const [k, v] of Object.entries(pngChunks)) {
    summary[k] = v;
    const low = `${k} ${v}`.toLowerCase();
    if (AI_KEYWORDS.some((t) => low.includes(t))) {
      flags.push(`Generative AI metadata chunk detected (${k})`);
    }
    if (EDITING_KEYWORDS.some((t) => low.includes(t))) {
      flags.push(`Image editor tag detected (${k}: ${v.slice(0, 60)})`);
    }
  }

  try {
    const exif = await exifr.parse(blob, ['Make', 'Model', 'Software', 'DateTimeOriginal', 'Artist']);
    if (exif && typeof exif === 'object') {
      for (const key of ['Make', 'Model', 'Software', 'DateTimeOriginal', 'Artist']) {
        const val = exif[key];
        if (val !== undefined && val !== null) {
          const sval = String(val).trim().slice(0, 120);
          summary[key] = sval;
          if (key === 'Software') {
            const low = sval.toLowerCase();
            if (EDITING_KEYWORDS.some((t) => low.includes(t))) {
              flags.push(`Editing software signature in EXIF: ${sval}`);
            }
            if (AI_KEYWORDS.some((t) => low.includes(t))) {
              flags.push(`AI tool signature in EXIF: ${sval}`);
            }
          }
        }
      }
    }
  } catch {
    // ignore missing EXIF
  }

  if (!summary.Make && !summary.Model) {
    flags.push('No camera Make/Model EXIF tags (stripped or non-camera origin)');
  }

  return { exif_summary: summary, metadata_flags: flags };
}

function buildOnnxTensors(
  rgbImg: HTMLImageElement,
  elaCanvas: HTMLCanvasElement
): { rgbTensor: Float32Array; elaTensor: Float32Array } {
  const size = 224;
  const cRgb = document.createElement('canvas');
  cRgb.width = size;
  cRgb.height = size;
  const ctxRgb = cRgb.getContext('2d')!;
  ctxRgb.drawImage(rgbImg, 0, 0, size, size);
  const rgbPx = ctxRgb.getImageData(0, 0, size, size).data;

  const cEla = document.createElement('canvas');
  cEla.width = size;
  cEla.height = size;
  const ctxEla = cEla.getContext('2d')!;
  ctxEla.drawImage(elaCanvas, 0, 0, size, size);
  const elaPx = ctxEla.getImageData(0, 0, size, size).data;

  const plane = size * size;
  const rgbTensor = new Float32Array(3 * plane);
  const elaTensor = new Float32Array(3 * plane);

  const mean = [0.485, 0.456, 0.406];
  const std = [0.229, 0.224, 0.225];

  for (let i = 0; i < plane; i++) {
    const p = i * 4;
    rgbTensor[i] = (rgbPx[p] / 255 - mean[0]) / std[0];
    rgbTensor[plane + i] = (rgbPx[p + 1] / 255 - mean[1]) / std[1];
    rgbTensor[2 * plane + i] = (rgbPx[p + 2] / 255 - mean[2]) / std[2];

    elaTensor[i] = (elaPx[p] / 255 - 0.5) / 0.5;
    elaTensor[plane + i] = (elaPx[p + 1] / 255 - 0.5) / 0.5;
    elaTensor[2 * plane + i] = (elaPx[p + 2] / 255 - 0.5) / 0.5;
  }

  return { rgbTensor, elaTensor };
}

export async function extractBrowserSignals(blob: Blob, filename: string): Promise<BrowserSignals> {
  const buf = await blob.arrayBuffer();
  const bytes = new Uint8Array(buf);
  const sha256 = await sha256Hex(buf);
  const { exif_summary, metadata_flags } = await extractMetadata(blob, bytes);

  const img = await loadImageFromBlob(blob);
  const w = img.naturalWidth || img.width;
  const h = img.naturalHeight || img.height;

  // Original canvas
  const origCanvas = document.createElement('canvas');
  origCanvas.width = w;
  origCanvas.height = h;
  const origCtx = origCanvas.getContext('2d')!;
  origCtx.drawImage(img, 0, 0, w, h);
  const original_image_b64 = origCanvas.toDataURL('image/png');
  const origData = origCtx.getImageData(0, 0, w, h).data;

  // JPEG Q90 recompression for ELA
  const jpegUrl = origCanvas.toDataURL('image/jpeg', 0.9);
  const recompImg = await loadImageFromDataUrl(jpegUrl);
  const recompCanvas = document.createElement('canvas');
  recompCanvas.width = w;
  recompCanvas.height = h;
  const recompCtx = recompCanvas.getContext('2d')!;
  recompCtx.drawImage(recompImg, 0, 0, w, h);
  const recompData = recompCtx.getImageData(0, 0, w, h).data;

  // Pixel-wise ELA residual
  const totalPx = w * h;
  const grayDiff = new Float32Array(totalPx);
  let sumDiff = 0;
  let maxChDiff = 1;
  let elaMax = 0;

  for (let i = 0; i < totalPx; i++) {
    const p = i * 4;
    const dr = Math.abs(origData[p] - recompData[p]);
    const dg = Math.abs(origData[p + 1] - recompData[p + 1]);
    const db = Math.abs(origData[p + 2] - recompData[p + 2]);
    if (dr > maxChDiff) maxChDiff = dr;
    if (dg > maxChDiff) maxChDiff = dg;
    if (db > maxChDiff) maxChDiff = db;
    const lum = 0.299 * dr + 0.587 * dg + 0.114 * db;
    grayDiff[i] = lum;
    sumDiff += lum;
    if (lum > elaMax) elaMax = lum;
  }

  const elaMean = sumDiff / Math.max(1, totalPx);
  const scale = Math.min(255 / maxChDiff, 15.0);

  const elaCanvas = document.createElement('canvas');
  elaCanvas.width = w;
  elaCanvas.height = h;
  const elaCtx = elaCanvas.getContext('2d')!;
  const elaImgData = elaCtx.createImageData(w, h);
  for (let i = 0; i < totalPx; i++) {
    const p = i * 4;
    elaImgData.data[p] = Math.min(255, Math.round(Math.abs(origData[p] - recompData[p]) * scale));
    elaImgData.data[p + 1] = Math.min(255, Math.round(Math.abs(origData[p + 1] - recompData[p + 1]) * scale));
    elaImgData.data[p + 2] = Math.min(255, Math.round(Math.abs(origData[p + 2] - recompData[p + 2]) * scale));
    elaImgData.data[p + 3] = 255;
  }
  elaCtx.putImageData(elaImgData, 0, 0);
  const ela_image_b64 = elaCanvas.toDataURL('image/png');

  // 10x10 spatial grid scan for ELA & gradient disparity
  const grid = 10;
  const cw = Math.max(1, Math.floor(w / grid));
  const ch = Math.max(1, Math.floor(h / grid));
  const cellMeans: number[] = [];
  const noiseMeans: number[] = [];
  const cellCoords: Array<[number, number, number, number, number]> = [];

  for (let gy = 0; gy < grid; gy++) {
    for (let gx = 0; gx < grid; gx++) {
      const x0 = gx * cw;
      const y0 = gy * ch;
      const x1 = Math.min(w, x0 + cw);
      const y1 = Math.min(h, y0 + ch);
      let cSum = 0;
      let nSum = 0;
      let count = 0;
      for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) {
          const idx = y * w + x;
          cSum += grayDiff[idx];
          if (x + 1 < w && y + 1 < h) {
            const p = idx * 4;
            const pr = (idx + 1) * 4;
            const pd = (idx + w) * 4;
            nSum +=
              Math.abs(origData[p] - origData[pr]) +
              Math.abs(origData[p] - origData[pd]);
          }
          count++;
        }
      }
      const cm = cSum / Math.max(1, count);
      cellMeans.push(cm);
      noiseMeans.push(nSum / Math.max(1, count));
      cellCoords.push([x0, y0, x1, y1, cm]);
    }
  }

  const avgCell = cellMeans.reduce((a, b) => a + b, 0) / cellMeans.length;
  const stdCell = Math.sqrt(
    cellMeans.reduce((a, b) => a + (b - avgCell) ** 2, 0) / cellMeans.length
  );
  const ela_spatial_disparity = Number((stdCell / Math.max(1.0, avgCell)).toFixed(4));

  const avgNoise = noiseMeans.reduce((a, b) => a + b, 0) / noiseMeans.length;
  const stdNoise = Math.sqrt(
    noiseMeans.reduce((a, b) => a + (b - avgNoise) ** 2, 0) / noiseMeans.length
  );
  const noise_disparity = Number((stdNoise / Math.max(1.0, avgNoise)).toFixed(4));

  // Localization overlay
  const locCanvas = document.createElement('canvas');
  locCanvas.width = w;
  locCanvas.height = h;
  const locCtx = locCanvas.getContext('2d')!;
  locCtx.drawImage(origCanvas, 0, 0);
  const elaThresh = Math.max(avgCell + 1.25 * stdCell, avgCell * 1.45 + 0.35);
  const bounding_boxes: BoundingBox[] = [];
  if (ela_spatial_disparity >= 0.55) {
    locCtx.strokeStyle = '#C8102E';
    locCtx.lineWidth = Math.max(2, Math.round(Math.min(w, h) / 140));
    for (const [x0, y0, x1, y1, cm] of cellCoords) {
      if (cm >= elaThresh && bounding_boxes.length < 16) {
        bounding_boxes.push({
          x: x0,
          y: y0,
          width: x1 - x0,
          height: y1 - y0,
          ela_intensity: Number(cm.toFixed(2)),
          label: 'COMPRESSION / SPLICE ANOMALY',
        });
        locCtx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      }
    }
  }
  const localization_image_b64 = locCanvas.toDataURL('image/png');

  // High-frequency ratio, RGB correlation & image quality diagnostics (blur/exposure/resolution)
  const high_freq_ratio = Number(Math.min(1, avgNoise / 64).toFixed(4));
  let sumR = 0;
  let sumG = 0;
  let sumLum = 0;
  let lapSum = 0;
  let lapCount = 0;
  const step = Math.max(1, Math.floor(totalPx / 8192));
  let sampleN = 0;
  for (let i = 0; i < totalPx; i += step) {
    const r = origData[i * 4];
    const g = origData[i * 4 + 1];
    const b = origData[i * 4 + 2];
    sumR += r;
    sumG += g;
    sumLum += 0.299 * r + 0.587 * g + 0.114 * b;
    sampleN++;
  }
  const mR = sumR / sampleN;
  const mG = sumG / sampleN;
  const brightness_mean = Number((sumLum / sampleN).toFixed(1));
  let num = 0;
  let dR = 0;
  let dG = 0;
  let lumVar = 0;
  for (let i = 0; i < totalPx; i += step) {
    const r = origData[i * 4];
    const g = origData[i * 4 + 1];
    const b = origData[i * 4 + 2];
    const ar = r - mR;
    const ag = g - mG;
    num += ar * ag;
    dR += ar * ar;
    dG += ag * ag;
    const lum = 0.299 * r + 0.587 * g + 0.114 * b;
    lumVar += (lum - brightness_mean) ** 2;
  }
  const color_correlation = Number(Math.abs(num / (Math.sqrt(dR * dG) || 1)).toFixed(4));
  const contrast_std = Number(Math.sqrt(lumVar / Math.max(1, sampleN)).toFixed(1));

  // Laplacian sharpness estimate on downsampled 224x224 luminance
  const qCanvas = document.createElement('canvas');
  qCanvas.width = 224;
  qCanvas.height = 224;
  const qCtx = qCanvas.getContext('2d')!;
  qCtx.drawImage(origCanvas, 0, 0, 224, 224);
  const qPx = qCtx.getImageData(0, 0, 224, 224).data;
  for (let y = 1; y < 223; y += 2) {
    for (let x = 1; x < 223; x += 2) {
      const idx = (y * 224 + x) * 4;
      const c = qPx[idx];
      const lap =
        Math.abs(
          4 * c -
            qPx[idx - 4] -
            qPx[idx + 4] -
            qPx[idx - 224 * 4] -
            qPx[idx + 224 * 4]
        );
      lapSum += lap;
      lapCount++;
    }
  }
  const sharpness_score = Number((lapSum / Math.max(1, lapCount)).toFixed(2));

  const quality_issues: string[] = [];
  if (Math.min(w, h) < 160) {
    quality_issues.push(`Low resolution (${w}×${h}px — minimum 160px on each side recommended).`);
  }
  if (sharpness_score < 6.0) {
    quality_issues.push(`Image appears blurry or out of focus (sharpness ${sharpness_score}).`);
  }
  if (brightness_mean < 28 || brightness_mean > 235) {
    quality_issues.push(`Extreme lighting/glare detected (brightness ${brightness_mean}/255).`);
  }
  if (contrast_std < 14.0) {
    quality_issues.push(`Very low contrast or washed-out frame (contrast ${contrast_std}).`);
  }
  const quality_passed = quality_issues.length === 0;

  const { rgbTensor, elaTensor } = buildOnnxTensors(img, elaCanvas);

  const ext = filename.split('.').pop()?.toUpperCase() || 'IMAGE';
  return {
    width: w,
    height: h,
    img_format: ext === 'JPG' ? 'JPEG' : ext,
    sha256,
    sharpness_score,
    brightness_mean,
    contrast_std,
    quality_passed,
    quality_issues,
    ela_mean: Number(elaMean.toFixed(3)),
    ela_max: Number(elaMax.toFixed(2)),
    ela_spatial_disparity,
    noise_disparity,
    high_freq_ratio,
    color_correlation,
    metadata_flags,
    exif_summary,
    original_image_b64,
    ela_image_b64,
    localization_image_b64,
    bounding_boxes,
    rgbTensor,
    elaTensor,
  };
}
