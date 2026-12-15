import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Camera, SwitchCamera, X } from 'lucide-react';

interface Props {
  loading: boolean;
  onAutoCroppedCapture: (file: File) => void;
}

/**
 * Automatically locate the main high-detail subject / photo region inside a camera frame,
 * trimming plain outer desk/wall/bezel borders while keeping at least 42% of the frame.
 */
function autoCropSubject(canvas: HTMLCanvasElement): HTMLCanvasElement {
  const w = canvas.width;
  const h = canvas.height;
  const probeW = 160;
  const probeH = Math.max(60, Math.round((h / w) * probeW));

  const probe = document.createElement('canvas');
  probe.width = probeW;
  probe.height = probeH;
  const pCtx = probe.getContext('2d')!;
  pCtx.drawImage(canvas, 0, 0, probeW, probeH);
  const px = pCtx.getImageData(0, 0, probeW, probeH).data;

  const colEnergy = new Float32Array(probeW);
  const rowEnergy = new Float32Array(probeH);

  for (let y = 1; y < probeH - 1; y++) {
    for (let x = 1; x < probeW - 1; x++) {
      const i = (y * probeW + x) * 4;
      const ir = (y * probeW + (x + 1)) * 4;
      const id = ((y + 1) * probeW + x) * 4;
      const grad =
        Math.abs(px[i] - px[ir]) +
        Math.abs(px[i + 1] - px[ir + 1]) +
        Math.abs(px[i + 2] - px[ir + 2]) +
        Math.abs(px[i] - px[id]) +
        Math.abs(px[i + 1] - px[id + 1]) +
        Math.abs(px[i + 2] - px[id + 2]);
      colEnergy[x] += grad;
      rowEnergy[y] += grad;
    }
  }

  const findSpan = (arr: Float32Array, len: number): [number, number] => {
    const mean = arr.reduce((a, b) => a + b, 0) / Math.max(1, len);
    const thresh = mean * 0.65;
    let start = 0;
    let end = len - 1;
    while (start < len * 0.28 && arr[start] < thresh) start++;
    while (end > len * 0.72 && arr[end] < thresh) end--;
    // Add 4% margin around detected subject
    const pad = Math.round(len * 0.04);
    start = Math.max(0, start - pad);
    end = Math.min(len - 1, end + pad);
    if (end - start < len * 0.42) {
      // Fallback safe centered frame (78%)
      return [Math.round(len * 0.11), Math.round(len * 0.89)];
    }
    return [start, end];
  };

  const [cx0, cx1] = findSpan(colEnergy, probeW);
  const [cy0, cy1] = findSpan(rowEnergy, probeH);

  const sx = Math.round((cx0 / probeW) * w);
  const sy = Math.round((cy0 / probeH) * h);
  const sw = Math.max(64, Math.round(((cx1 - cx0) / probeW) * w));
  const sh = Math.max(64, Math.round(((cy1 - cy0) / probeH) * h));

  const out = document.createElement('canvas');
  out.width = sw;
  out.height = sh;
  const oCtx = out.getContext('2d')!;
  oCtx.drawImage(canvas, sx, sy, sw, sh, 0, 0, sw, sh);
  return out;
}

export const CameraCaptureCropper: React.FC<Props> = ({ loading, onAutoCroppedCapture }) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  const [cameraActive, setCameraActive] = useState(false);
  const [facingMode, setFacingMode] = useState<'environment' | 'user'>('environment');
  const [cameraError, setCameraError] = useState('');

  const stopCamera = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    setCameraActive(false);
  }, []);

  useEffect(() => {
    return () => {
      stopCamera();
    };
  }, [stopCamera]);

  const startCamera = async (mode: 'environment' | 'user' = facingMode) => {
    setCameraError('');
    stopCamera();
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: mode },
          width: { ideal: 1280 },
          height: { ideal: 960 },
        },
        audio: false,
      });
      streamRef.current = stream;
      setCameraActive(true);
      setTimeout(() => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          videoRef.current.play().catch(() => {});
        }
      }, 60);
    } catch {
      setCameraError(
        'Camera permission was denied or no camera was detected. Allow camera access in your browser settings to scan directly.'
      );
    }
  };

  const toggleFacing = () => {
    const next = facingMode === 'environment' ? 'user' : 'environment';
    setFacingMode(next);
    startCamera(next);
  };

  const captureAndAutoAnalyze = () => {
    const video = videoRef.current;
    if (!video || !video.videoWidth || !video.videoHeight) return;
    const rawCanvas = document.createElement('canvas');
    rawCanvas.width = video.videoWidth;
    rawCanvas.height = video.videoHeight;
    const ctx = rawCanvas.getContext('2d');
    if (!ctx) return;
    ctx.drawImage(video, 0, 0, rawCanvas.width, rawCanvas.height);

    const croppedCanvas = autoCropSubject(rawCanvas);
    stopCamera();

    croppedCanvas.toBlob(
      (blob) => {
        if (!blob) return;
        const file = new File([blob], `camera-autocrop-${Date.now()}.jpg`, {
          type: 'image/jpeg',
        });
        onAutoCroppedCapture(file);
      },
      'image/jpeg',
      0.95
    );
  };

  return (
    <div className="space-y-5">
      {!cameraActive && (
        <div className="border border-dashed border-[var(--rule)] bg-[var(--paper)] p-8 text-center space-y-4">
          <div className="w-14 h-14 mx-auto border border-[var(--rule)] bg-[var(--paper-sheet)] flex items-center justify-center">
            <Camera className="w-6 h-6" />
          </div>
          <div>
            <div className="font-serif-display text-3xl mb-1">
              Scan &amp; auto-crop with your camera
            </div>
            <p className="text-xs text-[var(--ink-soft)] max-w-md mx-auto">
              Point your phone or webcam at any image in front of you. When you tap Capture,
              TruthCode automatically crops the subject out of the background and checks if
              it is authentic, AI-generated, or inconclusive.
            </p>
          </div>
          <button
            type="button"
            disabled={loading}
            onClick={() => startCamera(facingMode)}
            className="tc-btn tc-btn-primary py-3 px-6"
          >
            <Camera className="w-4 h-4" />
            Open Camera Viewfinder
          </button>
        </div>
      )}

      {cameraError && (
        <div className="p-3.5 border border-[var(--stamp)] bg-[var(--stamp-soft)] font-mono-code text-xs text-[var(--stamp)]">
          {cameraError}
        </div>
      )}

      {cameraActive && (
        <div className="space-y-4">
          <div className="relative border border-[var(--rule)] bg-black overflow-hidden">
            <video
              ref={videoRef}
              playsInline
              muted
              className="w-full max-h-[420px] object-contain mx-auto block"
            />
            <div
              className="pointer-events-none absolute inset-6 border border-dashed border-[var(--paper)]/75 flex items-end justify-center pb-2"
              aria-hidden="true"
            >
              <span className="bg-black/70 text-[var(--paper)] font-mono-code text-[10px] px-2 py-0.5 uppercase tracking-wider">
                Keep subject steady &amp; well-lit — auto-crop enabled
              </span>
            </div>
          </div>

          <div className="flex flex-wrap gap-3 justify-between items-center">
            <div className="flex flex-wrap gap-2.5">
              <button
                type="button"
                disabled={loading}
                onClick={captureAndAutoAnalyze}
                className="tc-btn tc-btn-primary py-2.5 px-5"
              >
                <Camera className="w-4 h-4" />
                {loading ? 'Auto-cropping & analyzing...' : 'Capture & Auto-Check →'}
              </button>
              <button type="button" onClick={toggleFacing} className="tc-btn py-2.5 px-4">
                <SwitchCamera className="w-4 h-4" />
                Flip Camera
              </button>
            </div>
            <button type="button" onClick={stopCamera} className="tc-btn py-2.5 px-4">
              <X className="w-4 h-4" />
              Close Camera
            </button>
          </div>
        </div>
      )}
    </div>
  );
};
