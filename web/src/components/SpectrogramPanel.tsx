import { useEffect, useRef } from "react";

import type { AcousticModemEngine } from "../lib/audioModem";
import type { DemodReport } from "../types/whiteout";

interface SpectrogramPanelProps {
  modem: AcousticModemEngine;
  lastReport: DemodReport | null;
}

const MIN_HZ = 200;
const MAX_HZ = 3200;

export function SpectrogramPanel({ modem, lastReport }: SpectrogramPanelProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.fillStyle = "#0f172a";
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    let rafId = 0;
    let freqData = new Uint8Array(1024);

    const draw = () => {
      rafId = requestAnimationFrame(draw);
      const w = canvas.width;
      const h = canvas.height;
      const analyser = modem.getAnalyser();

      ctx.drawImage(canvas, 2, 0, w - 2, h, 0, 0, w - 2, h);
      ctx.fillStyle = "#0f172a";
      ctx.fillRect(w - 2, 0, 2, h);

      if (analyser) {
        if (freqData.length !== analyser.frequencyBinCount) {
          freqData = new Uint8Array(analyser.frequencyBinCount);
        }
        analyser.getByteFrequencyData(freqData);
        const nyquist = modem.getSampleRate() / 2;

        for (let y = 0; y < h; y++) {
          const normY = 1 - y / h;
          const hz = MIN_HZ + normY * (MAX_HZ - MIN_HZ);
          const bin = Math.min(
            freqData.length - 1,
            Math.max(0, Math.round((hz / nyquist) * freqData.length)),
          );
          const val = freqData[bin] / 255;
          if (val > 0.05) {
            const r = val > 0.65 ? 255 : Math.round(val * 115);
            const g =
              val > 0.35 ? Math.round(Math.min(1, val * 1.25) * 230) : Math.round(val * 135);
            const b = val > 0.78 ? 225 : Math.round(Math.min(1, 0.35 + val) * 255);
            ctx.fillStyle = `rgb(${r},${g},${b})`;
            ctx.fillRect(w - 2, y, 2, 1);
          }
        }
      }

      const yForHz = (hz: number) => Math.round(h * (1 - (hz - MIN_HZ) / (MAX_HZ - MIN_HZ)));
      ctx.fillStyle = "rgba(56, 189, 248, 0.32)";
      ctx.fillRect(w - 2, yForHz(2250), 2, 1);
      ctx.fillRect(w - 2, yForHz(750), 2, 1);
      ctx.fillStyle = "rgba(251, 113, 133, 0.4)";
      ctx.fillRect(w - 2, yForHz(3000), 2, 1);
    };

    draw();
    return () => cancelAnimationFrame(rafId);
  }, [modem]);

  const errorSet = new Set(lastReport?.error_positions ?? []);

  return (
    <div className="space-y-2.5">
      <div className="flex items-center justify-between text-[11px]">
        <span className="text-slate-800 font-semibold">Audio Waterfall (750–2,250 Hz)</span>
        {lastReport ? (
          <span className="font-mono text-[10px] font-semibold text-emerald-700">
            Healed {lastReport.errors_corrected}/6 B · {lastReport.estimated_snr_db.toFixed(1)} dB
          </span>
        ) : (
          <span className="font-mono text-[10px] text-slate-400">Idle</span>
        )}
      </div>

      <div className="relative h-[74px] w-full overflow-hidden rounded-xl border border-slate-900/15 bg-[#0f172a]">
        <canvas ref={canvasRef} width={320} height={74} className="w-full h-full block" />
        <div className="pointer-events-none absolute inset-y-0 left-1.5 flex flex-col justify-between py-1 text-[9px] font-mono">
          <span className="text-rose-300">3.0k FM</span>
          <span className="text-sky-300">2.25k</span>
          <span className="text-sky-300">0.75k</span>
        </div>
      </div>

      <div>
        <div className="flex items-center justify-between text-[10px] text-slate-500 mb-1.5">
          <span>24-Byte Reed-Solomon Frame (12B Data + 12B Parity)</span>
          {lastReport && (
            <span className="font-mono font-semibold text-sky-700">
              Lock {(lastReport.preamble_confidence * 100).toFixed(0)}%
            </span>
          )}
        </div>
        <div className="grid grid-cols-12 gap-1 font-mono text-[9px]">
          {Array.from({ length: 24 }).map((_, i) => {
            const isParity = i >= 12;
            const healed = errorSet.has(i);
            const byteVal = lastReport?.corrected_bytes[i];
            const rawVal = lastReport?.raw_rx_bytes[i];
            const hex =
              byteVal !== undefined ? byteVal.toString(16).toUpperCase().padStart(2, "0") : "--";
            const rawHex =
              rawVal !== undefined ? rawVal.toString(16).toUpperCase().padStart(2, "0") : "--";

            return (
              <div
                key={i}
                title={
                  healed
                    ? `Byte ${i}: Corrupted 0x${rawHex} -> Healed 0x${hex}`
                    : `Byte ${i} (${isParity ? "Parity" : "Data"}): 0x${hex}`
                }
                className={`h-5 rounded flex items-center justify-center border ${
                  healed
                    ? "bg-emerald-600 border-emerald-700 text-white font-bold"
                    : byteVal !== undefined
                      ? isParity
                        ? "bg-indigo-50 border-indigo-200 text-indigo-700"
                        : "bg-sky-50 border-sky-200 text-sky-800"
                      : "bg-slate-100 border-slate-200 text-slate-400"
                }`}
              >
                {hex}
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
