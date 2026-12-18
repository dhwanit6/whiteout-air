import { useEffect, useMemo, useRef, useState } from "react";

import type { RawAudioStatus } from "../lib/audioModem";
import type {
  DownlinkGmmPacket,
  LoadedDem,
  OperationalBox,
  SafePath,
  UplinkPacket,
} from "../types/whiteout";
import { FieldPovViewport } from "./FieldPovViewport";

interface FieldConsoleProps {
  bbox: OperationalBox;
  dem: LoadedDem | null;
  teamPos: { lat: number; lon: number };
  onUpdateTeamPos: (pos: { lat: number; lon: number }) => void;
  safePath: SafePath | null;
  downlinkGmm: DownlinkGmmPacket | null;
  onFieldReport: (pkt: UplinkPacket, directRadioLoopback: boolean) => Promise<void>;
  micStatus: RawAudioStatus | null;
  onToggleMicRx: () => void;
  lastStatusNote: string;
}

const VIS_PRESETS = [
  { label: "Whiteout", vis: 25, pod: 0.35 },
  { label: "Snowfall", vis: 80, pod: 0.65 },
  { label: "Clear", vis: 250, pod: 0.85 },
];

function bearingDegBetween(lat1: number, lon1: number, lat2: number, lon2: number): number {
  const dy = (lat2 - lat1) * 111_320;
  const dx = (lon2 - lon1) * 111_320 * Math.cos((lat1 * Math.PI) / 180);
  return ((Math.atan2(dx, dy) * 180) / Math.PI + 360) % 360;
}

function cardinalDir(deg: number): string {
  const dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
  return dirs[Math.round((((deg % 360) + 360) % 360) / 45) % 8];
}

function sampleDemBilinear(dem: LoadedDem, u: number, v: number): number {
  const gx = Math.max(0, Math.min(dem.width - 1, u * (dem.width - 1)));
  const gy = Math.max(0, Math.min(dem.height - 1, v * (dem.height - 1)));
  const x0 = Math.floor(gx);
  const y0 = Math.floor(gy);
  const x1 = Math.min(dem.width - 1, x0 + 1);
  const y1 = Math.min(dem.height - 1, y0 + 1);
  const tx = gx - x0;
  const ty = gy - y0;
  const z00 = dem.elevations[y0 * dem.width + x0];
  const z10 = dem.elevations[y0 * dem.width + x1];
  const z01 = dem.elevations[y1 * dem.width + x0];
  const z11 = dem.elevations[y1 * dem.width + x1];
  const top = z00 + (z10 - z00) * tx;
  const bot = z01 + (z11 - z01) * tx;
  return top + (bot - top) * ty;
}

/** Render crisp Daylight Swiss hillshaded circular topo radar base */
function renderSwissRadarBase(dem: LoadedDem, size: number): HTMLCanvasElement {
  const off = document.createElement("canvas");
  off.width = size;
  off.height = size;
  const ctx = off.getContext("2d");
  if (!ctx) return off;

  const elevBuf = new Float32Array(size * size);
  for (let py = 0; py < size; py++) {
    const v = py / (size - 1);
    for (let px = 0; px < size; px++) {
      elevBuf[py * size + px] = sampleDemBilinear(dem, px / (size - 1), v);
    }
  }

  const img = ctx.createImageData(size, size);
  const span = Math.max(dem.maxElev - dem.minElev, 1);

  for (let py = 0; py < size; py++) {
    const yUp = Math.max(0, py - 1);
    const yDn = Math.min(size - 1, py + 1);
    for (let px = 0; px < size; px++) {
      const xLt = Math.max(0, px - 1);
      const xRt = Math.min(size - 1, px + 1);

      const z = elevBuf[py * size + px];
      const dzdx = (elevBuf[py * size + xRt] - elevBuf[py * size + xLt]) * 0.5;
      const dzdy = (elevBuf[yDn * size + px] - elevBuf[yUp * size + px]) * 0.5;

      const nx = -dzdx * 0.14;
      const ny = -dzdy * 0.14;
      const nz = 1.0;
      const invLen = 1 / Math.hypot(nx, ny, nz);
      const shade = Math.max(0, (nx * -0.58 + ny * -0.58 + nz * 0.57) * invLen);
      const norm = (z - dem.minElev) / span;

      let r = 198 + norm * 32 + shade * 24;
      let g = 210 + norm * 28 + shade * 20;
      let b = 224 + norm * 22 + shade * 14;

      const gradPx = Math.max(Math.hypot(dzdx, dzdy), 0.35);
      const distMaj = Math.abs((((z + 100) % 200) + 200) % 200 - 100) / gradPx;
      if (distMaj < 0.9) {
        const a = (1 - distMaj / 0.9) * 0.38;
        r = r * (1 - a) + 72 * a;
        g = g * (1 - a) + 98 * a;
        b = b * (1 - a) + 128 * a;
      }

      const idx = (py * size + px) * 4;
      img.data[idx] = Math.min(255, Math.round(r));
      img.data[idx + 1] = Math.min(255, Math.round(g));
      img.data[idx + 2] = Math.min(255, Math.round(b));
      img.data[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return off;
}

export function FieldConsole({
  bbox,
  dem,
  teamPos,
  onUpdateTeamPos,
  safePath,
  downlinkGmm,
  onFieldReport,
  micStatus,
  onToggleMicRx,
  lastStatusNote,
}: FieldConsoleProps) {
  const [visIdx, setVisIdx] = useState(0);
  const [seqNum, setSeqNum] = useState(1);
  const [transmitting, setTransmitting] = useState(false);
  const [autoWalk, setAutoWalk] = useState(false);
  const [liveSensorsOn, setLiveSensorsOn] = useState(false);
  const [radioOnlyMode, setRadioOnlyMode] = useState(false);
  const [cameraHeightMode, setCameraHeightMode] = useState<"EYE" | "CHASE">("EYE");
  const [headingDeg, setHeadingDeg] = useState(320);
  const [pitchDeg, setPitchDeg] = useState(-4);

  const minimapRef = useRef<HTMLCanvasElement | null>(null);
  const walkPathRef = useRef<SafePath | null>(safePath);
  const walkIndexRef = useRef(0);
  const lastPathEndKeyRef = useRef<string>("");

  const radarBase = useMemo(() => (dem ? renderSwissRadarBase(dem, 132) : null), [dem]);

  // Point visor cleanly down the blue trail only when a new destination/peak route starts
  useEffect(() => {
    walkPathRef.current = safePath;
    if (!safePath || safePath.waypoints.length < 2 || liveSensorsOn) return;
    const end = safePath.waypoints[safePath.waypoints.length - 1];
    const endKey = `${end.lat.toFixed(4)}_${end.lon.toFixed(4)}`;
    if (endKey !== lastPathEndKeyRef.current) {
      lastPathEndKeyRef.current = endKey;
      walkIndexRef.current = 0;
      const lookIdx = Math.min(3, safePath.waypoints.length - 1);
      const b = bearingDegBetween(
        safePath.waypoints[0].lat,
        safePath.waypoints[0].lon,
        safePath.waypoints[lookIdx].lat,
        safePath.waypoints[lookIdx].lon,
      );
      let cancelled = false;
      queueMicrotask(() => {
        if (!cancelled) setHeadingDeg(b);
      });
      return () => {
        cancelled = true;
      };
    }
    return undefined;
  }, [safePath, liveSensorsOn]);

  // Smooth human-paced walk along the glowing blue path (lets you freely look up at peaks while walking)
  useEffect(() => {
    if (!autoWalk) return;
    const timer = window.setInterval(() => {
      const path = walkPathRef.current;
      if (!path || path.waypoints.length < 2) return;
      const nextIdx = Math.min(walkIndexRef.current + 1, path.waypoints.length - 1);
      walkIndexRef.current = nextIdx;
      const wp = path.waypoints[nextIdx];
      onUpdateTeamPos({ lat: wp.lat, lon: wp.lon });
      const ahead = path.waypoints[Math.min(nextIdx + 2, path.waypoints.length - 1)];
      if (ahead && nextIdx < path.waypoints.length - 1) {
        setHeadingDeg(bearingDegBetween(wp.lat, wp.lon, ahead.lat, ahead.lon));
      } else {
        setAutoWalk(false);
      }
    }, 360);
    return () => window.clearInterval(timer);
  }, [autoWalk, onUpdateTeamPos]);

  // Real Offline Phone GPS + Magnetometer Compass Pairing
  useEffect(() => {
    if (!liveSensorsOn) return;

    let watchId: number | null = null;
    if ("geolocation" in navigator) {
      watchId = navigator.geolocation.watchPosition(
        (pos) => {
          const { latitude, longitude } = pos.coords;
          const inBox =
            Math.abs(latitude - bbox.center_lat) <= bbox.half_span_lat &&
            Math.abs(longitude - bbox.center_lon) <= bbox.half_span_lon;
          if (inBox) {
            onUpdateTeamPos({ lat: latitude, lon: longitude });
          }
        },
        () => {
          // Keep alpine demo GPS if user is outside the selected mountain box
        },
        { enableHighAccuracy: true, maximumAge: 2000 },
      );
    }

    const onOrientation = (ev: DeviceOrientationEvent) => {
      const webkitHeading = (ev as DeviceOrientationEvent & { webkitCompassHeading?: number })
        .webkitCompassHeading;
      if (typeof webkitHeading === "number" && Number.isFinite(webkitHeading)) {
        setHeadingDeg(webkitHeading);
      } else if (typeof ev.alpha === "number" && Number.isFinite(ev.alpha)) {
        setHeadingDeg((360 - ev.alpha) % 360);
      }
    };
    window.addEventListener("deviceorientation", onOrientation);

    return () => {
      if (watchId !== null) navigator.geolocation.clearWatch(watchId);
      window.removeEventListener("deviceorientation", onOrientation);
    };
  }, [liveSensorsOn, bbox, onUpdateTeamPos]);

  const currentStats = useMemo(() => {
    if (!dem) return { elevM: 0, slopeDeg: 0 };
    const u = Math.max(
      0,
      Math.min(
        1,
        (teamPos.lon - (bbox.center_lon - bbox.half_span_lon)) / (2 * bbox.half_span_lon),
      ),
    );
    const v = Math.max(
      0,
      Math.min(
        1,
        (bbox.center_lat + bbox.half_span_lat - teamPos.lat) / (2 * bbox.half_span_lat),
      ),
    );
    const elevM = sampleDemBilinear(dem, u, v);
    const slopeDeg = safePath?.waypoints[0]?.slope_deg ?? 12;
    return { elevM, slopeDeg };
  }, [dem, bbox, teamPos, safePath]);

  const targetBearing = useMemo(() => {
    if (!downlinkGmm) return headingDeg;
    return bearingDegBetween(teamPos.lat, teamPos.lon, downlinkGmm.c1_lat, downlinkGmm.c1_lon);
  }, [downlinkGmm, teamPos, headingDeg]);

  // Paint Daylight Swiss Topo Radar Minimap
  useEffect(() => {
    const canvas = minimapRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const s = canvas.width;
    ctx.clearRect(0, 0, s, s);
    if (radarBase) {
      ctx.drawImage(radarBase, 0, 0, s, s);
    } else {
      ctx.fillStyle = "#dce6f0";
      ctx.fillRect(0, 0, s, s);
    }

    const toPx = (lat: number, lon: number) => {
      const u = (lon - (bbox.center_lon - bbox.half_span_lon)) / (2 * bbox.half_span_lon);
      const v = (bbox.center_lat + bbox.half_span_lat - lat) / (2 * bbox.half_span_lat);
      return { x: u * s, y: v * s };
    };

    if (safePath && safePath.waypoints.length >= 2) {
      ctx.strokeStyle = "#0284c7";
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      safePath.waypoints.forEach((wp, i) => {
        const pt = toPx(wp.lat, wp.lon);
        if (i === 0) ctx.moveTo(pt.x, pt.y);
        else ctx.lineTo(pt.x, pt.y);
      });
      ctx.stroke();
    }

    if (downlinkGmm) {
      const tgt = toPx(downlinkGmm.c1_lat, downlinkGmm.c1_lon);
      ctx.fillStyle = "rgba(5, 150, 105, 0.25)";
      ctx.beginPath();
      ctx.arc(tgt.x, tgt.y, 12, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#059669";
      ctx.beginPath();
      ctx.arc(tgt.x, tgt.y, 3.8, 0, Math.PI * 2);
      ctx.fill();
    }

    const me = toPx(teamPos.lat, teamPos.lon);
    const rad = ((headingDeg - 90) * Math.PI) / 180;
    ctx.fillStyle = "rgba(2, 132, 199, 0.28)";
    ctx.beginPath();
    ctx.moveTo(me.x, me.y);
    ctx.arc(me.x, me.y, 22, rad - 0.42, rad + 0.42);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = "#0f172a";
    ctx.beginPath();
    ctx.arc(me.x, me.y, 4, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }, [radarBase, bbox, teamPos, headingDeg, safePath, downlinkGmm]);

  const handleChirpReport = async (pktType: UplinkPacket["pkt_type"]) => {
    if (transmitting) return;
    setTransmitting(true);
    setAutoWalk(false);
    const vis = VIS_PRESETS[visIdx];
    const pkt: UplinkPacket = {
      pkt_type: pktType,
      team_id: 1,
      seq_num: seqNum,
      lat: teamPos.lat,
      lon: teamPos.lon,
      radius_m: 550,
      pod: vis.pod,
      visibility_m: vis.vis,
      temp_c: -14,
      mission_min: 140,
      flags: 0,
    };
    try {
      await onFieldReport(pkt, !radioOnlyMode);
      setSeqNum((s) => (s + 1) % 256);
    } finally {
      setTransmitting(false);
    }
  };

  const relBearing = ((targetBearing - headingDeg + 540) % 360) - 180;

  return (
    <div className="relative w-full h-full overflow-hidden bg-[#dfe9f5]">
      {/* FULL-BLEED 1:1m HUMAN-SCALE FIRST-PERSON SYNTHETIC VISION */}
      <FieldPovViewport
        dem={dem}
        bbox={bbox}
        teamPos={teamPos}
        headingDeg={headingDeg}
        pitchDeg={pitchDeg}
        cameraHeightMode={cameraHeightMode}
        safePath={safePath}
        targetPos={
          downlinkGmm
            ? {
                lat: downlinkGmm.c1_lat,
                lon: downlinkGmm.c1_lon,
                sigmaM: downlinkGmm.c1_sigma_m,
              }
            : null
        }
        onLookDelta={(dyaw, dpitch) => {
          setHeadingDeg((h) => (h + dyaw + 360) % 360);
          setPitchDeg((p) => Math.max(-32, Math.min(58, p + dpitch)));
        }}
      />

      {/* TOP-CENTER FROSTED SWISS COMPASS & GUIDANCE HUD */}
      <div className="pointer-events-none absolute top-[68px] left-1/2 -translate-x-1/2 z-10 flex items-center gap-2">
        <div className="rounded-2xl border border-slate-900/10 bg-white/82 backdrop-blur-2xl px-5 py-2 shadow-[0_12px_36px_rgba(15,23,42,0.12)] flex items-center gap-5">
          <div className="text-center">
            <div className="text-[9px] uppercase tracking-wider text-slate-500 font-medium">
              Heading
            </div>
            <div className="font-mono text-sm font-bold text-slate-900">
              {Math.round(((headingDeg % 360) + 360) % 360)}° {cardinalDir(headingDeg)}
            </div>
          </div>

          <div className="h-6 w-px bg-slate-900/12" />

          <div className="text-center">
            <div className="text-[9px] uppercase tracking-wider text-sky-700 font-semibold">
              Blue Trail Guidance
            </div>
            <div className="font-mono text-sm font-bold text-sky-700">
              {safePath ? `${(safePath.total_dist_m / 1000).toFixed(2)} km` : "--"}{" "}
              <span className="text-[11px] text-slate-600 font-normal">
                {Math.abs(relBearing) < 12
                  ? "STRAIGHT"
                  : relBearing > 0
                    ? `RIGHT ${Math.round(relBearing)}°`
                    : `LEFT ${Math.round(-relBearing)}°`}
              </span>
            </div>
          </div>

          <div className="h-6 w-px bg-slate-900/12 hidden sm:block" />

          <div className="text-center hidden sm:block">
            <div className="text-[9px] uppercase tracking-wider text-slate-500 font-medium">
              Elev · Slope
            </div>
            <div className="font-mono text-sm font-semibold text-slate-800">
              {Math.round(currentStats.elevM)}m ·{" "}
              <span className={currentStats.slopeDeg > 34 ? "text-red-600" : "text-emerald-700"}>
                {Math.round(currentStats.slopeDeg)}°
              </span>
            </div>
          </div>
        </div>

        {/* 1-Click Human Eye (1.8m) vs Chase (6m) Toggle */}
        <div className="pointer-events-auto hidden md:flex rounded-full border border-slate-900/10 bg-white/82 backdrop-blur-2xl p-1 shadow-lg text-[11px]">
          <button
            onClick={() => setCameraHeightMode("EYE")}
            className={`px-2.5 py-1 rounded-full font-medium transition cursor-pointer ${
              cameraHeightMode === "EYE"
                ? "bg-slate-900 text-white"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            1.8m Eye
          </button>
          <button
            onClick={() => setCameraHeightMode("CHASE")}
            className={`px-2.5 py-1 rounded-full font-medium transition cursor-pointer ${
              cameraHeightMode === "CHASE"
                ? "bg-slate-900 text-white"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            6m Chase
          </button>
        </div>
      </div>

      {/* TOP-RIGHT DAYLIGHT SWISS TOPO RADAR + SENSOR CONTROLS */}
      <div className="absolute top-[72px] right-4 z-10 flex flex-col items-end gap-2">
        <div className="relative w-[132px] h-[132px] rounded-full overflow-hidden border-2 border-white shadow-[0_12px_32px_rgba(15,23,42,0.18)] bg-[#dce6f0]">
          <canvas
            ref={minimapRef}
            width={132}
            height={132}
            onClick={(e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              const u = (e.clientX - rect.left) / rect.width;
              const v = (e.clientY - rect.top) / rect.height;
              setAutoWalk(false);
              onUpdateTeamPos({
                lat: bbox.center_lat + bbox.half_span_lat - v * (2 * bbox.half_span_lat),
                lon: bbox.center_lon - bbox.half_span_lon + u * (2 * bbox.half_span_lon),
              });
            }}
            className="w-full h-full cursor-crosshair block"
            title="Tap radar to reposition Team 1 GPS"
          />
          <div className="pointer-events-none absolute bottom-1.5 inset-x-0 text-center text-[8px] font-mono font-semibold uppercase tracking-wider text-slate-700 bg-white/65 py-0.5">
            Tap GPS
          </div>
        </div>

        <div className="flex flex-col gap-1.5 items-end">
          <button
            onClick={() => setLiveSensorsOn((v) => !v)}
            className={`px-3 py-1 rounded-full text-[11px] font-medium border backdrop-blur-xl transition cursor-pointer shadow-sm ${
              liveSensorsOn
                ? "bg-emerald-600 border-emerald-600 text-white"
                : "bg-white/82 border-slate-900/12 text-slate-800 hover:bg-white"
            }`}
          >
            {liveSensorsOn ? "GPS + Compass Live" : "Pair Phone GPS"}
          </button>

          <button
            onClick={onToggleMicRx}
            className={`px-3 py-1 rounded-full text-[11px] font-medium border backdrop-blur-xl transition cursor-pointer shadow-sm ${
              micStatus?.active
                ? "bg-sky-600 border-sky-600 text-white"
                : "bg-white/82 border-slate-900/12 text-slate-800 hover:bg-white"
            }`}
          >
            {micStatus?.active ? "Listening Radio" : "Listen Basecamp"}
          </button>
        </div>
      </div>

      {/* BOTTOM-LEFT CLEAN SCALE & HAZARD KEY */}
      <div className="pointer-events-none absolute bottom-24 left-4 z-10 hidden sm:flex flex-col gap-1 rounded-2xl border border-slate-900/10 bg-white/80 backdrop-blur-xl px-3.5 py-2 text-[10px] font-medium text-slate-700 shadow-md">
        <div className="flex items-center gap-2">
          <span className="w-3.5 h-1 rounded-full bg-sky-600" />
          <span>2.7m Safe Trail · Drag anywhere to look up &amp; around</span>
        </div>
        <div className="flex items-center gap-2">
          <span className="w-3.5 h-1 rounded-full bg-red-500" />
          <span>Avalanche / Cliff Hazard (&gt;35° slope)</span>
        </div>
        <div className="flex items-center gap-2">
          <span className="w-2 h-2 rounded-full bg-emerald-600" />
          <span>Priority Zone Beacon · 100m Ground Range Rings</span>
        </div>
      </div>

      {/* BOTTOM FROSTED-WHITE GLOVED ACTION DOCK */}
      <div className="pointer-events-none absolute bottom-5 inset-x-4 z-20 flex flex-col items-center gap-2">
        <div className="pointer-events-auto flex flex-wrap items-center justify-center gap-2 rounded-2xl border border-slate-900/12 bg-white/86 backdrop-blur-2xl px-3 py-2 shadow-[0_16px_48px_rgba(15,23,42,0.16)]">
          <button
            onClick={() => setAutoWalk((w) => !w)}
            className={`px-3.5 py-2 rounded-xl border text-xs font-semibold transition cursor-pointer ${
              autoWalk
                ? "bg-sky-600 border-sky-600 text-white"
                : "bg-slate-900/[0.05] hover:bg-slate-900/10 border-slate-900/10 text-slate-900"
            }`}
          >
            {autoWalk ? "Pause Hike" : "Walk Blue Path"}
          </button>

          <div className="flex rounded-xl bg-slate-900/[0.06] p-0.5 text-[11px]">
            {VIS_PRESETS.map((p, idx) => (
              <button
                key={p.label}
                onClick={() => setVisIdx(idx)}
                className={`px-2.5 py-1.5 rounded-lg font-medium transition cursor-pointer ${
                  visIdx === idx
                    ? "bg-white text-slate-900 shadow-sm"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                {p.label}
              </button>
            ))}
          </div>

          <button
            disabled={transmitting}
            onClick={() => void handleChirpReport("NegSweep")}
            className="px-4 py-2 rounded-xl bg-slate-900 hover:bg-slate-800 text-white font-semibold text-xs shadow-md transition cursor-pointer disabled:opacity-50"
          >
            {transmitting ? "Chirping..." : "Sector Clear · Chirp"}
          </button>

          <button
            disabled={transmitting}
            onClick={() => void handleChirpReport("Clue")}
            className="px-3 py-2 rounded-xl bg-amber-500/15 hover:bg-amber-500/25 border border-amber-600/30 text-amber-900 font-semibold text-xs transition cursor-pointer disabled:opacity-50"
          >
            Clue
          </button>

          <button
            disabled={transmitting}
            onClick={() => void handleChirpReport("Sos")}
            className="px-3 py-2 rounded-xl bg-red-600 hover:bg-red-700 text-white font-semibold text-xs transition cursor-pointer disabled:opacity-50"
          >
            SOS
          </button>

          <button
            onClick={() => setRadioOnlyMode((v) => !v)}
            className="px-2.5 py-2 rounded-xl bg-slate-900/[0.05] hover:bg-slate-900/10 border border-slate-900/10 text-[10px] font-mono text-slate-700 transition cursor-pointer"
            title="Toggle between single-device FM loopback demo and 2-device speaker-to-mic mode"
          >
            {radioOnlyMode ? "2-DEVICE MIC" : "DEMO FM LOOP"}
          </button>
        </div>

        <div className="pointer-events-none text-[11px] font-medium text-slate-700 bg-white/82 backdrop-blur-md px-3.5 py-1 rounded-full border border-slate-900/10 shadow-sm">
          {transmitting ? "Transmitting 16-FSK + Reed-Solomon burst over radio..." : lastStatusNote}
        </div>
      </div>
    </div>
  );
}
