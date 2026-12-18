import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import init, {
  wasm_compute_safe_path,
  wasm_demodulate_audio,
  wasm_encode_downlink_audio,
  wasm_encode_uplink_audio,
  wasm_make_bbox,
  wasm_run_bayesian_local,
  wasm_simulate_fm_channel,
  wasm_synthetic_dem,
} from "./wasm/whiteout_wasm";
import { FieldConsole } from "./components/FieldConsole";
import { SpectrogramPanel } from "./components/SpectrogramPanel";
import { TerrainViewport } from "./components/TerrainViewport";
import { AcousticModemEngine, type RawAudioStatus } from "./lib/audioModem";
import { loadGlobalDem } from "./lib/terrarium";
import {
  LOCATION_PRESETS,
  type DemodReport,
  type IncidentConfig,
  type LoadedDem,
  type LoggedObservation,
  type OperationalBox,
  type PosteriorSummary,
  type SafePath,
  type UplinkPacket,
} from "./types/whiteout";

const DEM_SIZE = 128;

export default function App() {
  const [wasmReady, setWasmReady] = useState(false);
  const [mode, setMode] = useState<"BASECAMP" | "FIELD">("BASECAMP");

  const [presetId, setPresetId] = useState(LOCATION_PRESETS[0].id);
  const [customLat, setCustomLat] = useState(String(LOCATION_PRESETS[0].lat));
  const [customLon, setCustomLon] = useState(String(LOCATION_PRESETS[0].lon));
  const [showCustomLoc, setShowCustomLoc] = useState(false);

  const [bbox, setBbox] = useState<OperationalBox>({
    center_lat: LOCATION_PRESETS[0].lat,
    center_lon: LOCATION_PRESETS[0].lon,
    half_span_lat: 0.04607,
    half_span_lon: 0.05367,
  });
  const [dem, setDem] = useState<LoadedDem | null>(null);
  const [demLoading, setDemLoading] = useState(true);

  // Shared live GPS position of Ground Rescuer Team 1
  const [teamPos, setTeamPos] = useState({
    lat: LOCATION_PRESETS[0].lat - 0.015,
    lon: LOCATION_PRESETS[0].lon + 0.014,
  });

  // Single collapsible right-side inspector drawer
  const [drawerTab, setDrawerTab] = useState<"CLOSED" | "LAB" | "LOG">("CLOSED");

  // Weather & Bioheat physics
  const [elapsedMin, setElapsedMin] = useState(140);
  const [baseTempC, setBaseTempC] = useState(-3);
  const [baseWindKmh, setBaseWindKmh] = useState(38);
  const [gearInsulation, setGearInsulation] = useState(0.85);

  // 3D Layers (Clean Swiss probability bands ON, dot confetti OFF by default!)
  const [showHeatmap, setShowHeatmap] = useState(true);
  const [showParticles, setShowParticles] = useState(false);
  const [showContours, setShowContours] = useState(true);

  // Radio controls
  const [pktType, setPktType] = useState<UplinkPacket["pkt_type"]>("NegSweep");
  const [teamId, setTeamId] = useState(1);
  const [seqCounter, setSeqCounter] = useState(1);
  const [radiusM, setRadiusM] = useState(550);
  const [pod, setPod] = useState(0.85);
  const [fmSnrDb, setFmSnrDb] = useState(6);
  const [windSlapBurst, setWindSlapBurst] = useState(true);
  const [txBusy, setTxBusy] = useState(false);

  // State
  const [selectedTarget, setSelectedTarget] = useState({
    lat: LOCATION_PRESETS[0].lat,
    lon: LOCATION_PRESETS[0].lon,
  });
  const [observations, setObservations] = useState<LoggedObservation[]>([]);
  const observationsRef = useRef<LoggedObservation[]>([]);
  const [stateRev, setStateRev] = useState(1);
  const [lastReport, setLastReport] = useState<DemodReport | null>(null);
  const [toast, setToast] = useState<string | null>(null);
  const [micStatus, setMicStatus] = useState<RawAudioStatus | null>(null);
  const [pulseEvent, setPulseEvent] = useState<{ lat: number; lon: number; id: number } | null>(
    null,
  );

  const [modem] = useState(() => new AcousticModemEngine());
  const bboxRef = useRef(bbox);
  useEffect(() => {
    bboxRef.current = bbox;
  }, [bbox]);

  const showToast = useCallback((msg: string) => {
    setToast(msg);
  }, []);

  // 1. Initialize Rust WASM
  useEffect(() => {
    void init().then(() => {
      const initBox: OperationalBox = JSON.parse(
        wasm_make_bbox(
          LOCATION_PRESETS[0].lat,
          LOCATION_PRESETS[0].lon,
          LOCATION_PRESETS[0].spanKm,
        ),
      );
      setBbox(initBox);
      setTeamPos({
        lat: initBox.center_lat - initBox.half_span_lat * 0.34,
        lon: initBox.center_lon + initBox.half_span_lon * 0.28,
      });
      setWasmReady(true);
    });
    return () => {
      modem.stopMicRx();
    };
  }, [modem]);

  // 2. Load real global AWS S3 Terrarium elevation tiles
  useEffect(() => {
    if (!wasmReady) return;
    let cancelled = false;
    void loadGlobalDem(bbox, DEM_SIZE, () =>
      wasm_synthetic_dem(JSON.stringify(bbox), DEM_SIZE),
    ).then((loaded) => {
      if (cancelled) return;
      setDem(loaded);
      setDemLoading(false);
    });
    return () => {
      cancelled = true;
    };
  }, [wasmReady, bbox]);

  const activePackets = useMemo(
    () => observations.filter((o) => !o.retracted).map((o) => o.packet),
    [observations],
  );

  // 3. Recompute 10,000-particle deterministic Bayesian + Bioheat posterior
  const posterior = useMemo<PosteriorSummary | null>(() => {
    if (!wasmReady || !dem) return null;
    const cfg: IncidentConfig = {
      incident_seed: 20261217,
      bbox,
      lkp_lat: bbox.center_lat,
      lkp_lon: bbox.center_lon,
      lkp_uncertainty_m: 160,
      elapsed_min: elapsedMin,
      base_temp_c: baseTempC,
      base_elev_m: dem.minElev + 150,
      base_wind_kmh: baseWindKmh,
      gear_insulation: gearInsulation,
    };
    const raw = wasm_run_bayesian_local(
      JSON.stringify(cfg),
      dem.width,
      dem.height,
      dem.elevations,
      JSON.stringify(activePackets),
      10,
      1000,
      stateRev & 0x0f,
    );
    return JSON.parse(raw) as PosteriorSummary;
  }, [
    wasmReady,
    dem,
    bbox,
    elapsedMin,
    baseTempC,
    baseWindKmh,
    gearInsulation,
    activePackets,
    stateRev,
  ]);

  // 4. Recompute Slope-Safe Alpine A* Route in Rust WASM (Team 1 -> Priority Zone)
  const safePath = useMemo<SafePath | null>(() => {
    if (!wasmReady || !dem || !posterior) return null;
    const raw = wasm_compute_safe_path(
      JSON.stringify(bbox),
      dem.width,
      dem.height,
      dem.elevations,
      teamPos.lat,
      teamPos.lon,
      posterior.next_search.target_lat,
      posterior.next_search.target_lon,
    );
    return JSON.parse(raw) as SafePath;
  }, [wasmReady, dem, bbox, teamPos, posterior]);

  // 5. Idempotent 2P-Set CRDT insertion
  const ingestUplink = useCallback(
    (
      pkt: UplinkPacket,
      via: LoggedObservation["via"],
      errorsCorrected: number,
      snrDb: number,
    ) => {
      const key = (pkt.team_id << 8) | pkt.seq_num;
      const prev = observationsRef.current;
      const existing = prev.find((o) => o.key === key);
      if (existing) {
        showToast(
          existing.retracted
            ? `Ignored retracted report (Team ${pkt.team_id} #${pkt.seq_num})`
            : "Duplicate radio echo blocked — zero double-counting",
        );
        return;
      }
      const next: LoggedObservation[] = [
        {
          key,
          packet: pkt,
          retracted: false,
          receivedAt: new Date().toLocaleTimeString([], {
            hour: "2-digit",
            minute: "2-digit",
            second: "2-digit",
          }),
          via,
          errorsCorrected,
          snrDb,
        },
        ...prev,
      ];
      observationsRef.current = next;
      setObservations(next);
      setStateRev((r) => r + 1);
      setPulseEvent({ lat: pkt.lat, lon: pkt.lon, id: Date.now() });
      const label =
        pkt.pkt_type === "NegSweep"
          ? "Sector Clear"
          : pkt.pkt_type === "Clue"
            ? "Clue Found"
            : "SOS Alert";
      showToast(
        `${label} decoded · Reed-Solomon healed ${errorsCorrected}/6 bytes (${snrDb.toFixed(1)} dB) · Route updated`,
      );
    },
    [showToast],
  );

  const handleSelectPreset = (id: string) => {
    const p = LOCATION_PRESETS.find((x) => x.id === id);
    if (!p || !wasmReady) return;
    setDemLoading(true);
    setPresetId(id);
    setCustomLat(String(p.lat));
    setCustomLon(String(p.lon));
    setBaseTempC(p.baseTempC);
    setBaseWindKmh(p.baseWindKmh);
    const nextBox: OperationalBox = JSON.parse(wasm_make_bbox(p.lat, p.lon, p.spanKm));
    setBbox(nextBox);
    setTeamPos({
      lat: nextBox.center_lat - nextBox.half_span_lat * 0.34,
      lon: nextBox.center_lon + nextBox.half_span_lon * 0.28,
    });
    setSelectedTarget({ lat: p.lat, lon: p.lon });
    observationsRef.current = [];
    setObservations([]);
    setStateRev(1);
    setLastReport(null);
    setToast(null);
  };

  const handleLoadCustomCoords = () => {
    const lat = Number(customLat);
    const lon = Number(customLon);
    if (!Number.isFinite(lat) || !Number.isFinite(lon) || !wasmReady) return;
    setDemLoading(true);
    const nextBox: OperationalBox = JSON.parse(wasm_make_bbox(lat, lon, 10.24));
    setBbox(nextBox);
    setTeamPos({
      lat: nextBox.center_lat - nextBox.half_span_lat * 0.34,
      lon: nextBox.center_lon + nextBox.half_span_lon * 0.28,
    });
    setSelectedTarget({ lat, lon });
    observationsRef.current = [];
    setObservations([]);
    setStateRev(1);
    setLastReport(null);
    setShowCustomLoc(false);
    showToast(`Loaded terrain at ${lat.toFixed(3)}°, ${lon.toFixed(3)}°`);
  };

  const transmitAndDecodeFm = async (pkt: UplinkPacket, decodeIntoBasecamp: boolean) => {
    const { ctx } = modem.ensureContext();
    const sr = ctx.sampleRate;

    const cleanPcm = wasm_encode_uplink_audio(JSON.stringify(pkt), JSON.stringify(bbox), sr);
    if (!decodeIntoBasecamp) {
      await modem.playPcm(cleanPcm, sr);
      return;
    }

    const pad = Math.floor(0.15 * sr);
    const padded = new Float32Array(cleanPcm.length + pad * 2);
    padded.set(cleanPcm, pad);

    const tortured = wasm_simulate_fm_channel(
      padded,
      sr,
      fmSnrDb,
      windSlapBurst ? 1120.0 : -1.0,
      220.0,
      (Date.now() & 0xffff) + pkt.seq_num,
    );

    showToast("Transmitting 16-FSK burst through simulated FM radio static...");
    const playPromise = modem.playPcm(tortured, sr);

    try {
      const rawReport = wasm_demodulate_audio(tortured, sr, JSON.stringify(bbox));
      const report: DemodReport = JSON.parse(rawReport);
      setLastReport(report);
      if ("Uplink" in report.packet) {
        ingestUplink(
          report.packet.Uplink,
          "FM_TORTURE",
          report.errors_corrected,
          report.estimated_snr_db,
        );
      }
    } catch {
      showToast("Signal lost (>6 corrupted bytes) — raise SNR or resend");
    }

    await playPromise;
  };

  const handleBasecampSimulateReport = async () => {
    if (!wasmReady || txBusy) return;
    setTxBusy(true);
    try {
      const pkt: UplinkPacket = {
        pkt_type: pktType,
        team_id: teamId,
        seq_num: seqCounter,
        lat: selectedTarget.lat,
        lon: selectedTarget.lon,
        radius_m: radiusM,
        pod,
        visibility_m: 35,
        temp_c: Math.round(baseTempC - 8),
        mission_min: elapsedMin,
        flags: 0,
      };
      await transmitAndDecodeFm(pkt, true);
      setSeqCounter((s) => (s + 1) % 256);
    } finally {
      setTxBusy(false);
    }
  };

  const handleFieldReport = async (pkt: UplinkPacket, directRadioLoopback: boolean) => {
    if (!wasmReady) return;
    await transmitAndDecodeFm(pkt, directRadioLoopback);
  };

  const handleToggleMicRx = async () => {
    if (micStatus?.active) {
      modem.stopMicRx();
      setMicStatus(null);
      showToast("Microphone radio listener paused");
      return;
    }
    const status = await modem.startMicRx(
      () => bboxRef.current,
      (samples, sr, bboxJson) => wasm_demodulate_audio(samples, sr, bboxJson),
      (report) => {
        setLastReport(report);
        if ("Uplink" in report.packet) {
          ingestUplink(
            report.packet.Uplink,
            "LIVE_MIC",
            report.errors_corrected,
            report.estimated_snr_db,
          );
        } else if ("DownlinkGmm" in report.packet) {
          showToast("Updated route from 16-byte Basecamp radio chirp");
        }
      },
    );
    setMicStatus(status);
    if (status.error) {
      showToast(`Mic unavailable: ${status.error}`);
    } else {
      showToast(
        status.rawLocked
          ? "Listening for walkie-talkie chirps (raw audio locked)"
          : "Listening for chirps (warning: OS noise filter active)",
      );
    }
  };

  const handleBroadcastMap = async () => {
    if (!wasmReady || !posterior || txBusy) return;
    setTxBusy(true);
    try {
      const { ctx } = modem.ensureContext();
      const pcm = wasm_encode_downlink_audio(
        JSON.stringify(posterior.downlink_gmm),
        JSON.stringify(bbox),
        ctx.sampleRate,
      );
      showToast("Broadcasting 16-byte route update to field radios...");
      await modem.playPcm(pcm, ctx.sampleRate);
    } finally {
      setTxBusy(false);
    }
  };

  const handleRetract = (key: number) => {
    const next = observationsRef.current.map((o) =>
      o.key === key ? { ...o, retracted: true } : o,
    );
    observationsRef.current = next;
    setObservations(next);
    setStateRev((r) => r + 1);
    showToast("Report undone — search map & safe route recalculated");
  };

  return (
    <div className="relative w-screen h-screen overflow-hidden bg-[#dde6f0] text-slate-900 select-none">
      {/* FULL-BLEED DAYLIGHT SWISS MAQUETTE OR 1:1m HUMAN-SCALE POV */}
      {mode === "BASECAMP" ? (
        <div className="absolute inset-0">
          <TerrainViewport
            dem={dem}
            bbox={bbox}
            lkpLat={bbox.center_lat}
            lkpLon={bbox.center_lon}
            teamPos={teamPos}
            safePath={safePath}
            posterior={posterior}
            observations={observations}
            selectedTarget={selectedTarget}
            onSelectTarget={(lat, lon) => setSelectedTarget({ lat, lon })}
            onJumpToTeamPov={() => setMode("FIELD")}
            showHeatmap={showHeatmap}
            showParticles={showParticles}
            showContours={showContours}
            pulseEvent={pulseEvent}
          />
        </div>
      ) : (
        <FieldConsole
          bbox={bbox}
          dem={dem}
          teamPos={teamPos}
          onUpdateTeamPos={setTeamPos}
          safePath={safePath}
          downlinkGmm={posterior?.downlink_gmm ?? null}
          onFieldReport={handleFieldReport}
          micStatus={micStatus}
          onToggleMicRx={() => void handleToggleMicRx()}
          lastStatusNote={toast ?? "Follow the blue trail · Drag sky to look around"}
        />
      )}

      {/* MINIMAL FLOATING DAYLIGHT SWISS TOP BAR */}
      <header className="pointer-events-none absolute top-4 inset-x-4 z-20 flex items-center justify-between gap-3">
        <div className="pointer-events-auto flex items-center gap-3 rounded-full border border-slate-900/10 bg-white/82 backdrop-blur-2xl pl-4 pr-1.5 py-1.5 shadow-[0_8px_30px_rgba(15,23,42,0.08)]">
          <div className="flex items-center gap-2">
            <span className="w-2 h-2 rounded-full bg-orange-600" />
            <span className="text-xs font-bold tracking-[0.18em] text-slate-900">WHITEOUT</span>
          </div>
          <div className="flex rounded-full bg-slate-900/[0.06] p-0.5 text-xs">
            <button
              onClick={() => setMode("BASECAMP")}
              className={`px-3 py-1 rounded-full font-semibold transition cursor-pointer ${
                mode === "BASECAMP"
                  ? "bg-slate-900 text-white shadow-sm"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              Basecamp
            </button>
            <button
              onClick={() => setMode("FIELD")}
              className={`px-3 py-1 rounded-full font-semibold transition cursor-pointer ${
                mode === "FIELD"
                  ? "bg-slate-900 text-white shadow-sm"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              Rescuer POV
            </button>
          </div>
        </div>

        <div className="pointer-events-auto hidden md:flex items-center gap-2 rounded-full border border-slate-900/10 bg-white/82 backdrop-blur-2xl px-3.5 py-1.5 shadow-[0_8px_30px_rgba(15,23,42,0.08)] text-xs">
          <select
            value={presetId}
            onChange={(e) => handleSelectPreset(e.target.value)}
            className="bg-transparent text-slate-900 font-semibold outline-none cursor-pointer"
          >
            {LOCATION_PRESETS.map((p) => (
              <option key={p.id} value={p.id} className="bg-white text-slate-900">
                {p.name}
              </option>
            ))}
          </select>
          <span className="text-slate-300">·</span>
          <span className="font-mono text-[11px] text-slate-500">
            {demLoading
              ? "Loading terrain..."
              : dem
                ? `${Math.round(dem.minElev)}–${Math.round(dem.maxElev)}m`
                : ""}
          </span>
          <button
            onClick={() => setShowCustomLoc((v) => !v)}
            className="ml-1 px-2.5 py-0.5 rounded-full bg-slate-900/[0.06] hover:bg-slate-900/12 text-[11px] font-medium text-slate-700 transition cursor-pointer"
          >
            Custom GPS
          </button>
        </div>

        {mode === "BASECAMP" && (
          <div className="pointer-events-auto flex items-center gap-2">
            {posterior && (
              <div className="hidden sm:flex items-center gap-3 rounded-full border border-slate-900/10 bg-white/82 backdrop-blur-2xl px-4 py-1.5 shadow-[0_8px_30px_rgba(15,23,42,0.08)] text-xs">
                <div className="flex items-center gap-1.5">
                  <span className="text-slate-500">Survival</span>
                  <span className="font-mono font-bold text-sky-700">
                    {(posterior.mean_survival_prob * 100).toFixed(0)}%
                  </span>
                </div>
                <span className="text-slate-300">·</span>
                <div className="flex items-center gap-1.5">
                  <span className="text-slate-500">Summit</span>
                  <span className="font-mono font-bold text-slate-800">
                    {posterior.min_ambient_temp_c.toFixed(0)}°C
                  </span>
                </div>
              </div>
            )}

            <div className="flex items-center rounded-full border border-slate-900/10 bg-white/82 backdrop-blur-2xl p-1 shadow-[0_8px_30px_rgba(15,23,42,0.08)] text-xs">
              <button
                onClick={() => setDrawerTab((t) => (t === "LAB" ? "CLOSED" : "LAB"))}
                className={`px-3 py-1 rounded-full font-semibold transition cursor-pointer flex items-center gap-1.5 ${
                  drawerTab === "LAB"
                    ? "bg-slate-900 text-white"
                    : "text-slate-700 hover:text-slate-900"
                }`}
              >
                {lastReport && <span className="w-1.5 h-1.5 rounded-full bg-emerald-500" />}
                Signal Lab
              </button>
              <button
                onClick={() => setDrawerTab((t) => (t === "LOG" ? "CLOSED" : "LOG"))}
                className={`px-3 py-1 rounded-full font-semibold transition cursor-pointer ${
                  drawerTab === "LOG"
                    ? "bg-slate-900 text-white"
                    : "text-slate-700 hover:text-slate-900"
                }`}
              >
                Log ({activePackets.length})
              </button>
            </div>
          </div>
        )}
      </header>

      {/* Custom GPS Popover */}
      {showCustomLoc && (
        <div className="absolute top-16 left-1/2 -translate-x-1/2 z-30 rounded-2xl border border-slate-900/12 bg-white/95 backdrop-blur-2xl p-3 shadow-2xl flex items-center gap-2 text-xs">
          <input
            value={customLat}
            onChange={(e) => setCustomLat(e.target.value)}
            placeholder="Latitude"
            className="w-24 rounded-lg bg-slate-100 border border-slate-900/10 px-2.5 py-1.5 font-mono text-slate-900 outline-none"
          />
          <input
            value={customLon}
            onChange={(e) => setCustomLon(e.target.value)}
            placeholder="Longitude"
            className="w-24 rounded-lg bg-slate-100 border border-slate-900/10 px-2.5 py-1.5 font-mono text-slate-900 outline-none"
          />
          <button
            onClick={handleLoadCustomCoords}
            className="px-3 py-1.5 rounded-lg bg-slate-900 text-white font-semibold cursor-pointer"
          >
            Load Peak
          </button>
        </div>
      )}

      {/* Subtle Floating Status Toast (Basecamp) */}
      {mode === "BASECAMP" && toast && (
        <div className="pointer-events-none absolute top-[68px] left-1/2 -translate-x-1/2 z-20 rounded-full border border-slate-900/10 bg-white/90 backdrop-blur-xl px-4 py-1.5 text-xs font-medium text-slate-800 shadow-lg flex items-center gap-2">
          <span className="w-1.5 h-1.5 rounded-full bg-emerald-600" />
          <span>{toast}</span>
        </div>
      )}

      {/* COLLAPSIBLE RIGHT SWISS INSPECTOR DRAWER */}
      {mode === "BASECAMP" && drawerTab !== "CLOSED" && (
        <aside className="absolute top-20 right-4 bottom-24 z-20 w-[348px] rounded-2xl border border-slate-900/12 bg-white/88 backdrop-blur-2xl p-4 shadow-[0_20px_60px_rgba(15,23,42,0.16)] flex flex-col overflow-hidden">
          <div className="flex items-center justify-between mb-3">
            <h2 className="text-xs font-bold uppercase tracking-wider text-slate-800">
              {drawerTab === "LAB" ? "Radio & Physics Inspector" : "Field Search Log"}
            </h2>
            <button
              onClick={() => setDrawerTab("CLOSED")}
              className="text-xs text-slate-500 hover:text-slate-900 cursor-pointer px-1.5"
            >
              ✕
            </button>
          </div>

          <div className="hud-scroll overflow-y-auto flex-1 space-y-4 pr-1">
            {drawerTab === "LAB" ? (
              <>
                <SpectrogramPanel modem={modem} lastReport={lastReport} />

                <div className="border-t border-slate-900/10 pt-3 space-y-2.5 text-xs">
                  <div className="font-semibold text-slate-800">Simulated Walkie-Talkie Channel</div>
                  <div>
                    <div className="flex justify-between text-[11px] text-slate-500 mb-1">
                      <span>Radio Static SNR</span>
                      <span className="font-mono font-semibold text-orange-600">
                        {fmSnrDb > 0 ? `+${fmSnrDb}` : fmSnrDb} dB
                      </span>
                    </div>
                    <input
                      type="range"
                      min={-2}
                      max={24}
                      value={fmSnrDb}
                      onChange={(e) => setFmSnrDb(Number(e.target.value))}
                      className="hud-slider"
                    />
                  </div>
                  <label className="flex items-center justify-between text-[11px] text-slate-700 cursor-pointer">
                    <span>220ms Blizzard Wind-Slap Burst</span>
                    <input
                      type="checkbox"
                      checked={windSlapBurst}
                      onChange={(e) => setWindSlapBurst(e.target.checked)}
                      className="accent-sky-600"
                    />
                  </label>
                </div>

                <div className="border-t border-slate-900/10 pt-3 space-y-2.5 text-xs">
                  <div className="font-semibold text-slate-800">Weather &amp; Bioheat Model</div>
                  <div>
                    <div className="flex justify-between text-[11px] text-slate-500 mb-1">
                      <span>Time Since Missing</span>
                      <span className="font-mono font-semibold text-slate-800">
                        {elapsedMin} min
                      </span>
                    </div>
                    <input
                      type="range"
                      min={10}
                      max={360}
                      step={10}
                      value={elapsedMin}
                      onChange={(e) => setElapsedMin(Number(e.target.value))}
                      className="hud-slider"
                    />
                  </div>
                  <div>
                    <div className="flex justify-between text-[11px] text-slate-500 mb-1">
                      <span>Basecamp Temp (-6.5°C/km)</span>
                      <span className="font-mono font-semibold text-slate-800">{baseTempC}°C</span>
                    </div>
                    <input
                      type="range"
                      min={-15}
                      max={10}
                      value={baseTempC}
                      onChange={(e) => setBaseTempC(Number(e.target.value))}
                      className="hud-slider"
                    />
                  </div>
                  <div>
                    <div className="flex justify-between text-[11px] text-slate-500 mb-1">
                      <span>Ridge Wind</span>
                      <span className="font-mono font-semibold text-slate-800">
                        {baseWindKmh} km/h
                      </span>
                    </div>
                    <input
                      type="range"
                      min={5}
                      max={85}
                      value={baseWindKmh}
                      onChange={(e) => setBaseWindKmh(Number(e.target.value))}
                      className="hud-slider"
                    />
                  </div>
                  <div>
                    <div className="flex justify-between text-[11px] text-slate-500 mb-1">
                      <span>Gear Insulation</span>
                      <span className="font-mono font-semibold text-slate-800">
                        {gearInsulation.toFixed(2)}x
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0.45}
                      max={1.6}
                      step={0.05}
                      value={gearInsulation}
                      onChange={(e) => setGearInsulation(Number(e.target.value))}
                      className="hud-slider"
                    />
                  </div>
                  <div className="grid grid-cols-3 gap-1.5 pt-1 text-[11px]">
                    <label className="rounded-lg bg-slate-100 border border-slate-900/10 px-2 py-1">
                      <span className="block text-[9px] text-slate-500">Team</span>
                      <input
                        type="number"
                        min={1}
                        max={15}
                        value={teamId}
                        onChange={(e) => setTeamId(Math.max(1, Number(e.target.value)))}
                        className="w-full bg-transparent font-mono font-semibold text-slate-900 outline-none"
                      />
                    </label>
                    <label className="rounded-lg bg-slate-100 border border-slate-900/10 px-2 py-1">
                      <span className="block text-[9px] text-slate-500">Radius m</span>
                      <input
                        type="number"
                        step={50}
                        value={radiusM}
                        onChange={(e) => setRadiusM(Math.max(50, Number(e.target.value)))}
                        className="w-full bg-transparent font-mono font-semibold text-slate-900 outline-none"
                      />
                    </label>
                    <label className="rounded-lg bg-slate-100 border border-slate-900/10 px-2 py-1">
                      <span className="block text-[9px] text-slate-500">Detection</span>
                      <input
                        type="number"
                        step={0.05}
                        min={0.1}
                        max={0.95}
                        value={pod}
                        onChange={(e) =>
                          setPod(Math.min(0.95, Math.max(0.1, Number(e.target.value))))
                        }
                        className="w-full bg-transparent font-mono font-semibold text-slate-900 outline-none"
                      />
                    </label>
                  </div>
                </div>

                <div className="border-t border-slate-900/10 pt-3 flex items-center gap-1.5 text-[11px] font-medium">
                  <button
                    onClick={() => setShowHeatmap((v) => !v)}
                    className={`flex-1 py-1.5 rounded-lg border cursor-pointer transition ${
                      showHeatmap
                        ? "border-orange-600/40 bg-orange-50 text-orange-800"
                        : "border-slate-200 text-slate-500"
                    }`}
                  >
                    Heatmap
                  </button>
                  <button
                    onClick={() => setShowParticles((v) => !v)}
                    className={`flex-1 py-1.5 rounded-lg border cursor-pointer transition ${
                      showParticles
                        ? "border-sky-600/40 bg-sky-50 text-sky-800"
                        : "border-slate-200 text-slate-500"
                    }`}
                  >
                    10k Swarm
                  </button>
                  <button
                    onClick={() => setShowContours((v) => !v)}
                    className={`flex-1 py-1.5 rounded-lg border cursor-pointer transition ${
                      showContours
                        ? "border-slate-900/30 bg-slate-100 text-slate-900"
                        : "border-slate-200 text-slate-500"
                    }`}
                  >
                    Contours
                  </button>
                </div>
              </>
            ) : observations.length === 0 ? (
              <div className="rounded-xl border border-dashed border-slate-300 p-6 text-center text-xs text-slate-500">
                No field reports yet. Click anywhere on the mountain or enter Rescuer POV to walk
                the blue path and report back over radio.
              </div>
            ) : (
              observations.map((obs) => (
                <div
                  key={obs.key}
                  className={`rounded-xl border p-3 text-xs ${
                    obs.retracted
                      ? "border-slate-200 bg-slate-50 opacity-50 line-through"
                      : "border-slate-200 bg-slate-50/70"
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-slate-900">
                      {obs.packet.pkt_type === "NegSweep"
                        ? "Sector Clear"
                        : obs.packet.pkt_type === "Clue"
                          ? "Clue Found"
                          : "SOS Contact"}{" "}
                      · Team {obs.packet.team_id}
                    </span>
                    <span className="font-mono text-[10px] font-semibold text-emerald-700">
                      Healed {obs.errorsCorrected}B
                    </span>
                  </div>
                  <div className="font-mono text-[10px] text-slate-500 mt-1">
                    {obs.packet.lat.toFixed(4)}°, {obs.packet.lon.toFixed(4)}° · {obs.receivedAt}
                  </div>
                  {!obs.retracted && (
                    <div className="mt-2.5 flex gap-2">
                      <button
                        onClick={() =>
                          ingestUplink(obs.packet, obs.via, obs.errorsCorrected, obs.snrDb)
                        }
                        className="flex-1 py-1 rounded-lg bg-white hover:bg-slate-100 border border-slate-200 text-[11px] font-medium text-slate-700 cursor-pointer"
                      >
                        Test Duplicate Echo
                      </button>
                      <button
                        onClick={() => handleRetract(obs.key)}
                        className="flex-1 py-1 rounded-lg bg-red-50 hover:bg-red-100 border border-red-200 text-[11px] font-medium text-red-700 cursor-pointer"
                      >
                        Undo Report
                      </button>
                    </div>
                  )}
                </div>
              ))
            )}
          </div>
        </aside>
      )}

      {/* SINGLE CENTERED FLOATING SWISS COMMAND DOCK */}
      {mode === "BASECAMP" && (
        <div className="pointer-events-none absolute bottom-5 inset-x-4 z-20 flex justify-center">
          <div className="pointer-events-auto flex flex-wrap items-center justify-center gap-2 rounded-2xl border border-slate-900/12 bg-white/86 backdrop-blur-2xl px-3 py-2 shadow-[0_16px_48px_rgba(15,23,42,0.16)]">
            {posterior && (
              <button
                onClick={() =>
                  setSelectedTarget({
                    lat: posterior.next_search.target_lat,
                    lon: posterior.next_search.target_lon,
                  })
                }
                className="px-3 py-2 rounded-xl bg-emerald-50 hover:bg-emerald-100 border border-emerald-600/25 text-xs font-semibold text-emerald-800 transition cursor-pointer flex items-center gap-1.5"
              >
                <span className="w-1.5 h-1.5 rounded-full bg-emerald-600" />
                Select Search Next
              </button>
            )}

            <div className="flex rounded-xl bg-slate-900/[0.06] p-0.5 text-xs">
              {(
                [
                  ["NegSweep", "Sector Clear"],
                  ["Clue", "Clue"],
                  ["Sos", "SOS"],
                ] as const
              ).map(([val, label]) => (
                <button
                  key={val}
                  onClick={() => setPktType(val)}
                  className={`px-3 py-1.5 rounded-lg font-semibold transition cursor-pointer ${
                    pktType === val
                      ? val === "Sos"
                        ? "bg-red-600 text-white shadow-sm"
                        : val === "Clue"
                          ? "bg-amber-500 text-white shadow-sm"
                          : "bg-sky-600 text-white shadow-sm"
                      : "text-slate-600 hover:text-slate-900"
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>

            <button
              disabled={txBusy || !wasmReady}
              onClick={() => void handleBasecampSimulateReport()}
              className="px-4 py-2 rounded-xl bg-slate-900 hover:bg-slate-800 text-white font-semibold text-xs shadow-md transition cursor-pointer disabled:opacity-50"
            >
              {txBusy ? "Receiving..." : "Receive Radio Report"}
            </button>

            <div className="hidden sm:block h-5 w-px bg-slate-900/12 mx-0.5" />

            <button
              disabled={txBusy || !posterior}
              onClick={() => void handleBroadcastMap()}
              className="px-3 py-2 rounded-xl bg-slate-900/[0.05] hover:bg-slate-900/10 border border-slate-900/10 text-xs font-medium text-slate-800 transition cursor-pointer disabled:opacity-50"
            >
              Broadcast Route
            </button>

            <button
              onClick={() => void handleToggleMicRx()}
              className={`px-3 py-2 rounded-xl border text-xs font-semibold transition cursor-pointer ${
                micStatus?.active
                  ? "bg-emerald-600 border-emerald-600 text-white"
                  : "bg-slate-900/[0.05] hover:bg-slate-900/10 border-slate-900/10 text-slate-800"
              }`}
            >
              {micStatus?.active ? "Mic Live" : "Listen Mic"}
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
