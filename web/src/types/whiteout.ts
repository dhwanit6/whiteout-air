export type PacketType = "NegSweep" | "Clue" | "Sos" | "DownlinkGmm";

export interface OperationalBox {
  center_lat: number;
  center_lon: number;
  half_span_lat: number;
  half_span_lon: number;
}

export interface UplinkPacket {
  pkt_type: "NegSweep" | "Clue" | "Sos";
  team_id: number;
  seq_num: number;
  lat: number;
  lon: number;
  radius_m: number;
  pod: number;
  visibility_m: number;
  temp_c: number;
  mission_min: number;
  flags: number;
}

export interface DownlinkGmmPacket {
  state_rev: number;
  obs_count: number;
  c1_lat: number;
  c1_lon: number;
  c1_sigma_m: number;
  c2_lat: number;
  c2_lon: number;
  c2_sigma_m: number;
  c1_weight: number;
  survival_prob: number;
}

export type DecodedPacket =
  | { Uplink: UplinkPacket }
  | { DownlinkGmm: DownlinkGmmPacket };

export interface DemodReport {
  packet: DecodedPacket;
  raw_rx_bytes: number[];
  corrected_bytes: number[];
  errors_corrected: number;
  error_positions: number[];
  estimated_snr_db: number;
  preamble_confidence: number;
  frame_start_sample: number;
}

export interface IncidentConfig {
  incident_seed: number;
  bbox: OperationalBox;
  lkp_lat: number;
  lkp_lon: number;
  lkp_uncertainty_m: number;
  elapsed_min: number;
  base_temp_c: number;
  base_elev_m: number;
  base_wind_kmh: number;
  gear_insulation: number;
}

export interface Particle {
  lat: number;
  lon: number;
  elev_m: number;
  weight: number;
  core_temp_c: number;
  survival_prob: number;
  archetype: number;
}

export interface SearchRecommendation {
  target_lat: number;
  target_lon: number;
  target_elev_m: number;
  recommended_radius_m: number;
  probability_mass: number;
  expected_survival: number;
}

export interface PosteriorSummary {
  state_rev: number;
  obs_count: number;
  total_particles: number;
  mean_survival_prob: number;
  mean_core_temp_c: number;
  min_ambient_temp_c: number;
  heatmap: number[];
  max_cell_prob: number;
  downlink_gmm: DownlinkGmmPacket;
  next_search: SearchRecommendation;
  render_particles: Particle[];
}

export interface PathWaypoint {
  lat: number;
  lon: number;
  elev_m: number;
  slope_deg: number;
  cum_dist_m: number;
}

export interface SafePath {
  waypoints: PathWaypoint[];
  total_dist_m: number;
  elev_gain_m: number;
  max_slope_deg: number;
}

export type DemSource = "AWS_S3_TERRARIUM" | "INDEXEDDB_CACHE" | "SYNTHETIC_FALLBACK";

export interface LoadedDem {
  width: number;
  height: number;
  elevations: Float32Array;
  minElev: number;
  maxElev: number;
  source: DemSource;
  tilesFetched: number;
}

export interface LoggedObservation {
  key: number;
  packet: UplinkPacket;
  retracted: boolean;
  receivedAt: string;
  via: "FM_TORTURE" | "LIVE_MIC" | "DIRECT_CLICK";
  errorsCorrected: number;
  snrDb: number;
}

export interface LocationPreset {
  id: string;
  name: string;
  region: string;
  lat: number;
  lon: number;
  spanKm: number;
  baseTempC: number;
  baseWindKmh: number;
}

export const LOCATION_PRESETS: LocationPreset[] = [
  {
    id: "kedarkantha",
    name: "Kedarkantha Peak",
    region: "Uttarkashi, Uttarakhand (3,811m)",
    lat: 31.0225,
    lon: 78.1719,
    spanKm: 10.24,
    baseTempC: -3,
    baseWindKmh: 38,
  },
  {
    id: "brahmatal",
    name: "Brahmatal Ridge",
    region: "Chamoli, Uttarakhand (3,734m)",
    lat: 30.1844,
    lon: 79.5913,
    spanKm: 10.24,
    baseTempC: -4,
    baseWindKmh: 34,
  },
  {
    id: "solang",
    name: "Solang / Atal Approach",
    region: "Kullu, Himachal Pradesh (3,200m)",
    lat: 32.316,
    lon: 77.157,
    spanKm: 10.24,
    baseTempC: -2,
    baseWindKmh: 42,
  },
  {
    id: "triund",
    name: "Triund / Indrahar Pass",
    region: "Dhauladhar, Himachal (3,600m)",
    lat: 32.259,
    lon: 76.351,
    spanKm: 10.24,
    baseTempC: -1,
    baseWindKmh: 30,
  },
];
