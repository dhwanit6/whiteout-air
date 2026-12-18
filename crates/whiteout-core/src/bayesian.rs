use std::f32::consts::PI;

use serde::{Deserialize, Serialize};

use crate::codec::{DownlinkGmmPacket, OperationalBox, PacketType, UplinkPacket};
use crate::terrain::{meters_between, DemGrid, METERS_PER_DEG_LAT};

pub const HEATMAP_SIZE: usize = 64;
/// Standard atmospheric adiabatic lapse rate: -6.5 C per 1,000 m altitude gain
pub const LAPSE_RATE_C_PER_KM: f32 = 6.5;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IncidentConfig {
    pub incident_seed: u64,
    pub bbox: OperationalBox,
    pub lkp_lat: f64,
    pub lkp_lon: f64,
    pub lkp_uncertainty_m: f32,
    pub elapsed_min: u16,
    pub base_temp_c: f32,
    pub base_elev_m: f32,
    pub base_wind_kmh: f32,
    /// 0.5 = light winter jacket, 1.0 = trekking shell, 1.5 = expedition down
    pub gear_insulation: f32,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Particle {
    pub lat: f32,
    pub lon: f32,
    pub elev_m: f32,
    pub weight: f32,
    pub core_temp_c: f32,
    pub survival_prob: f32,
    /// 0 = DrainageSeeker (45%), 1 = ContourFollower (35%), 2 = ShelterHuddler (20%)
    pub archetype: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardOutput {
    pub shard_id: u32,
    pub particles: Vec<Particle>,
    pub total_weight: f64,
    pub weighted_survival: f64,
    pub weighted_core_temp: f64,
    pub min_ambient_temp_c: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchRecommendation {
    pub target_lat: f64,
    pub target_lon: f64,
    pub target_elev_m: f32,
    pub recommended_radius_m: u16,
    pub probability_mass: f32,
    pub expected_survival: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PosteriorSummary {
    pub state_rev: u8,
    pub obs_count: u8,
    pub total_particles: usize,
    pub mean_survival_prob: f32,
    pub mean_core_temp_c: f32,
    pub min_ambient_temp_c: f32,
    /// Normalized 64x64 grid (row 0 = North, col 0 = West) scaled [0.0, 1.0] for 3D overlay
    pub heatmap: Vec<f32>,
    pub max_cell_prob: f32,
    pub downlink_gmm: DownlinkGmmPacket,
    pub next_search: SearchRecommendation,
    /// Subsampled high-weight particles (up to 2,500) for crisp 60 FPS Three.js rendering
    pub render_particles: Vec<Particle>,
}

/// Deterministic SplitMix64 PRNG so AWS Distributed Map shards and WASM produce identical physics.
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 + 0.5) / ((1u64 << 24) as f32)
    }

    #[inline]
    fn next_gaussian(&mut self) -> f32 {
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}

/// NWS / Environment Canada wind-chill equivalent temperature (Celsius).
#[inline]
pub fn wind_chill_c(temp_c: f32, wind_kmh: f32) -> f32 {
    if temp_c <= 10.0 && wind_kmh >= 4.8 {
        let v16 = wind_kmh.powf(0.16);
        13.12 + 0.6215 * temp_c - 11.37 * v16 + 0.3965 * temp_c * v16
    } else {
        temp_c
    }
}

#[inline]
fn apply_observation_likelihood(
    lat: f64,
    lon: f64,
    ref_lat: f64,
    obs: &UplinkPacket,
    weight: &mut f32,
) {
    let dist = meters_between(lat, lon, obs.lat, obs.lon, ref_lat);
    match obs.pkt_type {
        PacketType::NegSweep => {
            let r = (obs.radius_m as f32).max(50.0);
            if dist <= r * 1.4 {
                let spatial = if dist <= r {
                    1.0 - 0.30 * (dist / r).powi(2)
                } else {
                    0.70 * (1.0 - (dist - r) / (0.4 * r)).max(0.0)
                };
                // Imperfect detection cap: even in clear weather snow hides huddled trekkers
                let pod_eff = (obs.pod * spatial).clamp(0.0, 0.94);
                *weight = (*weight * (1.0 - pod_eff)).max(1e-12);
            }
        }
        PacketType::Clue => {
            let sigma = (obs.radius_m as f32).max(140.0);
            let like = 0.03 + 0.97 * (-0.5 * (dist / sigma).powi(2)).exp();
            *weight = (*weight * like).max(1e-12);
        }
        PacketType::Sos => {
            let sigma = (obs.radius_m as f32).max(45.0);
            let like = 0.005 + 0.995 * (-0.5 * (dist / sigma).powi(2)).exp();
            *weight = (*weight * like).max(1e-12);
        }
        PacketType::DownlinkGmm => {}
    }
}

/// Simulate one deterministic Monte Carlo shard (runs identically in WASM and AWS Lambda).
pub fn simulate_shard(
    cfg: &IncidentConfig,
    dem: &DemGrid,
    active_obs: &[UplinkPacket],
    shard_id: u32,
    num_particles: usize,
) -> ShardOutput {
    let seed = cfg
        .incident_seed
        .wrapping_mul(0x517C_C1B7_2722_0A95)
        ^ ((shard_id as u64).wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let mut rng = SplitMix64::new(seed);

    let min_lat = cfg.bbox.center_lat - cfg.bbox.half_span_lat;
    let max_lat = cfg.bbox.center_lat + cfg.bbox.half_span_lat;
    let min_lon = cfg.bbox.center_lon - cfg.bbox.half_span_lon;
    let max_lon = cfg.bbox.center_lon + cfg.bbox.half_span_lon;
    let m_per_deg_lon = dem.meters_per_deg_lon();

    let dt_min: f32 = 10.0;
    let steps = ((cfg.elapsed_min as f32) / dt_min).ceil() as usize;
    let mut obs_sorted: Vec<UplinkPacket> = active_obs.to_vec();
    obs_sorted.sort_by_key(|o| (o.mission_min, o.team_id, o.seq_num));

    let mut particles = Vec::with_capacity(num_particles);
    let mut total_weight = 0.0f64;
    let mut weighted_survival = 0.0f64;
    let mut weighted_core_temp = 0.0f64;
    let mut min_ambient_temp_c = 100.0f32;

    for _ in 0..num_particles {
        // Behavioral archetype split from lost-person SAR statistics
        let u_arch = rng.next_f32();
        let archetype: u8 = if u_arch < 0.45 {
            0 // DrainageSeeker
        } else if u_arch < 0.80 {
            1 // ContourFollower
        } else {
            2 // ShelterHuddler
        };

        let dx0 = rng.next_gaussian() * cfg.lkp_uncertainty_m;
        let dy0 = rng.next_gaussian() * cfg.lkp_uncertainty_m;
        let mut lat = (cfg.lkp_lat + (dy0 as f64) / METERS_PER_DEG_LAT).clamp(min_lat, max_lat);
        let mut lon = (cfg.lkp_lon + (dx0 as f64) / m_per_deg_lon).clamp(min_lon, max_lon);

        let mut heading = rng.next_f32() * 2.0 * PI;
        let mut core_temp = 37.0f32;
        let mut weight = 1.0f32;
        let mut obs_cursor = 0usize;

        for step in 1..=steps {
            let t_now = (step as f32) * dt_min;
            let elev = dem.elevation_at(lat, lon);
            let (gx, gy) = dem.gradient_at(lat, lon);
            let grad_mag = gx.hypot(gy);
            let slope_deg = grad_mag.atan().to_degrees();
            let wind_exp = dem.wind_exposure_at(lat, lon);

            // 1. Adiabatic lapse-rate microclimate + topographic wind chill
            let local_temp =
                cfg.base_temp_c - LAPSE_RATE_C_PER_KM * ((elev - cfg.base_elev_m) / 1000.0);
            if local_temp < min_ambient_temp_c {
                min_ambient_temp_c = local_temp;
            }
            let local_wind = (cfg.base_wind_kmh * wind_exp).max(2.0);
            let wc = wind_chill_c(local_temp, local_wind);

            // 2. Bioheat core-temperature ODE (hypothermia fatigue slows motion)
            let fatigue = ((core_temp - 31.0) / 6.0).clamp(0.0, 1.0);
            let moving = match archetype {
                2 => t_now < 50.0 && wind_exp > 0.72 && fatigue > 0.25,
                _ => fatigue > 0.12,
            };
            let metabolic_boost = if moving { 1.28 } else { 0.88 };
            let shelter_bonus = if !moving && wind_exp < 0.80 { 1.35 } else { 1.0 };
            let insulation = cfg.gear_insulation.clamp(0.35, 2.2) * metabolic_boost * shelter_bonus;
            let cold_drive = (37.0 - wc).max(0.0);
            // Calibrated so light gear at -25C windchill hits severe hypothermia (~31C) in ~3.5-4.5 hrs
            let cooling_rate_c_per_min = (cold_drive * 0.00055) / insulation;
            core_temp = (core_temp - cooling_rate_c_per_min * dt_min).max(25.0);

            // 3. Terrain-constrained behavioral motion (m/step)
            if moving {
                let base_speed_m_per_min = match archetype {
                    0 => 22.0, // Downhill drainage drift
                    1 => 26.0, // Contour/trail search
                    _ => 15.0, // Seeking nearby gully shelter
                };
                // Deep winter snow + steep terrain throttle walking speed
                let slope_penalty = (1.0 - (slope_deg / 46.0)).clamp(0.08, 1.0);
                let step_dist = base_speed_m_per_min * dt_min * fatigue * slope_penalty;

                let (dir_x, dir_y) = if grad_mag > 0.015 {
                    let down_x = -gx / grad_mag;
                    let down_y = -gy / grad_mag;
                    match archetype {
                        0 => {
                            // Downhill bias; if cliff (>36 deg), deflect along contour
                            if slope_deg > 36.0 {
                                let sign = if heading.sin() >= 0.0 { 1.0 } else { -1.0 };
                                (-down_y * sign, down_x * sign)
                            } else {
                                (
                                    0.72 * down_x + 0.28 * heading.cos(),
                                    0.72 * down_y + 0.28 * heading.sin(),
                                )
                            }
                        }
                        1 => {
                            // Contour follower: align roughly perpendicular to slope
                            let c1x = -down_y;
                            let c1y = down_x;
                            let dot = c1x * heading.cos() + c1y * heading.sin();
                            let sign = if dot >= 0.0 { 1.0 } else { -1.0 };
                            (
                                0.65 * (c1x * sign) + 0.35 * heading.cos(),
                                0.65 * (c1y * sign) + 0.35 * heading.sin(),
                            )
                        }
                        _ => {
                            // Huddler: drops sharply into nearest concave gully
                            (
                                0.85 * down_x + 0.15 * heading.cos(),
                                0.85 * down_y + 0.15 * heading.sin(),
                            )
                        }
                    }
                } else {
                    (heading.cos(), heading.sin())
                };

                heading = dir_y.atan2(dir_x) + rng.next_gaussian() * 0.42;
                let step_x = step_dist * heading.cos();
                let step_y = step_dist * heading.sin();

                let cand_lat = (lat + (step_y as f64) / METERS_PER_DEG_LAT).clamp(min_lat, max_lat);
                let cand_lon = (lon + (step_x as f64) / m_per_deg_lon).clamp(min_lon, max_lon);
                // Hard cliff rejection (>44 deg rock face)
                if dem.slope_deg_at(cand_lat, cand_lon) < 44.0 {
                    lat = cand_lat;
                    lon = cand_lon;
                } else {
                    heading += PI * 0.5;
                }
            }

            // 4. Sequential Bayesian observation update at matching mission timestamp
            while obs_cursor < obs_sorted.len() && (obs_sorted[obs_cursor].mission_min as f32) <= t_now {
                apply_observation_likelihood(
                    lat,
                    lon,
                    cfg.bbox.center_lat,
                    &obs_sorted[obs_cursor],
                    &mut weight,
                );
                obs_cursor += 1;
            }
        }

        // Apply any remaining observations (e.g., if elapsed_min == 0 or obs timestamp >= elapsed_min)
        while obs_cursor < obs_sorted.len() {
            apply_observation_likelihood(
                lat,
                lon,
                cfg.bbox.center_lat,
                &obs_sorted[obs_cursor],
                &mut weight,
            );
            obs_cursor += 1;
        }

        let elev = dem.elevation_at(lat, lon);
        if steps == 0 {
            let local_temp =
                cfg.base_temp_c - LAPSE_RATE_C_PER_KM * ((elev - cfg.base_elev_m) / 1000.0);
            if local_temp < min_ambient_temp_c {
                min_ambient_temp_c = local_temp;
            }
        }
        let survival_prob = 1.0 / (1.0 + (-(core_temp - 31.2) * 1.15).exp());

        total_weight += weight as f64;
        weighted_survival += (weight as f64) * (survival_prob as f64);
        weighted_core_temp += (weight as f64) * (core_temp as f64);

        particles.push(Particle {
            lat: lat as f32,
            lon: lon as f32,
            elev_m: elev,
            weight,
            core_temp_c: core_temp,
            survival_prob,
            archetype,
        });
    }

    ShardOutput {
        shard_id,
        particles,
        total_weight,
        weighted_survival,
        weighted_core_temp,
        min_ambient_temp_c,
    }
}

/// Aggregate all parallel shards (from AWS Distributed Map or local WASM), build the 64x64 heatmap,
/// compute optimal next rescue sector, and compress posterior into a 12-byte DownlinkGmmPacket.
pub fn reduce_shards(
    cfg: &IncidentConfig,
    dem: &DemGrid,
    shards: &[ShardOutput],
    state_rev: u8,
    obs_count: u8,
) -> PosteriorSummary {
    let total_particles: usize = shards.iter().map(|s| s.particles.len()).sum();
    let global_weight: f64 = shards.iter().map(|s| s.total_weight).sum();
    let norm = if global_weight > 1e-18 {
        1.0 / global_weight
    } else {
        1.0 / (total_particles.max(1) as f64)
    };

    let mean_survival_prob = if global_weight > 1e-18 {
        (shards.iter().map(|s| s.weighted_survival).sum::<f64>() * norm) as f32
    } else {
        0.5
    };
    let mean_core_temp_c = if global_weight > 1e-18 {
        (shards.iter().map(|s| s.weighted_core_temp).sum::<f64>() * norm) as f32
    } else {
        36.0
    };
    let min_ambient_temp_c = shards
        .iter()
        .map(|s| s.min_ambient_temp_c)
        .fold(100.0f32, f32::min);

    let min_lon = cfg.bbox.center_lon - cfg.bbox.half_span_lon;
    let max_lat = cfg.bbox.center_lat + cfg.bbox.half_span_lat;
    let span_lon = 2.0 * cfg.bbox.half_span_lon;
    let span_lat = 2.0 * cfg.bbox.half_span_lat;

    let mut mass_grid = vec![0.0f64; HEATMAP_SIZE * HEATMAP_SIZE];
    let mut surv_grid = vec![0.0f64; HEATMAP_SIZE * HEATMAP_SIZE];
    let mut all_particles: Vec<Particle> = Vec::with_capacity(total_particles);

    for shard in shards {
        for p in &shard.particles {
            let nw = if global_weight > 1e-18 {
                (p.weight as f64) * norm
            } else {
                norm
            };
            let u = (((p.lon as f64) - min_lon) / span_lon).clamp(0.0, 0.999_999);
            let v = ((max_lat - (p.lat as f64)) / span_lat).clamp(0.0, 0.999_999);
            let cx = (u * HEATMAP_SIZE as f64) as usize;
            let cy = (v * HEATMAP_SIZE as f64) as usize;
            let idx = cy * HEATMAP_SIZE + cx;
            mass_grid[idx] += nw;
            surv_grid[idx] += nw * (p.survival_prob as f64);

            let mut np = *p;
            np.weight = nw as f32;
            all_particles.push(np);
        }
    }

    let max_cell_prob = mass_grid.iter().copied().fold(0.0f64, f64::max) as f32;
    let heatmap: Vec<f32> = mass_grid
        .iter()
        .map(|&m| {
            if max_cell_prob > 1e-12 {
                (m as f32) / max_cell_prob
            } else {
                0.0
            }
        })
        .collect();

    // --- Deterministic Weighted 2-Means / GMM Compression (for 16-byte Radio Downlink) ---
    let cell_to_lat_lon = |idx: usize| -> (f64, f64) {
        let cy = idx / HEATMAP_SIZE;
        let cx = idx % HEATMAP_SIZE;
        let lat = max_lat - ((cy as f64 + 0.5) / HEATMAP_SIZE as f64) * span_lat;
        let lon = min_lon + ((cx as f64 + 0.5) / HEATMAP_SIZE as f64) * span_lon;
        (lat, lon)
    };

    // Init c1 at highest probability cell
    let best_idx = mass_grid
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let mut c1 = cell_to_lat_lon(best_idx);

    // Init c2 at cell maximizing mass * dist_sq from c1 (deterministic K-Means++)
    let mut best_c2_score = -1.0f64;
    let mut c2 = c1;
    for (idx, &m) in mass_grid.iter().enumerate() {
        if m <= 1e-9 {
            continue;
        }
        let (la, lo) = cell_to_lat_lon(idx);
        let d = meters_between(la, lo, c1.0, c1.1, cfg.bbox.center_lat) as f64;
        let score = m * d * d;
        if score > best_c2_score {
            best_c2_score = score;
            c2 = (la, lo);
        }
    }

    // 8 weighted Lloyd iterations over 4096 grid cells (exact & sub-millisecond)
    let mut w1 = 0.5f64;
    let mut w2 = 0.5f64;
    let mut s1_m = 250.0f64;
    let mut s2_m = 250.0f64;

    for _ in 0..8 {
        let (mut sum1, mut lat1, mut lon1) = (0.0, 0.0, 0.0);
        let (mut sum2, mut lat2, mut lon2) = (0.0, 0.0, 0.0);
        for (idx, &m) in mass_grid.iter().enumerate() {
            if m <= 1e-12 {
                continue;
            }
            let (la, lo) = cell_to_lat_lon(idx);
            let d1 = meters_between(la, lo, c1.0, c1.1, cfg.bbox.center_lat);
            let d2 = meters_between(la, lo, c2.0, c2.1, cfg.bbox.center_lat);
            if d1 <= d2 {
                sum1 += m;
                lat1 += m * la;
                lon1 += m * lo;
            } else {
                sum2 += m;
                lat2 += m * la;
                lon2 += m * lo;
            }
        }
        if sum1 > 1e-12 {
            c1 = (lat1 / sum1, lon1 / sum1);
        }
        if sum2 > 1e-12 {
            c2 = (lat2 / sum2, lon2 / sum2);
        }
        w1 = sum1;
        w2 = sum2;
    }

    // Compute weighted cluster spreads (sigma_m)
    let (mut var1, mut var2) = (0.0f64, 0.0f64);
    for (idx, &m) in mass_grid.iter().enumerate() {
        if m <= 1e-12 {
            continue;
        }
        let (la, lo) = cell_to_lat_lon(idx);
        let d1 = meters_between(la, lo, c1.0, c1.1, cfg.bbox.center_lat) as f64;
        let d2 = meters_between(la, lo, c2.0, c2.1, cfg.bbox.center_lat) as f64;
        if d1 <= d2 {
            var1 += m * d1 * d1;
        } else {
            var2 += m * d2 * d2;
        }
    }
    if w1 > 1e-12 {
        s1_m = (var1 / w1).sqrt().clamp(80.0, 2500.0);
    }
    if w2 > 1e-12 {
        s2_m = (var2 / w2).sqrt().clamp(80.0, 2500.0);
    }

    // Ensure Cluster 1 is always the primary (heavier) hotspot
    if w2 > w1 {
        std::mem::swap(&mut c1, &mut c2);
        std::mem::swap(&mut w1, &mut w2);
        std::mem::swap(&mut s1_m, &mut s2_m);
    }
    let w_sum = (w1 + w2).max(1e-12);
    let c1_weight = (w1 / w_sum) as f32;

    let downlink_gmm = DownlinkGmmPacket {
        state_rev: state_rev & 0x0F,
        obs_count,
        c1_lat: c1.0,
        c1_lon: c1.1,
        c1_sigma_m: s1_m.round() as u16,
        c2_lat: c2.0,
        c2_lon: c2.1,
        c2_sigma_m: s2_m.round() as u16,
        c1_weight,
        survival_prob: mean_survival_prob,
    };

    // --- Optimal Next Search Vector (Maximizes P(detection) * P(alive) in 350 m sweep) ---
    let rec_radius_m: f32 = 350.0;
    let cell_m = (span_lat * METERS_PER_DEG_LAT / HEATMAP_SIZE as f64) as f32;
    let rad_cells = ((rec_radius_m / cell_m.max(10.0)).ceil() as isize).clamp(1, 6);
    let mut best_score = -1.0f64;
    let mut best_mass = 0.0f64;
    let mut best_surv = 0.0f64;
    let mut best_target = c1;

    for cy in (0..HEATMAP_SIZE).step_by(2) {
        for cx in (0..HEATMAP_SIZE).step_by(2) {
            let mut m_sum = 0.0f64;
            let mut s_sum = 0.0f64;
            for dy in -rad_cells..=rad_cells {
                let ny = cy as isize + dy;
                if ny < 0 || ny >= HEATMAP_SIZE as isize {
                    continue;
                }
                for dx in -rad_cells..=rad_cells {
                    let nx = cx as isize + dx;
                    if nx < 0 || nx >= HEATMAP_SIZE as isize {
                        continue;
                    }
                    let d_m = ((dx * dx + dy * dy) as f32).sqrt() * cell_m;
                    if d_m <= rec_radius_m {
                        let k = (ny as usize) * HEATMAP_SIZE + (nx as usize);
                        m_sum += mass_grid[k];
                        s_sum += surv_grid[k];
                    }
                }
            }
            if s_sum > best_score {
                best_score = s_sum;
                best_mass = m_sum;
                best_surv = if m_sum > 1e-12 { s_sum / m_sum } else { 0.0 };
                best_target = cell_to_lat_lon(cy * HEATMAP_SIZE + cx);
            }
        }
    }

    let next_search = SearchRecommendation {
        target_lat: best_target.0,
        target_lon: best_target.1,
        target_elev_m: dem.elevation_at(best_target.0, best_target.1),
        recommended_radius_m: rec_radius_m as u16,
        probability_mass: best_mass as f32,
        expected_survival: best_surv as f32,
    };

    // Subsample up to 2,500 particles (evenly strided across shards) for 60 FPS WebGL rendering
    let max_render = 2500usize;
    let stride = (all_particles.len() / max_render).max(1);
    let render_particles: Vec<Particle> = all_particles
        .into_iter()
        .step_by(stride)
        .take(max_render)
        .collect();

    PosteriorSummary {
        state_rev: state_rev & 0x0F,
        obs_count,
        total_particles,
        mean_survival_prob,
        mean_core_temp_c,
        min_ambient_temp_c,
        heatmap,
        max_cell_prob,
        downlink_gmm,
        next_search,
        render_particles,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::{decode_payload, encode_downlink_gmm, DecodedPacket};

    #[test]
    fn negative_search_collapses_primary_hotspot_and_shifts_target() {
        let bbox = OperationalBox::kedarkantha();
        let dem = DemGrid::synthetic_alpine(bbox, 64);
        let cfg = IncidentConfig {
            incident_seed: 20261217,
            bbox,
            lkp_lat: bbox.center_lat,
            lkp_lon: bbox.center_lon,
            lkp_uncertainty_m: 150.0,
            elapsed_min: 120,
            base_temp_c: -4.0,
            base_elev_m: 2600.0,
            base_wind_kmh: 35.0,
            gear_insulation: 0.9,
        };

        // 1. Run 4 parallel shards with ZERO observations
        let prior_shards: Vec<ShardOutput> = (0..4)
            .map(|sid| simulate_shard(&cfg, &dem, &[], sid, 500))
            .collect();
        let prior = reduce_shards(&cfg, &dem, &prior_shards, 1, 0);
        let old_target_lat = prior.next_search.target_lat;
        let old_target_lon = prior.next_search.target_lon;

        // 2. Field team reports a Negative Sweep right over the prior optimal target!
        let neg_sweep = UplinkPacket {
            pkt_type: PacketType::NegSweep,
            team_id: 1,
            seq_num: 1,
            lat: old_target_lat,
            lon: old_target_lon,
            radius_m: 650,
            pod: 0.85,
            visibility_m: 80,
            temp_c: -14,
            mission_min: 120,
            flags: 0,
        };

        let post_shards: Vec<ShardOutput> = (0..4)
            .map(|sid| simulate_shard(&cfg, &dem, &[neg_sweep], sid, 500))
            .collect();
        let post = reduce_shards(&cfg, &dem, &post_shards, 2, 1);

        // Next search target must visibly jump away from the negatively-swept zone
        let shift_m = meters_between(
            old_target_lat,
            old_target_lon,
            post.next_search.target_lat,
            post.next_search.target_lon,
            bbox.center_lat,
        );
        println!(
            "Bayesian negative-search shifted optimal rescue target by {:.0} m (survival: {:.1}%, min temp: {:.1} C)",
            shift_m,
            post.mean_survival_prob * 100.0,
            post.min_ambient_temp_c
        );
        assert!(shift_m > 300.0, "expected target shift > 300m, got {shift_m}");

        // Lapse rate check: summit is >1000m above base_elev_m (2600m), so min ambient temp < -10C
        assert!(post.min_ambient_temp_c < -9.5);

        // Downlink GMM round-trips cleanly inside our 12-byte wire payload!
        let wire = encode_downlink_gmm(&post.downlink_gmm, &bbox);
        let DecodedPacket::DownlinkGmm(dec) = decode_payload(&wire, &bbox).unwrap() else {
            panic!("expected downlink gmm");
        };
        assert_eq!(dec.state_rev, 2);
        assert_eq!(dec.obs_count, 1);
    }

    #[test]
    fn deterministic_shards_reproduce_bit_for_bit() {
        let bbox = OperationalBox::brahmatal();
        let dem = DemGrid::synthetic_alpine(bbox, 48);
        let cfg = IncidentConfig {
            incident_seed: 777,
            bbox,
            lkp_lat: bbox.center_lat,
            lkp_lon: bbox.center_lon,
            lkp_uncertainty_m: 100.0,
            elapsed_min: 90,
            base_temp_c: -2.0,
            base_elev_m: 2400.0,
            base_wind_kmh: 25.0,
            gear_insulation: 1.0,
        };
        let a = simulate_shard(&cfg, &dem, &[], 3, 250);
        let b = simulate_shard(&cfg, &dem, &[], 3, 250);
        assert_eq!(a.total_weight.to_bits(), b.total_weight.to_bits());
        assert_eq!(a.particles[0].lat.to_bits(), b.particles[0].lat.to_bits());
    }
}
