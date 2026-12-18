use std::f32::consts::PI;

use serde::{Deserialize, Serialize};

use crate::codec::{decode_payload, DecodedPacket, OperationalBox, FRAME_LEN};
use crate::rs_fec::{decode_frame, encode_frame};

// --- Immutable WHITEOUT-16 AIR Acoustic Layer Constants ---
// 16 orthogonal tones strictly inside 750..2250 Hz (analog FM walkie-talkie sweet spot)
pub const TONE_BASE_HZ: f32 = 750.0;
pub const TONE_STEP_HZ: f32 = 100.0;
pub const NUM_TONES: usize = 16;

// Wakeup pilot opens cheap walkie-talkie squelch / settles AGC before Byte 0
pub const PILOT_FREQ_HZ: f32 = 1500.0;
pub const PILOT_MS: f32 = 200.0;
pub const PILOT_GAP_MS: f32 = 20.0;

// 30 ms active tone (centered 20 ms Goertzel window -> df*T = 100*0.02 = 2.0 exact cycles!)
// + 10 ms echo guard interval = 40 ms/symbol (exact multiple of 5 ms search hop)
pub const SYMBOL_ACTIVE_MS: f32 = 30.0;
pub const SYMBOL_GUARD_MS: f32 = 10.0;
pub const SYMBOL_TOTAL_MS: f32 = SYMBOL_ACTIVE_MS + SYMBOL_GUARD_MS;
pub const GOERTZEL_WINDOW_MS: f32 = 20.0;
pub const RAMP_MS: f32 = 2.5;

pub const PREAMBLE_TONES: [u8; 4] = [0, 15, 5, 10]; // 750, 2250, 1250, 1750 Hz
pub const DATA_SYMBOLS: usize = FRAME_LEN * 2; // 48 nibbles = 24 bytes
pub const TOTAL_SYMBOLS: usize = PREAMBLE_TONES.len() + DATA_SYMBOLS; // 52 symbols

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DemodReport {
    pub packet: DecodedPacket,
    pub raw_rx_bytes: [u8; FRAME_LEN],
    pub corrected_bytes: [u8; FRAME_LEN],
    pub errors_corrected: usize,
    pub error_positions: Vec<usize>,
    pub estimated_snr_db: f32,
    pub preamble_confidence: f32,
    pub frame_start_sample: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DemodError {
    BufferTooShort,
    NoPreambleDetected,
    DecodeFailed,
}

#[inline]
pub fn tone_freq(sym: u8) -> f32 {
    TONE_BASE_HZ + (sym as f32) * TONE_STEP_HZ
}

/// Convert a 12-byte payload -> 24-byte whitened RS(24,12) frame -> 16-FSK PCM audio [-1.0, 1.0].
pub fn modulate_payload(payload: &[u8; 12], sample_rate: f32) -> Vec<f32> {
    let frame = encode_frame(payload);
    modulate_raw_frame(&frame, sample_rate)
}

/// Modulate an already-encoded 24-byte frame into PCM audio (sample-rate agnostic).
pub fn modulate_raw_frame(frame: &[u8; FRAME_LEN], sample_rate: f32) -> Vec<f32> {
    let pilot_samples = ((PILOT_MS / 1000.0) * sample_rate).round() as usize;
    let gap_samples = ((PILOT_GAP_MS / 1000.0) * sample_rate).round() as usize;
    let active_samples = ((SYMBOL_ACTIVE_MS / 1000.0) * sample_rate).round() as usize;
    let guard_samples = ((SYMBOL_GUARD_MS / 1000.0) * sample_rate).round() as usize;
    let ramp_samples = ((RAMP_MS / 1000.0) * sample_rate).round() as usize;

    let total_samples =
        pilot_samples + gap_samples + TOTAL_SYMBOLS * (active_samples + guard_samples);
    let mut out = Vec::with_capacity(total_samples);

    // 1. 200 ms Squelch Wakeup Pilot (1500 Hz)
    append_tone(&mut out, PILOT_FREQ_HZ, sample_rate, pilot_samples, ramp_samples, 0.75);
    out.resize(out.len() + gap_samples, 0.0);

    // 2. 4-symbol Sync Preamble
    for &sym in &PREAMBLE_TONES {
        append_tone(&mut out, tone_freq(sym), sample_rate, active_samples, ramp_samples, 0.85);
        out.resize(out.len() + guard_samples, 0.0);
    }

    // 3. 48 Data Symbols (high nibble, then low nibble — adjacent nibbles minimize burst expansion)
    for &byte in frame {
        let hi = (byte >> 4) & 0x0F;
        let lo = byte & 0x0F;
        append_tone(&mut out, tone_freq(hi), sample_rate, active_samples, ramp_samples, 0.85);
        out.resize(out.len() + guard_samples, 0.0);
        append_tone(&mut out, tone_freq(lo), sample_rate, active_samples, ramp_samples, 0.85);
        out.resize(out.len() + guard_samples, 0.0);
    }

    out
}

fn append_tone(
    buf: &mut Vec<f32>,
    freq_hz: f32,
    sample_rate: f32,
    len: usize,
    ramp: usize,
    amp: f32,
) {
    let omega = 2.0 * PI * freq_hz / sample_rate;
    let r = ramp.min(len / 2);
    for n in 0..len {
        let env = if n < r {
            0.5 * (1.0 - (PI * (n as f32) / (r as f32)).cos())
        } else if n >= len - r {
            let k = len - 1 - n;
            0.5 * (1.0 - (PI * (k as f32) / (r as f32)).cos())
        } else {
            1.0
        };
        buf.push(amp * env * (omega * (n as f32)).sin());
    }
}

/// Normalized Goertzel DFT bin power at `freq_hz` over `samples`.
#[inline]
pub fn goertzel_power(samples: &[f32], freq_hz: f32, sample_rate: f32) -> f32 {
    let n = samples.len() as f32;
    if n <= 0.0 {
        return 0.0;
    }
    let omega = 2.0 * PI * freq_hz / sample_rate;
    let coeff = 2.0 * omega.cos();
    let (mut s1, mut s2) = (0.0f32, 0.0f32);
    for &x in samples {
        let s0 = x + coeff * s1 - s2;
        s2 = s1;
        s1 = s0;
    }
    let power = s1 * s1 + s2 * s2 - coeff * s1 * s2;
    (power / (n * n)).max(0.0)
}

fn tone_energies(window: &[f32], sample_rate: f32) -> [f32; NUM_TONES] {
    let mut e = [0.0f32; NUM_TONES];
    for k in 0..NUM_TONES {
        e[k] = goertzel_power(window, tone_freq(k as u8), sample_rate);
    }
    e
}

/// Demodulate a WHITEOUT-16 AIR packet from raw PCM audio (works at 44.1k, 48k, etc.).
pub fn demodulate_audio(
    samples: &[f32],
    sample_rate: f32,
    bbox: &OperationalBox,
) -> Result<DemodReport, DemodError> {
    let sym_samples = ((SYMBOL_TOTAL_MS / 1000.0) * sample_rate).round() as usize;
    let win_samples = ((GOERTZEL_WINDOW_MS / 1000.0) * sample_rate).round() as usize;
    let inner_offset = (((SYMBOL_ACTIVE_MS - GOERTZEL_WINDOW_MS) * 0.5 / 1000.0) * sample_rate)
        .round() as usize;
    let frame_body_samples = TOTAL_SYMBOLS * sym_samples;

    if samples.len() < frame_body_samples {
        return Err(DemodError::BufferTooShort);
    }

    // 1. Coarse 5 ms spectrogram grid across the buffer (1 symbol = exactly 8 hops)
    let hop_samples = ((0.005 * sample_rate).round() as usize).max(1);
    let sym_hops = 8usize;
    let max_start = samples.len() - frame_body_samples;
    let num_hops = ((samples.len() - win_samples) / hop_samples) + 1;

    let mut grid: Vec<[f32; NUM_TONES]> = Vec::with_capacity(num_hops);
    for h in 0..num_hops {
        let idx = h * hop_samples;
        if idx + win_samples <= samples.len() {
            grid.push(tone_energies(&samples[idx..idx + win_samples], sample_rate));
        }
    }

    // 2. Score every coarse hop for the 4-symbol preamble [0, 15, 5, 10]
    let max_cand_hop = (max_start / hop_samples).min(grid.len().saturating_sub(3 * sym_hops + 1));
    let mut scores: Vec<(f32, usize)> = Vec::with_capacity(max_cand_hop + 1);

    for h in 0..=max_cand_hop {
        let mut ratio_sum = 0.0f32;
        let mut energy_sum = 0.0f32;
        for (p_idx, &expected_tone) in PREAMBLE_TONES.iter().enumerate() {
            let row = &grid[h + p_idx * sym_hops];
            let total: f32 = row.iter().sum();
            energy_sum += total;
            if total > 1e-9 {
                ratio_sum += row[expected_tone as usize] / total;
            }
        }
        let avg_ratio = ratio_sum * 0.25;
        if energy_sum > 1e-7 && avg_ratio > 0.22 {
            scores.push((avg_ratio, h * hop_samples));
        }
    }

    if scores.is_empty() {
        return Err(DemodError::NoPreambleDetected);
    }

    // Sort descending and pick up to 4 non-overlapping peak regions
    scores.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let min_sep = ((0.15 * sample_rate) as usize).max(1);
    let mut peaks: Vec<(f32, usize)> = Vec::new();
    for &(sc, off) in &scores {
        if peaks.iter().all(|&(_, p_off)| off.abs_diff(p_off) > min_sep) {
            peaks.push((sc, off));
            if peaks.len() >= 4 {
                break;
            }
        }
    }

    // 3. Fine 1 ms alignment around each peak, attempt RS(24,12) + CRC-8 decode
    let fine_step = ((0.001 * sample_rate).round() as usize).max(1);
    let fine_radius = (0.012 * sample_rate).round() as usize;

    for &(_, coarse_off) in &peaks {
        // coarse_off corresponds to the Goertzel window start; symbol start is shifted by -inner_offset
        let approx_sym_start = coarse_off.saturating_sub(inner_offset);
        let lo = approx_sym_start.saturating_sub(fine_radius);
        let hi = (approx_sym_start + fine_radius).min(max_start);

        let mut best_fine = approx_sym_start.min(max_start);
        let mut best_score = -1.0f32;

        let mut off = lo;
        while off <= hi {
            let mut rsum = 0.0f32;
            for (p_idx, &expected_tone) in PREAMBLE_TONES.iter().enumerate() {
                let w_start = off + p_idx * sym_samples + inner_offset;
                if w_start + win_samples > samples.len() {
                    break;
                }
                let e = tone_energies(&samples[w_start..w_start + win_samples], sample_rate);
                let total: f32 = e.iter().sum();
                if total > 1e-9 {
                    rsum += e[expected_tone as usize] / total;
                }
            }
            let sc = rsum * 0.25;
            if sc > best_score {
                best_score = sc;
                best_fine = off;
            }
            off += fine_step;
        }

        if let Some(report) = try_slice_and_decode(
            samples,
            sample_rate,
            best_fine,
            sym_samples,
            inner_offset,
            win_samples,
            best_score,
            bbox,
        ) {
            return Ok(report);
        }
    }

    Err(DemodError::DecodeFailed)
}

#[allow(clippy::too_many_arguments)]
fn try_slice_and_decode(
    samples: &[f32],
    sample_rate: f32,
    frame_start: usize,
    sym_samples: usize,
    inner_offset: usize,
    win_samples: usize,
    preamble_confidence: f32,
    bbox: &OperationalBox,
) -> Option<DemodReport> {
    let mut rx_bytes = [0u8; FRAME_LEN];
    let mut sig_power_sum = 0.0f32;
    let mut noise_power_sum = 0.0f32;

    for byte_idx in 0..FRAME_LEN {
        let mut nibbles = [0u8; 2];
        for half in 0..2 {
            let sym_idx = PREAMBLE_TONES.len() + byte_idx * 2 + half;
            let w_start = frame_start + sym_idx * sym_samples + inner_offset;
            if w_start + win_samples > samples.len() {
                return None;
            }
            let energies = tone_energies(&samples[w_start..w_start + win_samples], sample_rate);
            let mut best_k = 0usize;
            let mut best_e = -1.0f32;
            let mut sum_e = 0.0f32;
            for (k, &ek) in energies.iter().enumerate() {
                sum_e += ek;
                if ek > best_e {
                    best_e = ek;
                    best_k = k;
                }
            }
            nibbles[half] = best_k as u8;
            sig_power_sum += best_e;
            noise_power_sum += (sum_e - best_e).max(1e-12) / ((NUM_TONES - 1) as f32);
        }
        rx_bytes[byte_idx] = (nibbles[0] << 4) | (nibbles[1] & 0x0F);
    }

    let fec = decode_frame(&rx_bytes).ok()?;
    let packet = decode_payload(&fec.payload, bbox).ok()?;
    let snr_linear = sig_power_sum / noise_power_sum.max(1e-12);
    let estimated_snr_db = 10.0 * snr_linear.max(1e-6).log10();

    Some(DemodReport {
        packet,
        raw_rx_bytes: rx_bytes,
        corrected_bytes: fec.corrected_frame,
        errors_corrected: fec.errors_corrected,
        error_positions: fec.error_positions,
        estimated_snr_db,
        preamble_confidence,
        frame_start_sample: frame_start,
    })
}

// --- Physics-Accurate Analog FM Walkie-Talkie Torture Channel Simulator ---

struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Biquad {
    fn butterworth_lpf(fc: f32, sr: f32) -> Self {
        let w0 = 2.0 * PI * fc / sr;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * std::f32::consts::FRAC_1_SQRT_2);
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 - cos_w0) * 0.5) / a0,
            b1: (1.0 - cos_w0) / a0,
            b2: ((1.0 - cos_w0) * 0.5) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn butterworth_hpf(fc: f32, sr: f32) -> Self {
        let w0 = 2.0 * PI * fc / sr;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * std::f32::consts::FRAC_1_SQRT_2);
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 + cos_w0) * 0.5) / a0,
            b1: (-(1.0 + cos_w0)) / a0,
            b2: ((1.0 + cos_w0) * 0.5) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// Deterministic Xorshift64 + Box-Muller Gaussian PRNG (zero external crate deps)
struct FastRng(u64);

impl FastRng {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 + 1.0) / ((1u64 << 24) as f32 + 1.0)
    }

    fn next_gaussian(&mut self) -> f32 {
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}

/// Simulate an analog FM walkie-talkie channel:
/// 300-3000 Hz voice bandpass + soft mic limiter + AWGN static + optional wind-slap burst dropout.
pub fn simulate_fm_channel(
    input: &[f32],
    sample_rate: f32,
    snr_db: f32,
    dropout_start_ms: Option<f32>,
    dropout_duration_ms: f32,
    seed: u64,
) -> Vec<f32> {
    let mut hpf = Biquad::butterworth_hpf(300.0, sample_rate);
    let mut lpf = Biquad::butterworth_lpf(3000.0, sample_rate);
    let mut rng = FastRng::new(seed);

    // Measure input RMS on active signal
    let mean_sq = input.iter().map(|&x| x * x).sum::<f32>() / (input.len().max(1) as f32);
    let sig_rms = mean_sq.sqrt().max(1e-5);
    let noise_rms = sig_rms * 10.0f32.powf(-snr_db / 20.0);

    let drop_range = dropout_start_ms.map(|start_ms| {
        let s = ((start_ms / 1000.0) * sample_rate) as usize;
        let e = s + ((dropout_duration_ms / 1000.0) * sample_rate) as usize;
        (s, e)
    });

    let mut out = Vec::with_capacity(input.len());
    for (idx, &x) in input.iter().enumerate() {
        let mut v = x;
        // Inject wind-slap dropout / loud static burst inside requested window
        if let Some((s, e)) = drop_range {
            if idx >= s && idx < e {
                v = rng.next_gaussian() * sig_rms * 2.5;
            }
        }
        // Soft analog FM mic limiter
        let driven = (v * 1.4).tanh() / 1.4_f32.tanh();
        // Add FM discriminator static
        let noisy = driven + rng.next_gaussian() * noise_rms;
        // Pass through 300-3000 Hz FM voice bandpass
        let bp = lpf.process(hpf.process(noisy));
        out.push(bp.clamp(-1.0, 1.0));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::{encode_downlink_gmm, encode_uplink, DownlinkGmmPacket, PacketType, UplinkPacket};

    fn sample_uplink(bbox: &OperationalBox) -> UplinkPacket {
        UplinkPacket {
            pkt_type: PacketType::NegSweep,
            team_id: 2,
            seq_num: 17,
            lat: bbox.center_lat + 0.0123,
            lon: bbox.center_lon - 0.0089,
            radius_m: 420,
            pod: 0.55,
            visibility_m: 40,
            temp_c: -16,
            mission_min: 145,
            flags: 0b0101,
        }
    }

    #[test]
    fn mod_demod_clean_48khz_roundtrip() {
        let bbox = OperationalBox::kedarkantha();
        let pkt = sample_uplink(&bbox);
        let payload = encode_uplink(&pkt, &bbox);
        let audio = modulate_payload(&payload, 48_000.0);

        let report = demodulate_audio(&audio, 48_000.0, &bbox).unwrap();
        assert_eq!(report.errors_corrected, 0);
        let DecodedPacket::Uplink(dec) = report.packet else {
            panic!("expected uplink");
        };
        assert_eq!(dec.team_id, pkt.team_id);
        assert_eq!(dec.seq_num, pkt.seq_num);
        assert!((dec.lat - pkt.lat).abs() < 0.00003);
        assert!((dec.lon - pkt.lon).abs() < 0.00003);
    }

    #[test]
    fn mod_demod_44100hz_mobile_downlink_gmm() {
        let bbox = OperationalBox::from_center(32.3160, 77.1570, 10.24);
        let gmm = DownlinkGmmPacket {
            state_rev: 5,
            obs_count: 9,
            c1_lat: 32.3201,
            c1_lon: 77.1612,
            c1_sigma_m: 310,
            c2_lat: 32.3110,
            c2_lon: 77.1522,
            c2_sigma_m: 450,
            c1_weight: 0.67,
            survival_prob: 0.80,
        };
        let payload = encode_downlink_gmm(&gmm, &bbox);
        let mut audio = vec![0.0f32; 11_025]; // 250 ms leading silence
        audio.extend(modulate_payload(&payload, 44_100.0));
        audio.extend(vec![0.0f32; 8_820]); // 200 ms trailing silence

        let report = demodulate_audio(&audio, 44_100.0, &bbox).unwrap();
        assert_eq!(report.errors_corrected, 0);
        let DecodedPacket::DownlinkGmm(dec) = report.packet else {
            panic!("expected downlink gmm");
        };
        assert_eq!(dec.state_rev, 5);
        assert_eq!(dec.obs_count, 9);
        assert!((dec.c1_lat - gmm.c1_lat).abs() < 0.00003);
    }

    #[test]
    fn survives_fm_bandpass_and_heavy_blizzard_static() {
        let bbox = OperationalBox::brahmatal();
        let pkt = sample_uplink(&bbox);
        let payload = encode_uplink(&pkt, &bbox);

        let mut audio = vec![0.0f32; 17_640]; // 367.5 ms arbitrary leading offset
        audio.extend(modulate_payload(&payload, 48_000.0));
        audio.extend(vec![0.0f32; 9_600]);

        // Brutal analog FM 300-3000 Hz bandpass + 0 dB heavy radio static
        let tortured = simulate_fm_channel(&audio, 48_000.0, 0.0, None, 0.0, 42);
        let report = demodulate_audio(&tortured, 48_000.0, &bbox).unwrap();
        let DecodedPacket::Uplink(dec) = report.packet else {
            panic!("expected uplink");
        };
        assert_eq!(dec.seq_num, pkt.seq_num);
        assert!((dec.lat - pkt.lat).abs() < 0.00003);
    }

    #[test]
    fn survives_220ms_wind_gust_burst_via_reed_solomon_healing() {
        let bbox = OperationalBox::kedarkantha();
        let pkt = sample_uplink(&bbox);
        let payload = encode_uplink(&pkt, &bbox);

        let mut audio = vec![0.0f32; 9_600]; // 200 ms lead-in
        audio.extend(modulate_payload(&payload, 48_000.0));
        audio.extend(vec![0.0f32; 9_600]);

        // Blast a 220 ms wind-slap burst straight through the middle of the data payload (at 1150 ms)
        let tortured = simulate_fm_channel(&audio, 48_000.0, 8.0, Some(1150.0), 220.0, 99);
        let report = demodulate_audio(&tortured, 48_000.0, &bbox).unwrap();
        println!(
            "Wind-gust test healed {} corrupted bytes at positions {:?} (SNR: {:.1} dB)",
            report.errors_corrected, report.error_positions, report.estimated_snr_db
        );
        assert!(report.errors_corrected >= 2, "expected wind gust to corrupt >= 2 bytes");
        assert!(report.errors_corrected <= 6);
        let DecodedPacket::Uplink(dec) = report.packet else {
            panic!("expected uplink");
        };
        assert_eq!(dec.team_id, pkt.team_id);
        assert_eq!(dec.seq_num, pkt.seq_num);
        assert!((dec.lat - pkt.lat).abs() < 0.00003);
    }
}
