use serde::{Deserialize, Serialize};

pub const PROTOCOL_VERSION: u8 = 1;
pub const PAYLOAD_LEN: usize = 12;
pub const PARITY_LEN: usize = 12;
pub const FRAME_LEN: usize = PAYLOAD_LEN + PARITY_LEN; // 24 bytes total

/// Dynamic operational bounding box agreed at incident/pre-trek creation.
/// Costs 0 extra bytes on the wire while giving ~2.5 m precision inside any
/// 10.24 km x 10.24 km box anywhere on Earth.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OperationalBox {
    pub center_lat: f64,
    pub center_lon: f64,
    pub half_span_lat: f64,
    pub half_span_lon: f64,
}

impl OperationalBox {
    /// Build a square operational box of `span_km x span_km` around any GPS point.
    pub fn from_center(center_lat: f64, center_lon: f64, span_km: f64) -> Self {
        const KM_PER_DEG_LAT: f64 = 111.32;
        let half_km = (span_km.max(0.5)) * 0.5;
        let half_span_lat = half_km / KM_PER_DEG_LAT;
        let cos_lat = center_lat.to_radians().cos().abs().max(0.05);
        let half_span_lon = half_km / (KM_PER_DEG_LAT * cos_lat);
        Self {
            center_lat,
            center_lon,
            half_span_lat,
            half_span_lon,
        }
    }

    /// Convenience offline default preset: Kedarkantha Summit, Uttarakhand (3,811 m)
    pub fn kedarkantha() -> Self {
        Self::from_center(31.0225, 78.1719, 10.24)
    }

    /// Convenience preset: Brahmatal Top, Uttarakhand (3,734 m)
    pub fn brahmatal() -> Self {
        Self::from_center(30.1844, 79.5913, 10.24)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum PacketType {
    NegSweep = 0,
    Clue = 1,
    Sos = 2,
    DownlinkGmm = 3,
}

impl PacketType {
    pub fn from_u8(v: u8) -> Self {
        match v & 0x03 {
            0 => Self::NegSweep,
            1 => Self::Clue,
            2 => Self::Sos,
            _ => Self::DownlinkGmm,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct UplinkPacket {
    pub pkt_type: PacketType, // NegSweep | Clue | Sos
    pub team_id: u8,          // 0..15
    pub seq_num: u8,          // 0..255 (CRDT idempotency key with team_id)
    pub lat: f64,
    pub lon: f64,
    pub radius_m: u16,        // 0..2550 m (10 m step)
    pub pod: f32,             // 0.0..1.0 Probability of Detection
    pub visibility_m: u16,    // 0..1275 m (5 m step)
    pub temp_c: i8,           // -50..+77 C
    pub mission_min: u16,     // 0..4095 min since incident start
    pub flags: u8,            // bit0: low_batt, bit1: injured, bit2: high_wind, bit3: relayed
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DownlinkGmmPacket {
    pub state_rev: u8,        // 0..15 (posterior revision mod 16)
    pub obs_count: u8,        // 0..255 observations folded
    pub c1_lat: f64,          // Primary hotspot lat
    pub c1_lon: f64,          // Primary hotspot lon
    pub c1_sigma_m: u16,      // Primary spread radius (0..2550 m)
    pub c2_lat: f64,          // Secondary hotspot lat
    pub c2_lon: f64,          // Secondary hotspot lon
    pub c2_sigma_m: u16,      // Secondary spread radius (0..2550 m)
    pub c1_weight: f32,       // 0.0..1.0 relative mass in Cluster 1
    pub survival_prob: f32,   // 0.0..1.0 bioheat survival probability
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum DecodedPacket {
    Uplink(UplinkPacket),
    DownlinkGmm(DownlinkGmmPacket),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodecError {
    CrcMismatch { expected: u8, got: u8 },
    UnsupportedVersion(u8),
}

/// CRC-8/CCITT (poly 0x07, init 0x00)
pub fn crc8(data: &[u8]) -> u8 {
    let mut crc: u8 = 0x00;
    for &b in data {
        crc ^= b;
        for _ in 0..8 {
            if (crc & 0x80) != 0 {
                crc = (crc << 1) ^ 0x07;
            } else {
                crc <<= 1;
            }
        }
    }
    crc
}

pub fn quantize_coord(val: f64, center: f64, half_span: f64) -> u16 {
    let norm = ((val - (center - half_span)) / (2.0 * half_span)).clamp(0.0, 1.0);
    (norm * 4095.0).round() as u16
}

pub fn dequantize_coord(q: u16, center: f64, half_span: f64) -> f64 {
    let norm = (q.min(4095) as f64) / 4095.0;
    (center - half_span) + norm * (2.0 * half_span)
}

fn pack_lat_lon(lat: f64, lon: f64, bbox: &OperationalBox) -> [u8; 3] {
    let qlat = quantize_coord(lat, bbox.center_lat, bbox.half_span_lat);
    let qlon = quantize_coord(lon, bbox.center_lon, bbox.half_span_lon);
    [
        (qlat >> 4) as u8,
        (((qlat & 0x0F) << 4) | ((qlon >> 8) & 0x0F)) as u8,
        (qlon & 0xFF) as u8,
    ]
}

fn unpack_lat_lon(b: &[u8], bbox: &OperationalBox) -> (f64, f64) {
    let qlat = ((b[0] as u16) << 4) | ((b[1] as u16) >> 4);
    let qlon = (((b[1] as u16) & 0x0F) << 8) | (b[2] as u16);
    (
        dequantize_coord(qlat, bbox.center_lat, bbox.half_span_lat),
        dequantize_coord(qlon, bbox.center_lon, bbox.half_span_lon),
    )
}

pub fn encode_uplink(p: &UplinkPacket, bbox: &OperationalBox) -> [u8; PAYLOAD_LEN] {
    let mut out = [0u8; PAYLOAD_LEN];
    let ptype = (p.pkt_type as u8) & 0x03;
    out[0] = ((PROTOCOL_VERSION & 0x03) << 6) | (ptype << 4) | (p.team_id & 0x0F);
    out[1] = p.seq_num;
    out[2..5].copy_from_slice(&pack_lat_lon(p.lat, p.lon, bbox));
    out[5] = ((p.radius_m / 10).min(255)) as u8;
    out[6] = (p.pod.clamp(0.0, 1.0) * 255.0).round() as u8;
    out[7] = ((p.visibility_m / 5).min(255)) as u8;
    out[8] = (p.temp_c as i16 + 50).clamp(0, 255) as u8;
    let mmin = p.mission_min.min(4095);
    out[9] = (mmin >> 4) as u8;
    out[10] = (((mmin & 0x0F) as u8) << 4) | (p.flags & 0x0F);
    out[11] = crc8(&out[0..11]);
    out
}

pub fn encode_downlink_gmm(p: &DownlinkGmmPacket, bbox: &OperationalBox) -> [u8; PAYLOAD_LEN] {
    let mut out = [0u8; PAYLOAD_LEN];
    out[0] = ((PROTOCOL_VERSION & 0x03) << 6)
        | ((PacketType::DownlinkGmm as u8) << 4)
        | (p.state_rev & 0x0F);
    out[1] = p.obs_count;
    out[2..5].copy_from_slice(&pack_lat_lon(p.c1_lat, p.c1_lon, bbox));
    out[5] = ((p.c1_sigma_m / 10).min(255)) as u8;
    out[6..9].copy_from_slice(&pack_lat_lon(p.c2_lat, p.c2_lon, bbox));
    out[9] = ((p.c2_sigma_m / 10).min(255)) as u8;
    let w1 = (p.c1_weight.clamp(0.0, 1.0) * 15.0).round() as u8;
    let surv = (p.survival_prob.clamp(0.0, 1.0) * 15.0).round() as u8;
    out[10] = (w1 << 4) | (surv & 0x0F);
    out[11] = crc8(&out[0..11]);
    out
}

pub fn decode_payload(
    buf: &[u8; PAYLOAD_LEN],
    bbox: &OperationalBox,
) -> Result<DecodedPacket, CodecError> {
    let expected = crc8(&buf[0..11]);
    if buf[11] != expected {
        return Err(CodecError::CrcMismatch {
            expected,
            got: buf[11],
        });
    }
    let version = (buf[0] >> 6) & 0x03;
    if version != PROTOCOL_VERSION {
        return Err(CodecError::UnsupportedVersion(version));
    }
    let pkt_type = PacketType::from_u8((buf[0] >> 4) & 0x03);
    if pkt_type == PacketType::DownlinkGmm {
        let (c1_lat, c1_lon) = unpack_lat_lon(&buf[2..5], bbox);
        let (c2_lat, c2_lon) = unpack_lat_lon(&buf[6..9], bbox);
        Ok(DecodedPacket::DownlinkGmm(DownlinkGmmPacket {
            state_rev: buf[0] & 0x0F,
            obs_count: buf[1],
            c1_lat,
            c1_lon,
            c1_sigma_m: (buf[5] as u16) * 10,
            c2_lat,
            c2_lon,
            c2_sigma_m: (buf[9] as u16) * 10,
            c1_weight: ((buf[10] >> 4) as f32) / 15.0,
            survival_prob: ((buf[10] & 0x0F) as f32) / 15.0,
        }))
    } else {
        let (lat, lon) = unpack_lat_lon(&buf[2..5], bbox);
        let mmin = ((buf[9] as u16) << 4) | ((buf[10] as u16) >> 4);
        Ok(DecodedPacket::Uplink(UplinkPacket {
            pkt_type,
            team_id: buf[0] & 0x0F,
            seq_num: buf[1],
            lat,
            lon,
            radius_m: (buf[5] as u16) * 10,
            pod: (buf[6] as f32) / 255.0,
            visibility_m: (buf[7] as u16) * 5,
            temp_c: (buf[8] as i16 - 50).clamp(-128, 127) as i8,
            mission_min: mmin,
            flags: buf[10] & 0x0F,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_any_global_box_precision() {
        // Test arbitrary mountain (Brahmatal) — proves zero hardcoded location
        let bbox = OperationalBox::brahmatal();
        let pkt = UplinkPacket {
            pkt_type: PacketType::NegSweep,
            team_id: 3,
            seq_num: 42,
            lat: 30.1770,
            lon: 79.5894,
            radius_m: 350,
            pod: 0.42,
            visibility_m: 35,
            temp_c: -14,
            mission_min: 195,
            flags: 0b0100,
        };
        let bytes = encode_uplink(&pkt, &bbox);
        let DecodedPacket::Uplink(dec) = decode_payload(&bytes, &bbox).unwrap() else {
            panic!("wrong variant");
        };
        assert_eq!(dec.team_id, 3);
        assert_eq!(dec.seq_num, 42);
        assert!((dec.lat - pkt.lat).abs() < 0.00003); // < 3 m
        assert!((dec.lon - pkt.lon).abs() < 0.00003);
        assert_eq!(dec.radius_m, 350);
        assert_eq!(dec.temp_c, -14);
        assert_eq!(dec.mission_min, 195);
    }

    #[test]
    fn roundtrip_downlink_gmm_custom_location() {
        // Test arbitrary custom coordinates (Solang Valley, HP)
        let bbox = OperationalBox::from_center(32.3160, 77.1570, 10.24);
        let gmm = DownlinkGmmPacket {
            state_rev: 7,
            obs_count: 14,
            c1_lat: 32.3210,
            c1_lon: 77.1620,
            c1_sigma_m: 280,
            c2_lat: 32.3090,
            c2_lon: 77.1510,
            c2_sigma_m: 410,
            c1_weight: 0.73,
            survival_prob: 0.87,
        };
        let bytes = encode_downlink_gmm(&gmm, &bbox);
        let DecodedPacket::DownlinkGmm(dec) = decode_payload(&bytes, &bbox).unwrap() else {
            panic!("wrong variant");
        };
        assert_eq!(dec.state_rev, 7);
        assert_eq!(dec.obs_count, 14);
        assert!((dec.c1_lat - gmm.c1_lat).abs() < 0.00003);
        assert!((dec.c2_lon - gmm.c2_lon).abs() < 0.00003);
        assert_eq!(dec.c1_sigma_m, 280);
    }

    #[test]
    fn crc_rejects_single_bit_flip() {
        let bbox = OperationalBox::kedarkantha();
        let pkt = UplinkPacket {
            pkt_type: PacketType::Sos,
            team_id: 1,
            seq_num: 1,
            lat: bbox.center_lat,
            lon: bbox.center_lon,
            radius_m: 50,
            pod: 0.9,
            visibility_m: 20,
            temp_c: -18,
            mission_min: 60,
            flags: 0b0010,
        };
        let mut bytes = encode_uplink(&pkt, &bbox);
        bytes[4] ^= 0x01;
        assert!(matches!(
            decode_payload(&bytes, &bbox),
            Err(CodecError::CrcMismatch { .. })
        ));
    }
}
