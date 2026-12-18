use serde::{Deserialize, Serialize};

use whiteout_core::bayesian::{reduce_shards, simulate_shard, IncidentConfig, PosteriorSummary, ShardOutput};
use whiteout_core::codec::{
    decode_payload, encode_downlink_gmm, DecodedPacket, OperationalBox, UplinkPacket, FRAME_LEN,
};
use whiteout_core::crdt::{InsertOutcome, ObservationLog};
use whiteout_core::pathfind::{compute_safe_path, SafePath};
use whiteout_core::rs_fec::{decode_frame, encode_frame};
use whiteout_core::terrain::DemGrid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IngestRequest {
    pub bbox: OperationalBox,
    /// Optional raw 24-byte whitened RS(24,12) radio frame (healed on-cloud if provided)
    pub raw_frame: Option<Vec<u8>>,
    /// Or pre-decoded uplink observation
    pub uplink: Option<UplinkPacket>,
    /// Existing 2P-Set CRDT log state (loaded from DynamoDB in production)
    #[serde(default)]
    pub current_log: ObservationLog,
    pub incident_cfg: IncidentConfig,
    pub dem_width: usize,
    pub dem_height: usize,
    pub dem_elevations: Vec<f32>,
    #[serde(default = "default_num_shards")]
    pub num_shards: u32,
    #[serde(default = "default_particles_per_shard")]
    pub particles_per_shard: usize,
    #[serde(default = "default_state_rev")]
    pub state_rev: u8,
}

fn default_num_shards() -> u32 {
    10
}
fn default_particles_per_shard() -> usize {
    1000
}
fn default_state_rev() -> u8 {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardTask {
    pub shard_id: u32,
    pub particles_per_shard: usize,
    pub incident_cfg: IncidentConfig,
    pub dem_width: usize,
    pub dem_height: usize,
    pub dem_elevations: Vec<f32>,
    pub active_observations: Vec<UplinkPacket>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IngestResponse {
    pub outcome: InsertOutcome,
    pub errors_corrected: usize,
    pub updated_log: ObservationLog,
    pub state_rev: u8,
    pub shard_tasks: Vec<ShardTask>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReduceRequest {
    pub incident_cfg: IncidentConfig,
    pub dem_width: usize,
    pub dem_height: usize,
    pub dem_elevations: Vec<f32>,
    pub state_rev: u8,
    pub obs_count: u8,
    pub shards: Vec<ShardOutput>,
    pub team_lat: Option<f64>,
    pub team_lon: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReduceResponse {
    pub summary: PosteriorSummary,
    /// Ready-to-chirp 24-byte whitened RS(24,12) Downlink GMM wire frame
    pub downlink_frame_bytes: Vec<u8>,
    pub safe_path: Option<SafePath>,
}

pub fn handle_ingest(req: IngestRequest) -> Result<IngestResponse, String> {
    let (pkt, errors_corrected) = if let Some(raw) = req.raw_frame {
        if raw.len() != FRAME_LEN {
            return Err(format!("expected {FRAME_LEN} bytes, got {}", raw.len()));
        }
        let mut frame = [0u8; FRAME_LEN];
        frame.copy_from_slice(&raw);
        let fec = decode_frame(&frame).map_err(|e| format!("RS(24,12) decode failed: {e:?}"))?;
        let decoded = decode_payload(&fec.payload, &req.bbox)
            .map_err(|e| format!("payload decode failed: {e:?}"))?;
        match decoded {
            DecodedPacket::Uplink(u) => (u, fec.errors_corrected),
            DecodedPacket::DownlinkGmm(_) => {
                return Err("received DownlinkGmm frame on Uplink ingest endpoint".to_string());
            }
        }
    } else if let Some(u) = req.uplink {
        (u, 0)
    } else {
        return Err("either raw_frame or uplink must be provided".to_string());
    };

    let mut log = req.current_log;
    let outcome = log.insert(pkt);
    let next_rev = if outcome == InsertOutcome::Inserted {
        req.state_rev.wrapping_add(1)
    } else {
        req.state_rev
    };

    let active_observations = log.active_observations();
    let shard_tasks = (0..req.num_shards)
        .map(|shard_id| ShardTask {
            shard_id,
            particles_per_shard: req.particles_per_shard,
            incident_cfg: req.incident_cfg.clone(),
            dem_width: req.dem_width,
            dem_height: req.dem_height,
            dem_elevations: req.dem_elevations.clone(),
            active_observations: active_observations.clone(),
        })
        .collect();

    Ok(IngestResponse {
        outcome,
        errors_corrected,
        updated_log: log,
        state_rev: next_rev,
        shard_tasks,
    })
}

pub fn handle_shard_worker(task: ShardTask) -> ShardOutput {
    let dem = DemGrid::new(
        task.dem_width,
        task.dem_height,
        task.incident_cfg.bbox,
        task.dem_elevations,
    );
    simulate_shard(
        &task.incident_cfg,
        &dem,
        &task.active_observations,
        task.shard_id,
        task.particles_per_shard,
    )
}

pub fn handle_reducer(req: ReduceRequest) -> ReduceResponse {
    let dem = DemGrid::new(
        req.dem_width,
        req.dem_height,
        req.incident_cfg.bbox,
        req.dem_elevations,
    );
    let summary = reduce_shards(
        &req.incident_cfg,
        &dem,
        &req.shards,
        req.state_rev,
        req.obs_count,
    );

    let payload = encode_downlink_gmm(&summary.downlink_gmm, &req.incident_cfg.bbox);
    let downlink_frame_bytes = encode_frame(&payload).to_vec();

    let safe_path = match (req.team_lat, req.team_lon) {
        (Some(tlat), Some(tlon)) => Some(compute_safe_path(
            &dem,
            tlat,
            tlon,
            summary.next_search.target_lat,
            summary.next_search.target_lon,
        )),
        _ => None,
    };

    ReduceResponse {
        summary,
        downlink_frame_bytes,
        safe_path,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use whiteout_core::codec::{encode_uplink, PacketType};

    #[test]
    fn end_to_end_ingest_map_reduce_pipeline_with_corrupted_radio_frame() {
        let bbox = OperationalBox::kedarkantha();
        let dem = DemGrid::synthetic_alpine(bbox, 48);
        let cfg = IncidentConfig {
            incident_seed: 20261217,
            bbox,
            lkp_lat: bbox.center_lat,
            lkp_lon: bbox.center_lon,
            lkp_uncertainty_m: 150.0,
            elapsed_min: 120,
            base_temp_c: -3.0,
            base_elev_m: 2500.0,
            base_wind_kmh: 38.0,
            gear_insulation: 0.9,
        };

        let pkt = UplinkPacket {
            pkt_type: PacketType::NegSweep,
            team_id: 1,
            seq_num: 1,
            lat: bbox.center_lat,
            lon: bbox.center_lon,
            radius_m: 500,
            pod: 0.8,
            visibility_m: 35,
            temp_c: -14,
            mission_min: 120,
            flags: 0,
        };

        // Encode & deliberately corrupt 4 bytes (simulating FM static burst)
        let mut frame = encode_frame(&encode_uplink(&pkt, &bbox));
        frame[2] ^= 0xAA;
        frame[7] ^= 0x55;
        frame[14] ^= 0xFF;
        frame[20] ^= 0x33;

        let ingest_res = handle_ingest(IngestRequest {
            bbox,
            raw_frame: Some(frame.to_vec()),
            uplink: None,
            current_log: ObservationLog::new(),
            incident_cfg: cfg.clone(),
            dem_width: dem.width,
            dem_height: dem.height,
            dem_elevations: dem.elevations.clone(),
            num_shards: 4,
            particles_per_shard: 250,
            state_rev: 1,
        })
        .unwrap();

        assert_eq!(ingest_res.outcome, InsertOutcome::Inserted);
        assert_eq!(ingest_res.errors_corrected, 4);
        assert_eq!(ingest_res.shard_tasks.len(), 4);

        // Simulate Step Functions Distributed Map parallel shard workers
        let shards: Vec<ShardOutput> = ingest_res
            .shard_tasks
            .into_iter()
            .map(handle_shard_worker)
            .collect();

        // Simulate Reducer Lambda
        let reduced = handle_reducer(ReduceRequest {
            incident_cfg: cfg,
            dem_width: dem.width,
            dem_height: dem.height,
            dem_elevations: dem.elevations,
            state_rev: ingest_res.state_rev,
            obs_count: ingest_res.updated_log.active_count() as u8,
            shards,
            team_lat: Some(bbox.center_lat - bbox.half_span_lat * 0.3),
            team_lon: Some(bbox.center_lon + bbox.half_span_lon * 0.25),
        });

        assert_eq!(reduced.summary.total_particles, 1000);
        assert_eq!(reduced.downlink_frame_bytes.len(), FRAME_LEN);
        assert!(reduced.safe_path.unwrap().waypoints.len() >= 2);
    }
}
