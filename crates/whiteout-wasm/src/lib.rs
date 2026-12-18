use wasm_bindgen::prelude::*;

use whiteout_core::bayesian::{reduce_shards, simulate_shard, IncidentConfig, ShardOutput};
use whiteout_core::codec::{
    encode_downlink_gmm, encode_uplink, DownlinkGmmPacket, OperationalBox, UplinkPacket,
};
use whiteout_core::dsp::{demodulate_audio, modulate_payload, simulate_fm_channel};
use whiteout_core::pathfind::compute_safe_path;
use whiteout_core::terrain::DemGrid;

fn js_err(msg: impl ToString) -> JsValue {
    JsValue::from_str(&msg.to_string())
}

#[wasm_bindgen]
pub fn wasm_encode_uplink_audio(
    pkt_json: &str,
    bbox_json: &str,
    sample_rate: f32,
) -> Result<Vec<f32>, JsValue> {
    let pkt: UplinkPacket = serde_json::from_str(pkt_json).map_err(js_err)?;
    let bbox: OperationalBox = serde_json::from_str(bbox_json).map_err(js_err)?;
    let payload = encode_uplink(&pkt, &bbox);
    Ok(modulate_payload(&payload, sample_rate))
}

#[wasm_bindgen]
pub fn wasm_encode_downlink_audio(
    pkt_json: &str,
    bbox_json: &str,
    sample_rate: f32,
) -> Result<Vec<f32>, JsValue> {
    let pkt: DownlinkGmmPacket = serde_json::from_str(pkt_json).map_err(js_err)?;
    let bbox: OperationalBox = serde_json::from_str(bbox_json).map_err(js_err)?;
    let payload = encode_downlink_gmm(&pkt, &bbox);
    Ok(modulate_payload(&payload, sample_rate))
}

#[wasm_bindgen]
pub fn wasm_simulate_fm_channel(
    samples: &[f32],
    sample_rate: f32,
    snr_db: f32,
    dropout_start_ms: f32,
    dropout_duration_ms: f32,
    seed: u32,
) -> Vec<f32> {
    let dropout = if dropout_start_ms >= 0.0 {
        Some(dropout_start_ms)
    } else {
        None
    };
    simulate_fm_channel(
        samples,
        sample_rate,
        snr_db,
        dropout,
        dropout_duration_ms,
        seed as u64,
    )
}

#[wasm_bindgen]
pub fn wasm_demodulate_audio(
    samples: &[f32],
    sample_rate: f32,
    bbox_json: &str,
) -> Result<String, JsValue> {
    let bbox: OperationalBox = serde_json::from_str(bbox_json).map_err(js_err)?;
    let report = demodulate_audio(samples, sample_rate, &bbox)
        .map_err(|e| js_err(format!("{e:?}")))?;
    serde_json::to_string(&report).map_err(js_err)
}

#[wasm_bindgen]
pub fn wasm_synthetic_dem(bbox_json: &str, size: usize) -> Result<Vec<f32>, JsValue> {
    let bbox: OperationalBox = serde_json::from_str(bbox_json).map_err(js_err)?;
    Ok(DemGrid::synthetic_alpine(bbox, size).elevations)
}

#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn wasm_run_bayesian_local(
    cfg_json: &str,
    dem_width: usize,
    dem_height: usize,
    dem_elevations: &[f32],
    obs_list_json: &str,
    num_shards: u32,
    particles_per_shard: usize,
    state_rev: u8,
) -> Result<String, JsValue> {
    let cfg: IncidentConfig = serde_json::from_str(cfg_json).map_err(js_err)?;
    let obs: Vec<UplinkPacket> = serde_json::from_str(obs_list_json).map_err(js_err)?;
    let dem = DemGrid::new(dem_width, dem_height, cfg.bbox, dem_elevations.to_vec());

    let shards: Vec<ShardOutput> = (0..num_shards)
        .map(|sid| simulate_shard(&cfg, &dem, &obs, sid, particles_per_shard))
        .collect();
    let summary = reduce_shards(&cfg, &dem, &shards, state_rev, obs.len().min(255) as u8);
    serde_json::to_string(&summary).map_err(js_err)
}

#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn wasm_compute_safe_path(
    bbox_json: &str,
    dem_width: usize,
    dem_height: usize,
    dem_elevations: &[f32],
    start_lat: f64,
    start_lon: f64,
    goal_lat: f64,
    goal_lon: f64,
) -> Result<String, JsValue> {
    let bbox: OperationalBox = serde_json::from_str(bbox_json).map_err(js_err)?;
    let dem = DemGrid::new(dem_width, dem_height, bbox, dem_elevations.to_vec());
    let path = compute_safe_path(&dem, start_lat, start_lon, goal_lat, goal_lon);
    serde_json::to_string(&path).map_err(js_err)
}

#[wasm_bindgen]
pub fn wasm_make_bbox(center_lat: f64, center_lon: f64, span_km: f64) -> Result<String, JsValue> {
    let bbox = OperationalBox::from_center(center_lat, center_lon, span_km);
    serde_json::to_string(&bbox).map_err(js_err)
}
