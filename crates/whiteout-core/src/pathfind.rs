use std::cmp::Ordering;
use std::collections::BinaryHeap;

use serde::{Deserialize, Serialize};

use crate::terrain::{meters_between, DemGrid};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PathWaypoint {
    pub lat: f64,
    pub lon: f64,
    pub elev_m: f32,
    pub slope_deg: f32,
    pub cum_dist_m: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SafePath {
    pub waypoints: Vec<PathWaypoint>,
    pub total_dist_m: f32,
    pub elev_gain_m: f32,
    pub max_slope_deg: f32,
}

#[derive(Clone, Copy)]
struct OpenNode {
    f_cost: f32,
    idx: usize,
}

impl PartialEq for OpenNode {
    fn eq(&self, other: &Self) -> bool {
        self.idx == other.idx && self.f_cost.to_bits() == other.f_cost.to_bits()
    }
}

impl Eq for OpenNode {}

impl Ord for OpenNode {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap by f_cost
        other
            .f_cost
            .total_cmp(&self.f_cost)
            .then_with(|| self.idx.cmp(&other.idx))
    }
}

impl PartialOrd for OpenNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Compute a slope-safe alpine walking route between any two GPS points inside `dem`
/// using 8-neighbor A* with cliff/avalanche penalties (>34 deg) + 2-pass Chaikin smoothing.
pub fn compute_safe_path(
    dem: &DemGrid,
    start_lat: f64,
    start_lon: f64,
    goal_lat: f64,
    goal_lon: f64,
) -> SafePath {
    let w = dem.width;
    let h = dem.height;
    let total_cells = w * h;
    let (dx_m, dy_m) = dem.cell_size_m();
    let diag_m = dx_m.hypot(dy_m);

    let (sx_f, sy_f) = dem.lat_lon_to_grid(start_lat, start_lon);
    let (gx_f, gy_f) = dem.lat_lon_to_grid(goal_lat, goal_lon);
    let sx = (sx_f.round() as usize).min(w - 1);
    let sy = (sy_f.round() as usize).min(h - 1);
    let gx = (gx_f.round() as usize).min(w - 1);
    let gy = (gy_f.round() as usize).min(h - 1);

    let start_idx = sy * w + sx;
    let goal_idx = gy * w + gx;

    if start_idx == goal_idx {
        let elev = dem.elevation_at(start_lat, start_lon);
        let slope = dem.slope_deg_at(start_lat, start_lon);
        return SafePath {
            waypoints: vec![
                PathWaypoint {
                    lat: start_lat,
                    lon: start_lon,
                    elev_m: elev,
                    slope_deg: slope,
                    cum_dist_m: 0.0,
                },
                PathWaypoint {
                    lat: goal_lat,
                    lon: goal_lon,
                    elev_m: dem.elevation_at(goal_lat, goal_lon),
                    slope_deg: dem.slope_deg_at(goal_lat, goal_lon),
                    cum_dist_m: meters_between(
                        start_lat,
                        start_lon,
                        goal_lat,
                        goal_lon,
                        dem.bbox.center_lat,
                    ),
                },
            ],
            total_dist_m: meters_between(
                start_lat,
                start_lon,
                goal_lat,
                goal_lon,
                dem.bbox.center_lat,
            ),
            elev_gain_m: 0.0,
            max_slope_deg: slope,
        };
    }

    let mut g_score = vec![f32::INFINITY; total_cells];
    let mut came_from = vec![usize::MAX; total_cells];
    let mut closed = vec![false; total_cells];
    let mut heap = BinaryHeap::with_capacity(1024);

    let heuristic = |x: usize, y: usize| -> f32 {
        let ex = (x as f32 - gx as f32) * dx_m;
        let ey = (y as f32 - gy as f32) * dy_m;
        ex.hypot(ey) * 0.98
    };

    g_score[start_idx] = 0.0;
    heap.push(OpenNode {
        f_cost: heuristic(sx, sy),
        idx: start_idx,
    });

    const DIRS: [(isize, isize); 8] = [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (1, -1),
        (-1, 1),
        (1, 1),
    ];

    while let Some(OpenNode { idx, .. }) = heap.pop() {
        if idx == goal_idx {
            break;
        }
        if closed[idx] {
            continue;
        }
        closed[idx] = true;

        let cx = (idx % w) as isize;
        let cy = (idx / w) as isize;
        let z_curr = dem.elevations[idx];
        let curr_g = g_score[idx];

        for &(ox, oy) in &DIRS {
            let nx = cx + ox;
            let ny = cy + oy;
            if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                continue;
            }
            let n_idx = (ny as usize) * w + (nx as usize);
            if closed[n_idx] {
                continue;
            }

            // Prevent diagonal corner-cutting past steep cliff/avalanche cells
            if ox != 0 && oy != 0 {
                let z_card_x = dem.elevations[(cy as usize) * w + (nx as usize)];
                let z_card_y = dem.elevations[(ny as usize) * w + (cx as usize)];
                let slope_x = ((z_card_x - z_curr).abs() / dx_m.max(1.0)).atan().to_degrees();
                let slope_y = ((z_card_y - z_curr).abs() / dy_m.max(1.0)).atan().to_degrees();
                if slope_x > 31.0 || slope_y > 31.0 {
                    continue;
                }
            }

            let horiz = if ox != 0 && oy != 0 {
                diag_m
            } else if ox != 0 {
                dx_m
            } else {
                dy_m
            };

            let z_next = dem.elevations[n_idx];
            let dz = z_next - z_curr;
            let grade = dz.abs() / horiz.max(1.0);
            let slope_deg = grade.atan().to_degrees();

            // Alpine effort + fierce avalanche/cliff barrier above 32 deg
            let effort = if dz > 0.0 {
                1.0 + grade * 2.4
            } else {
                1.0 + grade * 0.55
            };
            let hazard = if slope_deg > 38.0 {
                55.0
            } else if slope_deg > 31.0 {
                let t = (slope_deg - 31.0) / 7.0;
                1.0 + t * t * 14.0
            } else {
                1.0
            };

            let tentative_g = curr_g + horiz * effort * hazard;
            if tentative_g < g_score[n_idx] {
                came_from[n_idx] = idx;
                g_score[n_idx] = tentative_g;
                let f = tentative_g + heuristic(nx as usize, ny as usize);
                heap.push(OpenNode { f_cost: f, idx: n_idx });
            }
        }
    }

    // Reconstruct raw grid polyline
    let mut raw_pts: Vec<(f32, f32)> = Vec::new();
    let mut cur = goal_idx;
    if came_from[cur] != usize::MAX {
        while cur != usize::MAX {
            raw_pts.push(((cur % w) as f32, (cur / w) as f32));
            if cur == start_idx {
                break;
            }
            cur = came_from[cur];
        }
        raw_pts.reverse();
    } else {
        raw_pts.push((sx_f, sy_f));
        raw_pts.push((gx_f, gy_f));
    }

    // Replace exact endpoints so ribbon starts/ends precisely on GPS pins
    if let Some(first) = raw_pts.first_mut() {
        *first = (sx_f, sy_f);
    }
    if let Some(last) = raw_pts.last_mut() {
        *last = (gx_f, gy_f);
    }

    // 2-pass Chaikin corner smoothing for silky Tesla-style curved ribbon
    let mut smooth = raw_pts;
    for _ in 0..2 {
        if smooth.len() < 3 {
            break;
        }
        let mut next = Vec::with_capacity(smooth.len() * 2);
        next.push(smooth[0]);
        for i in 0..smooth.len() - 1 {
            let (x0, y0) = smooth[i];
            let (x1, y1) = smooth[i + 1];
            next.push((0.75 * x0 + 0.25 * x1, 0.75 * y0 + 0.25 * y1));
            next.push((0.25 * x0 + 0.75 * x1, 0.25 * y0 + 0.75 * y1));
        }
        next.push(*smooth.last().unwrap());
        smooth = next;
    }

    // Resample into clean waypoints with exact bilinear elevation, slope, and cumulative distance
    let mut waypoints = Vec::with_capacity(smooth.len());
    let mut cum_dist_m = 0.0f32;
    let mut elev_gain_m = 0.0f32;
    let mut max_slope_deg = 0.0f32;
    let mut prev_lat = 0.0f64;
    let mut prev_lon = 0.0f64;
    let mut prev_elev = 0.0f32;

    for (i, &(px, py)) in smooth.iter().enumerate() {
        let (lat, lon) = dem.grid_to_lat_lon(px, py);
        let elev = dem.elevation_at(lat, lon);
        let slope = dem.slope_deg_at(lat, lon);
        if i > 0 {
            let seg = meters_between(prev_lat, prev_lon, lat, lon, dem.bbox.center_lat);
            if seg < 12.0 && i + 1 < smooth.len() {
                continue;
            }
            cum_dist_m += seg;
            if elev > prev_elev {
                elev_gain_m += elev - prev_elev;
            }
        }
        if slope > max_slope_deg {
            max_slope_deg = slope;
        }
        waypoints.push(PathWaypoint {
            lat,
            lon,
            elev_m: elev,
            slope_deg: slope,
            cum_dist_m,
        });
        prev_lat = lat;
        prev_lon = lon;
        prev_elev = elev;
    }

    SafePath {
        total_dist_m: cum_dist_m,
        elev_gain_m,
        max_slope_deg,
        waypoints,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::OperationalBox;

    #[test]
    fn astar_routes_around_vertical_cliff_wall() {
        let bbox = OperationalBox::kedarkantha();
        let size = 64usize;
        let mut elev = vec![2500.0f32; size * size];
        // Build an impassable 600m cliff wall across the center rows 14..50, cols 29..35
        for r in 14..50 {
            for c in 29..35 {
                elev[r * size + c] = 3150.0;
            }
        }
        let dem = DemGrid::new(size, size, bbox, elev);
        let (start_lat, start_lon) = dem.grid_to_lat_lon(16.0, 32.0);
        let (goal_lat, goal_lon) = dem.grid_to_lat_lon(48.0, 32.0);

        let path = compute_safe_path(&dem, start_lat, start_lon, goal_lat, goal_lon);
        assert!(path.waypoints.len() >= 6);
        // Must detour around the cliff wall rather than climbing 3150m
        let peak_on_path = path
            .waypoints
            .iter()
            .map(|w| w.elev_m)
            .fold(0.0f32, f32::max);
        assert!(
            peak_on_path < 2600.0,
            "expected safe detour around cliff, got peak elev {peak_on_path}"
        );
    }
}
