use serde::{Deserialize, Serialize};

use crate::codec::OperationalBox;

pub const METERS_PER_DEG_LAT: f64 = 111_320.0;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DemGrid {
    pub width: usize,
    pub height: usize,
    pub bbox: OperationalBox,
    /// Row-major elevations in meters: row 0 = North (max_lat), col 0 = West (min_lon).
    pub elevations: Vec<f32>,
}

impl DemGrid {
    pub fn new(width: usize, height: usize, bbox: OperationalBox, elevations: Vec<f32>) -> Self {
        assert!(width >= 4 && height >= 4, "DEM grid must be at least 4x4");
        assert_eq!(
            elevations.len(),
            width * height,
            "elevations length must equal width * height"
        );
        Self {
            width,
            height,
            bbox,
            elevations,
        }
    }

    #[inline]
    pub fn meters_per_deg_lon(&self) -> f64 {
        METERS_PER_DEG_LAT * self.bbox.center_lat.to_radians().cos().abs().max(0.05)
    }

    #[inline]
    pub fn cell_size_m(&self) -> (f32, f32) {
        let span_x_m = 2.0 * self.bbox.half_span_lon * self.meters_per_deg_lon();
        let span_y_m = 2.0 * self.bbox.half_span_lat * METERS_PER_DEG_LAT;
        (
            (span_x_m / (self.width - 1) as f64) as f32,
            (span_y_m / (self.height - 1) as f64) as f32,
        )
    }

    #[inline]
    pub fn lat_lon_to_grid(&self, lat: f64, lon: f64) -> (f32, f32) {
        let min_lon = self.bbox.center_lon - self.bbox.half_span_lon;
        let max_lat = self.bbox.center_lat + self.bbox.half_span_lat;
        let u = ((lon - min_lon) / (2.0 * self.bbox.half_span_lon)).clamp(0.0, 1.0);
        let v = ((max_lat - lat) / (2.0 * self.bbox.half_span_lat)).clamp(0.0, 1.0);
        (
            (u * (self.width - 1) as f64) as f32,
            (v * (self.height - 1) as f64) as f32,
        )
    }

    #[inline]
    pub fn grid_to_lat_lon(&self, gx: f32, gy: f32) -> (f64, f64) {
        let min_lon = self.bbox.center_lon - self.bbox.half_span_lon;
        let max_lat = self.bbox.center_lat + self.bbox.half_span_lat;
        let u = (gx as f64 / (self.width - 1) as f64).clamp(0.0, 1.0);
        let v = (gy as f64 / (self.height - 1) as f64).clamp(0.0, 1.0);
        let lat = max_lat - v * (2.0 * self.bbox.half_span_lat);
        let lon = min_lon + u * (2.0 * self.bbox.half_span_lon);
        (lat, lon)
    }

    #[inline]
    pub fn get_clamped(&self, x: isize, y: isize) -> f32 {
        let cx = x.clamp(0, (self.width - 1) as isize) as usize;
        let cy = y.clamp(0, (self.height - 1) as isize) as usize;
        self.elevations[cy * self.width + cx]
    }

    /// Bilinearly interpolated elevation (meters) at any lat/lon inside the OperationalBox.
    pub fn elevation_at(&self, lat: f64, lon: f64) -> f32 {
        let (gx, gy) = self.lat_lon_to_grid(lat, lon);
        let x0 = gx.floor() as isize;
        let y0 = gy.floor() as isize;
        let tx = gx - x0 as f32;
        let ty = gy - y0 as f32;

        let z00 = self.get_clamped(x0, y0);
        let z10 = self.get_clamped(x0 + 1, y0);
        let z01 = self.get_clamped(x0, y0 + 1);
        let z11 = self.get_clamped(x0 + 1, y0 + 1);

        let top = z00 + (z10 - z00) * tx;
        let bot = z01 + (z11 - z01) * tx;
        top + (bot - top) * ty
    }

    /// Local terrain gradient (dz/dx_east, dz/dy_north) in dimensionless rise/run.
    pub fn gradient_at(&self, lat: f64, lon: f64) -> (f32, f32) {
        let (gx, gy) = self.lat_lon_to_grid(lat, lon);
        let xi = gx.round() as isize;
        let yi = gy.round() as isize;
        let (dx_m, dy_m) = self.cell_size_m();

        let dz_dx_east = (self.get_clamped(xi + 1, yi) - self.get_clamped(xi - 1, yi)) / (2.0 * dx_m);
        // Row 0 is North, so yi - 1 is further North than yi + 1
        let dz_dy_north =
            (self.get_clamped(xi, yi - 1) - self.get_clamped(xi, yi + 1)) / (2.0 * dy_m);
        (dz_dx_east, dz_dy_north)
    }

    pub fn slope_deg_at(&self, lat: f64, lon: f64) -> f32 {
        let (gx, gy) = self.gradient_at(lat, lon);
        gx.hypot(gy).atan().to_degrees()
    }

    /// Topographic Position Index (TPI) wind exposure factor in [0.45, 1.55].
    /// Exposed ridges/summits amplify wind; sheltered gullies attenuate wind.
    pub fn wind_exposure_at(&self, lat: f64, lon: f64) -> f32 {
        let (gx, gy) = self.lat_lon_to_grid(lat, lon);
        let xi = gx.round() as isize;
        let yi = gy.round() as isize;
        let center = self.get_clamped(xi, yi);
        let r = 4isize;
        let ring = [
            self.get_clamped(xi + r, yi),
            self.get_clamped(xi - r, yi),
            self.get_clamped(xi, yi + r),
            self.get_clamped(xi, yi - r),
            self.get_clamped(xi + r, yi + r),
            self.get_clamped(xi - r, yi - r),
            self.get_clamped(xi + r, yi - r),
            self.get_clamped(xi - r, yi + r),
        ];
        let mean = ring.iter().sum::<f32>() / ring.len() as f32;
        let tpi = center - mean; // meters above (+) or below (-) surroundings
        (1.0 + (tpi / 90.0) * 0.55).clamp(0.45, 1.55)
    }

    /// Realistic alpine summit + ridges + gullies generator (used for unit tests & offline fallback
    /// before live AWS Open Data Terrarium DEM tiles are loaded).
    pub fn synthetic_alpine(bbox: OperationalBox, size: usize) -> Self {
        let mut elev = Vec::with_capacity(size * size);
        for row in 0..size {
            let ny = 1.0 - 2.0 * (row as f32 / (size - 1) as f32); // +1 North, -1 South
            for col in 0..size {
                let nx = 2.0 * (col as f32 / (size - 1) as f32) - 1.0; // -1 West, +1 East
                let r2 = nx * nx + ny * ny;
                // Main peak ~3810 m
                let peak = 1550.0 * (-r2 * 2.1).exp();
                // North ridge spur
                let north_ridge =
                    480.0 * (-((nx - 0.08).powi(2) / 0.05 + (ny - 0.35).powi(2) / 0.25)).exp();
                // Southwest shoulder
                let sw_ridge =
                    420.0 * (-((nx + 0.35).powi(2) / 0.14 + (ny + 0.25).powi(2) / 0.12)).exp();
                // Sheltered East Gully carved into slope
                let east_gully =
                    -290.0 * (-((nx - 0.32).powi(2) / 0.04 + (ny + 0.05).powi(2) / 0.22)).exp();
                // High-frequency alpine roughness
                let detail = 45.0 * (nx * 9.0).sin() * (ny * 8.0).cos()
                    + 22.0 * ((nx + ny) * 14.0).cos();
                let z = (2250.0 + peak + north_ridge + sw_ridge + east_gully + detail).max(1800.0);
                elev.push(z);
            }
        }
        Self::new(size, size, bbox, elev)
    }
}

/// Fast equirectangular distance in meters inside a <= 20 km operational box.
#[inline]
pub fn meters_between(lat1: f64, lon1: f64, lat2: f64, lon2: f64, ref_lat: f64) -> f32 {
    let dy = (lat2 - lat1) * METERS_PER_DEG_LAT;
    let dx = (lon2 - lon1) * METERS_PER_DEG_LAT * ref_lat.to_radians().cos().abs().max(0.05);
    dx.hypot(dy) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summit_wind_exposure_exceeds_gully_exposure() {
        let bbox = OperationalBox::kedarkantha();
        let dem = DemGrid::synthetic_alpine(bbox, 64);
        let summit_elev = dem.elevation_at(bbox.center_lat, bbox.center_lon);
        let gully_lat = bbox.center_lat - 0.05 * bbox.half_span_lat;
        let gully_lon = bbox.center_lon + 0.32 * bbox.half_span_lon;
        let gully_elev = dem.elevation_at(gully_lat, gully_lon);

        assert!(summit_elev > gully_elev + 400.0);
        assert!(
            dem.wind_exposure_at(bbox.center_lat, bbox.center_lon)
                > dem.wind_exposure_at(gully_lat, gully_lon)
        );
    }
}
