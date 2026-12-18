use crate::codec::{FRAME_LEN, PARITY_LEN, PAYLOAD_LEN};

/// Fixed 24-byte LFSR whitening mask to break up long 0x00 runs in tone stream.
const WHITEN_MASK: [u8; FRAME_LEN] = [
    0xA5, 0x3C, 0x69, 0xF1, 0x2E, 0x87, 0xD4, 0x5B,
    0x19, 0xE2, 0x4C, 0x93, 0x7A, 0x0F, 0xB8, 0x61,
    0xC3, 0x54, 0x8E, 0x17, 0xD9, 0x42, 0xAF, 0x36,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FecError {
    Uncorrectable,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FecDecodeResult {
    pub payload: [u8; PAYLOAD_LEN],
    pub corrected_frame: [u8; FRAME_LEN],
    pub errors_corrected: usize,
    pub error_positions: Vec<usize>,
}

/// GF(2^8) arithmetic with primitive polynomial x^8 + x^4 + x^3 + x^2 + 1 (0x11D)
struct Gf256 {
    exp: [u8; 512],
    log: [u8; 256],
}

impl Gf256 {
    fn new() -> Self {
        let mut exp = [0u8; 512];
        let mut log = [0u8; 256];
        let mut x: u16 = 1;
        for i in 0..255 {
            exp[i] = x as u8;
            log[x as usize] = i as u8;
            x <<= 1;
            if (x & 0x100) != 0 {
                x ^= 0x11D;
            }
        }
        for i in 255..512 {
            exp[i] = exp[i - 255];
        }
        Self { exp, log }
    }

    #[inline]
    fn mul(&self, a: u8, b: u8) -> u8 {
        if a == 0 || b == 0 {
            0
        } else {
            self.exp[self.log[a as usize] as usize + self.log[b as usize] as usize]
        }
    }

    #[inline]
    fn div(&self, a: u8, b: u8) -> u8 {
        debug_assert!(b != 0);
        if a == 0 {
            0
        } else {
            let diff = (self.log[a as usize] as usize + 255 - self.log[b as usize] as usize) % 255;
            self.exp[diff]
        }
    }

    #[inline]
    fn inv(&self, a: u8) -> u8 {
        debug_assert!(a != 0);
        self.exp[255 - self.log[a as usize] as usize]
    }

    #[inline]
    fn pow(&self, a: u8, n: usize) -> u8 {
        if n == 0 {
            1
        } else if a == 0 {
            0
        } else {
            self.exp[(self.log[a as usize] as usize * n) % 255]
        }
    }

    fn poly_mul_high_first(&self, p: &[u8], q: &[u8]) -> Vec<u8> {
        let mut out = vec![0u8; p.len() + q.len() - 1];
        for (i, &pi) in p.iter().enumerate() {
            if pi == 0 {
                continue;
            }
            for (j, &qj) in q.iter().enumerate() {
                if qj != 0 {
                    out[i + j] ^= self.mul(pi, qj);
                }
            }
        }
        out
    }

    fn generator_poly(&self, nsym: usize) -> Vec<u8> {
        let mut g = vec![1u8];
        for i in 0..nsym {
            g = self.poly_mul_high_first(&g, &[1u8, self.exp[i]]);
        }
        g
    }

    /// Evaluate polynomial in highest-degree-first order at x using Horner's rule.
    fn poly_eval_high_first(&self, p: &[u8], x: u8) -> u8 {
        let mut y = p[0];
        for &coeff in &p[1..] {
            y = self.mul(y, x) ^ coeff;
        }
        y
    }
}

/// Encode 12-byte payload into a whitened 24-byte RS(24, 12) frame (heals up to 6 corrupted bytes).
pub fn encode_frame(payload: &[u8; PAYLOAD_LEN]) -> [u8; FRAME_LEN] {
    let gf = Gf256::new();
    let gen = gf.generator_poly(PARITY_LEN);
    let mut cw = [0u8; FRAME_LEN];
    cw[..PAYLOAD_LEN].copy_from_slice(payload);

    for i in 0..PAYLOAD_LEN {
        let coef = cw[i];
        if coef != 0 {
            for j in 1..=PARITY_LEN {
                cw[i + j] ^= gf.mul(gen[j], coef);
            }
        }
    }
    cw[..PAYLOAD_LEN].copy_from_slice(payload);

    let mut whitened = [0u8; FRAME_LEN];
    for i in 0..FRAME_LEN {
        whitened[i] = cw[i] ^ WHITEN_MASK[i];
    }
    whitened
}

/// Decode a received 24-byte whitened frame using Berlekamp-Massey + Chien + Forney.
pub fn decode_frame(rx_whitened: &[u8; FRAME_LEN]) -> Result<FecDecodeResult, FecError> {
    let gf = Gf256::new();
    let mut cw = [0u8; FRAME_LEN];
    for i in 0..FRAME_LEN {
        cw[i] = rx_whitened[i] ^ WHITEN_MASK[i];
    }

    // 1. Compute 12 syndromes S_i = R(alpha^i), i = 0..11
    let mut synd = [0u8; PARITY_LEN];
    let mut any_nonzero = false;
    for i in 0..PARITY_LEN {
        synd[i] = gf.poly_eval_high_first(&cw, gf.exp[i]);
        if synd[i] != 0 {
            any_nonzero = true;
        }
    }

    if !any_nonzero {
        let mut payload = [0u8; PAYLOAD_LEN];
        payload.copy_from_slice(&cw[..PAYLOAD_LEN]);
        return Ok(FecDecodeResult {
            payload,
            corrected_frame: *rx_whitened,
            errors_corrected: 0,
            error_positions: Vec::new(),
        });
    }

    // 2. Berlekamp-Massey: find error locator Lambda(z) (lowest-degree first)
    let mut c: Vec<u8> = vec![1];
    let mut b_poly: Vec<u8> = vec![1];
    let mut l: usize = 0;
    let mut m: usize = 1;
    let mut b_val: u8 = 1;

    for n_iter in 0..PARITY_LEN {
        let mut d = synd[n_iter];
        for i in 1..c.len() {
            if i <= n_iter {
                d ^= gf.mul(c[i], synd[n_iter - i]);
            }
        }
        if d == 0 {
            m += 1;
        } else {
            let t = c.clone();
            let scale = gf.div(d, b_val);
            if c.len() < b_poly.len() + m {
                c.resize(b_poly.len() + m, 0);
            }
            for i in 0..b_poly.len() {
                c[i + m] ^= gf.mul(scale, b_poly[i]);
            }
            if 2 * l <= n_iter {
                l = n_iter + 1 - l;
                b_poly = t;
                b_val = d;
                m = 1;
            } else {
                m += 1;
            }
        }
    }

    while c.len() > 1 && *c.last().unwrap() == 0 {
        c.pop();
    }
    let num_errs = c.len() - 1;
    if num_errs == 0 || num_errs > PARITY_LEN / 2 {
        return Err(FecError::Uncorrectable);
    }

    // 3. Chien search: roots z = X_k^{-1} = alpha^{-p_k} where p_k = (FRAME_LEN - 1) - pos
    let mut err_positions: Vec<(usize, usize)> = Vec::with_capacity(num_errs);
    for pos in 0..FRAME_LEN {
        let p = FRAME_LEN - 1 - pos;
        let x_inv = gf.inv(gf.exp[p]);
        let mut eval = 0u8;
        let mut xp = 1u8;
        for &ci in &c {
            eval ^= gf.mul(ci, xp);
            xp = gf.mul(xp, x_inv);
        }
        if eval == 0 {
            err_positions.push((pos, p));
        }
    }
    if err_positions.len() != num_errs {
        return Err(FecError::Uncorrectable);
    }

    // 4. Forney algorithm (FCR = 0): Omega(z) = S(z) * Lambda(z) mod z^PARITY_LEN
    let mut omega = [0u8; PARITY_LEN];
    for i in 0..PARITY_LEN {
        let mut acc = 0u8;
        for j in 0..c.len() {
            if j <= i {
                acc ^= gf.mul(c[j], synd[i - j]);
            }
        }
        omega[i] = acc;
    }

    let mut healed_indices = Vec::with_capacity(num_errs);
    for &(pos, p) in &err_positions {
        let x_k = gf.exp[p];
        let x_inv = gf.inv(x_k);

        let mut omega_val = 0u8;
        let mut xp = 1u8;
        for &oi in &omega {
            omega_val ^= gf.mul(oi, xp);
            xp = gf.mul(xp, x_inv);
        }

        // Formal derivative Lambda'(x_inv) in characteristic 2 (odd terms only)
        let mut deriv = 0u8;
        let mut i = 1;
        while i < c.len() {
            deriv ^= gf.mul(c[i], gf.pow(x_inv, i - 1));
            i += 2;
        }
        if deriv == 0 {
            return Err(FecError::Uncorrectable);
        }

        let mag = gf.mul(x_k, gf.div(omega_val, deriv));
        cw[pos] ^= mag;
        healed_indices.push(pos);
    }

    // 5. Hard post-correction syndrome verification (zero silent miscorrections)
    for i in 0..PARITY_LEN {
        if gf.poly_eval_high_first(&cw, gf.exp[i]) != 0 {
            return Err(FecError::Uncorrectable);
        }
    }

    let mut payload = [0u8; PAYLOAD_LEN];
    payload.copy_from_slice(&cw[..PAYLOAD_LEN]);
    let mut corrected_whitened = [0u8; FRAME_LEN];
    for i in 0..FRAME_LEN {
        corrected_whitened[i] = cw[i] ^ WHITEN_MASK[i];
    }

    Ok(FecDecodeResult {
        payload,
        corrected_frame: corrected_whitened,
        errors_corrected: healed_indices.len(),
        error_positions: healed_indices,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heals_1_through_6_corrupted_bytes() {
        let payload = [0x41, 0x2A, 0x8F, 0x10, 0x77, 0x23, 0xC4, 0x09, 0xE5, 0x11, 0x50, 0x9B];
        let frame = encode_frame(&payload);

        // Clean decode
        let clean = decode_frame(&frame).unwrap();
        assert_eq!(clean.payload, payload);
        assert_eq!(clean.errors_corrected, 0);

        // Corrupt 1..=6 distinct positions (scattered across payload and parity)
        let attack_positions = [0usize, 4, 11, 13, 19, 23];
        for count in 1..=6 {
            let mut rx = frame;
            for &pos in &attack_positions[..count] {
                rx[pos] ^= 0xA7;
            }
            let dec = decode_frame(&rx).unwrap();
            assert_eq!(dec.payload, payload);
            assert_eq!(dec.errors_corrected, count);
            assert_eq!(dec.error_positions, attack_positions[..count]);
        }
    }

    #[test]
    fn heals_6_byte_contiguous_wind_burst() {
        let payload = [0x55, 0x00, 0x00, 0xFF, 0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF0];
        let frame = encode_frame(&payload);
        let mut rx = frame;
        // Wipe 6 consecutive bytes mid-frame
        for pos in 6..12 {
            rx[pos] = 0x00;
        }
        let dec = decode_frame(&rx).unwrap();
        assert_eq!(dec.payload, payload);
        assert!(dec.errors_corrected <= 6);
    }

    #[test]
    fn rejects_7_corrupted_bytes() {
        let payload = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xAA, 0xBB, 0xCC];
        let mut rx = encode_frame(&payload);
        for pos in [0, 3, 6, 9, 12, 16, 21] {
            rx[pos] ^= 0xFF;
        }
        assert_eq!(decode_frame(&rx), Err(FecError::Uncorrectable));
    }
}
