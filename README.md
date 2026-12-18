# WHITEOUT

**Zero-hardware acoustic walkie-talkie data bridge + deterministic Bayesian alpine search & rescue + true 1:1m Synthetic-Vision field navigation.**

Built with a single shared **Rust** core (`whiteout-core`) compiling to both **WebAssembly (`196 KB`)** for offline phones in Airplane Mode and **AWS Lambda ARM64 (Graviton2)** for Step Functions fan-out inference.

---

## The Problem

When trekkers go missing in Himalayan winter whiteouts, cellular networks do not exist and rescuers in the field carry only two everyday devices: an offline smartphone and a dumb analog FM walkie-talkie (`300–3,000 Hz` voice passband). Rescuers lose critical hours searching by intuition while hypothermia clocks tick down.

**WHITEOUT** turns any ordinary analog walkie-talkie into a bidirectional, error-corrected **24-byte semantic telemetry & cloud-inference bus** — requiring zero extra cables, zero LoRa pucks, and zero internet on the mountain.

---

## Architecture

```text
[Offline Field Phone (Rust WASM)]
  • True 1:1m First-Person Synthetic Vision (Catmull-Rom bicubic terrain + 2.7m blue A* safe trail)
  • Offline GPS + Magnetometer Compass + Cached AWS Open Data Terrarium DEM (IndexedDB)
  • Encodes 12B observation -> RS(24,12) GF(256) -> 750–2,250 Hz 16-FSK acoustic chirp
        │
        ▼  (Acoustic Air-Gap -> Any Analog FM Walkie-Talkie 5–15 km)
        │
[Basecamp Command Center (Daylight Swiss Maquette 3D + Signal Lab)]
  • Web Audio API (EC/NS/AGC disabled) + Goertzel preamble-locked demodulator
  • Reed-Solomon GF(256) heals up to 6 corrupted bytes (survives 220 ms wind-slap bursts)
  • 2P-Set CRDT blocks duplicate radio echoes & supports instant deterministic rollback
        │
        ▼  (Local Rust WASM or AWS Step Functions Express Map -> 10x Rust ARM64 Lambdas)
        │
[Bayesian Terrain + Bioheat Engine]
  • 10,000 deterministic terrain-constrained particles (Drainage / Contour / Shelter archetypes)
  • -6.5°C / 1,000m adiabatic lapse-rate microclimate + NWS wind-chill core-temp ODE
  • Imperfect-POD negative-search Bayesian collapse
  • Weighted 2-Means compresses 10,000 particles into a 12-byte Gaussian Mixture Downlink
        │
        ▼  (Basecamp chirps 24-byte GMM update back over walkie-talkie)
        │
[Field Phone Decodes Offline -> Blue Safe Trail Dynamically Re-Routes Around Cliffs]
```

---

## Core Engineering Highlights

### 1. `WHITEOUT-16 AIR` Zero-Hardware Acoustic Modem (`codec.rs`, `rs_fec.rs`, `dsp.rs`)
- **Dynamic Global Bounding Box (`OperationalBox`):** Quantizes any `10.24 km × 10.24 km` operational region anywhere on Earth into 24 bits (~2.5 m precision) at **0 extra wire bytes**.
- **24-Byte Wire Frame:** `12-byte payload` (CRC-8/CCITT guarded) + `12-byte Reed-Solomon RS(24,12)` parity over `GF(256)` (`poly 0x11D`) with Berlekamp–Massey + Chien + Forney decoding + fixed LFSR whitening. Heals **up to 6 corrupted bytes (25% total frame corruption)**, verified in unit tests against a `220 ms` FM wind-slap dropout and `0 dB` blizzard static.
- **Analog FM Passband Physical Layer:** 16 orthogonal tones (`750–2,250 Hz`, `100 Hz` spacing, `Δf·T = 2.0` exact cycles inside centered `20 ms` Goertzel windows, `10 ms` echo guard interval, `200 ms` `1,500 Hz` walkie-talkie squelch wakeup pilot).

### 2. Conflict-Free Distributed State (`crdt.rs`)
- **2P-Set CRDT (`ObservationLog`):** Composite `(team_id << 8) | seq_num` idempotency keys guarantee duplicate radio echoes and multi-hop parrot relays never double-count Bayesian evidence.
- **Deterministic Rollback:** Tombstoning a misreported sector triggers an exact deterministic SplitMix64 replay over sorted active observations.

### 3. Physics, Pathfinding & 3D Visualization (`terrain.rs`, `bayesian.rs`, `pathfind.rs`)
- **Global AWS Open Data Topography:** Fetches real elevation PNGs on demand from [s3.amazonaws.com/elevation-tiles-prod/terrarium/](https://s3.amazonaws.com/elevation-tiles-prod/terrarium/){z}/{x}/{y}.png (`(R×256 + G + B/256) − 32768`) and caches grids in IndexedDB.
- **Slope-Safe Alpine A\* Pathfinder:** 8-neighbor A\* with steep-grade penalties (`>34°` avalanche/cliff wall avoidance) + 2-pass Chaikin smoothing.
- **Daylight Swiss Maquette Basecamp & 1:1m Human-Scale Rescuer POV:** Custom GLSL hillshading, hairline `fwidth()` topographic isolines, Rayleigh daylight sky dome, full yaw/pitch camera control (`1.8 m` human eye / `6 m` over-shoulder chase), crimson `>35°` cliff hazard overlays, and an animated `2.7 m` electric-blue walking corridor.

### 4. AWS Serverless Backend (`crates/whiteout-lambdas`, `infra/`)
- Three ARM64 Graviton2 Rust Lambda binaries (`ingest`, `shard_worker`, `reducer`) sharing `whiteout-core` with zero protocol drift.
- Defined via AWS SAM (`infra/template.yaml`) and AWS Step Functions Express Map (`infra/statemachine.asl.json`) + DynamoDB 2P-Set CRDT table + S3 ephemeral shards bucket.

---

## Verified Test Suite

```text
whiteout-core    : 16/16 unit tests passing (CRC-8, RS(24,12) 1..6 byte + burst healing,
                   16-FSK 44.1k/48k + 0 dB FM static + 220ms wind-slap, 2P-Set CRDT
                   commutativity/rollback, Bayesian negative-search target shift, A* cliff detour)
whiteout-lambdas : End-to-end ingest (4-byte corrupted frame) -> 4x shard_worker -> reducer test
whiteout-wasm    : 196 KB compiled WebAssembly binary
web/             : 0 oxlint warnings, clean TypeScript + Vite production bundle
```

---

## Quickstart (Local)

### Prerequisites
- Rust (`rustup target add wasm32-unknown-unknown`) + `wasm-pack`
- [Bun](https://bun.sh/) (`>= 1.2`)

### Build & Run
```bash
# 1. Run full Rust test suite (core + lambda pipeline)
cargo test --workspace -- --nocapture

# 2. Build WebAssembly engine into web/src/wasm
wasm-pack build crates/whiteout-wasm --target web --out-dir ../../web/src/wasm

# 3. Install & start frontend
cd web
bun install
bun run dev
```

### Deploy AWS Serverless Pipeline (Optional)
```bash
# Requires AWS CLI, SAM CLI, and cargo-lambda
cd infra
sam build && sam deploy --guided
```

---

## Project Structure

```text
├── crates/
│   ├── whiteout-core/      # Pure Rust: codec, RS(24,12), 16-FSK DSP, CRDT, DEM, Bayesian, A*
│   ├── whiteout-wasm/      # wasm-bindgen bridge for offline browser / PWA
│   └── whiteout-lambdas/   # 3 ARM64 Rust Lambda handlers (ingest, shard_worker, reducer)
├── infra/
│   ├── template.yaml       # AWS SAM template (DynamoDB, S3, Lambdas, Step Functions)
│   └── statemachine.asl.json
└── web/                    # Vite + React + TypeScript + Three.js + Web Audio PWA
```

---

## License

MIT © 2026 Dhwanit Patel
