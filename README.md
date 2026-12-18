<div align="center">

# WHITEOUT

**Zero-hardware acoustic walkie-talkie data bridge · Deterministic Bayesian alpine SAR · 1:1m Synthetic-Vision 3D navigation**

[![Rust](https://img.shields.io/badge/Rust-Core%20%2B%20WASM%20%2B%20ARM64-0f172a?style=flat-square&logo=rust&logoColor=white)](crates/whiteout-core)
[![WebAssembly](https://img.shields.io/badge/WASM-204%20KB%20(94%20KB%20gzip)-654ff0?style=flat-square&logo=webassembly&logoColor=white)](crates/whiteout-wasm)
[![AWS](https://img.shields.io/badge/AWS-Step%20Functions%20%2B%20ARM64%20Lambda-ff9900?style=flat-square&logo=amazonwebservices&logoColor=white)](infra/template.yaml)
[![Three.js](https://img.shields.io/badge/Three.js-Custom%20GLSL%201%3A1m%20SVS-0284c7?style=flat-square&logo=threedotjs&logoColor=white)](web/src/components)
[![Tests](https://img.shields.io/badge/Tests-17%2F17%20Passing-059669?style=flat-square)](#verified-benchmarks--test-suite)
[![License: MIT](https://img.shields.io/badge/License-MIT-334155?style=flat-square)](LICENSE)

*Turns any dumb analog FM walkie-talkie and an offline smartphone into a bidirectional, error-corrected cloud-inference bus for winter mountain rescue — zero cables, zero LoRa hardware, zero cellular signal.*

</div>

---

<!-- Drop screenshots at docs/basecamp.png and docs/rescuer-pov.png and uncomment below for visual hero -->
<!--
| Basecamp 3D · Daylight Swiss Maquette | Rescuer POV · 1:1m Human-Scale Synthetic Vision |
| :---: | :---: |
| ![Basecamp 3D](docs/basecamp.png) | ![Rescuer POV](docs/rescuer-pov.png) |
-->

## Why WHITEOUT Exists

During Himalayan winter whiteouts, cellular networks do not exist, satellite messengers are rare among local trek teams, and search crews on the mountain carry only two everyday devices: **an offline smartphone** and **a standard analog FM walkie-talkie** (`300–3,000 Hz` voice passband).

Rather than inventing custom RF hardware or rebuilding radio chat, **WHITEOUT** treats the analog voice channel as a **24-byte semantic state-compression bus** bridging heavy cloud inference at Basecamp to offline phones in the blizzard:

1. **Uplink (`24 bytes`):** A rescuer in Airplane Mode taps **Sector Clear**; their phone emits a `~2.3s` `16-FSK` acoustic chirp into their walkie-talkie mic.
2. **Heal & Deduplicate:** Basecamp demodulates the chirp through FM static, heals up to **6 completely destroyed bytes** via `GF(256)` Reed-Solomon, and deduplicates echoes/relays through a **2P-Set CRDT**.
3. **Cloud Fan-Out:** Ten deterministic shards (running the exact same Rust core on **WASM** or **AWS Step Functions + ARM64 Graviton2 Lambdas**) simulate **10,000 terrain-constrained particles** with `-6.5°C/km` adiabatic lapse-rate bioheat decay and imperfect-POD Bayesian collapse.
4. **Downlink (`24 bytes`):** Weighted 2-Means compresses all 10,000 particles into two Gaussian survival clusters (`12B payload + 12B RS parity`) and chirps them back over the walkie-talkie — updating every offline rescuer's **1:1m First-Person Synthetic-Vision blue trail** automatically.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Field["Offline Field Phone · Airplane Mode (Rust WASM + PWA)"]
        SVS["1:1m Synthetic Vision<br/>Catmull-Rom DEM + 2.7m A* Trail"]
        TX["16-FSK + RS(24,12)<br/>750–2,250 Hz Chirp TX"]
        SVS --> TX
    end

    subgraph RF["Existing Analog FM Walkie-Talkie (Zero Hardware)"]
        AIR["300–3,000 Hz Voice Passband<br/>5–15 km VHF/UHF Broadcast"]
    end

    subgraph Basecamp["Basecamp Command · Daylight Swiss Maquette 3D"]
        RX["Web Audio API (EC/NS/AGC Off)<br/>Goertzel Sync + GF(256) Heal"]
        CRDT["2P-Set CRDT Log<br/>Idempotent Echo Dedupe + Rollback"]
        RX --> CRDT
    end

    subgraph Cloud["AWS Serverless Fan-Out (Rust ARM64 Graviton2)"]
        SFN["Step Functions Express Map<br/>MaxConcurrency: 10"]
        SHARD["10x Shard Workers<br/>10,000 Bioheat Particles"]
        RED["Reducer Lambda<br/>64x64 Heatmap + 12B GMM"]
        DDB[("DynamoDB<br/>CRDT Log")]
        DEM[("AWS Open Data S3<br/>Terrarium DEM")]
        SFN --> SHARD --> RED
        CRDT --> DDB
        DEM --> SHARD
    end

    TX -- "Acoustic Air-Gap" --> AIR
    AIR -- "Live Mic / FM Channel" --> RX
    CRDT --> SFN
    RED -- "24B GMM Chirp Downlink" --> AIR
    AIR -- "Offline Decode -> Re-Routes Blue Trail" --> SVS
```

---

## Protocol & Engineering Deep Dive

### 1. `WHITEOUT-16 AIR` Physical & Wire Layer (`codec.rs` · `rs_fec.rs` · `dsp.rs`)

Every frame is strictly **24 bytes** (`12B payload + 12B Reed-Solomon parity`), XOR-whitened with a fixed 24-byte LFSR mask so zero-heavy payloads never produce monotonous tones. Coordinates are dynamically quantized against a session `OperationalBox` (`10.24 km × 10.24 km` anywhere on Earth, true `cos(lat)` spherical scaling) — achieving **~2.5 m precision at 0 extra wire bytes**.

| Bytes | Size | Uplink Observation (`NegSweep` / `Clue` / `Sos`) | Downlink Posterior (`DownlinkGmm`) |
| :---: | :---: | :--- | :--- |
| `0` | 8 bits | `ver[2]` · `type[2]` · `team_id[4]` | `ver[2]` · `type=3[2]` · `state_rev[4]` |
| `1` | 8 bits | `seq_num` (CRDT idempotency key with `team_id`) | `obs_count` (total observations folded) |
| `2..4` | 24 bits | Quantized `ΔLat[12]` + `ΔLon[12]` (~2.5 m) | Primary hotspot `C1 ΔLat[12]` + `ΔLon[12]` |
| `5` | 8 bits | Search `radius_m` (`10 m` step, `0..2550 m`) | Primary spread `C1 σ_m` (`10 m` step) |
| `6..8` | 24 bits | `POD[8]` · `visibility_m[8]` · `temp_c[8]` | Secondary hotspot `C2 ΔLat[12]` + `ΔLon[12]` |
| `9..10` | 16 bits | `mission_min[12]` · `flags[4]` | `C2 σ_m[8]` · `c1_weight[4]` · `survival_prob[4]` |
| `11` | 8 bits | **CRC-8/CCITT** (`poly 0x07`) hard integrity gate | **CRC-8/CCITT** (`poly 0x07`) hard integrity gate |
| `12..23` | 96 bits | **Reed-Solomon `RS(24,12)` over `GF(256)` (`0x11D`)** | **Reed-Solomon `RS(24,12)` over `GF(256)` (`0x11D`)** |

**Acoustic Modulation Parameters (Zero-Hardware Air-Gap):**
- **Carrier Bank:** 16 orthogonal tones (`750 + 100k Hz`, `k = 0..15` → `750–2,250 Hz`), dead-center inside analog FM walkie-talkies' `300–3,000 Hz` bandpass.
- **Orthogonality & Echo Immunity:** `30 ms` Hann-ramped active tone (centered `20 ms` Goertzel DFT window where `Δf · T = 100 × 0.02 = 2.0` exact cycles) + `10 ms` multipath echo guard interval.
- **Squelch Wakeup Pilot:** `200 ms` `1,500 Hz` pilot tone opens cheap handheld squelch and settles AGC *before* the 4-symbol sync preamble `[0, 15, 5, 10]`.
- **Error Recovery:** Berlekamp–Massey + Chien search + Forney error evaluator + mandatory post-correction syndrome verification heals up to **6 corrupted bytes (25% total packet loss)** with zero silent miscorrections.

### 2. Conflict-Free Distributed State (`crdt.rs`)
- **2P-Set CRDT (`ObservationLog`):** Deduplicates acoustic echoes and multi-hop parrot relays using composite `(team_id << 8) | seq_num` keys so negative-search evidence is never double-counted.
- **Deterministic Replay & Rollback:** Tombstoning a misreported observation triggers a bit-exact `SplitMix64` replay over chronologically sorted active observations across all shards.

### 3. Physics, Pathfinding & Dual 3D Visualization (`terrain.rs` · `bayesian.rs` · `pathfind.rs`)
- **Global AWS Open Data Topography:** Fetches real elevation tiles directly from `[s3.amazonaws.com/elevation-tiles-prod/terrarium/](https://s3.amazonaws.com/elevation-tiles-prod/terrarium/){z}/{x}/{y}.png` (`(R×256 + G + B/256) − 32768`) for any peak or custom GPS coordinate on Earth, cached in IndexedDB for Airplane Mode.
- **Lapse-Rate Bioheat + Imperfect POD:** Models 3 lost-person archetypes (*Drainage-Seeker* 45%, *Contour-Follower* 35%, *Shelter-Huddler* 20%) under `-6.5°C / 1,000 m` adiabatic cooling, TPI ridge wind exposure (`0.45×–1.55×`), NWS wind-chill core-temp decay, and imperfect visibility-capped detection (`POD ≤ 0.94`).
- **Slope-Safe Alpine A\* Pathfinder:** 8-neighbor A\* avoiding `>34°` avalanche/cliff faces (with orthogonal corner-cut protection) + 2-pass Chaikin smoothing.
- **Daylight Swiss Maquette + True 1:1m Human-Scale SVS:** Basecamp renders a clean architectural glacier-white relief with GPU `fwidth()` contours and rescue-orange probability bands. Clicking **Team 1 → Enter POV** drops into a seamless radial-concentrated `180×180` Catmull-Rom bicubic terrain at true **`1.8 m` human eye height** (toggleable `6 m` over-shoulder chase), full yaw/pitch Rayleigh daylight sky dome, `100 m` ground range rings, crimson `>35°` cliff warnings, and an animated `2.7 m` electric-blue walking trail.

---

## Verified Benchmarks & Test Suite

| Subsystem | Verification Result |
| :--- | :--- |
| **`whiteout-core` (Rust)** | **16 / 16 passing** (`0.23s`) — CRC-8, `RS(24,12)` 1..6 byte & 6-byte contiguous burst healing, `44.1 kHz` / `48 kHz` 16-FSK roundtrip, `0 dB` FM static survival, `220 ms` wind-slap burst healing (`3` corrupted bytes repaired at `32.3 dB`), 2P-Set CRDT commutativity/rollback, Bayesian negative-search target shift (`2,024 m`, `-14.2°C` summit lapse), and A\* cliff detour |
| **`whiteout-lambdas` (Rust)** | **1 / 1 passing** — End-to-end 4-byte corrupted radio frame → `ingest` RS heal → 4 parallel `shard_worker` runs → `reducer` 24-byte GMM downlink + safe A\* path |
| **`whiteout-wasm` (WASM)** | Compiled via `wasm-pack`: **`204.47 KB`** raw (**`93.94 KB`** gzipped) |
| **`web/` (TypeScript + Three.js)** | **`0` warnings / `0` errors** (`oxlint` across 11 files) · clean `tsc -b && vite build` |

---

## Honest Physical Constraints & Limitations

- **Air-gap wind noise:** In extreme `>60 km/h` ridge gusts, holding a phone speaker in open air next to a walkie-talkie mic degrades SNR unless shielded inside a jacket or coupled via a standard ₹150 `3.5mm-to-K1` audio cable.
- **Line-of-sight RF shadowing:** Analog VHF/UHF handhelds are terrain-blocked in deep valleys unless a ridge-top unit relays the chirp (which the 2P-Set CRDT supports natively without double-counting).
- **DEM spatial resolution:** Global public Terrarium tiles provide ~30 m base spacing; Catmull-Rom bicubic interpolation gives smooth human-scale geometry for slope guidance, not centimeter-level boulder/crevasse detection.
- **Cloud deployment note:** The three ARM64 Lambda binaries (`ingest`, `shard_worker`, `reducer`) and SAM/Step Functions templates (`infra/`) compile and pass end-to-end tests locally; deploying to AWS requires `aws`, `sam`, and `cargo-lambda`.

---

## Quickstart

### Local Development
```bash
# Prerequisites: Rust (with wasm32-unknown-unknown target), wasm-pack, Bun >= 1.2

# 1. Run full Rust test suite (core + AWS Lambda pipeline)
cargo test --workspace -- --nocapture

# 2. Compile shared Rust core to WebAssembly
wasm-pack build crates/whiteout-wasm --target web --out-dir ../../web/src/wasm

# 3. Launch Daylight Swiss Basecamp + 1:1m Synthetic Vision POV
cd web
bun install
bun run dev
```

### Deploy AWS Serverless Backend (Optional)
```bash
# Prerequisites: AWS CLI, AWS SAM CLI, cargo-lambda
cd infra
sam build && sam deploy --guided
```

---

## Repository Layout

```text
whiteout-air/
├── crates/
│   ├── whiteout-core/        # Shared Rust engine: codec, RS(24,12), 16-FSK DSP, CRDT, DEM, Bayesian, A*
│   ├── whiteout-wasm/        # wasm-bindgen bridge compiling whiteout-core into a 94 KB gzipped WASM binary
│   └── whiteout-lambdas/     # 3 ARM64 Graviton2 Lambda binaries: ingest, shard_worker, reducer
├── infra/
│   ├── template.yaml         # AWS SAM IaC: DynamoDB CRDT table, S3 shards, ARM64 Lambdas, Express Map
│   └── statemachine.asl.json # AWS Step Functions 10-way parallel Bayesian fan-out/reduce definition
├── web/
│   ├── public/               # Offline PWA manifest + cache-first Service Worker (Airplane Mode ready)
│   └── src/
│       ├── components/       # TerrainViewport (Maquette 3D), FieldPovViewport (1:1m SVS), FieldConsole, SpectrogramPanel
│       ├── lib/              # AWS Open Data Terrarium DEM loader + IndexedDB cache, Web Audio Ring-Capture Modem
│       └── types/            # Strict TypeScript interfaces mirrored 1:1 with whiteout-core
├── LICENSE                   # MIT License
└── README.md
```

---

## License

MIT © 2026 Dhwanit Patel
