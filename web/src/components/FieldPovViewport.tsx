import { useEffect, useRef } from "react";
import * as THREE from "three";

import type { LoadedDem, OperationalBox, SafePath } from "../types/whiteout";

interface FieldPovViewportProps {
  dem: LoadedDem | null;
  bbox: OperationalBox;
  teamPos: { lat: number; lon: number };
  headingDeg: number;
  pitchDeg: number;
  cameraHeightMode: "EYE" | "CHASE";
  safePath: SafePath | null;
  targetPos: { lat: number; lon: number; sigmaM: number } | null;
  onLookDelta: (yawDeltaDeg: number, pitchDeltaDeg: number) => void;
}

const METERS_PER_DEG_LAT = 111_320;
const GRID_SEGMENTS = 180;
const RADIAL_EXTENT_M = 5200;

// Smooth Daylight Alpine Rayleigh Sky Dome (look straight up at real Himalayan azure sky!)
const SKY_VERT = /* glsl */ `
  varying vec3 vDir;
  void main() {
    vDir = normalize(position);
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const SKY_FRAG = /* glsl */ `
  varying vec3 vDir;

  void main() {
    vec3 dir = normalize(vDir);
    float up = clamp(dir.y, -0.15, 1.0);

    vec3 horizonMist = vec3(0.87, 0.915, 0.96);
    vec3 midSky = vec3(0.57, 0.74, 0.91);
    vec3 zenithBlue = vec3(0.27, 0.49, 0.76);

    vec3 sky = mix(horizonMist, midSky, smoothstep(0.0, 0.24, up));
    sky = mix(sky, zenithBlue, smoothstep(0.22, 0.85, up));

    // Subtle crisp high-altitude winter sun glow
    vec3 sunDir = normalize(vec3(0.60, 0.42, -0.68));
    float sunDot = max(dot(dir, sunDir), 0.0);
    sky += vec3(1.0, 0.96, 0.88) * pow(sunDot, 22.0) * 0.28;
    sky += vec3(1.0, 0.99, 0.96) * pow(sunDot, 280.0) * 0.55;

    // Below-horizon bounce blend
    sky = mix(vec3(0.79, 0.85, 0.91), sky, smoothstep(-0.12, 0.02, dir.y));
    gl_FragColor = vec4(sky, 1.0);
  }
`;

// True 1:1 Meter Daylight Swiss Maquette Synthetic Vision Terrain
const SVS_TERRAIN_VERT = /* glsl */ `
  varying float vElevM;
  varying vec3 vNormalW;
  varying vec3 vWorldPos;

  void main() {
    vec4 wp = modelMatrix * vec4(position, 1.0);
    vWorldPos = wp.xyz;
    vElevM = position.y;
    vNormalW = normalize(mat3(modelMatrix) * normal);
    gl_Position = projectionMatrix * viewMatrix * wp;
  }
`;

const SVS_TERRAIN_FRAG = /* glsl */ `
  uniform float uMinElev;
  uniform float uMaxElev;
  uniform vec3 uCamPos;
  uniform vec3 uRescuerXZ;
  uniform vec3 uHorizonColor;

  varying float vElevM;
  varying vec3 vNormalW;
  varying vec3 vWorldPos;

  void main() {
    float elevM = uMinElev + vElevM;
    float normH = clamp((elevM - uMinElev) / max(uMaxElev - uMinElev, 1.0), 0.0, 1.0);
    vec3 N = normalize(vNormalW);

    // Crisp alpine daylight sun + cool glacier shadow fill
    vec3 sunDir = normalize(vec3(0.60, 0.50, -0.62));
    vec3 fillDir = normalize(vec3(-0.62, 0.45, 0.64));
    float diff = max(dot(N, sunDir), 0.0);
    float fill = max(dot(N, fillDir), 0.0);

    float slopeDeg = degrees(acos(clamp(N.y, 0.0, 1.0)));
    float rockMask = smoothstep(28.0, 40.0, slopeDeg);

    vec3 glacierSnow = vec3(0.95, 0.97, 0.995);
    vec3 alpineSlate = vec3(0.68, 0.74, 0.82);
    vec3 baseAlbedo = mix(vec3(0.84, 0.89, 0.94), glacierSnow, smoothstep(0.12, 0.55, normH));
    baseAlbedo = mix(baseAlbedo, alpineSlate, rockMask * 0.62);

    vec3 col = baseAlbedo * (0.42 * vec3(0.66, 0.79, 0.94) + 0.76 * diff * vec3(1.03, 0.99, 0.94) + 0.16 * fill * vec3(0.75, 0.85, 0.96));

    // Avalanche / Cliff Hazard Warning (>35 deg steep walls glow subtle Swiss crimson-orange)
    float danger = smoothstep(35.0, 43.0, slopeDeg);
    if (danger > 0.01) {
      float hatch = abs(fract((vWorldPos.x + vWorldPos.z) * 0.08) - 0.5);
      float stripe = smoothstep(0.32, 0.18, hatch);
      col = mix(col, vec3(0.92, 0.24, 0.20), danger * (0.28 + 0.24 * stripe));
    }

    // Subtle hairline topographic contours (25m fine near ground, 100m major on distant peaks)
    float fFine = abs(fract(elevM / 25.0 - 0.5) - 0.5) / max(fwidth(elevM / 25.0), 0.001);
    float fineLine = (1.0 - smoothstep(0.45, 1.35, fFine)) * (1.0 - smoothstep(250.0, 1100.0, length(vWorldPos - uCamPos)));
    float fMaj = abs(fract(elevM / 100.0 - 0.5) - 0.5) / max(fwidth(elevM / 100.0), 0.001);
    float majLine = 1.0 - smoothstep(0.55, 1.5, fMaj);

    col = mix(col, vec3(0.32, 0.48, 0.64), fineLine * 0.18);
    col = mix(col, vec3(0.20, 0.34, 0.50), majLine * 0.26);

    // Meaningful human-scale 100m ground range rings radiating from rescuer boots
    float groundDist = length(vWorldPos.xz - uRescuerXZ.xz);
    if (groundDist > 20.0 && groundDist < 650.0) {
      float fRing = abs(fract(groundDist / 100.0 - 0.5) - 0.5) / max(fwidth(groundDist / 100.0), 0.002);
      float ringLine = (1.0 - smoothstep(0.5, 1.4, fRing)) * (1.0 - groundDist / 650.0);
      col = mix(col, vec3(0.06, 0.48, 0.85), ringLine * 0.28);
    }

    // Real aerial-perspective alpine haze (distant ridges blend into pale sky horizon)
    float camDist = length(vWorldPos - uCamPos);
    float haze = 1.0 - exp(-pow(camDist / 3400.0, 1.35));
    col = mix(col, uHorizonColor, clamp(haze, 0.0, 0.92));

    gl_FragColor = vec4(col, 1.0);
  }
`;

// Crisp Tesla FSD Electric-Blue Walking Corridor (2.7m wide at true human scale)
const TESLA_RIBBON_VERT = /* glsl */ `
  varying vec2 vUv;
  varying float vCamDist;

  void main() {
    vUv = uv;
    vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
    vCamDist = -mvPos.z;
    gl_Position = projectionMatrix * mvPos;
  }
`;

const TESLA_RIBBON_FRAG = /* glsl */ `
  uniform float uTime;
  varying vec2 vUv;
  varying float vCamDist;

  void main() {
    float edge = abs(vUv.x - 0.5) * 2.0;
    float carpet = (1.0 - smoothstep(0.20, 0.96, edge)) * 0.62;
    float rails = smoothstep(0.76, 0.90, edge) * (1.0 - smoothstep(0.90, 1.0, edge)) * 0.95;

    // Animated forward-gliding chevron pulses (1 chevron every ~6m)
    float arrowWave = fract(vUv.y * 0.16 - uTime * 1.45 - abs(vUv.x - 0.5) * 0.95);
    float chevron = smoothstep(0.14, 0.0, abs(arrowWave - 0.5)) * (1.0 - smoothstep(0.50, 0.80, edge));

    vec3 teslaBlue = vec3(0.02, 0.47, 0.98);
    vec3 pureWhite = vec3(0.95, 0.99, 1.0);
    vec3 col = mix(teslaBlue, pureWhite, clamp(chevron * 0.92 + rails * 0.35, 0.0, 1.0));

    float distFade = 1.0 - smoothstep(700.0, 2600.0, vCamDist);
    float alpha = clamp((carpet + rails + chevron * 0.55) * distFade, 0.0, 0.96);
    gl_FragColor = vec4(col, alpha);
  }
`;

function metersPerDegLon(centerLat: number): number {
  return METERS_PER_DEG_LAT * Math.max(0.05, Math.abs(Math.cos((centerLat * Math.PI) / 180)));
}

function latLonToMeters(lat: number, lon: number, bbox: OperationalBox): { x: number; z: number } {
  const mLon = metersPerDegLon(bbox.center_lat);
  return {
    x: (lon - bbox.center_lon) * mLon,
    z: -(lat - bbox.center_lat) * METERS_PER_DEG_LAT,
  };
}

function cubic1D(p0: number, p1: number, p2: number, p3: number, t: number): number {
  const t2 = t * t;
  const t3 = t2 * t;
  return (
    0.5 *
    (2 * p1 +
      (-p0 + p2) * t +
      (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 +
      (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
  );
}

/**
 * C1-smooth Catmull-Rom bicubic elevation lookup in true meters relative to dem.minElev.
 * Eliminates coarse 80m planar facets when standing at 1.8m human eye height.
 */
function sampleElevBicubicRelM(
  dem: LoadedDem,
  bbox: OperationalBox,
  xM: number,
  zM: number,
): number {
  const halfW = bbox.half_span_lon * metersPerDegLon(bbox.center_lat);
  const halfH = bbox.half_span_lat * METERS_PER_DEG_LAT;
  const u = Math.max(0, Math.min(1, (xM + halfW) / (2 * halfW)));
  const v = Math.max(0, Math.min(1, (zM + halfH) / (2 * halfH)));

  const gx = u * (dem.width - 1);
  const gy = v * (dem.height - 1);
  const ix = Math.floor(gx);
  const iy = Math.floor(gy);
  const tx = gx - ix;
  const ty = gy - iy;

  const get = (c: number, r: number) => {
    const cc = Math.max(0, Math.min(dem.width - 1, c));
    const rr = Math.max(0, Math.min(dem.height - 1, r));
    return dem.elevations[rr * dem.width + cc];
  };

  const rowVals = [0, 0, 0, 0];
  for (let j = -1; j <= 2; j++) {
    rowVals[j + 1] = cubic1D(
      get(ix - 1, iy + j),
      get(ix, iy + j),
      get(ix + 1, iy + j),
      get(ix + 2, iy + j),
      tx,
    );
  }
  const elev = cubic1D(rowVals[0], rowVals[1], rowVals[2], rowVals[3], ty);
  return elev - dem.minElev;
}

/**
 * Build a seamless radial-concentrated 180x180 terrain mesh in true 1:1 meters:
 * ~14.5m fine resolution right around the rescuer's boots, smoothly stretching to 5.2 km horizon peaks.
 */
function buildRadialTerrainGeo(
  dem: LoadedDem,
  bbox: OperationalBox,
  originX: number,
  originZ: number,
): THREE.BufferGeometry {
  const n = GRID_SEGMENTS + 1;
  const positions = new Float32Array(n * n * 3);
  const indices = new Uint32Array(GRID_SEGMENTS * GRID_SEGMENTS * 6);

  const warp = (t: number) => {
    const s = Math.sign(t);
    const a = Math.abs(t);
    return s * (0.26 * a + 0.74 * a * a) * RADIAL_EXTENT_M;
  };

  for (let r = 0; r < n; r++) {
    const tz = (r / GRID_SEGMENTS) * 2 - 1;
    const wz = originZ + warp(tz);
    for (let c = 0; c < n; c++) {
      const tx = (c / GRID_SEGMENTS) * 2 - 1;
      const wx = originX + warp(tx);
      const wy = sampleElevBicubicRelM(dem, bbox, wx, wz);
      const idx = (r * n + c) * 3;
      positions[idx] = wx;
      positions[idx + 1] = wy;
      positions[idx + 2] = wz;
    }
  }

  let ptr = 0;
  for (let r = 0; r < GRID_SEGMENTS; r++) {
    for (let c = 0; c < GRID_SEGMENTS; c++) {
      const a = r * n + c;
      const b = a + 1;
      const d = (r + 1) * n + c;
      const e = d + 1;
      indices[ptr++] = a;
      indices[ptr++] = d;
      indices[ptr++] = b;
      indices[ptr++] = b;
      indices[ptr++] = d;
      indices[ptr++] = e;
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geo.setIndex(new THREE.BufferAttribute(indices, 1));
  geo.computeVertexNormals();
  return geo;
}

/**
 * Resample SafePath every 10 meters and build a crisp 2.7m-wide Tesla electric-blue footpath ribbon
 * plus subtle 150m distance gate ticks along the ground.
 */
function buildHumanScalePathGroup(
  path: SafePath,
  bbox: OperationalBox,
  dem: LoadedDem,
  ribbonMat: THREE.ShaderMaterial,
): THREE.Group | null {
  if (path.waypoints.length < 2) return null;

  const rawXZ = path.waypoints.map((wp) => latLonToMeters(wp.lat, wp.lon, bbox));
  const dense: Array<{ x: number; z: number; dist: number }> = [];
  let accum = 0;
  dense.push({ x: rawXZ[0].x, z: rawXZ[0].z, dist: 0 });

  for (let i = 1; i < rawXZ.length; i++) {
    const p0 = rawXZ[i - 1];
    const p1 = rawXZ[i];
    const segLen = Math.hypot(p1.x - p0.x, p1.z - p0.z);
    const subSteps = Math.max(1, Math.ceil(segLen / 10.0));
    for (let s = 1; s <= subSteps; s++) {
      const f = s / subSteps;
      const x = p0.x + (p1.x - p0.x) * f;
      const z = p0.z + (p1.z - p0.z) * f;
      accum += segLen / subSteps;
      dense.push({ x, z, dist: accum });
    }
  }

  const halfWidth = 1.35; // 2.7 meters wide = realistic mountain trail!
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  const group = new THREE.Group();
  const gateGeo = new THREE.CylinderGeometry(0.08, 0.08, 1.6, 8);
  const gateMat = new THREE.MeshBasicMaterial({
    color: 0x0284c7,
    transparent: true,
    opacity: 0.7,
  });
  let nextGateM = 150;

  for (let i = 0; i < dense.length; i++) {
    const curr = dense[i];
    const prev = dense[Math.max(0, i - 1)];
    const next = dense[Math.min(dense.length - 1, i + 1)];
    let tx = next.x - prev.x;
    let tz = next.z - prev.z;
    const len = Math.hypot(tx, tz) || 1;
    tx /= len;
    tz /= len;
    const rx = -tz;
    const rz = tx;

    const lx = curr.x - rx * halfWidth;
    const lz = curr.z - rz * halfWidth;
    const rxP = curr.x + rx * halfWidth;
    const rzP = curr.z + rz * halfWidth;

    const yL = sampleElevBicubicRelM(dem, bbox, lx, lz) + 0.24;
    const yR = sampleElevBicubicRelM(dem, bbox, rxP, rzP) + 0.24;
    positions.push(lx, yL, lz, rxP, yR, rzP);
    uvs.push(0, curr.dist, 1, curr.dist);

    if (i < dense.length - 1) {
      const b = i * 2;
      indices.push(b, b + 1, b + 2, b + 1, b + 3, b + 2);
    }

    // Subtle 150m trail-edge scale markers (gives instant human depth perception)
    if (curr.dist >= nextGateM && curr.dist < 1800) {
      nextGateM += 150;
      const postL = new THREE.Mesh(gateGeo, gateMat);
      postL.position.set(lx - rx * 0.4, yL + 0.8, lz - rz * 0.4);
      const postR = new THREE.Mesh(gateGeo, gateMat);
      postR.position.set(rxP + rx * 0.4, yR + 0.8, rzP + rz * 0.4);
      group.add(postL, postR);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  group.add(new THREE.Mesh(geo, ribbonMat));

  return group;
}

function disposeGroup(group: THREE.Group, sharedMats: Set<THREE.Material>): void {
  while (group.children.length > 0) {
    const child = group.children[0];
    group.remove(child);
    child.traverse((obj) => {
      if ((obj as THREE.Mesh).geometry) (obj as THREE.Mesh).geometry.dispose();
      const m = (obj as THREE.Mesh).material;
      if (Array.isArray(m)) {
        m.forEach((mat) => {
          if (!sharedMats.has(mat)) mat.dispose();
        });
      } else if (m && !sharedMats.has(m)) {
        m.dispose();
      }
    });
  }
}

export function FieldPovViewport({
  dem,
  bbox,
  teamPos,
  headingDeg,
  pitchDeg,
  cameraHeightMode,
  safePath,
  targetPos,
  onLookDelta,
}: FieldPovViewportProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const sceneRef = useRef<THREE.Scene | null>(null);
  const terrainMeshRef = useRef<THREE.Mesh | null>(null);
  const terrainMatRef = useRef<THREE.ShaderMaterial | null>(null);
  const ribbonGroupRef = useRef<THREE.Group | null>(null);
  const ribbonMatRef = useRef<THREE.ShaderMaterial | null>(null);
  const targetBeaconRef = useRef<THREE.Group | null>(null);
  const rescuerMarkerRef = useRef<THREE.Group | null>(null);
  const meshOriginRef = useRef<{ x: number; z: number } | null>(null);

  const camStateRef = useRef({
    pos: new THREE.Vector3(0, 100, 0),
    lookAt: new THREE.Vector3(0, 100, -100),
    initialized: false,
  });

  const propsRef = useRef({
    dem,
    bbox,
    teamPos,
    headingDeg,
    pitchDeg,
    cameraHeightMode,
    onLookDelta,
  });
  useEffect(() => {
    propsRef.current = {
      dem,
      bbox,
      teamPos,
      headingDeg,
      pitchDeg,
      cameraHeightMode,
      onLookDelta,
    };
  }, [dem, bbox, teamPos, headingDeg, pitchDeg, cameraHeightMode, onLookDelta]);

  // 1. Setup True 1:1m Daylight Alpine First-Person Scene + Sky Dome (ZERO fake snow)
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xdfe9f5);
    sceneRef.current = scene;

    // 25 cm near plane to 12 km far plane for razor-sharp human-scale + skyline depth
    const camera = new THREE.PerspectiveCamera(62, el.clientWidth / el.clientHeight, 0.25, 12000);

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: "high-performance",
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(el.clientWidth, el.clientHeight);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.02;
    el.appendChild(renderer.domElement);

    // Procedural Rayleigh Alpine Sky Dome (follows camera)
    const skyGeo = new THREE.SphereGeometry(9800, 32, 24);
    const skyMat = new THREE.ShaderMaterial({
      vertexShader: SKY_VERT,
      fragmentShader: SKY_FRAG,
      side: THREE.BackSide,
      depthWrite: false,
    });
    const skyDome = new THREE.Mesh(skyGeo, skyMat);
    scene.add(skyDome);

    const terrainMat = new THREE.ShaderMaterial({
      vertexShader: SVS_TERRAIN_VERT,
      fragmentShader: SVS_TERRAIN_FRAG,
      uniforms: {
        uMinElev: { value: 2000 },
        uMaxElev: { value: 3800 },
        uCamPos: { value: new THREE.Vector3() },
        uRescuerXZ: { value: new THREE.Vector3() },
        uHorizonColor: { value: new THREE.Color(0xdfe9f5) },
      },
    });
    terrainMatRef.current = terrainMat;

    const ribbonMat = new THREE.ShaderMaterial({
      vertexShader: TESLA_RIBBON_VERT,
      fragmentShader: TESLA_RIBBON_FRAG,
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      uniforms: { uTime: { value: 0 } },
    });
    ribbonMatRef.current = ribbonMat;

    // Subtle ground ring shown at rescuer feet when in 6m Over-Shoulder Chase mode
    const rescuerMarker = new THREE.Group();
    const footRing = new THREE.Mesh(
      new THREE.RingGeometry(0.65, 0.95, 28),
      new THREE.MeshBasicMaterial({
        color: 0x0284c7,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.9,
      }),
    );
    footRing.rotation.x = -Math.PI / 2;
    const footCore = new THREE.Mesh(
      new THREE.CircleGeometry(0.35, 20),
      new THREE.MeshBasicMaterial({ color: 0xffffff, side: THREE.DoubleSide }),
    );
    footCore.rotation.x = -Math.PI / 2;
    footCore.position.y = 0.03;
    rescuerMarker.add(footRing, footCore);
    rescuerMarker.visible = false;
    scene.add(rescuerMarker);
    rescuerMarkerRef.current = rescuerMarker;

    // Full 2-axis drag to look around AND look straight up into the sky!
    let dragging = false;
    let lastX = 0;
    let lastY = 0;
    const onPointerDown = (e: PointerEvent) => {
      dragging = true;
      lastX = e.clientX;
      lastY = e.clientY;
    };
    const onPointerMove = (e: PointerEvent) => {
      if (!dragging) return;
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      lastX = e.clientX;
      lastY = e.clientY;
      // Street-View natural grab: drag right pans left, drag down tilts up toward sky
      propsRef.current.onLookDelta(-dx * 0.24, dy * 0.22);
    };
    const onPointerUp = () => {
      dragging = false;
    };
    renderer.domElement.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("pointermove", onPointerMove);
    window.addEventListener("pointerup", onPointerUp);

    const ro = new ResizeObserver(() => {
      if (!el) return;
      const w = Math.max(1, el.clientWidth);
      const h = Math.max(1, el.clientHeight);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    ro.observe(el);

    let rafId = 0;
    const startTime = performance.now();
    const desiredPos = new THREE.Vector3();
    const desiredLook = new THREE.Vector3();

    const animate = () => {
      rafId = requestAnimationFrame(animate);
      const t = (performance.now() - startTime) * 0.001;
      ribbonMat.uniforms.uTime.value = t;

      const {
        dem: curDem,
        bbox: curBbox,
        teamPos: curPos,
        headingDeg: curHeading,
        pitchDeg: curPitch,
        cameraHeightMode: heightMode,
      } = propsRef.current;

      if (curDem) {
        const { x: rx, z: rz } = latLonToMeters(curPos.lat, curPos.lon, curBbox);
        const groundY = sampleElevBicubicRelM(curDem, curBbox, rx, rz);

        const yawRad = (curHeading * Math.PI) / 180;
        const pitchRad = (curPitch * Math.PI) / 180;
        const horizX = Math.sin(yawRad);
        const horizZ = -Math.cos(yawRad);

        const fx = horizX * Math.cos(pitchRad);
        const fy = Math.sin(pitchRad);
        const fz = horizZ * Math.cos(pitchRad);

        if (heightMode === "EYE") {
          // True 1.8m human eye level directly above snowpack
          desiredPos.set(rx, groundY + 1.85, rz);
          rescuerMarker.visible = false;
        } else {
          // 6m over-shoulder chase camera with guaranteed hillside clearance check
          const backX = rx - horizX * 9.0;
          const backZ = rz - horizZ * 9.0;
          const backGroundY = sampleElevBicubicRelM(curDem, curBbox, backX, backZ);
          desiredPos.set(backX, Math.max(groundY + 6.0, backGroundY + 2.6), backZ);
          rescuerMarker.position.set(rx, groundY + 0.28, rz);
          rescuerMarker.visible = true;
        }

        desiredLook.set(
          desiredPos.x + fx * 120,
          desiredPos.y + fy * 120,
          desiredPos.z + fz * 120,
        );

        if (!camStateRef.current.initialized) {
          camStateRef.current.pos.copy(desiredPos);
          camStateRef.current.lookAt.copy(desiredLook);
          camStateRef.current.initialized = true;
        } else {
          camStateRef.current.pos.lerp(desiredPos, 0.18);
          camStateRef.current.lookAt.lerp(desiredLook, 0.22);
        }

        camera.position.copy(camStateRef.current.pos);
        camera.lookAt(camStateRef.current.lookAt);
        skyDome.position.copy(camera.position);
        terrainMat.uniforms.uCamPos.value.copy(camera.position);
        terrainMat.uniforms.uRescuerXZ.value.set(rx, groundY, rz);
      }

      renderer.render(scene, camera);
    };
    animate();

    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
      renderer.domElement.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("pointerup", onPointerUp);
      skyGeo.dispose();
      skyMat.dispose();
      footRing.geometry.dispose();
      (footRing.material as THREE.Material).dispose();
      footCore.geometry.dispose();
      (footCore.material as THREE.Material).dispose();
      terrainMat.dispose();
      ribbonMat.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === el) el.removeChild(renderer.domElement);
    };
  }, []);

  // 2. Build/re-center radial-concentrated 1:1m terrain mesh when DEM loads or rescuer moves >220m
  useEffect(() => {
    const scene = sceneRef.current;
    const terrainMat = terrainMatRef.current;
    if (!scene || !terrainMat || !dem) return;

    const { x: tx, z: tz } = latLonToMeters(teamPos.lat, teamPos.lon, bbox);
    const prev = meshOriginRef.current;
    const needsRebuild =
      !terrainMeshRef.current || !prev || Math.hypot(tx - prev.x, tz - prev.z) > 220;

    if (!needsRebuild) return;

    if (terrainMeshRef.current) {
      scene.remove(terrainMeshRef.current);
      terrainMeshRef.current.geometry.dispose();
      terrainMeshRef.current = null;
    }

    const geo = buildRadialTerrainGeo(dem, bbox, tx, tz);
    meshOriginRef.current = { x: tx, z: tz };
    terrainMat.uniforms.uMinElev.value = dem.minElev;
    terrainMat.uniforms.uMaxElev.value = dem.maxElev;

    const mesh = new THREE.Mesh(geo, terrainMat);
    scene.add(mesh);
    terrainMeshRef.current = mesh;
  }, [dem, bbox, teamPos]);

  // Reset camera + mesh origin cleanly when switching peaks
  useEffect(() => {
    meshOriginRef.current = null;
    camStateRef.current.initialized = false;
  }, [dem, bbox]);

  // 3. Rebuild 2.7m-wide Tesla electric-blue footpath ribbon + 150m scale gates
  useEffect(() => {
    const scene = sceneRef.current;
    const ribbonMat = ribbonMatRef.current;
    if (!scene || !ribbonMat || !dem) return;

    if (ribbonGroupRef.current) {
      disposeGroup(ribbonGroupRef.current, new Set([ribbonMat]));
      scene.remove(ribbonGroupRef.current);
      ribbonGroupRef.current = null;
    }
    if (!safePath) return;

    const group = buildHumanScalePathGroup(safePath, bbox, dem, ribbonMat);
    if (group) {
      scene.add(group);
      ribbonGroupRef.current = group;
    }
  }, [safePath, dem, bbox]);

  // 4. Clean Emerald Arrival Pillar marking the Priority Search Zone in true meters
  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene || !dem) return;

    if (targetBeaconRef.current) {
      disposeGroup(targetBeaconRef.current, new Set());
      scene.remove(targetBeaconRef.current);
      targetBeaconRef.current = null;
    }
    if (!targetPos) return;

    const { x, z } = latLonToMeters(targetPos.lat, targetPos.lon, bbox);
    const groundY = sampleElevBicubicRelM(dem, bbox, x, z);

    const group = new THREE.Group();
    const beam = new THREE.Mesh(
      new THREE.CylinderGeometry(1.5, 9.0, 220, 24, 1, true),
      new THREE.MeshBasicMaterial({
        color: 0x059669,
        transparent: true,
        opacity: 0.24,
        side: THREE.DoubleSide,
        depthWrite: false,
      }),
    );
    beam.position.set(x, groundY + 110, z);
    group.add(beam);

    const ring = new THREE.Mesh(
      new THREE.RingGeometry(14, 18, 36),
      new THREE.MeshBasicMaterial({
        color: 0x059669,
        transparent: true,
        opacity: 0.85,
        side: THREE.DoubleSide,
      }),
    );
    ring.rotation.x = -Math.PI / 2;
    ring.position.set(x, groundY + 0.6, z);
    group.add(ring);

    scene.add(group);
    targetBeaconRef.current = group;
  }, [targetPos, dem, bbox]);

  return <div ref={containerRef} className="w-full h-full cursor-grab active:cursor-grabbing" />;
}
