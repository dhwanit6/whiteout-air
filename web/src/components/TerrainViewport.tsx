import { useEffect, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

import type {
  LoadedDem,
  LoggedObservation,
  OperationalBox,
  PosteriorSummary,
  SafePath,
} from "../types/whiteout";

interface TerrainViewportProps {
  dem: LoadedDem | null;
  bbox: OperationalBox;
  lkpLat: number;
  lkpLon: number;
  teamPos: { lat: number; lon: number };
  safePath: SafePath | null;
  posterior: PosteriorSummary | null;
  observations: LoggedObservation[];
  selectedTarget: { lat: number; lon: number };
  onSelectTarget: (lat: number, lon: number) => void;
  onJumpToTeamPov: () => void;
  showHeatmap: boolean;
  showParticles: boolean;
  showContours: boolean;
  pulseEvent: { lat: number; lon: number; id: number } | null;
}

const WORLD_SIZE = 128;
const HEATMAP_DIM = 64;
const METERS_PER_DEG_LAT = 111_320;

const TERRAIN_VERT = /* glsl */ `
  varying vec2 vUv;
  varying float vElev;
  varying vec3 vNormalW;
  varying vec3 vWorldPos;

  void main() {
    vUv = uv;
    vec4 worldPos = modelMatrix * vec4(position, 1.0);
    vWorldPos = worldPos.xyz;
    vElev = position.y;
    vNormalW = normalize(mat3(modelMatrix) * normal);
    gl_Position = projectionMatrix * viewMatrix * worldPos;
  }
`;

const TERRAIN_FRAG = /* glsl */ `
  uniform sampler2D uHeatmap;
  uniform float uMinElev;
  uniform float uMaxElev;
  uniform float uYScale;
  uniform float uShowHeatmap;
  uniform float uShowContours;
  uniform vec2 uPulseXZ;
  uniform float uPulseAge;

  varying vec2 vUv;
  varying float vElev;
  varying vec3 vNormalW;
  varying vec3 vWorldPos;

  // Swiss rescue thermal palette for high legibility on glacier-white relief
  vec3 swissHeat(float t) {
    vec3 c0 = vec3(0.99, 0.84, 0.45);
    vec3 c1 = vec3(0.96, 0.49, 0.14);
    vec3 c2 = vec3(0.86, 0.16, 0.16);
    if (t < 0.45) return mix(c0, c1, t / 0.45);
    return mix(c1, c2, (t - 0.45) / 0.55);
  }

  void main() {
    float elevM = uMinElev + vElev / max(uYScale, 0.0001);
    float normH = clamp((elevM - uMinElev) / max(uMaxElev - uMinElev, 1.0), 0.0, 1.0);
    vec3 N = normalize(vNormalW);

    // Classic Swisstopo directional NW/NE alpine daylight illumination
    vec3 sunDir = normalize(vec3(0.64, 0.56, -0.52));
    vec3 skyFillDir = normalize(vec3(-0.62, 0.48, 0.62));
    float diff = max(dot(N, sunDir), 0.0);
    float fill = max(dot(N, skyFillDir), 0.0);
    float ao = 0.72 + 0.28 * smoothstep(0.0, 0.85, normH);

    // Sculpted glacier-white maquette with subtle cool limestone cliffs
    float flatness = clamp(N.y, 0.0, 1.0);
    float cliffRock = 1.0 - smoothstep(0.58, 0.86, flatness);
    float snowMask = smoothstep(0.18, 0.60, normH) * (1.0 - cliffRock * 0.72);
    snowMask = clamp(snowMask + smoothstep(0.75, 0.96, normH) * 0.45, 0.0, 1.0);

    vec3 valleyMist = vec3(0.74, 0.80, 0.86);
    vec3 limestone = vec3(0.78, 0.83, 0.89);
    vec3 glacierChalk = vec3(0.96, 0.98, 1.00);

    vec3 albedo = mix(valleyMist, limestone, smoothstep(0.05, 0.45, normH));
    albedo = mix(albedo, glacierChalk, snowMask);
    // Slightly darken steep rocky faces for crisp architectural shadow relief
    albedo = mix(albedo, vec3(0.66, 0.72, 0.79), cliffRock * 0.45);

    vec3 warmSun = vec3(1.03, 1.00, 0.96);
    vec3 arcticShadow = vec3(0.66, 0.78, 0.92);
    vec3 col = albedo * ao * (0.44 * arcticShadow + 0.72 * diff * warmSun + 0.16 * fill * arcticShadow);

    // Hairline Swisstopo elevation isolines (50m minor, 200m major)
    if (uShowContours > 0.5) {
      float fMinor = abs(fract(elevM / 50.0 - 0.5) - 0.5) / max(fwidth(elevM / 50.0), 0.0005);
      float minorLine = 1.0 - smoothstep(0.45, 1.35, fMinor);
      float fMajor = abs(fract(elevM / 200.0 - 0.5) - 0.5) / max(fwidth(elevM / 200.0), 0.0005);
      float majorLine = 1.0 - smoothstep(0.55, 1.55, fMajor);

      col = mix(col, vec3(0.36, 0.48, 0.62), minorLine * 0.16);
      col = mix(col, vec3(0.18, 0.30, 0.44), majorLine * 0.34);
    }

    // Clean translucent Bayesian probability contour bands
    if (uShowHeatmap > 0.5) {
      float h = texture2D(uHeatmap, vec2(vUv.x, 1.0 - vUv.y)).r;
      if (h > 0.04) {
        float boosted = pow(clamp(h, 0.0, 1.0), 0.78);
        vec3 heat = swissHeat(boosted);
        float alpha = smoothstep(0.04, 0.28, h) * 0.56;
        col = mix(col, heat, alpha);

        // Crisp probability iso-lines inside the search zone
        float iso = abs(fract(boosted * 4.0 - 0.5) - 0.5) / max(fwidth(boosted * 4.0), 0.01);
        float isoLine = (1.0 - smoothstep(0.45, 1.35, iso)) * smoothstep(0.20, 0.75, boosted);
        col = mix(col, vec3(1.0, 0.97, 0.92), isoLine * 0.55);
      }
    }

    // Crisp electric-blue acoustic decode sonar wave
    if (uPulseAge >= 0.0 && uPulseAge < 2.2) {
      float dist = length(vWorldPos.xz - uPulseXZ);
      float waveR = uPulseAge * 36.0;
      float ring = exp(-pow((dist - waveR) * 0.55, 2.0)) * (1.0 - uPulseAge / 2.2);
      col = mix(col, vec3(0.02, 0.52, 0.95), clamp(ring * 0.85, 0.0, 0.85));
    }

    gl_FragColor = vec4(col, 1.0);
  }
`;

const PARTICLE_VERT = /* glsl */ `
  attribute float aSize;
  attribute float aPhase;
  attribute vec3 aColor;
  attribute float aAlpha;
  uniform float uTime;
  uniform float uPixelRatio;

  varying vec3 vColor;
  varying float vAlpha;

  void main() {
    vColor = aColor;
    vAlpha = aAlpha;
    vec3 pos = position;
    pos.y += sin(uTime * 1.6 + aPhase) * 0.14 + 0.36;
    vec4 mvPos = modelViewMatrix * vec4(pos, 1.0);
    gl_PointSize = clamp(aSize * uPixelRatio * (100.0 / max(-mvPos.z, 1.0)), 2.0, 5.5);
    gl_Position = projectionMatrix * mvPos;
  }
`;

const PARTICLE_FRAG = /* glsl */ `
  varying vec3 vColor;
  varying float vAlpha;

  void main() {
    vec2 uv = gl_PointCoord - vec2(0.5);
    float d = length(uv);
    if (d > 0.5) discard;
    float edge = 1.0 - smoothstep(0.22, 0.5, d);
    gl_FragColor = vec4(vColor, edge * vAlpha);
  }
`;

const ROUTE_RIBBON_VERT = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const ROUTE_RIBBON_FRAG = /* glsl */ `
  uniform float uTime;
  varying vec2 vUv;

  void main() {
    float edge = abs(vUv.x - 0.5) * 2.0;
    float body = 1.0 - smoothstep(0.42, 1.0, edge);
    float rail = smoothstep(0.68, 0.86, edge) * (1.0 - smoothstep(0.86, 1.0, edge));
    float chevCoord = fract(vUv.y * 0.55 - uTime * 1.4 - abs(vUv.x - 0.5) * 0.9);
    float chev = smoothstep(0.18, 0.0, abs(chevCoord - 0.5)) * (1.0 - smoothstep(0.55, 0.85, edge));

    vec3 deepBlue = vec3(0.01, 0.45, 0.92);
    vec3 crispWhite = vec3(0.92, 0.98, 1.0);
    vec3 col = mix(deepBlue, crispWhite, clamp(chev * 0.85 + rail * 0.35, 0.0, 1.0));
    float alpha = clamp(body * 0.82 + rail * 0.92 + chev * 0.35, 0.0, 0.98);
    gl_FragColor = vec4(col, alpha);
  }
`;

function computeYScale(dem: LoadedDem, bbox: OperationalBox): number {
  const spanM = 2 * bbox.half_span_lat * METERS_PER_DEG_LAT;
  const metersPerUnit = spanM / WORLD_SIZE;
  const baseScale = 1 / metersPerUnit;
  const relief = Math.max(dem.maxElev - dem.minElev, 200);
  return Math.min(baseScale * 1.45, 28 / relief);
}

function sampleElevBilinear(dem: LoadedDem, u: number, v: number): number {
  const gx = Math.max(0, Math.min(dem.width - 1, u * (dem.width - 1)));
  const gy = Math.max(0, Math.min(dem.height - 1, v * (dem.height - 1)));
  const x0 = Math.floor(gx);
  const y0 = Math.floor(gy);
  const x1 = Math.min(dem.width - 1, x0 + 1);
  const y1 = Math.min(dem.height - 1, y0 + 1);
  const tx = gx - x0;
  const ty = gy - y0;
  const z00 = dem.elevations[y0 * dem.width + x0];
  const z10 = dem.elevations[y0 * dem.width + x1];
  const z01 = dem.elevations[y1 * dem.width + x0];
  const z11 = dem.elevations[y1 * dem.width + x1];
  const top = z00 + (z10 - z00) * tx;
  const bot = z01 + (z11 - z01) * tx;
  return top + (bot - top) * ty;
}

function latLonToWorld(
  lat: number,
  lon: number,
  bbox: OperationalBox,
  dem: LoadedDem,
  yScale: number,
): THREE.Vector3 {
  const minLon = bbox.center_lon - bbox.half_span_lon;
  const maxLat = bbox.center_lat + bbox.half_span_lat;
  const u = Math.max(0, Math.min(1, (lon - minLon) / (2 * bbox.half_span_lon)));
  const v = Math.max(0, Math.min(1, (maxLat - lat) / (2 * bbox.half_span_lat)));
  const x = (u - 0.5) * WORLD_SIZE;
  const z = (v - 0.5) * WORLD_SIZE;
  const elev = sampleElevBilinear(dem, u, v);
  return new THREE.Vector3(x, (elev - dem.minElev) * yScale, z);
}

function metersToWorldRadius(radiusM: number, bbox: OperationalBox): number {
  const spanM = 2 * bbox.half_span_lat * METERS_PER_DEG_LAT;
  return (radiusM / spanM) * WORLD_SIZE;
}

function buildTerrainRing(
  centerLat: number,
  centerLon: number,
  radiusM: number,
  bbox: OperationalBox,
  dem: LoadedDem,
  yScale: number,
  color: number,
  opacity: number,
  yOffset = 0.5,
  dashed = false,
): THREE.Line {
  const segments = 72;
  const rWorld = metersToWorldRadius(radiusM, bbox);
  const center = latLonToWorld(centerLat, centerLon, bbox, dem, yScale);
  const pts: THREE.Vector3[] = [];
  for (let i = 0; i <= segments; i++) {
    const a = (i / segments) * Math.PI * 2;
    const x = Math.max(-WORLD_SIZE / 2, Math.min(WORLD_SIZE / 2, center.x + Math.cos(a) * rWorld));
    const z = Math.max(-WORLD_SIZE / 2, Math.min(WORLD_SIZE / 2, center.z + Math.sin(a) * rWorld));
    const elev = sampleElevBilinear(dem, x / WORLD_SIZE + 0.5, z / WORLD_SIZE + 0.5);
    pts.push(new THREE.Vector3(x, (elev - dem.minElev) * yScale + yOffset, z));
  }
  const geo = new THREE.BufferGeometry().setFromPoints(pts);
  if (dashed) {
    const line = new THREE.Line(
      geo,
      new THREE.LineDashedMaterial({
        color,
        transparent: true,
        opacity,
        dashSize: 1.5,
        gapSize: 1.1,
      }),
    );
    line.computeLineDistances();
    return line;
  }
  return new THREE.Line(geo, new THREE.LineBasicMaterial({ color, transparent: true, opacity }));
}

function buildSlenderPin(pos: THREE.Vector3, height: number, color: number): THREE.Group {
  const g = new THREE.Group();
  const line = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(pos.x, pos.y + 0.15, pos.z),
      new THREE.Vector3(pos.x, pos.y + height, pos.z),
    ]),
    new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.9 }),
  );
  const cap = new THREE.Mesh(
    new THREE.SphereGeometry(0.62, 16, 16),
    new THREE.MeshBasicMaterial({ color }),
  );
  cap.position.set(pos.x, pos.y + height, pos.z);
  const baseRing = new THREE.Mesh(
    new THREE.RingGeometry(0.8, 1.25, 24),
    new THREE.MeshBasicMaterial({
      color,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.78,
    }),
  );
  baseRing.rotation.x = -Math.PI / 2;
  baseRing.position.set(pos.x, pos.y + 0.35, pos.z);
  g.add(line, cap, baseRing);
  return g;
}

function buildPathRibbonMesh(
  path: SafePath,
  bbox: OperationalBox,
  dem: LoadedDem,
  yScale: number,
  halfWidth: number,
  mat: THREE.ShaderMaterial,
): THREE.Mesh | null {
  if (path.waypoints.length < 2) return null;
  const pts = path.waypoints.map((wp) => {
    const v = latLonToWorld(wp.lat, wp.lon, bbox, dem, yScale);
    v.y += 0.58;
    return v;
  });

  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  for (let i = 0; i < pts.length; i++) {
    const curr = pts[i];
    const prev = pts[Math.max(0, i - 1)];
    const next = pts[Math.min(pts.length - 1, i + 1)];
    let tx = next.x - prev.x;
    let tz = next.z - prev.z;
    const len = Math.hypot(tx, tz) || 1;
    tx /= len;
    tz /= len;
    const rx = -tz;
    const rz = tx;

    const lx = curr.x - rx * halfWidth;
    const lz = curr.z - rz * halfWidth;
    const rxPos = curr.x + rx * halfWidth;
    const rzPos = curr.z + rz * halfWidth;

    const uL = Math.max(0, Math.min(1, lx / WORLD_SIZE + 0.5));
    const vL = Math.max(0, Math.min(1, lz / WORLD_SIZE + 0.5));
    const uR = Math.max(0, Math.min(1, rxPos / WORLD_SIZE + 0.5));
    const vR = Math.max(0, Math.min(1, rzPos / WORLD_SIZE + 0.5));

    const yL = (sampleElevBilinear(dem, uL, vL) - dem.minElev) * yScale + 0.6;
    const yR = (sampleElevBilinear(dem, uR, vR) - dem.minElev) * yScale + 0.6;

    positions.push(lx, yL, lz, rxPos, yR, rzPos);
    const vDist = path.waypoints[i].cum_dist_m / 65.0;
    uvs.push(0, vDist, 1, vDist);

    if (i < pts.length - 1) {
      const b = i * 2;
      indices.push(b, b + 1, b + 2, b + 1, b + 3, b + 2);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  return new THREE.Mesh(geo, mat);
}

function buildPlinthSkirt(dem: LoadedDem, yScale: number, baseDepth = -6.0): THREE.Mesh {
  const w = dem.width;
  const h = dem.height;
  const positions: number[] = [];
  const pushQuad = (
    x0: number,
    y0: number,
    z0: number,
    x1: number,
    y1: number,
    z1: number,
  ) => {
    positions.push(x0, y0, z0, x0, baseDepth, z0, x1, y1, z1);
    positions.push(x1, y1, z1, x0, baseDepth, z0, x1, baseDepth, z1);
  };
  const toX = (c: number) => (c / (w - 1) - 0.5) * WORLD_SIZE;
  const toZ = (r: number) => (r / (h - 1) - 0.5) * WORLD_SIZE;
  const toY = (r: number, c: number) => (dem.elevations[r * w + c] - dem.minElev) * yScale;

  for (let c = 0; c < w - 1; c++) {
    pushQuad(toX(c + 1), toY(0, c + 1), toZ(0), toX(c), toY(0, c), toZ(0));
    pushQuad(toX(c), toY(h - 1, c), toZ(h - 1), toX(c + 1), toY(h - 1, c + 1), toZ(h - 1));
  }
  for (let r = 0; r < h - 1; r++) {
    pushQuad(toX(0), toY(r, 0), toZ(r), toX(0), toY(r + 1, 0), toZ(r + 1));
    pushQuad(toX(w - 1), toY(r + 1, w - 1), toZ(r + 1), toX(w - 1), toY(r, w - 1), toZ(r));
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geo.computeVertexNormals();
  // Matte architectural limestone plinth
  return new THREE.Mesh(
    geo,
    new THREE.MeshStandardMaterial({
      color: 0xc2cedb,
      roughness: 0.92,
      metalness: 0.04,
      side: THREE.DoubleSide,
    }),
  );
}

function disposeGroup(group: THREE.Group, sharedMats: Set<THREE.Material>): void {
  while (group.children.length > 0) {
    const child = group.children[0];
    group.remove(child);
    child.traverse((obj) => {
      if ((obj as THREE.Mesh).geometry) (obj as THREE.Mesh).geometry.dispose();
      const mat = (obj as THREE.Mesh).material;
      if (Array.isArray(mat)) {
        mat.forEach((m) => {
          if (!sharedMats.has(m)) m.dispose();
        });
      } else if (mat && !sharedMats.has(mat)) {
        mat.dispose();
      }
    });
  }
}

export function TerrainViewport({
  dem,
  bbox,
  lkpLat,
  lkpLon,
  teamPos,
  safePath,
  posterior,
  observations,
  selectedTarget,
  onSelectTarget,
  onJumpToTeamPov,
  showHeatmap,
  showParticles,
  showContours,
  pulseEvent,
}: TerrainViewportProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const lkpLabelRef = useRef<HTMLDivElement | null>(null);
  const priorityLabelRef = useRef<HTMLDivElement | null>(null);
  const teamLabelRef = useRef<HTMLButtonElement | null>(null);

  const sceneRef = useRef<THREE.Scene | null>(null);
  const terrainMeshRef = useRef<THREE.Mesh | null>(null);
  const terrainMatRef = useRef<THREE.ShaderMaterial | null>(null);
  const ribbonMatRef = useRef<THREE.ShaderMaterial | null>(null);
  const skirtMeshRef = useRef<THREE.Mesh | null>(null);
  const particlesRef = useRef<THREE.Points | null>(null);
  const particleMatRef = useRef<THREE.ShaderMaterial | null>(null);
  const overlayGroupRef = useRef<THREE.Group | null>(null);
  const heatmapTexRef = useRef<THREE.DataTexture | null>(null);
  const simTimeRef = useRef<number>(0);
  const pulseStartRef = useRef<number>(-999);
  const yScaleRef = useRef<number>(0.015);
  const bboxRef = useRef<OperationalBox>(bbox);
  const onSelectTargetRef = useRef(onSelectTarget);

  const anchorsRef = useRef<{
    lkp: THREE.Vector3 | null;
    priority: THREE.Vector3 | null;
    team: THREE.Vector3 | null;
  }>({ lkp: null, priority: null, team: null });

  useEffect(() => {
    bboxRef.current = bbox;
    onSelectTargetRef.current = onSelectTarget;
  }, [bbox, onSelectTarget]);

  // 1. Setup Daylight Swiss Maquette Studio Scene (zero fake snow)
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const studioBg = 0xdde6f0;
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(studioBg);
    scene.fog = new THREE.FogExp2(studioBg, 0.0022);
    sceneRef.current = scene;

    const camera = new THREE.PerspectiveCamera(36, el.clientWidth / el.clientHeight, 0.5, 900);
    camera.position.set(18, 72, 126);

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: "high-performance",
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(el.clientWidth, el.clientHeight);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.02;
    el.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.055;
    controls.maxPolarAngle = Math.PI * 0.465;
    controls.minDistance = 44;
    controls.maxDistance = 240;
    controls.target.set(0, 7, 0);

    scene.add(new THREE.AmbientLight(0xd8e4f2, 1.1));
    const sun = new THREE.DirectionalLight(0xfffaf0, 0.95);
    sun.position.set(80, 95, -70);
    scene.add(sun);

    // Subtle architectural drafting table grid beneath plinth
    const tableGrid = new THREE.GridHelper(320, 40, 0xb7c6d8, 0xcad6e3);
    tableGrid.position.y = -6.05;
    scene.add(tableGrid);

    // Soft ambient contact shadow beneath the maquette plinth
    const shadowPlane = new THREE.Mesh(
      new THREE.PlaneGeometry(WORLD_SIZE + 10, WORLD_SIZE + 10),
      new THREE.MeshBasicMaterial({
        color: 0x64748b,
        transparent: true,
        opacity: 0.14,
        depthWrite: false,
      }),
    );
    shadowPlane.rotation.x = -Math.PI / 2;
    shadowPlane.position.y = -6.02;
    scene.add(shadowPlane);

    const overlayGroup = new THREE.Group();
    scene.add(overlayGroup);
    overlayGroupRef.current = overlayGroup;

    const heatBuf = new Uint8Array(HEATMAP_DIM * HEATMAP_DIM * 4);
    const heatTex = new THREE.DataTexture(heatBuf, HEATMAP_DIM, HEATMAP_DIM, THREE.RGBAFormat);
    heatTex.magFilter = THREE.LinearFilter;
    heatTex.minFilter = THREE.LinearFilter;
    heatTex.wrapS = THREE.ClampToEdgeWrapping;
    heatTex.wrapT = THREE.ClampToEdgeWrapping;
    heatTex.needsUpdate = true;
    heatmapTexRef.current = heatTex;

    const terrainMat = new THREE.ShaderMaterial({
      vertexShader: TERRAIN_VERT,
      fragmentShader: TERRAIN_FRAG,
      uniforms: {
        uHeatmap: { value: heatTex },
        uMinElev: { value: 2000 },
        uMaxElev: { value: 3800 },
        uYScale: { value: 0.015 },
        uShowHeatmap: { value: 1.0 },
        uShowContours: { value: 1.0 },
        uPulseXZ: { value: new THREE.Vector2(0, 0) },
        uPulseAge: { value: -1.0 },
      },
    });
    terrainMatRef.current = terrainMat;

    const ribbonMat = new THREE.ShaderMaterial({
      vertexShader: ROUTE_RIBBON_VERT,
      fragmentShader: ROUTE_RIBBON_FRAG,
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      uniforms: { uTime: { value: 0 } },
    });
    ribbonMatRef.current = ribbonMat;

    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let downX = 0;
    let downY = 0;
    const onPointerDown = (ev: PointerEvent) => {
      downX = ev.clientX;
      downY = ev.clientY;
    };
    const onPointerUp = (ev: PointerEvent) => {
      if (Math.hypot(ev.clientX - downX, ev.clientY - downY) > 5) return;
      const mesh = terrainMeshRef.current;
      if (!mesh) return;
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObject(mesh, false);
      if (hits.length > 0) {
        const pt = hits[0].point;
        const b = bboxRef.current;
        const u = Math.max(0, Math.min(1, pt.x / WORLD_SIZE + 0.5));
        const v = Math.max(0, Math.min(1, pt.z / WORLD_SIZE + 0.5));
        const lat = b.center_lat + b.half_span_lat - v * (2 * b.half_span_lat);
        const lon = b.center_lon - b.half_span_lon + u * (2 * b.half_span_lon);
        onSelectTargetRef.current(lat, lon);
      }
    };
    renderer.domElement.addEventListener("pointerdown", onPointerDown);
    renderer.domElement.addEventListener("pointerup", onPointerUp);

    const ro = new ResizeObserver(() => {
      if (!el) return;
      const w = Math.max(1, el.clientWidth);
      const h = Math.max(1, el.clientHeight);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    ro.observe(el);

    const projVec = new THREE.Vector3();
    const placeLabel = (
      node: HTMLElement | null,
      world: THREE.Vector3 | null,
      w: number,
      h: number,
    ) => {
      if (!node) return;
      if (!world) {
        node.style.opacity = "0";
        return;
      }
      projVec.copy(world).project(camera);
      if (projVec.z > 1) {
        node.style.opacity = "0";
        return;
      }
      const sx = (projVec.x * 0.5 + 0.5) * w;
      const sy = (-projVec.y * 0.5 + 0.5) * h;
      node.style.opacity = "1";
      node.style.transform = `translate3d(${sx}px, ${sy}px, 0) translate(-50%, -120%)`;
    };

    let rafId = 0;
    const startTime = performance.now();
    const animate = () => {
      rafId = requestAnimationFrame(animate);
      const t = (performance.now() - startTime) * 0.001;
      simTimeRef.current = t;
      ribbonMat.uniforms.uTime.value = t;
      if (pulseStartRef.current >= 0) {
        terrainMat.uniforms.uPulseAge.value = t - pulseStartRef.current;
      }
      if (particleMatRef.current) {
        particleMatRef.current.uniforms.uTime.value = t;
      }

      controls.update();
      renderer.render(scene, camera);

      const cw = el.clientWidth;
      const ch = el.clientHeight;
      placeLabel(lkpLabelRef.current, anchorsRef.current.lkp, cw, ch);
      placeLabel(priorityLabelRef.current, anchorsRef.current.priority, cw, ch);
      placeLabel(teamLabelRef.current, anchorsRef.current.team, cw, ch);
    };
    animate();

    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
      renderer.domElement.removeEventListener("pointerdown", onPointerDown);
      renderer.domElement.removeEventListener("pointerup", onPointerUp);
      controls.dispose();
      shadowPlane.geometry.dispose();
      (shadowPlane.material as THREE.Material).dispose();
      heatTex.dispose();
      terrainMat.dispose();
      ribbonMat.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === el) el.removeChild(renderer.domElement);
    };
  }, []);

  // 2. Rebuild sculpted mountain mesh + limestone plinth
  useEffect(() => {
    const scene = sceneRef.current;
    const terrainMat = terrainMatRef.current;
    if (!scene || !terrainMat || !dem) return;

    if (terrainMeshRef.current) {
      scene.remove(terrainMeshRef.current);
      terrainMeshRef.current.geometry.dispose();
      terrainMeshRef.current = null;
    }
    if (skirtMeshRef.current) {
      scene.remove(skirtMeshRef.current);
      skirtMeshRef.current.geometry.dispose();
      (skirtMeshRef.current.material as THREE.Material).dispose();
      skirtMeshRef.current = null;
    }

    const yScale = computeYScale(dem, bbox);
    yScaleRef.current = yScale;

    const geo = new THREE.PlaneGeometry(WORLD_SIZE, WORLD_SIZE, dem.width - 1, dem.height - 1);
    geo.rotateX(-Math.PI / 2);
    const pos = geo.attributes.position as THREE.BufferAttribute;
    for (let i = 0; i < pos.count; i++) {
      pos.setY(i, ((dem.elevations[i] ?? dem.minElev) - dem.minElev) * yScale);
    }
    pos.needsUpdate = true;
    geo.computeVertexNormals();

    terrainMat.uniforms.uMinElev.value = dem.minElev;
    terrainMat.uniforms.uMaxElev.value = dem.maxElev;
    terrainMat.uniforms.uYScale.value = yScale;

    const mesh = new THREE.Mesh(geo, terrainMat);
    scene.add(mesh);
    terrainMeshRef.current = mesh;

    const skirt = buildPlinthSkirt(dem, yScale);
    scene.add(skirt);
    skirtMeshRef.current = skirt;
  }, [dem, bbox]);

  // 3. Layer toggles
  useEffect(() => {
    const mat = terrainMatRef.current;
    if (!mat) return;
    mat.uniforms.uShowHeatmap.value = showHeatmap ? 1.0 : 0.0;
    mat.uniforms.uShowContours.value = showContours ? 1.0 : 0.0;
  }, [showHeatmap, showContours]);

  // 4. Sonar pulse on radio update
  useEffect(() => {
    const mat = terrainMatRef.current;
    if (!mat || !pulseEvent || !dem) return;
    const p = latLonToWorld(pulseEvent.lat, pulseEvent.lon, bbox, dem, yScaleRef.current);
    mat.uniforms.uPulseXZ.value.set(p.x, p.z);
    pulseStartRef.current = simTimeRef.current;
    mat.uniforms.uPulseAge.value = 0.0;
  }, [pulseEvent, bbox, dem]);

  // 5. Update heatmap texture + optional Monte Carlo particles (off by default)
  useEffect(() => {
    const scene = sceneRef.current;
    const heatTex = heatmapTexRef.current;
    if (!scene || !heatTex || !dem || !posterior) return;

    const data = heatTex.image.data as Uint8Array;
    for (let i = 0; i < HEATMAP_DIM * HEATMAP_DIM; i++) {
      const v = Math.max(0, Math.min(255, Math.round((posterior.heatmap[i] ?? 0) * 255)));
      data[i * 4] = v;
      data[i * 4 + 1] = v;
      data[i * 4 + 2] = v;
      data[i * 4 + 3] = 255;
    }
    heatTex.needsUpdate = true;

    if (particlesRef.current) {
      scene.remove(particlesRef.current);
      particlesRef.current.geometry.dispose();
      particleMatRef.current?.dispose();
      particlesRef.current = null;
      particleMatRef.current = null;
    }

    if (!showParticles || posterior.render_particles.length === 0) return;

    const yScale = yScaleRef.current;
    const stride = posterior.render_particles.length > 1200 ? 2 : 1;
    const pts = posterior.render_particles.filter((_, idx) => idx % stride === 0);

    let maxW = 1e-9;
    for (let i = 0; i < pts.length; i++) {
      if (pts[i].weight > maxW) maxW = pts[i].weight;
    }

    const positions = new Float32Array(pts.length * 3);
    const colors = new Float32Array(pts.length * 3);
    const sizes = new Float32Array(pts.length);
    const alphas = new Float32Array(pts.length);
    const phases = new Float32Array(pts.length);

    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      const world = latLonToWorld(p.lat, p.lon, bbox, dem, yScale);
      positions[i * 3] = world.x;
      positions[i * 3 + 1] = world.y;
      positions[i * 3 + 2] = world.z;

      if (p.core_temp_c >= 34.5) {
        colors[i * 3] = 0.02;
        colors[i * 3 + 1] = 0.52;
        colors[i * 3 + 2] = 0.85;
      } else if (p.core_temp_c >= 31.8) {
        colors[i * 3] = 0.92;
        colors[i * 3 + 1] = 0.45;
        colors[i * 3 + 2] = 0.06;
      } else {
        colors[i * 3] = 0.86;
        colors[i * 3 + 1] = 0.15;
        colors[i * 3 + 2] = 0.22;
      }

      const relW = Math.sqrt(Math.max(0, p.weight / maxW));
      sizes[i] = 2.0 + relW * 2.8;
      alphas[i] = 0.32 + relW * 0.52;
      phases[i] = (i * 1.61803) % (Math.PI * 2);
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geo.setAttribute("aColor", new THREE.BufferAttribute(colors, 3));
    geo.setAttribute("aSize", new THREE.BufferAttribute(sizes, 1));
    geo.setAttribute("aAlpha", new THREE.BufferAttribute(alphas, 1));
    geo.setAttribute("aPhase", new THREE.BufferAttribute(phases, 1));

    const mat = new THREE.ShaderMaterial({
      vertexShader: PARTICLE_VERT,
      fragmentShader: PARTICLE_FRAG,
      transparent: true,
      depthWrite: false,
      blending: THREE.NormalBlending,
      uniforms: {
        uTime: { value: simTimeRef.current },
        uPixelRatio: { value: Math.min(window.devicePixelRatio, 2) },
      },
    });
    particleMatRef.current = mat;

    const cloud = new THREE.Points(geo, mat);
    scene.add(cloud);
    particlesRef.current = cloud;
  }, [posterior, dem, bbox, showParticles]);

  // 6. Rebuild clean pins, electric-blue safe-slope route, rings, and projected callout anchors
  useEffect(() => {
    const group = overlayGroupRef.current;
    const ribbonMat = ribbonMatRef.current;
    if (!group || !dem || !ribbonMat) return;
    disposeGroup(group, new Set([ribbonMat]));

    const yScale = yScaleRef.current;

    // Last Known Position (ink slate)
    const lkpPos = latLonToWorld(lkpLat, lkpLon, bbox, dem, yScale);
    group.add(buildSlenderPin(lkpPos, 10, 0x0f172a));
    anchorsRef.current.lkp = new THREE.Vector3(lkpPos.x, lkpPos.y + 10.6, lkpPos.z);

    // Ground Rescuer Team 1 (electric blue)
    const teamWorld = latLonToWorld(teamPos.lat, teamPos.lon, bbox, dem, yScale);
    group.add(buildSlenderPin(teamWorld, 9.5, 0x0284c7));
    anchorsRef.current.team = new THREE.Vector3(teamWorld.x, teamWorld.y + 10.2, teamWorld.z);

    // Safe-slope A* walking corridor
    if (safePath) {
      const ribbon = buildPathRibbonMesh(safePath, bbox, dem, yScale, 0.72, ribbonMat);
      if (ribbon) group.add(ribbon);
    }

    // Clicked sector reticle (rescue orange dashed)
    group.add(
      buildTerrainRing(
        selectedTarget.lat,
        selectedTarget.lon,
        380,
        bbox,
        dem,
        yScale,
        0xea580c,
        0.9,
        0.75,
        true,
      ),
    );

    // Priority Search Zone (Swiss emerald)
    if (posterior) {
      const ns = posterior.next_search;
      const nsPos = latLonToWorld(ns.target_lat, ns.target_lon, bbox, dem, yScale);
      group.add(buildSlenderPin(nsPos, 12.5, 0x059669));
      group.add(
        buildTerrainRing(
          ns.target_lat,
          ns.target_lon,
          ns.recommended_radius_m,
          bbox,
          dem,
          yScale,
          0x059669,
          0.92,
          0.65,
        ),
      );
      anchorsRef.current.priority = new THREE.Vector3(nsPos.x, nsPos.y + 13.2, nsPos.z);
    } else {
      anchorsRef.current.priority = null;
    }

    // Active field reports
    for (const obs of observations) {
      if (obs.retracted) continue;
      const p = obs.packet;
      if (p.pkt_type === "NegSweep") {
        group.add(
          buildTerrainRing(p.lat, p.lon, p.radius_m, bbox, dem, yScale, 0x0284c7, 0.78, 0.55),
        );
      } else if (p.pkt_type === "Clue") {
        group.add(buildSlenderPin(latLonToWorld(p.lat, p.lon, bbox, dem, yScale), 9, 0xd97706));
      } else if (p.pkt_type === "Sos") {
        group.add(buildSlenderPin(latLonToWorld(p.lat, p.lon, bbox, dem, yScale), 14, 0xdc2626));
      }
    }
  }, [dem, bbox, lkpLat, lkpLon, teamPos, safePath, posterior, observations, selectedTarget]);

  return (
    <div className="relative w-full h-full">
      <div ref={containerRef} className="w-full h-full cursor-crosshair" />

      {/* 60 FPS Projected Swiss Callout Tags */}
      <div className="pointer-events-none absolute inset-0 overflow-hidden z-10">
        <div
          ref={lkpLabelRef}
          style={{ opacity: 0 }}
          className="absolute top-0 left-0 rounded-full border border-slate-900/15 bg-white/90 backdrop-blur-md px-2.5 py-0.5 text-[10px] font-semibold text-slate-900 shadow-lg whitespace-nowrap flex items-center gap-1.5"
        >
          <span className="w-1.5 h-1.5 rounded-full bg-slate-900" />
          <span>Last Seen</span>
        </div>

        <div
          ref={priorityLabelRef}
          style={{ opacity: 0 }}
          className="absolute top-0 left-0 rounded-full border border-emerald-600/30 bg-white/92 backdrop-blur-md px-2.5 py-0.5 text-[10px] font-semibold text-emerald-800 shadow-lg whitespace-nowrap flex items-center gap-1.5"
        >
          <span className="w-1.5 h-1.5 rounded-full bg-emerald-600" />
          <span>
            Search Next · {posterior ? `${Math.round(posterior.next_search.target_elev_m)}m` : ""}
          </span>
        </div>

        <button
          ref={teamLabelRef}
          onClick={onJumpToTeamPov}
          style={{ opacity: 0 }}
          className="pointer-events-auto absolute top-0 left-0 rounded-full border border-sky-600/35 bg-sky-600 hover:bg-sky-700 px-3 py-0.5 text-[10px] font-semibold text-white shadow-lg whitespace-nowrap flex items-center gap-1.5 cursor-pointer transition"
          title="Enter Team 1 First-Person Ground View"
        >
          <span className="w-1.5 h-1.5 rounded-full bg-white" />
          <span>
            Team 1{safePath ? ` · ${(safePath.total_dist_m / 1000).toFixed(2)} km` : ""} · Enter POV
            →
          </span>
        </button>
      </div>

      {/* Minimal Swiss Cartographic Legend */}
      <div className="pointer-events-none absolute bottom-20 left-4 z-10 hidden md:flex items-center gap-3 rounded-full border border-slate-900/10 bg-white/82 backdrop-blur-xl px-3.5 py-1.5 text-[10px] font-medium text-slate-700 shadow-md">
        <span className="flex items-center gap-1.5">
          <span className="w-2.5 h-2.5 rounded-full bg-gradient-to-tr from-amber-400 to-red-600" />
          Search Probability Zone
        </span>
        <span className="text-slate-300">·</span>
        <span className="flex items-center gap-1.5 text-sky-700">
          <span className="w-3.5 h-1 rounded-full bg-sky-600" />
          Safe Slope Route
        </span>
        <span className="text-slate-300">·</span>
        <span className="flex items-center gap-1.5 text-emerald-700">
          <span className="w-2 h-2 rounded-full bg-emerald-600" />
          Priority Target
        </span>
      </div>
    </div>
  );
}
