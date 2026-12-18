import type { LoadedDem, OperationalBox } from "../types/whiteout";

const DB_NAME = "whiteout-dem-cache";
const STORE_NAME = "grids";
const TERRARIUM_BASE = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium";

function latLonToTileFloat(lat: number, lon: number, z: number): { x: number; y: number } {
  const n = Math.pow(2, z);
  const x = ((lon + 180) / 360) * n;
  const latRad = (lat * Math.PI) / 180;
  const y = ((1 - Math.log(Math.tan(latRad) + 1 / Math.cos(latRad)) / Math.PI) / 2) * n;
  return { x, y };
}

function cacheKey(bbox: OperationalBox, size: number): string {
  return `${bbox.center_lat.toFixed(4)}_${bbox.center_lon.toFixed(4)}_${bbox.half_span_lat.toFixed(4)}_${size}`;
}

function openDemDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => {
      if (!req.result.objectStoreNames.contains(STORE_NAME)) {
        req.result.createObjectStore(STORE_NAME);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function readCachedDem(key: string): Promise<Float32Array | null> {
  try {
    const db = await openDemDb();
    return await new Promise((resolve) => {
      const tx = db.transaction(STORE_NAME, "readonly");
      const req = tx.objectStore(STORE_NAME).get(key);
      req.onsuccess = () => {
        const val = req.result;
        if (val instanceof ArrayBuffer) {
          resolve(new Float32Array(val));
        } else if (val instanceof Float32Array) {
          resolve(val);
        } else {
          resolve(null);
        }
      };
      req.onerror = () => resolve(null);
    });
  } catch {
    return null;
  }
}

async function writeCachedDem(key: string, grid: Float32Array): Promise<void> {
  try {
    const db = await openDemDb();
    await new Promise<void>((resolve) => {
      const tx = db.transaction(STORE_NAME, "readwrite");
      tx.objectStore(STORE_NAME).put(grid.buffer.slice(0), key);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    });
  } catch {
    // Ignore storage quota / private mode failures
  }
}

function loadTilePixels(z: number, x: number, y: number): Promise<Uint8ClampedArray> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      const canvas = document.createElement("canvas");
      canvas.width = 256;
      canvas.height = 256;
      const ctx = canvas.getContext("2d");
      if (!ctx) {
        reject(new Error("2D canvas unavailable"));
        return;
      }
      ctx.drawImage(img, 0, 0, 256, 256);
      resolve(ctx.getImageData(0, 0, 256, 256).data);
    };
    img.onerror = () => reject(new Error(`Failed to fetch Terrarium tile ${z}/${x}/${y}`));
    img.src = `${TERRARIUM_BASE}/${z}/${x}/${y}.png`;
  });
}

function summarize(
  elevations: Float32Array,
  size: number,
  source: LoadedDem["source"],
  tilesFetched: number,
): LoadedDem {
  let minElev = Infinity;
  let maxElev = -Infinity;
  for (let i = 0; i < elevations.length; i++) {
    const v = elevations[i];
    if (v < minElev) minElev = v;
    if (v > maxElev) maxElev = v;
  }
  return { width: size, height: size, elevations, minElev, maxElev, source, tilesFetched };
}

/**
 * Fetch real global elevation data directly from AWS Open Data (elevation-tiles-prod Terrarium S3).
 * Decodes (R*256 + G + B/256) - 32768 into a row-major Float32Array (row 0 = North, col 0 = West)
 * and caches it in IndexedDB for Airplane-Mode offline use.
 */
export async function loadGlobalDem(
  bbox: OperationalBox,
  size: number,
  fallbackSynthetic: () => Float32Array,
): Promise<LoadedDem> {
  const key = cacheKey(bbox, size);

  const cached = await readCachedDem(key);
  if (cached && cached.length === size * size) {
    return summarize(cached, size, "INDEXEDDB_CACHE", 0);
  }

  try {
    const minLat = bbox.center_lat - bbox.half_span_lat;
    const maxLat = bbox.center_lat + bbox.half_span_lat;
    const minLon = bbox.center_lon - bbox.half_span_lon;
    const maxLon = bbox.center_lon + bbox.half_span_lon;

    const z = bbox.half_span_lat > 0.08 ? 11 : 12;
    const tl = latLonToTileFloat(maxLat, minLon, z);
    const br = latLonToTileFloat(minLat, maxLon, z);

    const xMin = Math.floor(tl.x);
    const xMax = Math.floor(br.x);
    const yMin = Math.floor(tl.y);
    const yMax = Math.floor(br.y);

    const tileCoords: Array<{ x: number; y: number }> = [];
    for (let ty = yMin; ty <= yMax; ty++) {
      for (let tx = xMin; tx <= xMax; tx++) {
        tileCoords.push({ x: tx, y: ty });
      }
    }

    const tileMap = new Map<string, Uint8ClampedArray>();
    await Promise.all(
      tileCoords.map(async ({ x, y }) => {
        const px = await loadTilePixels(z, x, y);
        tileMap.set(`${x}_${y}`, px);
      }),
    );

    const elevations = new Float32Array(size * size);
    for (let row = 0; row < size; row++) {
      const lat = maxLat - (row / (size - 1)) * (maxLat - minLat);
      for (let col = 0; col < size; col++) {
        const lon = minLon + (col / (size - 1)) * (maxLon - minLon);
        const tf = latLonToTileFloat(lat, lon, z);
        const tx = Math.floor(tf.x);
        const ty = Math.floor(tf.y);
        const pxX = Math.min(255, Math.max(0, Math.floor((tf.x - tx) * 256)));
        const pxY = Math.min(255, Math.max(0, Math.floor((tf.y - ty) * 256)));
        const data = tileMap.get(`${tx}_${ty}`);
        if (data) {
          const offset = (pxY * 256 + pxX) * 4;
          const r = data[offset];
          const g = data[offset + 1];
          const b = data[offset + 2];
          elevations[row * size + col] = r * 256 + g + b / 256 - 32768;
        }
      }
    }

    await writeCachedDem(key, elevations);
    return summarize(elevations, size, "AWS_S3_TERRARIUM", tileCoords.length);
  } catch (err) {
    console.warn("Terrarium S3 fetch failed, falling back to synthetic alpine DEM:", err);
    return summarize(fallbackSynthetic(), size, "SYNTHETIC_FALLBACK", 0);
  }
}
