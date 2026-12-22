import { mat4 } from "gl-matrix";
import GUI from "lil-gui";
import * as zarr from "zarrita";
import {
  Idetik,
  OmeZarrImageSource,
  OrbitControls,
  PerspectiveCamera,
  Viewport,
  VolumeLayer,
  createExplorationPolicy,
} from "idetik";

const PORTAL = "https://files.cryoetdataportal.cziscience.com";
// Each entry is a path on the portal and the tomogram's size in millions of
// voxels, which picks the level to draw
const TOMOGRAMS: Record<string, [string, number]> = {
  "E. coli VLPs, denoised (10519)": [
    `${PORTAL}/10519/pt398_ts_002/Reconstructions/VoxelSpacing10.403/Tomograms/107/pt398_ts_002.zarr`,
    137,
  ],
  "E. coli VLPs, raw (10519)": [
    `${PORTAL}/10519/pt398_ts_002/Reconstructions/VoxelSpacing10.403/Tomograms/101/pt398_ts_002.zarr`,
    137,
  ],
  "Rat synaptosomes (10443)": [
    `${PORTAL}/10443/24sep24a_Position_39/Reconstructions/VoxelSpacing4.990/Tomograms/100/24sep24a_Position_39.zarr`,
    591,
  ],
  "Chlamydomonas, in situ (10301)": [
    `${PORTAL}/10301/15042022_BrnoKrios_Arctis_grid9_Position_65/Reconstructions/VoxelSpacing7.840/Tomograms/100/15042022_BrnoKrios_Arctis_grid9_Position_65.zarr`,
    537,
  ],
  "Mycoplasma minimal cells (10442)": [
    `${PORTAL}/10442/24jul17a_Position_11/Reconstructions/VoxelSpacing5.006/Tomograms/100/24jul17a_Position_11.zarr`,
    946,
  ],
  "Mouse synaptic vesicles (10453)": [
    `${PORTAL}/10453/tomogram_062/Reconstructions/VoxelSpacing10.000/Tomograms/102/tomogram_062.zarr`,
    200,
  ],
  "Purified ribosomes (10498)": [
    `${PORTAL}/10498/9x9_ts_41_sort/Reconstructions/VoxelSpacing10.005/Tomograms/104/9x9_ts_41_sort.zarr`,
    57,
  ],
  "Mouse fibroblast lamella (10521)": [
    `${PORTAL}/10521/L2_P2_ts_002/Reconstructions/VoxelSpacing10.005/Tomograms/102/L2_P2_ts_002.zarr`,
    135,
  ],
  "Mouse brain lift-out (10510)": [
    `${PORTAL}/10510/Whopper128/Reconstructions/VoxelSpacing10.012/Tomograms/104/Whopper128.zarr`,
    370,
  ],
  "Human NPC1-deficient cells (10456)": [
    `${PORTAL}/10456/25jul30a_Position_11_3/Reconstructions/VoxelSpacing14.985/Tomograms/101/25jul30a_Position_11_3.zarr`,
    403,
  ],
  "Yeast lamella, raw (10496)": [
    `${PORTAL}/10496/n26mar10a__010/Reconstructions/VoxelSpacing7.437/Tomograms/100/n26mar10a__010.zarr`,
    0,
  ],
};

// Fluorescence volumes: bright signal on a dark background, with the
// timepoint and channel to draw
type Fluorescence = {
  url: string;
  megavoxels: number;
  t: number;
  c: number;
  version?: "0.4" | "0.5";
};
const ZEBRAHUB = "https://public.czbiohub.org/royerlab/zebrahub/imaging";
const FLUORESCENCE: Record<string, Fluorescence> = {
  "Zebrafish embryo nuclei, light sheet": {
    url: `${ZEBRAHUB}/multi-view/ZMNS001.ome.zarr`,
    megavoxels: 998,
    t: 133,
    c: 0,
  },
  "Zebrafish embryo membranes, light sheet": {
    url: `${ZEBRAHUB}/multi-view/ZMNS001.ome.zarr`,
    megavoxels: 998,
    t: 133,
    c: 1,
  },
  "Zebrafish tail nuclei, light sheet": {
    url: `${ZEBRAHUB}/single-objective/ZSNS001_tail.ome.zarr`,
    megavoxels: 558,
    t: 400,
    c: 0,
  },
  "HeLa chromosomes, confocal": {
    url: "https://data.idetik.org/examples/idr0052-hela-condensin/image.ome.zarr",
    megavoxels: 2,
    t: 20,
    c: 1,
    version: "0.5",
  },
};

// Rays without a clear feature fall back to an average with the slow density
// variation removed, and take their tint from salience alone
type Preset = Partial<VolumeLayer["synthetic"]> & {
  window?: { dense?: number; background?: number; clip?: number };
  noiseScale?: number;
};
const AVERAGED: Preset = {
  flatten: 1,
  floor: 5e-10,
  spreadGain: 1.5,
  tintSharpness: 1.5,
  depthContrast: 2.5,
  window: { clip: 6 },
};
const PRESETS: Record<string, Preset> = {
  "Human NPC1-deficient cells (10456)": {
    ...AVERAGED,
    floor: 2e-9,
    spreadGain: 2,
  },
  // Averaging makes these vesicles harsher. The background is so clean that
  // faint grains in it would count as features at the measured noise level.
  "Mouse synaptic vesicles (10453)": {
    noiseScale: 4,
    tintSharpness: 1.5,
    depthContrast: 2.5,
  },
  // Too crowded to project whole, and covered in dense contamination, so only
  // a slab inside the tissue is drawn
  "Mouse brain lift-out (10510)": {
    focus: 0.6,
    focusWidth: 0.035,
    focusContext: 0,
    flatten: 1,
    tintSharpness: 1,
    tintConfidence: [0.3, 1],
    depthContrast: 7,
    window: { dense: 1.5, background: 0.7 },
  },
};

const radians = (degrees: number) => (degrees * Math.PI) / 180;
const clamp = (v: number, lo: number, hi: number) =>
  Math.min(Math.max(v, lo), hi);

const q = new URLSearchParams(location.search);
const DEFAULT_TOMOGRAM = Object.keys(TOMOGRAMS)[0];
const name = q.get("tomogram") ?? DEFAULT_TOMOGRAM;
const fluorescence: Fluorescence | undefined = FLUORESCENCE[name];
const [path, megavoxels] = fluorescence
  ? [fluorescence.url, fluorescence.megavoxels]
  : (TOMOGRAMS[name] ?? TOMOGRAMS[DEFAULT_TOMOGRAM]);
const url = q.get("url") ?? path;
const {
  window: presetWindow,
  noiseScale = 1,
  ...preset
}: Preset = fluorescence ? {} : (PRESETS[name] ?? AVERAGED);
// Dense material is dark in a tomogram and bright in fluorescence
const sign = fluorescence ? 1 : -1;
// Phones draw fewer pixels to keep the ray march fast
const mobile = matchMedia("(pointer: coarse)").matches;
// The first level that fits a voxel budget, each level being 8x smaller
const budget = mobile ? 30 : 100;
const fitLod = megavoxels
  ? Math.min(Math.max(Math.ceil(Math.log2(megavoxels / budget) / 3), 0), 2)
  : 1;
const lod = Number(q.get("lod") ?? fitLod);
const pixelRatio = Math.min(
  devicePixelRatio,
  Number(q.get("pixelRatio") ?? (mobile ? 1.5 : devicePixelRatio))
);
Object.defineProperty(window, "devicePixelRatio", { get: () => pixelRatio });

const robustSd = (values: Float32Array) => {
  const sorted = values.slice().sort();
  const median = sorted[sorted.length >> 1];
  const deviations = sorted.map((v) => Math.abs(v - median)).sort();
  return { median, sd: 1.4826 * deviations[deviations.length >> 1] };
};

type Level = { data: Float32Array; nx: number; ny: number; nz: number };

const halve = ({ data, nx, ny, nz }: Level): Level => {
  const [hx, hy, hz] = [nx >> 1, ny >> 1, nz >> 1];
  const out = new Float32Array(hx * hy * hz);
  for (let z = 0; z < hz * 2; z++)
    for (let y = 0; y < hy * 2; y++)
      for (let x = 0; x < hx * 2; x++)
        out[((z >> 1) * hy + (y >> 1)) * hx + (x >> 1)] +=
          data[(z * ny + y) * nx + x] / 8;
  return { data: out, nx: hx, ny: hy, nz: hz };
};

// Band of a level against a level `shift` halvings coarser
const band = (fine: Level, coarse: Level, shift: number) => {
  const out = new Float32Array(fine.data.length);
  for (let z = 0; z < fine.nz; z++)
    for (let y = 0; y < fine.ny; y++)
      for (let x = 0; x < fine.nx; x++)
        out[(z * fine.ny + y) * fine.nx + x] =
          fine.data[(z * fine.ny + y) * fine.nx + x] -
          coarse.data[
            ((z >> shift) * coarse.ny + (y >> shift)) * coarse.nx + (x >> shift)
          ];
  return robustSd(out).sd;
};

// Noise levels come from a block at the centre of the level being drawn
const root = zarr.root(new zarr.FetchStore(url));
const open = fluorescence?.version === "0.5" ? zarr.open.v3 : zarr.open.v2;
const array = await open(root.resolve(String(lod)), { kind: "array" });
const [sz, sy, sx] = array.shape.slice(-3);
const block = (size: number, want: number) => {
  const n = Math.min(want, size) & ~7;
  const start = (size - n) >> 1;
  return [start, start + n] as const;
};
const [bz, by, bx] = [block(sz, 64), block(sy, 160), block(sx, 160)];
const sample = await zarr.get(array, [
  ...(fluorescence && array.shape.length === 5
    ? [fluorescence.t, fluorescence.c]
    : []),
  zarr.slice(...bz),
  zarr.slice(...by),
  zarr.slice(...bx),
]);
const level0: Level = {
  data: Float32Array.from(sample.data as ArrayLike<number>),
  nx: bx[1] - bx[0],
  ny: by[1] - by[0],
  nz: bz[1] - bz[0],
};
const level1 = halve(level0);
const level2 = halve(level1);
const level3 = halve(level2);
const sigma: [number, number, number, number] = [
  band(level0, level1, 1),
  band(level1, level2, 1),
  band(level2, level3, 1),
  band(level1, level3, 2),
];
const { median, sd } = robustSd(level0.data);
const sortedSample = level0.data.slice().sort();
const quantile = (f: number) =>
  sortedSample[Math.floor(f * (sortedSample.length - 1))];
const brightest = quantile(0.999);

const tomogram = await OmeZarrImageSource.fromHttp({
  url,
  version: fluorescence?.version ?? "0.4",
});
const { x, y, z, t } = tomogram.getDimensions();
const [xLod, yLod, zLod] = [x.lods[0], y.lods[0], z!.lods[0]];
const width = xLod.size * xLod.scale;
const height = yLod.size * yLod.scale;
const depth = zLod.size * zLod.scale;

// Dense outliers (gold, ice) are clipped here; without it they take the
// whole display range and every ray that crosses one
// Fluorescence has a long bright tail instead, so its window runs from the
// background up to the brightest part of the sample
// Sparse objects on a clean background reach many deviations, so the window
// widens to hold all but the densest 3% of a tomogram
const DENSE_SD = fluorescence
  ? Math.max(Math.round((brightest - median) / sd), 4)
  : (presetWindow?.dense ?? Math.max((median - quantile(0.03)) / sd, 2.8));
const CLIP_SD = fluorescence
  ? 2 * DENSE_SD
  : Math.max(presetWindow?.clip ?? 3.2, 1.15 * DENSE_SD);
const BACKGROUND_SD = fluorescence ? 0 : (presetWindow?.background ?? 1);
// The window's ends, the first being the side dense material is on
const windowLimits = (dense: number, background: number) => {
  const ends = [median + sign * dense * sd, median - sign * background * sd];
  return [Math.min(...ends), Math.max(...ends)] as [number, number];
};
// Only the chosen channel is drawn, but every source channel needs an entry
const channelCount = array.shape.length === 5 ? array.shape[1] : 1;
const channelProps = (dense: number, background: number) =>
  Array.from({ length: channelCount }, (_, c) => ({
    visible: c === (fluorescence?.c ?? 0),
    contrastLimits: windowLimits(dense, background),
  }));

const volume = new VolumeLayer({
  source: tomogram,
  sliceCoords:
    fluorescence && t
      ? {
          t: t.lods[0].translation + fluorescence.t * t.lods[0].scale,
          c: undefined,
        }
      : {},
  policy: createExplorationPolicy({ lod: { min: lod, max: lod } }),
  // The window sits mostly on the dense side of the median
  channelProps: channelProps(DENSE_SD, BACKGROUND_SD),
});
volume.projection = "synthetic";
Object.assign(volume.synthetic, {
  sign,
  invert: !fluorescence,
  sigma: sigma.map((v) => v * noiseScale) as typeof sigma,
  gamma: 0.8,
  clip: [median - CLIP_SD * sd, median + CLIP_SD * sd],
  baseline: median,
  // Thick samples have no occlusion to say which side is in front
  frontBias: fluorescence ? 6 : 0,
  ...preset,
});
volume.opacityMultiplier = 0.01;

// Orbit controls need a perspective camera, so a long lens stands in for
// the parallel projection of the microscope. Averaged rays blur towards the
// edges unless it is nearly parallel.
const fov = Number(q.get("fov") ?? (fluorescence ? 12 : 2));
const aspect = innerWidth / innerHeight;
const fit = Math.max(height, width / aspect, fluorescence ? depth : 0);

// Turns orbit angles into a shear of the view instead of a rotation: the
// camera stays head-on and each depth slides sideways in proportion to its
// distance from the target plane. The slab keeps its outline and only the
// parallax between depths moves.
class ShearCamera extends PerspectiveCamera {
  public shear = !fluorescence;
  public controls?: OrbitControls;

  override get viewMatrix() {
    const controls = this.controls;
    if (!this.shear || !controls) return super.viewMatrix;
    const limit = radians(80);
    const sx = -Math.tan(clamp(controls.yaw, -limit, limit));
    const sy = Math.tan(clamp(controls.pitch, -limit, limit));
    const [tx, ty, tz] = controls.target;
    const r = controls.radius;
    // prettier-ignore
    return mat4.fromValues(
      1, 0, 0, 0,
      0, 1, 0, 0,
      sx, sy, 1, 0,
      -tx - sx * tz, -ty - sy * tz, -tz - r, 1
    );
  }
}
const camera = new ShearCamera({ fov, near: 10, far: 1e7 });
const controls = new OrbitControls(camera, {
  radius: (0.55 * fit) / Math.tan((fov * Math.PI) / 360),
  target: [width / 2, height / 2, depth / 2],
});
const canvas = document.querySelector<HTMLCanvasElement>("#canvas")!;
camera.controls = controls;
const idetik = new Idetik({
  canvas,
  chunkMipmapLevels: 5,
  viewports: [
    new Viewport({
      domElement: canvas,
      camera,
      cameraControls: controls,
      layers: [volume],
    }),
  ],
});
idetik.start();

const gl = canvas.getContext("webgl2")!;
if (
  !gl.getExtension("OES_texture_float_linear") ||
  !gl.getExtension("EXT_color_buffer_float")
) {
  document.querySelector("#notice")!.textContent =
    "This device cannot build mipmaps for float textures, so the view falls back to a plain average.";
}

const view = {
  tomogram: name,
  limitToTilt: !fluorescence,
  tiltRange: Number(q.get("tilt") ?? 60),
  rock: false,
  rockAngle: 18,
  rockPeriod: 4,
  noiseScale,
  background: BACKGROUND_SD,
  dense: DENSE_SD,
  clip: CLIP_SD,
};
const applyContrast = () =>
  volume.setChannelProps(channelProps(view.dense, view.background));
const applyLimits = () => {
  const tilt = radians(view.tiltRange);
  controls.yawLimits = view.limitToTilt ? [-tilt, tilt] : undefined;
  controls.pitchLimits = view.limitToTilt ? [0, 0] : undefined;
  controls.setAngles(controls.yaw, controls.pitch);
};
applyLimits();

const changed = () => volume.invalidateProjection();

// Contamination is far denser than the rest of its own tomogram, so the mask
// starts at a multiple of the densest 1%. That needs the whole volume, read
// from the coarsest level and blurred like the level the mask samples.
const mask = { on: false, multiple: 1.5, dense: 0 };
const applyMask = async () => {
  if (mask.on && !mask.dense) mask.dense = await (measured ??= measureDense());
  volume.synthetic.maskDensity = mask.on ? mask.multiple * mask.dense : 0;
  changed();
};
let measured: Promise<number> | undefined;
const measureDense = async () => {
  const coarse = await open(root.resolve("2"), { kind: "array" });
  const whole = await zarr.get(coarse);
  const [nz, ny, nx] = whole.shape;
  let level: Level = {
    data: Float32Array.from(whole.data as ArrayLike<number>),
    nx,
    ny,
    nz,
  };
  for (let i = 0; i < lod; i++) level = halve(level);
  // Specimen edges can be dense all along a side, so a border is left out
  const [mx, my] = [level.nx >> 4, level.ny >> 4];
  const sorted = level.data
    .filter((_, i) => {
      const px = i % level.nx;
      const py = Math.floor(i / level.nx) % level.ny;
      return px >= mx && px < level.nx - mx && py >= my && py < level.ny - my;
    })
    .sort();
  return median - sorted[Math.floor(0.01 * (sorted.length - 1))];
};
const gui = new GUI({ title: "Synthetic projection" });
gui
  .add(view, "tomogram", [
    ...Object.keys(TOMOGRAMS),
    ...Object.keys(FLUORESCENCE),
  ])
  .name("sample")
  .onChange((value: string) => {
    q.set("tomogram", value);
    q.delete("url");
    location.search = q.toString();
  });
gui.add(volume, "projection", ["synthetic", "composite"]).onChange(changed);
const s = volume.synthetic;
gui
  .add(s, "tint", ["depth", "scale", "orientation", "spread", "none"])
  .onChange(changed);
gui.add(s, "tintStrength", 0, 1, 0.05).name("tint strength").onChange(changed);
gui
  .add(s, "depthContrast", 0.5, 6, 0.1)
  .name("depth contrast")
  .onChange(changed);
gui.add(s, "depthFade", 0, 0.9, 0.05).name("depth fade").onChange(changed);
gui.add(s, "relief", 0, 1.5, 0.05).onChange(changed);
gui.add(s, "reliefScale", 0.1, 10, 0.1).name("relief scale").onChange(changed);
const spread = { overlap: s.spread[1] };
gui
  .add(spread, "overlap", 0.02, 0.5, 0.01)
  .name("overlap spread")
  .onChange((high: number) => {
    s.spread = [high * 0.4, high];
    changed();
  });
gui.add(s, "frontBias", 0, 12, 0.25).name("front bias").onChange(changed);
// Double-click a feature to bring its depth into focus
const focusGui = gui.addFolder("Focus");
const focus = { on: s.focusWidth > 0, width: s.focusWidth || 0.08 };
const applyFocus = () => {
  s.focusWidth = focus.on ? focus.width : 0;
  changed();
};
focusGui.add(focus, "on").name("focal slab").onChange(applyFocus).listen();
focusGui.add(s, "focus", 0, 1, 0.005).name("depth").onChange(changed).listen();
focusGui.add(focus, "width", 0.01, 0.5, 0.01).onChange(applyFocus);
focusGui.add(s, "focusContext", 0, 1, 0.01).name("context").onChange(changed);
canvas.addEventListener("dblclick", (event) => {
  const picked = idetik.sampleProjection(event.clientX, event.clientY);
  if (!picked) return;
  s.focus = clamp(picked.depth, 0, 1);
  focus.on = true;
  applyFocus();
});
gui.add(s, "sharpness", 0.5, 8, 0.5).onChange(changed);
gui.add(s, "saturation", 2, 80, 1).onChange(changed);
gui
  .add(s, "smoothRadius", 0, 8, 0.5)
  .name("lateral smoothing (voxels)")
  .onChange(changed);
gui
  .add(view, "clip", 2, Math.max(40, 4 * CLIP_SD), 0.5)
  .name("outlier clip (sd)")
  .onChange((clip: number) => {
    s.clip = [median - clip * sd, median + clip * sd];
    changed();
  });
gui.add(s, "flatten", 0, 1, 0.05).onChange(changed);
if (!fluorescence) {
  const maskGui = gui.addFolder("Contamination mask");
  maskGui.add(mask, "on").onChange(applyMask);
  maskGui
    .add(mask, "multiple", 1, 5, 0.1)
    .name("times densest 1%")
    .onChange(applyMask);
  maskGui
    .add(s, "maskRadius", 0, 16, 0.5)
    .name("reach (voxels)")
    .onChange(changed);
}
const averaging = { floor: Math.log10(s.floor) };
gui
  .add(averaging, "floor", -10, -6, 0.1)
  .name("average weak rays (log10)")
  .onChange((exponent: number) => {
    s.floor = 10 ** exponent;
    changed();
  });
gui.add(s, "spreadGain", 0, 4, 0.1).name("averaged contrast").onChange(changed);
gui
  .add(s, "tintSharpness", 0, 4, 0.25)
  .name("tint sharpness")
  .onChange(changed);
gui.add(s, "lod", 0, 1, 0.25).name("selection level").onChange(changed);
gui.add(s, "valueLod", 0, 3, 0.25).name("value level").onChange(changed);
gui
  .add(view, "noiseScale", 0.25, 4, 0.05)
  .name("noise scale")
  .onChange((scale: number) => {
    s.sigma = sigma.map((v) => v * scale) as typeof sigma;
    changed();
  });
gui
  .add(view, "dense", 1, Math.max(30, 3 * DENSE_SD), 0.5)
  .name("dense end (sd)")
  .onChange(applyContrast);
gui
  .add(view, "background", -4, 8, 0.25)
  .name("background end (sd)")
  .onChange(applyContrast);
gui.add(s, "gamma", 0.3, 3, 0.05).onChange(changed);
gui.add(s, "scaleGain", 0.02, 1, 0.01).name("scale gain").onChange(changed);
gui.add(s, "invert").onChange(changed);
const cameraGui = gui.addFolder("Camera");
cameraGui
  .add(view, "limitToTilt")
  .name("limit to tilt range")
  .onChange(applyLimits);
cameraGui
  .add(view, "tiltRange", 10, 80, 1)
  .name("tilt range (°)")
  .onChange(applyLimits);
cameraGui.add(camera, "shear").name("shear parallax").onChange(changed);
cameraGui.add(view, "rock");
cameraGui.add(view, "rockAngle", 2, 60, 1).name("rock angle (°)");
cameraGui.add(view, "rockPeriod", 1, 12, 0.5).name("rock period (s)");

if (mobile || innerWidth < 600) gui.close();

const animate = (time: number) => {
  if (view.rock) {
    const phase = (2 * Math.PI * time) / (1000 * view.rockPeriod);
    controls.setAngles(radians(view.rockAngle) * Math.sin(phase), 0);
  }
  requestAnimationFrame(animate);
};
requestAnimationFrame(animate);

Object.assign(globalThis, {
  stats: { sigma, median, sd },
  volume,
  mask,
  applyMask,
  controls,
  idetik,
});
