/**
 * One box per tensor. The fragment shader draws the cell grid from a small colour texture,
 * so a block costs twelve triangles whether it holds 64 cells or 16,000.
 */
import * as THREE from "three";
import { BG, GHOST } from "./colors";
import type { BlockSpec } from "./layout";

const vertex = /* glsl */ `
out vec3 vPos;
out vec3 vNormal;
void main() {
  vPos = position;
  vNormal = normal;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}`;

const fragment = /* glsl */ `
precision highp float;
uniform sampler2D uTex;
uniform vec2 uDims;
uniform float uReveal;
uniform float uSweep;
uniform float uDim;
uniform vec2 uHi;
uniform vec2 uGroup;
uniform vec2 uSplit;
uniform vec3 uBg;
uniform vec3 uGhost;
uniform vec3 uAccent;
#ifdef IMAGE
uniform sampler2D uMask;
uniform float uPatch;
uniform float uGrid;
uniform vec2 uHiPatch;
#endif
in vec3 vPos;
in vec3 vNormal;
out vec4 fragColor;

float lineAt(float coord, float at, float halfWidth, float aa) {
  return 1.0 - smoothstep(halfWidth - aa, halfWidth + aa, abs(coord - at));
}

void main() {
  vec3 n = abs(vNormal);
  bool front = n.z > 0.5;
  vec2 uv;
  float shade;
  if (front) {
    uv = vec2(vPos.x, 1.0 - vPos.y) * uDims;
    shade = vNormal.z > 0.0 ? 1.0 : 0.5;
  } else if (n.x > 0.5) {
    uv = vec2(vNormal.x > 0.0 ? uDims.x - 0.5 : 0.5, (1.0 - vPos.y) * uDims.y);
    shade = 0.55;
  } else {
    uv = vec2(vPos.x * uDims.x, vNormal.y > 0.0 ? 0.5 : uDims.y - 0.5);
    shade = vNormal.y > 0.0 ? 0.72 : 0.4;
  }
  uv = clamp(uv, vec2(0.0), uDims - 1e-4);
  vec2 cell = floor(uv);
  vec2 f = fract(uv);
  vec2 g = vec2(vPos.x, 1.0 - vPos.y);
  vec3 col = front
    ? textureGrad(uTex, (cell + 0.5) / uDims, dFdx(g), dFdy(g)).rgb
    : textureLod(uTex, (cell + 0.5) / uDims, 0.0).rgb;

  vec2 px = max(fwidth(uv), vec2(1e-5));   // cells per screen pixel
  float cellPx = 1.0 / max(px.x, px.y);    // screen pixels per cell
  float fine = smoothstep(2.5, 7.0, cellPx);

  // not yet computed: a dark blank that the reveal front sweeps across
  float rx = uv.x / uDims.x;
  if (uSweep < 0.0) rx = 1.0 - rx;   // the backward pass sweeps right to left
  float shown = uReveal >= 0.999 ? 1.0 : smoothstep(0.0, 0.02, uReveal - rx) * step(0.0005, uReveal);
  vec3 ghost = uGhost;
  col = mix(ghost, col, shown);
  float frontGlow = exp(-abs(rx - uReveal) * uDims.x * 0.9) * step(0.001, uReveal) * step(uReveal, 0.999);
  col += uAccent * frontGlow * 0.6;

  if (front) {
    // gaps between cells, fading out once cells get too small to resolve
    vec2 d = min(f, 1.0 - f);
    float aa = max(px.x, px.y);
    float gap = 1.0 - smoothstep(0.07 - aa, 0.07 + aa, min(d.x, d.y));
    col = mix(col, col * 0.42, gap * fine);

    // separators between groups of rows or columns (heads, colour channels)
    float sep = 0.0;
    if (uGroup.x > 0.0) sep = max(sep, lineAt(uv.x, floor(uv.x / uGroup.x + 0.5) * uGroup.x, max(0.1, px.x * 0.8), px.x));
    if (uGroup.y > 0.0) sep = max(sep, lineAt(uv.y, floor(uv.y / uGroup.y + 0.5) * uGroup.y, max(0.1, px.y * 0.8), px.y));
    if (uSplit.x > 0.0) sep = max(sep, lineAt(uv.x, uSplit.x, max(0.16, px.x * 1.1), px.x));
    if (uSplit.y > 0.0) sep = max(sep, lineAt(uv.y, uSplit.y, max(0.16, px.y * 1.1), px.y));
    float inside = step(0.5, uv.x) * step(uv.x, uDims.x - 0.5) * step(0.5, uv.y) * step(uv.y, uDims.y - 0.5);
    col = mix(col, uBg, sep * inside * 0.9);

#ifdef IMAGE
    vec2 pc = floor(uv / uPatch);
    vec2 pf = uv - pc * uPatch;
    float pe = min(min(pf.x, uPatch - pf.x), min(pf.y, uPatch - pf.y));
    vec4 m = texelFetch(uMask, ivec2(pc), 0);
    float bw = max(0.42, aa * 1.4);
    float border = 1.0 - smoothstep(bw - aa, bw + aa, pe);
    col = mix(col, m.rgb, border * m.a * shown);
    float pid = pc.y * uGrid + pc.x;
    float hw = max(0.7, aa * 2.2);
    float hb = 1.0 - smoothstep(hw - aa, hw + aa, pe);
    if (abs(pid - uHiPatch.x) < 0.5) col = mix(col, vec3(1.0), hb);
    else if (abs(pid - uHiPatch.y) < 0.5) col = mix(col, vec3(1.0, 0.92, 0.5), hb * 0.9);
    else if (uHiPatch.x >= 0.0) col *= 0.72;
#else
    // the hovered token's column (and, in attention maps, the row it reads from)
    if (uHi.x >= 0.0 || uHi.y >= 0.0) {
      float on = max(step(abs(cell.x - uHi.x), 0.25), step(abs(cell.y - uHi.y), 0.25));
      col = mix(col * 0.5, col * 1.12 + 0.07, on);
    }
#endif
  }

  col = mix(col, uBg, uDim * 0.86);
  fragColor = vec4(col * shade, 1.0);
}`;

const v3 = (c: readonly [number, number, number]) => new THREE.Vector3(c[0] / 255, c[1] / 255, c[2] / 255);

function dataTexture(data: Uint8Array<ArrayBuffer>, w: number, h: number, mip: boolean): THREE.DataTexture {
  const t = new THREE.DataTexture(data, w, h, THREE.RGBAFormat, THREE.UnsignedByteType);
  t.magFilter = THREE.NearestFilter;
  t.minFilter = mip ? THREE.LinearMipmapLinearFilter : THREE.NearestFilter;
  t.generateMipmaps = mip;
  t.colorSpace = THREE.NoColorSpace;
  t.needsUpdate = true;
  return t;
}

export function blockMaterial(spec: BlockSpec, accent: readonly [number, number, number]): THREE.ShaderMaterial {
  const uniforms: Record<string, THREE.IUniform> = {
    uTex: { value: dataTexture(spec.tex, spec.cols, spec.rows, true) },
    uDims: { value: new THREE.Vector2(spec.cols, spec.rows) },
    uReveal: { value: 1 },
    uSweep: { value: 1 },
    uDim: { value: 0 },
    uHi: { value: new THREE.Vector2(-1, -1) },
    uGroup: { value: new THREE.Vector2(...spec.group) },
    uSplit: { value: new THREE.Vector2(...spec.split) },
    uBg: { value: v3(BG) },
    uGhost: { value: v3(GHOST) },
    uAccent: { value: v3(accent) },
  };
  if (spec.image) {
    uniforms.uMask = { value: dataTexture(spec.image.mask, spec.image.grid, spec.image.grid, false) };
    uniforms.uPatch = { value: spec.image.patch };
    uniforms.uGrid = { value: spec.image.grid };
    uniforms.uHiPatch = { value: new THREE.Vector2(-1, -1) };
  }
  return new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    vertexShader: vertex,
    fragmentShader: fragment,
    uniforms,
    defines: spec.image ? { IMAGE: "" } : {},
  });
}

export function disposeMaterial(m: THREE.ShaderMaterial): void {
  (m.uniforms.uTex.value as THREE.Texture).dispose();
  (m.uniforms.uMask?.value as THREE.Texture | undefined)?.dispose();
  m.dispose();
}
