/** Row-major 2D matrix. Activations are [token, channel]; weights are [out, in]. */
export interface Mat {
  rows: number;
  cols: number;
  data: Float32Array;
}

export function mat(rows: number, cols: number, data?: Float32Array): Mat {
  return { rows, cols, data: data ?? new Float32Array(rows * cols) };
}

/** y = x Wᵀ + b, applied to every row of x. */
export function linear(x: Mat, w: Mat, b: Float32Array): Mat {
  const out = mat(x.rows, w.rows);
  const n = x.cols;
  for (let t = 0; t < x.rows; t++) {
    const xo = t * n;
    for (let o = 0; o < w.rows; o++) {
      const wo = o * n;
      let s = b[o];
      for (let i = 0; i < n; i++) s += x.data[xo + i] * w.data[wo + i];
      out.data[t * w.rows + o] = s;
    }
  }
  return out;
}

/** Layer norm over each row. Pass no gain/bias for the plain, unlearned version. */
export function layerNorm(x: Mat, eps: number, gain?: Float32Array, bias?: Float32Array): Mat {
  const out = mat(x.rows, x.cols);
  for (let t = 0; t < x.rows; t++) {
    const o = t * x.cols;
    let mean = 0;
    for (let i = 0; i < x.cols; i++) mean += x.data[o + i];
    mean /= x.cols;
    let v = 0;
    for (let i = 0; i < x.cols; i++) v += (x.data[o + i] - mean) ** 2;
    const inv = 1 / Math.sqrt(v / x.cols + eps);
    for (let i = 0; i < x.cols; i++) {
      const n = (x.data[o + i] - mean) * inv;
      out.data[o + i] = gain && bias ? n * gain[i] + bias[i] : n;
    }
  }
  return out;
}

export function add(a: Mat, b: Mat): Mat {
  const out = mat(a.rows, a.cols);
  for (let i = 0; i < out.data.length; i++) out.data[i] = a.data[i] + b.data[i];
  return out;
}

/** Keep the listed rows, in the listed order. */
export function takeRows(x: Mat, idx: readonly number[]): Mat {
  const out = mat(idx.length, x.cols);
  idx.forEach((r, i) => out.data.set(x.data.subarray(r * x.cols, (r + 1) * x.cols), i * x.cols));
  return out;
}

export function concatRows(a: Mat, b: Mat): Mat {
  const out = mat(a.rows + b.rows, a.cols);
  out.data.set(a.data, 0);
  out.data.set(b.data, a.data.length);
  return out;
}

/** Columns [from, from + n) of x. */
export function sliceCols(x: Mat, from: number, n: number): Mat {
  const out = mat(x.rows, n);
  for (let t = 0; t < x.rows; t++) out.data.set(x.data.subarray(t * x.cols + from, t * x.cols + from + n), t * n);
  return out;
}

/** Abramowitz and Stegun 7.1.26. Error below 1.5e-7, inside the parity test's tolerance. */
export function erf(x: number): number {
  const s = x < 0 ? -1 : 1;
  const a = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * a);
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a);
  return s * y;
}

export function gelu(x: Mat): Mat {
  const out = mat(x.rows, x.cols);
  for (let i = 0; i < out.data.length; i++) out.data[i] = 0.5 * x.data[i] * (1 + erf(x.data[i] * Math.SQRT1_2));
  return out;
}

export function cosine(a: Float32Array, b: Float32Array): number {
  let ab = 0;
  let aa = 0;
  let bb = 0;
  for (let i = 0; i < a.length; i++) {
    ab += a[i] * b[i];
    aa += a[i] * a[i];
    bb += b[i] * b[i];
  }
  return ab / (Math.sqrt(aa * bb) + 1e-12);
}

export function row(x: Mat, r: number): Float32Array {
  return x.data.subarray(r * x.cols, (r + 1) * x.cols);
}
