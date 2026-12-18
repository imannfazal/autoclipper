// grade.js - the video layer's adjustments for the live preview. Same formulas as pipeline.ColorGrade (the exporter):
// brightness and contrast through a lookup table, saturation with luma weights, clarity as an unsharp mask, radial vignette.
// It works on plain pixel arrays, so it needs no browser filter support and can be tested outside a browser.
(function (root) {
  "use strict";

  function params(st) {
    return {
      b: 1 + st.brightness / 200,
      c: 1 + st.contrast / 100 * 0.5,
      s: 1 + st.saturation / 100,
      k: Math.max(0, st.clarity) / 100 * 0.8,
      v: Math.max(0, Math.min(1, st.vignette / 100)),
    };
  }

  function isNeutral(p) {
    return p.b === 1 && p.c === 1 && Math.abs(p.s - 1) < 1e-3 && p.k === 0 && p.v === 0;
  }

  const lutCache = {};
  function lutFor(b, c) {
    const key = b + "|" + c;
    if (!lutCache[key]) {
      const t = new Uint8Array(256);
      for (let x = 0; x < 256; x++) {
        let y = Math.min(1, Math.max(0, (x / 255) * b));
        y = (y - 0.5) * c + 0.5;
        t[x] = Math.round(Math.min(1, Math.max(0, y)) * 255);
      }
      lutCache[key] = t;
    }
    return lutCache[key];
  }

  const maskCache = {};
  function maskFor(w, h, v) {
    const key = w + "x" + h + "|" + v;
    if (!maskCache[key]) {
      const m = new Uint8Array(w * h);
      const s2 = Math.sqrt(2);
      for (let y = 0; y < h; y++) {
        const dy = (y - h / 2) / (h / 2);
        for (let x = 0; x < w; x++) {
          const dx = (x - w / 2) / (w / 2);
          const r = Math.sqrt(dx * dx + dy * dy) / s2;            // 1 at the corners
          const ramp = Math.min(1, Math.max(0, (r - 0.35) / 0.65));
          m[y * w + x] = Math.floor(255 * (1 - 0.75 * v * ramp));
        }
      }
      maskCache[key] = m;
    }
    return maskCache[key];
  }

  function gaussKernel(sigma) {
    const radius = Math.max(1, Math.ceil(sigma * 3));
    const k = new Float32Array(radius * 2 + 1);
    let sum = 0;
    for (let i = -radius; i <= radius; i++) { const v = Math.exp(-(i * i) / (2 * sigma * sigma)); k[i + radius] = v; sum += v; }
    for (let i = 0; i < k.length; i++) k[i] /= sum;
    return k;
  }

  // blur a w*h image with 3 interleaved channels (separable gaussian, edges repeated)
  function blur3(src, w, h, sigma) {
    const k = gaussKernel(sigma), r = (k.length - 1) / 2;
    const tmp = new Float32Array(src.length), out = new Float32Array(src.length);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        for (let c = 0; c < 3; c++) {
          let acc = 0;
          for (let i = -r; i <= r; i++) acc += k[i + r] * src[(y * w + Math.min(w - 1, Math.max(0, x + i))) * 3 + c];
          tmp[(y * w + x) * 3 + c] = acc;
        }
      }
    }
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        for (let c = 0; c < 3; c++) {
          let acc = 0;
          for (let i = -r; i <= r; i++) acc += k[i + r] * tmp[(Math.min(h - 1, Math.max(0, y + i)) * w + x) * 3 + c];
          out[(y * w + x) * 3 + c] = acc;
        }
      }
    }
    return out;
  }

  // adjust an RGBA pixel array (Uint8ClampedArray) of size w*h in place
  function grade(data, w, h, p) {
    if (isNeutral(p)) return;
    const n = w * h;

    if (p.b !== 1 || p.c !== 1) {
      const L = lutFor(p.b, p.c);
      for (let i = 0; i < n * 4; i += 4) { data[i] = L[data[i]]; data[i + 1] = L[data[i + 1]]; data[i + 2] = L[data[i + 2]]; }
    }

    if (Math.abs(p.s - 1) >= 1e-3) {
      const s = p.s;
      for (let i = 0; i < n * 4; i += 4) {
        const r = data[i], g = data[i + 1], b = data[i + 2];
        const lum = 0.213 * r + 0.715 * g + 0.072 * b;
        data[i] = lum + s * (r - lum); data[i + 1] = lum + s * (g - lum); data[i + 2] = lum + s * (b - lum);
      }
    }

    if (p.k > 0) {
      const f = 4, sw = Math.floor(w / f), sh = Math.floor(h / f);
      const small = new Float32Array(sw * sh * 3);
      for (let y = 0; y < sh; y++) {
        for (let x = 0; x < sw; x++) {
          let r = 0, g = 0, b = 0;
          for (let dy = 0; dy < f; dy++) {
            for (let dx = 0; dx < f; dx++) {
              const j = ((y * f + dy) * w + (x * f + dx)) * 4;
              r += data[j]; g += data[j + 1]; b += data[j + 2];
            }
          }
          const o = (y * sw + x) * 3, d = f * f;
          small[o] = r / d; small[o + 1] = g / d; small[o + 2] = b / d;
        }
      }
      const blurred = blur3(small, sw, sh, 6 * w / 1080);        // sigma is 6 at quarter resolution of a 1080 wide frame
      const k = p.k;
      for (let y = 0; y < h; y++) {
        const fy = Math.min(sh - 1, Math.max(0, (y + 0.5) / f - 0.5)), y0 = Math.floor(fy), y1 = Math.min(sh - 1, y0 + 1), ty = fy - y0;
        for (let x = 0; x < w; x++) {
          const fx = Math.min(sw - 1, Math.max(0, (x + 0.5) / f - 0.5)), x0 = Math.floor(fx), x1 = Math.min(sw - 1, x0 + 1), tx = fx - x0;
          const j = (y * w + x) * 4;
          for (let c = 0; c < 3; c++) {
            const a = blurred[(y0 * sw + x0) * 3 + c], b = blurred[(y0 * sw + x1) * 3 + c];
            const cc = blurred[(y1 * sw + x0) * 3 + c], d = blurred[(y1 * sw + x1) * 3 + c];
            const bl = (a * (1 - tx) + b * tx) * (1 - ty) + (cc * (1 - tx) + d * tx) * ty;
            data[j + c] = data[j + c] * (1 + k) - bl * k;
          }
        }
      }
    }

    if (p.v > 0) {
      const m = maskFor(w, h, p.v);
      for (let q = 0, i = 0; q < n; q++, i += 4) {
        const mm = m[q];
        data[i] = Math.round(data[i] * mm / 255); data[i + 1] = Math.round(data[i + 1] * mm / 255); data[i + 2] = Math.round(data[i + 2] * mm / 255);
      }
    }
  }

  root.Grade = { params: params, isNeutral: isNeutral, grade: grade };
})(typeof window !== "undefined" ? window : globalThis);
