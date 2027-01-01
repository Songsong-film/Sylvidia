// Sylvidia image kernels, one source for four back ends.
//
// This file is compiled as C++ (CPU fallback), CUDA C, Metal Shading Language
// and OpenCL C. Keep to the common subset: scalars, sy_f3/sy_f4 built with
// F3()/F4(), only + - * between vectors, f-suffixed literals, no swizzles.
// Images are tightly packed float arrays, bottom row first.

#if defined(__OPENCL_VERSION__) || defined(__OPENCL_C_VERSION__)
  #define SY_FN static inline
  #define GL __global
  typedef float3 sy_f3;
  typedef float4 sy_f4;
  typedef uint sy_uint;
  #define SY_BITS(v) as_uint(v)
  #define F3(a,b,c) ((float3)((a),(b),(c)))
  #define F4(a,b,c,d) ((float4)((a),(b),(c),(d)))
#elif defined(__METAL_VERSION__)
  #include <metal_stdlib>
  using namespace metal;
  #define SY_FN static inline
  #define GL device
  typedef float3 sy_f3;
  typedef float4 sy_f4;
  typedef uint sy_uint;
  #define SY_BITS(v) as_type<uint>(v)
  #define F3(a,b,c) float3((a),(b),(c))
  #define F4(a,b,c,d) float4((a),(b),(c),(d))
#else
  #if defined(__CUDACC__)
    #define SY_FN static __device__ __forceinline__
  #else
    #define SY_FN static inline
  #endif
  #define GL
  typedef unsigned int sy_uint;
  SY_FN sy_uint SY_BITS(float v) { union { float f; sy_uint u; } b; b.f = v; return b.u; }
  struct sy_f3 { float x, y, z; };
  struct sy_f4 { float x, y, z, w; };
  SY_FN sy_f3 F3(float a, float b, float c) { sy_f3 r; r.x = a; r.y = b; r.z = c; return r; }
  SY_FN sy_f4 F4(float a, float b, float c, float d) { sy_f4 r; r.x = a; r.y = b; r.z = c; r.w = d; return r; }
  SY_FN sy_f3 operator+(sy_f3 a, sy_f3 b) { return F3(a.x + b.x, a.y + b.y, a.z + b.z); }
  SY_FN sy_f3 operator-(sy_f3 a, sy_f3 b) { return F3(a.x - b.x, a.y - b.y, a.z - b.z); }
  SY_FN sy_f3 operator*(sy_f3 a, sy_f3 b) { return F3(a.x * b.x, a.y * b.y, a.z * b.z); }
  SY_FN sy_f3 operator*(sy_f3 a, float s) { return F3(a.x * s, a.y * s, a.z * s); }
  SY_FN sy_f4 operator+(sy_f4 a, sy_f4 b) { return F4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
  SY_FN sy_f4 operator*(sy_f4 a, float s) { return F4(a.x * s, a.y * s, a.z * s, a.w * s); }
  #if !defined(__CUDACC__)
    using std::exp; using std::log2; using std::log10; using std::pow; using std::sqrt;
    using std::atan; using std::atan2; using std::floor; using std::fabs; using std::sin; using std::cos;
  #endif
#endif

#define SY_ARGS GL const float* i0, GL const float* i1, GL const float* i2, GL const float* i3, \
                GL const float* i4, GL const float* i5, GL const float* i6, GL float* out, \
                GL const SyParams* P, SyPass q, int x, int y

// ---------------------------------------------------------------- helpers

SY_FN float sy_min(float a, float b) { return a < b ? a : b; }
SY_FN float sy_max(float a, float b) { return a > b ? a : b; }
SY_FN int sy_imin(int a, int b) { return a < b ? a : b; }
SY_FN int sy_iclamp(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
SY_FN float sy_clamp(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
SY_FN float sy_sat(float v) { return sy_clamp(v, 0.0f, 1.0f); }
SY_FN float sy_mix(float a, float b, float t) { return a + (b - a) * t; }
SY_FN sy_f3 sy_mix3(sy_f3 a, sy_f3 b, float t) { return a + (b - a) * t; }
SY_FN float sy_smooth(float a, float b, float v) {
    float t = sy_sat((v - a) / sy_max(b - a, 1e-6f));
    return t * t * (3.0f - 2.0f * t);
}
// NaN becomes 0 and infinity a very large number. A single such pixel would otherwise spoil
// everything around it through the diffusion pyramid. Tests the bits, because the GPU compilers
// may assume that NaN does not exist.
SY_FN float sy_finite(float v) {
    sy_uint b = SY_BITS(v);
    if ((b & 0x7f800000u) == 0x7f800000u) return (b & 0x007fffffu) ? 0.0f : ((b >> 31) ? -1e6f : 1e6f);
    return sy_clamp(v, -1e6f, 1e6f);
}
SY_FN float sy_dot3(sy_f3 a, sy_f3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
SY_FN float sy_len3(sy_f3 a) { return sqrt(sy_dot3(a, a)); }
SY_FN sy_f3 sy_norm3(sy_f3 a) { return a * (1.0f / sy_max(sy_len3(a), 1e-8f)); }
SY_FN float sy_exp2(float v) { return exp(v * 0.69314718056f); }
SY_FN float sy_exp10(float v) { return exp(v * 2.30258509299f); }
SY_FN float sy_luma(GL const SyParams* P, sy_f3 c) { return c.x * P->lumaR + c.y * P->lumaG + c.z * P->lumaB; }

SY_FN sy_f4 sy_ld4(GL const float* p, int w, int h, int x, int y) {
    int i = (sy_iclamp(y, 0, h - 1) * w + sy_iclamp(x, 0, w - 1)) * 4;
    return F4(p[i], p[i + 1], p[i + 2], p[i + 3]);
}
SY_FN float sy_ld1(GL const float* p, int w, int h, int x, int y) {
    return p[sy_iclamp(y, 0, h - 1) * w + sy_iclamp(x, 0, w - 1)];
}
// Depth buffers hold two floats per pixel: camera z, and haze depth 0..1.
SY_FN float sy_ldz(GL const float* p, int w, int h, int x, int y, int c) {
    return p[(sy_iclamp(y, 0, h - 1) * w + sy_iclamp(x, 0, w - 1)) * 2 + c];
}
SY_FN void sy_st4(GL float* p, int w, int x, int y, sy_f4 v) {
    int i = (y * w + x) * 4;
    p[i] = v.x; p[i + 1] = v.y; p[i + 2] = v.z; p[i + 3] = v.w;
}
SY_FN sy_f4 sy_bilin4(GL const float* p, int w, int h, float u, float v) {
    float fx = u * (float)w - 0.5f, fy = v * (float)h - 0.5f;
    float bx = floor(fx), by = floor(fy);
    float tx = fx - bx, ty = fy - by;
    int ix = (int)bx, iy = (int)by;
    return sy_ld4(p, w, h, ix, iy) * ((1.0f - tx) * (1.0f - ty)) + sy_ld4(p, w, h, ix + 1, iy) * (tx * (1.0f - ty))
         + sy_ld4(p, w, h, ix, iy + 1) * ((1.0f - tx) * ty) + sy_ld4(p, w, h, ix + 1, iy + 1) * (tx * ty);
}

// ---------------------------------------------------------------- transfer curves

SY_FN float sy_decode(int c, float v) {
    if (c == SY_CURVE_DI) return v > 0.02740668f ? sy_exp2(v / 0.07329248f - 7.0f) - 0.0075f : v / 10.44426855f;
    if (c == SY_CURVE_ACESCCT) return v > 0.155251141552511f ? sy_exp2(v * 17.52f - 9.72f) : (v - 0.0729055341958355f) / 10.5402377416545f;
    if (c == SY_CURVE_ACESCC) return v < -0.3013698630f ? (sy_exp2(v * 17.52f - 9.72f) - 0.0000152587890625f) * 2.0f : sy_exp2(v * 17.52f - 9.72f);
    if (c == SY_CURVE_G24) return v < 0.0f ? -pow(-v, 2.4f) : pow(v, 2.4f);
    if (c == SY_CURVE_G22) return v < 0.0f ? -pow(-v, 2.2f) : pow(v, 2.2f);
    if (c == SY_CURVE_SRGB) return v <= 0.04045f ? v / 12.92f : pow((v + 0.055f) / 1.055f, 2.4f);
    if (c == SY_CURVE_LOGC3) return v > 0.1496582f ? (sy_exp10((v - 0.385537f) / 0.2471896f) - 0.052272f) / 5.555556f : (v - 0.092809f) / 5.367655f;
    if (c == SY_CURVE_LOGC4) {
        float p = 14.0f * (v - 0.0928641251f) / 0.9071358749f + 6.0f;
        return v >= 0.0f ? (sy_exp2(p) - 64.0f) / 2231.8263091f : v * 0.1135972086f - 0.0180569961f;
    }
    if (c == SY_CURVE_SLOG3) return v >= 0.1673609920f ? sy_exp10((v * 1023.0f - 420.0f) / 261.5f) * 0.19f - 0.01f
                                                        : (v * 1023.0f - 95.0f) * 0.01125f / 76.2102946929f;
    if (c == SY_CURVE_VLOG) return v < 0.181f ? (v - 0.125f) / 5.6f : sy_exp10((v - 0.598206f) / 0.241514f) - 0.00873f;
    if (c == SY_CURVE_LOG3G10) return v < 0.0f ? v / 15.1927f - 0.01f : (sy_exp10(v / 0.224282f) - 1.0f) / 155.975327f - 0.01f;
    if (c == SY_CURVE_BMDFILM5) return v < 0.13388378f ? (v - 0.09246575342465753f) / 8.283605932402494f
                                                        : exp((v - 0.5300133392291939f) / 0.08692876065491224f) - 0.005494072432257808f;
    return v;
}

SY_FN float sy_encode(int c, float v) {
    if (c == SY_CURVE_DI) return v > 0.00262409f ? (log2(v + 0.0075f) + 7.0f) * 0.07329248f : v * 10.44426855f;
    if (c == SY_CURVE_ACESCCT) return v > 0.0078125f ? (log2(v) + 9.72f) / 17.52f : 10.5402377416545f * v + 0.0729055341958355f;
    if (c == SY_CURVE_ACESCC) return v <= 0.0f ? -0.3584474886f
        : (v < 0.000030517578125f ? (log2(0.0000152587890625f + v * 0.5f) + 9.72f) / 17.52f : (log2(v) + 9.72f) / 17.52f);
    if (c == SY_CURVE_G24) return v < 0.0f ? -pow(-v, 0.41666667f) : pow(v, 0.41666667f);
    if (c == SY_CURVE_G22) return v < 0.0f ? -pow(-v, 0.45454545f) : pow(v, 0.45454545f);
    if (c == SY_CURVE_SRGB) return v <= 0.0031308f ? v * 12.92f : 1.055f * pow(v, 0.41666667f) - 0.055f;
    if (c == SY_CURVE_LOGC3) return v > 0.010591f ? 0.2471896f * log10(5.555556f * v + 0.052272f) + 0.385537f : 5.367655f * v + 0.092809f;
    if (c == SY_CURVE_LOGC4) return v >= -0.0180569961f ? (log2(2231.8263091f * v + 64.0f) - 6.0f) / 14.0f * 0.9071358749f + 0.0928641251f
                                                        : (v + 0.0180569961f) / 0.1135972086f;
    if (c == SY_CURVE_SLOG3) return v >= 0.01125f ? (420.0f + log10((v + 0.01f) / 0.19f) * 261.5f) / 1023.0f
                                                  : (v * 76.2102946929f / 0.01125f + 95.0f) / 1023.0f;
    if (c == SY_CURVE_VLOG) return v < 0.01f ? 5.6f * v + 0.125f : 0.241514f * log10(v + 0.00873f) + 0.598206f;
    if (c == SY_CURVE_LOG3G10) return v + 0.01f < 0.0f ? (v + 0.01f) * 15.1927f : 0.224282f * log10((v + 0.01f) * 155.975327f + 1.0f);
    if (c == SY_CURVE_BMDFILM5) return v < 0.005f ? 8.283605932402494f * v + 0.09246575342465753f
                                                  : 0.08692876065491224f * log2(v + 0.005494072432257808f) * 0.69314718056f + 0.5300133392291939f;
    return v;
}

// ---------------------------------------------------------------- noise

#define SY_HX 0x8da6b343u
#define SY_HY 0xd8163841u
#define SY_HZ 0xcb1ab31fu
#if defined(__OPENCL_VERSION__) || defined(__OPENCL_C_VERSION__) || defined(__METAL_VERSION__) || defined(__CUDACC__)
  #define sy_floor floor
#else   // a library call on plain x86-64, and there are dozens per sample
  SY_FN float sy_floor(float v) { float t = (float)(int)v; return t > v ? t - 1.0f : t; }
#endif
SY_FN float sy_hash01(sy_uint h) {
    h = (h ^ (h >> 15)) * 0x2c1b3c6du;
    h = (h ^ (h >> 12)) * 0x297a2d39u;
    return (float)((h ^ (h >> 15)) & 0xffffffu) * (1.0f / 16777216.0f);
}
SY_FN float sy_rnd(int x, int y, int z) { return sy_hash01((sy_uint)x * SY_HX + (sy_uint)y * SY_HY + (sy_uint)z * SY_HZ); }

SY_FN float sy_noise(sy_f3 p) {
    float bx = sy_floor(p.x), by = sy_floor(p.y), bz = sy_floor(p.z);
    float fx = p.x - bx, fy = p.y - by, fz = p.z - bz;
    int ix = (int)bx, iy = (int)by, iz = (int)bz;
    float sx = fx * fx * fx * (fx * (fx * 6.0f - 15.0f) + 10.0f);
    float sy = fy * fy * fy * (fy * (fy * 6.0f - 15.0f) + 10.0f);
    float sz = fz * fz * fz * (fz * (fz * 6.0f - 15.0f) + 10.0f);
    sy_uint h = (sy_uint)ix * SY_HX + (sy_uint)iy * SY_HY + (sy_uint)iz * SY_HZ, k = h + SY_HZ; // next corner = add a constant
    float a = sy_mix(sy_mix(sy_hash01(h), sy_hash01(h + SY_HX), sx), sy_mix(sy_hash01(h + SY_HY), sy_hash01(h + SY_HX + SY_HY), sx), sy);
    float b = sy_mix(sy_mix(sy_hash01(k), sy_hash01(k + SY_HX), sx), sy_mix(sy_hash01(k + SY_HY), sy_hash01(k + SY_HX + SY_HY), sx), sy);
    return sy_mix(a, b, sz);
}

// Haze density multiplier at a world position, averaging close to one.
SY_FN float sy_air(GL const SyParams* P, sy_f3 w) {
    // swirl around a vertical axis through the vortex centre
    float cx = P->vortexCos, sx = P->vortexSin;
    float dz = w.z - P->vortexZ;
    sy_f3 p = F3(cx * w.x + sx * dz, w.y, cx * dz - sx * w.x);
    float ca = P->texCos, sa = P->texSin;
    p = F3(ca * p.x - sa * p.y, sa * p.x + ca * p.y, p.z);
    p = p * P->texScale - F3(P->flowX, P->flowY, P->flowZ) + F3(P->texSeed, P->texSeed * 0.37f, P->texSeed * 0.71f);
    float e = P->evolution;
    float v = P->texVorticity;
    if (v > 0.0f) {
        sy_f3 s = p * 0.7f;
        p = p + F3(sy_noise(s + F3(17.3f, e, 2.1f)) - 0.5f, sy_noise(s + F3(e, 41.7f, 8.9f)) - 0.5f,
                   sy_noise(s + F3(5.5f, 11.9f, 73.1f + e)) - 0.5f) * (3.0f * v);
    }
    float n1 = sy_noise(p + F3(0.0f, 0.0f, e));
    float n2 = sy_noise(p * 2.03f + F3(31.4f, -1.3f * e, 7.7f));
    float n3 = sy_noise(p * 4.11f + F3(1.7f * e, 12.1f, 47.0f));
    float base = n1 * 0.57f + n2 * 0.28f + n3 * 0.15f;
    float ridge = 1.0f - fabs(2.0f * n2 - 1.0f);
    ridge = ridge * ridge * (0.6f + 0.8f * n3);
    base = sy_mix(base, ridge + 0.1f, 0.75f * P->texFilament);
    if (P->texTurbulence > 0.0f) base = base + P->texTurbulence * 0.9f * (sy_noise(p * 0.31f + F3(3.3f, 0.4f * e, 9.2f)) - 0.5f);
    return exp(P->texStrength * 6.0f * (base - P->texPivot));
}

// ---------------------------------------------------------------- geometry

SY_FN sy_f3 sy_viewdir(GL const SyParams* P, float u, float v) { // z = 1
    return F3((2.0f * u - 1.0f) * P->tanX, (2.0f * v - 1.0f) * P->tanY, 1.0f);
}
SY_FN sy_f3 sy_rot(GL const SyParams* P, sy_f3 c) {
    return F3(P->c2w[0] * c.x + P->c2w[1] * c.y + P->c2w[2] * c.z,
              P->c2w[4] * c.x + P->c2w[5] * c.y + P->c2w[6] * c.z,
              P->c2w[8] * c.x + P->c2w[9] * c.y + P->c2w[10] * c.z);
}
SY_FN sy_f3 sy_world(GL const SyParams* P, sy_f3 c) {
    return sy_rot(P, c) + F3(P->c2w[3], P->c2w[7], P->c2w[11]);
}
// Interval of the ray o + t d inside the haze bounds, clipped to [t0, t1].
SY_FN sy_f3 sy_slab(sy_f3 iv, float o, float d, float lo, float hi) {
    float t0 = iv.x, t1 = iv.y;
    if (fabs(d) < 1e-7f) {
        if (o < lo || o > hi) t1 = t0;
    } else {
        float a = (lo - o) / d, b = (hi - o) / d;
        t0 = sy_max(t0, sy_min(a, b));
        t1 = sy_min(t1, sy_max(a, b));
    }
    return F3(t0, sy_max(t0, t1), 0.0f);
}
SY_FN sy_f3 sy_clipbounds(GL const SyParams* P, sy_f3 d, float tmax) {
    sy_f3 iv = F3(0.0f, tmax, 0.0f);
    if (!P->boundsOn) return iv;
    sy_f3 o = F3(P->c2w[3], P->c2w[7], P->c2w[11]);
    sy_f3 w = sy_rot(P, d);
    iv = sy_slab(iv, o.x, w.x, P->bminX, P->bmaxX);
    iv = sy_slab(iv, o.y, w.y, P->bminY, P->bmaxY);
    iv = sy_slab(iv, o.z, w.z, P->bminZ, P->bmaxZ);
    return iv;
}
SY_FN float sy_inside(GL const SyParams* P, sy_f3 w) {
    if (!P->boundsOn) return 1.0f;
    float f = sy_max(P->boundsFeather, 1e-4f);
    float a = sy_min(sy_min(w.x - P->bminX, P->bmaxX - w.x), sy_min(w.y - P->bminY, P->bmaxY - w.y));
    a = sy_min(a, sy_min(w.z - P->bminZ, P->bmaxZ - w.z));
    return sy_sat(a / f);
}
SY_FN float sy_phase(int mode, float c) { // relative to isotropic
    if (mode == 1) return 0.75f * (1.0f + c * c);
    if (mode == 2) { // Henyey-Greenstein, g = 0.6
        float k = 1.36f - 1.2f * c;
        return 0.64f / (k * sqrt(k));
    }
    return 1.0f;
}
SY_FN float sy_jitter(int x, int y) { // interleaved gradient noise
    float f = 0.06711056f * (float)x + 0.00583715f * (float)y;
    f = 52.9829189f * (f - floor(f));
    return f - floor(f);
}
// Optical depth between the camera and haze depth d (0..1).
SY_FN float sy_tau(GL const SyParams* P, float d) {
    return P->density * pow(sy_max(d, 1e-6f), P->depthResponse);
}

// ---------------------------------------------------------------- kernels

// Host image -> tight linear float4
SY_FN void sy_b_ingest(SY_ARGS) {
    GL const float* s = i0 + (long)(y + q.offY) * q.strideIn + (x + q.offX) * q.compsIn;
    float a = q.compsIn == 4 ? s[3] : 1.0f;
    sy_st4(out, q.w, x, y, F4(sy_finite(sy_decode(P->curve, s[0])), sy_finite(sy_decode(P->curve, s[1])),
                              sy_finite(sy_decode(P->curve, s[2])), sy_finite(a)));
}

// Host image -> disparity-like single channel (external depth input), resampled
SY_FN void sy_b_extdepth(SY_ARGS) {
    int sx = sy_iclamp((int)(((float)x + 0.5f) / (float)q.w * (float)q.aw), 0, q.aw - 1);
    int sy = sy_iclamp((int)(((float)y + 0.5f) / (float)q.h * (float)q.ah), 0, q.ah - 1);
    GL const float* s = i0 + (long)sy * q.strideIn + sx * q.compsIn;
    float v = s[0];
    if (P->extChannel == 0 && q.compsIn >= 3) v = (s[0] + s[1] + s[2]) / 3.0f;
    if (P->extChannel == 2 && q.compsIn == 4) v = s[3];
    v = sy_sat(sy_finite(v));
    if (!P->extNearIsWhite) v = 1.0f - v;
    if (!P->extIsDisparity) { // v is linear nearness: turn it into normalised disparity
        float z = P->zNear + (1.0f - v) * (1.0f - P->zNear);
        v = (1.0f / z - 1.0f) / (1.0f / P->zNear - 1.0f);
    }
    out[y * q.w + x] = v;
}

// Area resample float4 (also upsamples bilinearly)
SY_FN void sy_b_resample(SY_ARGS) {
    float sx = (float)q.aw / (float)q.w, sy = (float)q.ah / (float)q.h;
    if (sx <= 1.0f && sy <= 1.0f) {
        sy_st4(out, q.w, x, y, sy_bilin4(i0, q.aw, q.ah, ((float)x + 0.5f) / (float)q.w, ((float)y + 0.5f) / (float)q.h));
        return;
    }
    float x0 = (float)x * sx, x1 = x0 + sx, y0 = (float)y * sy, y1 = y0 + sy;
    int ix0 = (int)x0, ix1 = sy_imin((int)(x1 - 1e-4f), q.aw - 1), iy0 = (int)y0, iy1 = sy_imin((int)(y1 - 1e-4f), q.ah - 1);
    sy_f4 s = F4(0.0f, 0.0f, 0.0f, 0.0f);
    float ws = 0.0f;
    for (int j = iy0; j <= iy1; j++) {
        float wy = sy_min(y1, (float)(j + 1)) - sy_max(y0, (float)j);
        for (int i = ix0; i <= ix1; i++) {
            float w = wy * (sy_min(x1, (float)(i + 1)) - sy_max(x0, (float)i));
            s = s + sy_ld4(i0, q.aw, q.ah, i, j) * w;
            ws += w;
        }
    }
    sy_st4(out, q.w, x, y, s * (1.0f / sy_max(ws, 1e-6f)));
}

// Edge-aware upsampling of a network depth map, in two steps.
// guide: i0 linear colour and i1 disparity at the network's size -> perceptual colour, disparity in w
SY_FN sy_f3 sy_guide(sy_f3 c) {
    return F3(log2(1.0f + 40.0f * sy_max(c.x, 0.0f)), log2(1.0f + 40.0f * sy_max(c.y, 0.0f)), log2(1.0f + 40.0f * sy_max(c.z, 0.0f)));
}
SY_FN void sy_b_guide(SY_ARGS) {
    sy_f4 c = sy_ld4(i0, q.w, q.h, x, y);
    sy_f3 g = sy_guide(F3(c.x, c.y, c.z));
    sy_st4(out, q.w, x, y, F4(g.x, g.y, g.z, i1[y * q.w + x]));
}
// refine: i0 result of guide (aw x ah), i1 full-resolution linear colour
SY_FN void sy_b_refine(SY_ARGS) {
    float fx = ((float)x + 0.5f) / (float)q.w * (float)q.aw - 0.5f;
    float fy = ((float)y + 0.5f) / (float)q.h * (float)q.ah - 0.5f;
    int cx = (int)floor(fx + 0.5f), cy = (int)floor(fy + 0.5f);
    sy_f4 c4 = sy_ld4(i1, q.w, q.h, x, y);
    sy_f3 g = sy_guide(F3(c4.x, c4.y, c4.z));
    float wx[5];
    for (int i = -2; i <= 2; i++) { float d = (float)(cx + i) - fx; wx[i + 2] = exp(-d * d * 1.1f); }
    float s = 0.0f, ws = 0.0f;
    for (int j = -2; j <= 2; j++) {
        float d = (float)(cy + j) - fy, wy = exp(-d * d * 1.1f);
        for (int i = -2; i <= 2; i++) {
            sy_f4 l = sy_ld4(i0, q.aw, q.ah, cx + i, cy + j);
            sy_f3 e = F3(l.x, l.y, l.z) - g;
            float w = wx[i + 2] * wy * (exp(-sy_dot3(e, e) * q.f0) + 1e-4f);
            s += w * l.w;
            ws += w;
        }
    }
    out[y * q.w + x] = s / ws;
}

// 1D min (f0 < 0, grows the foreground away) / max filter on disparity
SY_FN void sy_b_morph(SY_ARGS) {
    float v = sy_ld1(i0, q.w, q.h, x, y);
    for (int k = -q.radius; k <= q.radius; k++) {
        float s = q.axis == 0 ? sy_ld1(i0, q.w, q.h, x + k, y) : sy_ld1(i0, q.w, q.h, x, y + k);
        v = q.f0 > 0.0f ? sy_max(v, s) : sy_min(v, s);
    }
    out[y * q.w + x] = v;
}

SY_FN void sy_b_gauss(SY_ARGS) {
    float s = 0.0f, ws = 0.0f, k2 = 1.0f / (2.0f * q.f0 * q.f0);
    for (int k = -q.radius; k <= q.radius; k++) {
        float w = exp(-(float)(k * k) * k2);
        s += w * (q.axis == 0 ? sy_ld1(i0, q.w, q.h, x + k, y) : sy_ld1(i0, q.w, q.h, x, y + k));
        ws += w;
    }
    out[y * q.w + x] = s / ws;
}

// Disparity -> (camera z, haze depth)
SY_FN void sy_b_depth(SY_ARGS) {
    float d = sy_sat(i0[y * q.w + x]);
    float z = 1.0f / (d * (1.0f / P->zNear - 1.0f) + 1.0f);
    float n = sy_sat((z - P->zNear) / (1.0f - P->zNear));
    float t = sy_sat((n - P->nearLimit) / sy_max(P->farLimit - P->nearLimit, 1e-4f));
    int i = (y * q.w + x) * 2;
    out[i] = z;
    t = sy_max(t, 1e-8f);
    out[i + 1] = P->nearFade == 1.0f ? t : pow(t, P->nearFade);
}

// Two-channel depth to working resolution. Point sampling keeps edges crisp.
SY_FN void sy_b_depthdown(SY_ARGS) {
    int sx = sy_imin((int)(((float)x + 0.5f) / (float)q.w * (float)q.aw), q.aw - 1);
    int sy = sy_imin((int)(((float)y + 0.5f) / (float)q.h * (float)q.ah), q.ah - 1);
    int i = (y * q.w + x) * 2;
    out[i] = sy_ldz(i0, q.aw, q.ah, sx, sy, 0);
    out[i + 1] = sy_ldz(i0, q.aw, q.ah, sx, sy, 1);
}

// Light source matte. i0 linear colour, i1 depth, same size
SY_FN float sy_sourcemask(GL const SyParams* P, sy_f3 c, float z01) {
    float m = sy_smooth(P->sourceNearLimit - 0.03f, P->sourceNearLimit + 0.03f, z01 + (P->sourceNearLimit <= 0.0f ? 1.0f : 0.0f));
    if (P->ambient) return m;
    float l = sy_max(sy_luma(P, c), sy_max(c.x, sy_max(c.y, c.z)) * 0.5f);
    return m * sy_smooth(P->thresholdLo, P->thresholdHi, l);
}
SY_FN void sy_b_extract(SY_ARGS) {
    sy_f4 c = sy_ld4(i0, q.w, q.h, x, y);
    sy_f3 e = F3(sy_max(c.x, 0.0f), sy_max(c.y, 0.0f), sy_max(c.z, 0.0f));
    float m = sy_sourcemask(P, e, sy_ldz(i1, q.w, q.h, x, y, 1));
    m = m / (1.0f + 0.25f * sy_luma(P, e)); // very bright sources scatter more, but not without limit
    sy_st4(out, q.w, x, y, F4(e.x * m, e.y * m, e.z * m, m > 0.0f ? 1.0f : 0.0f));
}

// Diffusion pyramid
SY_FN void sy_b_down(SY_ARGS) {
    sy_f4 s = F4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int j = -1; j <= 2; j++) for (int i = -1; i <= 2; i++) {
        float w = (i == 0 || i == 1 ? 3.0f : 1.0f) * (j == 0 || j == 1 ? 3.0f : 1.0f);
        s = s + sy_ld4(i0, q.aw, q.ah, 2 * x + i, 2 * y + j) * w;
    }
    sy_st4(out, q.w, x, y, s * (1.0f / 64.0f));
}
// out = f0 * i1 + f1 * tent(i0)
SY_FN void sy_b_up(SY_ARGS) {
    float u = ((float)x + 0.5f) / (float)q.w, v = ((float)y + 0.5f) / (float)q.h;
    float du = 0.5f / (float)q.aw, dv = 0.5f / (float)q.ah;
    sy_f4 s = sy_bilin4(i0, q.aw, q.ah, u - du, v - dv) + sy_bilin4(i0, q.aw, q.ah, u + du, v - dv)
            + sy_bilin4(i0, q.aw, q.ah, u - du, v + dv) + sy_bilin4(i0, q.aw, q.ah, u + du, v + dv);
    sy_st4(out, q.w, x, y, sy_ld4(i1, q.w, q.h, x, y) * q.f0 + s * (0.25f * q.f1));
}

// Air texture averaged along the view ray. i0 depth
SY_FN void sy_b_air(SY_ARGS) {
    float u = ((float)x + 0.5f) / (float)q.w, v = ((float)y + 0.5f) / (float)q.h;
    float z = sy_ldz(i0, q.w, q.h, x, y, 0);
    sy_f3 d = sy_viewdir(P, u, v);
    float jit = sy_jitter(x, y), s = 0.0f, ws = 0.0f;
    for (int k = 0; k < 10; k++) {
        float t = ((float)k + jit) / 10.0f;
        float zz = z * t;
        float w = 1.0f - 0.5f * t;
        float m = sy_air(P, sy_world(P, d * zz));
        m = sy_mix(1.0f, m, sy_smooth(0.0f, sy_max(P->texNearFade, 1e-3f), zz));
        s += m * w; ws += w;
    }
    float m = s / ws;
    sy_st4(out, q.w, x, y, F4(m, m, m, m));
}

// Airlight colour from i0, texture from i1 when radius is set
SY_FN void sy_b_pack(SY_ARGS) {
    int i = (y * q.w + x) * 4;
    out[i] = i0[i]; out[i + 1] = i0[i + 1]; out[i + 2] = i0[i + 2];
    out[i + 3] = q.radius ? i1[i] : 1.0f;
}

// In-scattering from the emitter list, integrated in closed form up to the
// visible surface: for a ray at distance h from a point light,
//   integral dt / (h^2 + (t-b)^2) = [atan((t-b)/h)] / h
// (the difference of the two angles is taken with a single atan2), so haze can never leak in front of closer geometry. i0 depth
SY_FN void sy_b_emitters(SY_ARGS) {
    float u = ((float)x + 0.5f) / (float)q.w, v = ((float)y + 0.5f) / (float)q.h;
    sy_f3 d = sy_viewdir(P, u, v);
    float len = sy_len3(d);
    d = d * (1.0f / len);
    sy_f3 iv = sy_clipbounds(P, d, sy_ldz(i0, q.w, q.h, x, y, 0) * len);
    sy_f3 scene = F3(0.0f, 0.0f, 0.0f), virt = F3(0.0f, 0.0f, 0.0f);
    if (iv.y > iv.x) for (int k = 0; k < P->emitterCount; k++) {
        GL const SyEmitter* e = &P->emitters[k];
        sy_f3 p = F3(e->x, e->y, e->z);
        float b = sy_dot3(p, d), pp = sy_dot3(p, p);
        float h2 = sy_max(pp - b * b, 0.0f);
        float h = sqrt(h2 + e->radius * e->radius);
        float g = atan2(h * (iv.y - iv.x), h * h + (iv.y - b) * (iv.x - b)) / h;
        g *= exp(-e->falloff * sqrt(h2));
        if (P->phase) g *= sy_phase(P->phase, b / sy_max(sqrt(pp), 1e-6f));
        sy_f3 c = F3(e->r, e->g, e->b) * g;
        if (k >= P->virtualIndex) virt = virt + c; else scene = scene + c;
    }
    sy_f3 s = scene * P->airGain + virt * P->virtualGain;
    s = s * P->density;
    sy_st4(out, q.w, x, y, F4(s.x, s.y, s.z, sy_luma(P, virt) * P->virtualGain * P->density)); // w is for the meter
}

// Shaft filter: breaks light up as if it had passed through foliage or a gobo
SY_FN float sy_gobo(GL const SyParams* P, float a, float b) {
    if (P->breakup <= 0.0f) return 1.0f;
    float n = 0.65f * sy_noise(F3(a * P->breakupScale, b * P->breakupScale, P->breakupPhase))
            + 0.35f * sy_noise(F3(a * P->breakupScale * 2.3f + 9.1f, b * P->breakupScale * 2.3f, P->breakupPhase * 1.4f + 3.7f));
    float m = sy_smooth(0.5f - 0.5f * P->breakupSoft, 0.5f + 0.5f * P->breakupSoft, n);
    return sy_mix(1.0f, m * 1.6f, P->breakup);
}

// Screen-space shafts. i0 depth, i1 sources, i2 blurred sources (bw x bh)
SY_FN void sy_b_shafts2d(SY_ARGS) {
    float u = ((float)x + 0.5f) / (float)q.w, v = ((float)y + 0.5f) / (float)q.h;
    float du = P->shaftU - u, dv = P->shaftV - v;
    float dist = sqrt(du * du * P->aspect * P->aspect + dv * dv);
    float gob;
    if (P->shaftMode == SY_SHAFT_SS_POINT) {
        float k = sy_min(P->shaftLength / sy_max(dist, 1e-4f), 1.0f);
        gob = sy_gobo(P, (du * P->aspect) / sy_max(dist, 1e-4f) * 2.0f + 5.0f, dv / sy_max(dist, 1e-4f) * 2.0f + 5.0f);
        du *= k; dv *= k;
        dist *= k;
    } else {
        du = P->shaftDirU * P->shaftLength / P->aspect; dv = P->shaftDirV * P->shaftLength;
        dist = P->shaftLength;
        gob = sy_gobo(P, (u * P->aspect * -P->shaftDirV + v * P->shaftDirU) * 3.0f + 5.0f, 0.5f);
    }
    float jit = sy_jitter(x, y);
    sy_f3 s = F3(0.0f, 0.0f, 0.0f);
    for (int k = 0; k < 56; k++) {
        float t = ((float)k + jit) / 56.0f;
        float su = u + du * t, sv = v + dv * t;
        if (su < 0.0f || su > 1.0f || sv < 0.0f || sv > 1.0f) continue;
        sy_f4 a = sy_bilin4(i1, q.w, q.h, su, sv);
        sy_f4 b = sy_bilin4(i2, q.bw, q.bh, su, sv);
        float m = sy_sat(P->shaftSpread * t * 1.5f);
        float w = exp(-P->shaftDecay * t);
        if (P->shaftProximity < 1.0f && P->shaftMode == SY_SHAFT_SS_POINT) {
            float ex = (su - P->shaftU) * P->aspect, ey = sv - P->shaftV;
            w *= 1.0f - sy_smooth(P->shaftProximity * 0.8f, P->shaftProximity, sqrt(ex * ex + ey * ey));
        }
        s = s + sy_mix3(F3(a.x, a.y, a.z), F3(b.x, b.y, b.z), m) * w;
    }
    float z = sy_ldz(i0, q.w, q.h, x, y, 1);
    float block = sy_mix(1.0f, sy_smooth(0.0f, 0.6f, z), sy_sat(P->shaftObstruction));
    s = s * (P->shaftGain * dist * gob * block * (0.45f / 56.0f));
    sy_st4(out, q.w, x, y, F4(s.x, s.y, s.z, 1.0f));
}

// World-space shafts: ray march the view ray and, from every sample, trace
// towards the light through the depth buffer. Point/angle modes let light in
// where the trace crosses a bright surface (a window, a lamp); the spot mode is
// a light of its own that geometry blocks. i0 depth, i1 sources
SY_FN void sy_b_shafts3d(SY_ARGS) {
    const int N = 18, M = 20;
    float u = ((float)x + 0.5f) / (float)q.w, v = ((float)y + 0.5f) / (float)q.h;
    float zmax = sy_ldz(i0, q.w, q.h, x, y, 0);
    sy_f3 d = sy_viewdir(P, u, v);
    float len = sy_len3(d);
    sy_f3 dn = d * (1.0f / len);
    float jit = sy_jitter(x, y), jit2 = sy_jitter(x + 37, y + 91);
    sy_f3 L = F3(P->lightX, P->lightY, P->lightZ);
    sy_f3 s = F3(0.0f, 0.0f, 0.0f);
    float thick = 0.02f + 0.35f * P->shaftObstruction;
    for (int k = 0; k < N; k++) {
        float t0 = (float)k / (float)N, t1 = (float)(k + 1) / (float)N;
        t0 *= t0; t1 *= t1; // finer near the camera, where shafts are seen edge-on
        sy_f3 X = d * (zmax * sy_mix(t0, t1, jit));
        float seg = zmax * (t1 - t0) * len;
        sy_f3 W = sy_world(P, X);
        float dens = sy_inside(P, W);
        if (dens <= 0.0f) continue;
        sy_f3 to = P->shaftMode == SY_SHAFT_WS_ANGLE ? L : L - X;
        float dl = P->shaftMode == SY_SHAFT_WS_ANGLE ? 1.0f : sy_max(sy_len3(to), 1e-5f);
        sy_f3 ln = to * (1.0f / dl);
        sy_f3 lw = sy_rot(P, ln);
        float reach = P->shaftMode == SY_SHAFT_WS_ANGLE ? P->shaftLength : dl;
        sy_f3 c = F3(0.0f, 0.0f, 0.0f);
        float travelled = reach, w = dens;
        if (P->shaftMode == SY_SHAFT_WS_SPOT) {
            float ca = -(ln.x * P->aimX + ln.y * P->aimY + ln.z * P->aimZ);
            w *= sy_smooth(P->coneCosOuter, P->coneCosInner, ca);
            w *= 1.0f / (0.02f + dl * dl * 4.0f);
        }
        if (w <= 1e-5f) continue;
        float step = reach / (float)M;
        float open = 1.0f;
        for (int j = 0; j < M; j++) {
            float r = ((float)j + jit2) * step;
            sy_f3 Y = X + ln * r;
            if (Y.z < P->zNear * 0.25f) break;
            float su = 0.5f + 0.5f * Y.x / (Y.z * P->tanX), sv = 0.5f + 0.5f * Y.y / (Y.z * P->tanY);
            if (su < 0.0f || su >= 1.0f || sv < 0.0f || sv >= 1.0f) break;
            int px = (int)(su * (float)q.w), py = (int)(sv * (float)q.h);
            float over = Y.z - sy_ldz(i0, q.w, q.h, px, py, 0) * 1.01f - 0.002f;
            if (over > 0.0f && over < sy_max(thick * Y.z, fabs(ln.z) * step * 1.5f)) {
                open = 0.0f;
                travelled = r;
                if (P->shaftMode != SY_SHAFT_WS_SPOT) {
                    sy_f4 e = sy_ld4(i1, q.w, q.h, px, py);
                    c = F3(e.x, e.y, e.z);
                    if (P->shaftProximity < 1.0f && P->shaftMode == SY_SHAFT_WS_POINT)
                        c = c * (1.0f - sy_smooth(P->shaftProximity * 0.8f, P->shaftProximity, dl - r));
                }
                break;
            }
        }
        if (P->shaftMode == SY_SHAFT_WS_SPOT) c = F3(P->shaftR, P->shaftG, P->shaftB) * open;
        if (c.x == 0.0f && c.y == 0.0f && c.z == 0.0f) continue; // no light comes this way
        // direction coordinates of the light path, stable under camera motion
        float gob = 1.0f;
        if (P->breakup > 0.0f) {
            if (P->shaftMode == SY_SHAFT_WS_ANGLE) {
                sy_f3 up = fabs(lw.y) < 0.95f ? F3(0.0f, 1.0f, 0.0f) : F3(1.0f, 0.0f, 0.0f);
                sy_f3 a = sy_norm3(F3(up.y * lw.z - up.z * lw.y, up.z * lw.x - up.x * lw.z, up.x * lw.y - up.y * lw.x));
                sy_f3 b = F3(lw.y * a.z - lw.z * a.y, lw.z * a.x - lw.x * a.z, lw.x * a.y - lw.y * a.x);
                gob = sy_gobo(P, sy_dot3(W, a) * 6.0f + 50.0f, sy_dot3(W, b) * 6.0f + 50.0f);
            } else {
                gob = sy_gobo(P, lw.x * 5.0f + lw.z * 3.1f + 50.0f, lw.y * 5.0f - lw.z * 2.3f + 50.0f);
            }
        }
        w *= gob * exp(-P->shaftDecay * travelled) * sy_phase(P->phase, sy_dot3(dn, ln)) * seg;
        s = s + c * w;
    }
    s = s * (P->shaftGain * (P->shaftMode == SY_SHAFT_WS_SPOT ? 0.4f : 0.45f));
    sy_st4(out, q.w, x, y, F4(s.x, s.y, s.z, 1.0f));
}

// Depth-aware 7-tap filter that removes ray-march jitter. i0 image, i1 depth
SY_FN void sy_b_denoise(SY_ARGS) {
    sy_f4 s = F4(0.0f, 0.0f, 0.0f, 0.0f);
    float ws = 0.0f, z = sy_ldz(i1, q.w, q.h, x, y, 0);
    for (int k = -3; k <= 3; k++) {
        int sx = q.axis == 0 ? x + k * q.radius : x, sy = q.axis == 0 ? y : y + k * q.radius;
        float dz = (sy_ldz(i1, q.w, q.h, sx, sy, 0) - z) / sy_max(z, 1e-4f);
        float w = exp(-(float)(k * k) * 0.14f - dz * dz * 200.0f);
        s = s + sy_ld4(i0, q.w, q.h, sx, sy) * w;
        ws += w;
    }
    sy_st4(out, q.w, x, y, s * (1.0f / ws));
}

// Dust motes: one particle per world-space cell, visited with a grid walk. i0 depth
SY_FN void sy_b_dust(SY_ARGS) {
    float u = ((float)x + 0.5f) / (float)q.w, v = ((float)y + 0.5f) / (float)q.h;
    sy_f3 d = sy_viewdir(P, u, v);
    float len = sy_len3(d);
    d = d * (1.0f / len);
    float tmax = sy_ldz(i0, q.w, q.h, x, y, 0) * len;
    float cs = P->dustCell;
    sy_f3 w = sy_rot(P, d);
    sy_f3 o = F3(P->c2w[3] - P->dustX, P->c2w[7] - P->dustY, P->c2w[11] - P->dustZ) * (1.0f / cs);
    // in cell units
    float tm = tmax / cs, pix = 2.0f * P->tanX / (float)q.w;
    int cx = (int)floor(o.x), cy = (int)floor(o.y), cz = (int)floor(o.z);
    int sx = w.x >= 0.0f ? 1 : -1, sy = w.y >= 0.0f ? 1 : -1, sz = w.z >= 0.0f ? 1 : -1;
    float ix = 1.0f / sy_max(fabs(w.x), 1e-6f), iy = 1.0f / sy_max(fabs(w.y), 1e-6f), iz = 1.0f / sy_max(fabs(w.z), 1e-6f);
    float tx = (sx > 0 ? (float)(cx + 1) - o.x : o.x - (float)cx) * ix;
    float ty = (sy > 0 ? (float)(cy + 1) - o.y : o.y - (float)cy) * iy;
    float tz = (sz > 0 ? (float)(cz + 1) - o.z : o.z - (float)cz) * iz;
    float s = 0.0f;
    int seed = (int)P->dustSeed;
    for (int k = 0; k < 48; k++) {
        float r0 = sy_rnd(cx + seed, cy, cz);
        if (r0 < 0.55f) {
            float r = P->dustSize * (0.35f + r0 * 1.2f);
            float bx = (float)cx + 0.25f + 0.5f * sy_rnd(cx, cy + 101 + seed, cz) - o.x;
            float by = (float)cy + 0.25f + 0.5f * sy_rnd(cx, cy, cz + 211 + seed) - o.y;
            float bz = (float)cz + 0.25f + 0.5f * sy_rnd(cx + 307, cy + seed, cz) - o.z;
            float b = bx * w.x + by * w.y + bz * w.z;
            if (b > 0.15f && b < tm) {
                float h = sqrt(sy_max(bx * bx + by * by + bz * bz - b * b, 0.0f));
                float re = sy_min(sy_max(r, 0.75f * pix * b) + 0.004f / b, 0.25f);
                s += (1.0f - sy_smooth(0.25f * re, re, h)) * (r * r) / (re * re) * (0.4f + 1.8f * r0);
            }
        }
        if (tx < ty && tx < tz) { if (tx > tm) break; tx += ix; cx += sx; }
        else if (ty < tz) { if (ty > tm) break; ty += iy; cy += sy; }
        else { if (tz > tm) break; tz += iz; cz += sz; }
    }
    out[y * q.w + x] = s * P->dustAmount;
}

// Copies a tight float4 image into part of the host image (viewer, inset)
SY_FN void sy_b_blit(SY_ARGS) {
    sy_f4 c = sy_ld4(i0, q.w, q.h, x, y);
    GL float* o = out + (long)(y + q.outY) * q.strideOut + (x + q.outX) * q.compsOut;
    o[0] = sy_encode(P->curve, c.x); o[1] = sy_encode(P->curve, c.y); o[2] = sy_encode(P->curve, c.z);
    if (q.compsOut == 4) o[3] = c.w;
}

// Working resolution -> pixel: weights of the four neighbours by distance and depth agreement
SY_FN sy_f4 sy_jointweights(GL const float* zl, int w, int h, float u, float v, float z) {
    float fx = u * (float)w - 0.5f, fy = v * (float)h - 0.5f;
    float bx = floor(fx), by = floor(fy), tx = fx - bx, ty = fy - by;
    int ix = (int)bx, iy = (int)by;
    float k[4], ws = 0.0f;
    for (int n = 0; n < 4; n++) {
        int i = n & 1, j = n >> 1;
        float dz = (sy_ldz(zl, w, h, ix + i, iy + j, 0) - z) / sy_max(z, 1e-4f);
        k[n] = ((i ? tx : 1.0f - tx) * (j ? ty : 1.0f - ty) + 1e-3f) * (exp(-dz * dz * 400.0f) + 1e-4f);
        ws += k[n];
    }
    return F4(k[0], k[1], k[2], k[3]) * (1.0f / ws);
}
SY_FN sy_f4 sy_jointup(GL const float* p, int w, int h, float u, float v, sy_f4 k) {
    int ix = (int)floor(u * (float)w - 0.5f), iy = (int)floor(v * (float)h - 0.5f);
    return sy_ld4(p, w, h, ix, iy) * k.x + sy_ld4(p, w, h, ix + 1, iy) * k.y
         + sy_ld4(p, w, h, ix, iy + 1) * k.z + sy_ld4(p, w, h, ix + 1, iy + 1) * k.w;
}

// Exposure balance: 0..1 scales the extinction, above 1 the whole picture is stopped down as well.
SY_FN float sy_through(GL const SyParams* P, float tau, float balance) {
    return 1.0f - sy_min(balance, 1.0f) * (1.0f - exp(-tau * P->extinction));
}
SY_FN float sy_stop(float balance) { return balance > 1.0f ? pow(1.6f - 0.6f * balance, 2.4f) : 1.0f; }
SY_FN float sy_veil(GL const SyParams* P, float tau, float texture) { return P->screenAirlight ? 1.0f - exp(-tau) : texture; }
SY_FN float sy_halogain(GL const SyParams* P, float z01) { return P->haloGain * 0.25f * sy_mix(0.15f, 1.0f, z01); }

// Hold Exposure. Haze and halo add light and extinction removes it; the two only cancel by chance.
// The meter compares the brightness of the picture, as seen on the display, before and after for a
// few balances, and hold picks the one where both are equal. Lights the artist adds (virtual light,
// volumetric light, dust) are left out, so they still brighten the picture.
#define SY_BALANCES 7
SY_FN float sy_balance(int i) {
    return i <= 0 ? 0.0f : i == 1 ? 0.35f : i == 2 ? 0.7f : i == 3 ? 1.0f : i == 4 ? 1.2f : i == 5 ? 1.5f : 2.0f;
}
SY_FN float sy_display(float l) { return pow(sy_sat(l), 0.41666667f); }
// i0 linear picture, i1 depth, i2 airlight + texture in w, i3 halo, i4 virtual light in w (if axis is set).
// radius 0: before, after with balance 0..2; radius 1: after with balance 3..6
SY_FN void sy_b_meter(SY_ARGS) {
    sy_f4 c = sy_ld4(i0, q.w, q.h, x, y), a = sy_ld4(i2, q.w, q.h, x, y), g = sy_ld4(i3, q.w, q.h, x, y);
    float z01 = sy_ldz(i1, q.w, q.h, x, y, 1), tau = sy_tau(P, z01) * a.w, l = sy_luma(P, F3(c.x, c.y, c.z));
    float air = sy_luma(P, F3(a.x, a.y, a.z)) - (q.axis ? i4[(y * q.w + x) * 4 + 3] : 0.0f);
    float add = sy_max(air, 0.0f) * sy_veil(P, tau, a.w) + sy_luma(P, F3(g.x, g.y, g.z)) * sy_halogain(P, z01);
    float r[4];
    for (int k = 0; k < 4; k++) {
        int i = q.radius * 4 + k - 1;
        float b = sy_balance(i);
        r[k] = sy_display(i < 0 ? l : (l * sy_through(P, tau, b) + add) * sy_stop(b));
    }
    sy_st4(out, q.w, x, y, F4(r[0], r[1], r[2], r[3]));
}
// i0 halo, i1 and i2 the two meter results averaged to one pixel, f0 amount -> halo with the balance in w
SY_FN void sy_b_hold(SY_ARGS) {
    float b = 1.0f;
    if (q.f0 > 0.0f) {
        float want = i1[0], after = i1[1];
        b = 0.0f;
        for (int k = 1; k < SY_BALANCES && after > want; k++) {
            float next = k < 3 ? i1[k + 1] : i2[k - 3];
            float t = next < want ? (after - want) / sy_max(after - next, 1e-9f) : 1.0f;
            b = sy_mix(sy_balance(k - 1), sy_balance(k), t);
            after = next;
        }
        b = sy_mix(1.0f, b, sy_sat(q.f0));
    }
    sy_f4 h = sy_ld4(i0, q.w, q.h, x, y);
    sy_st4(out, q.w, x, y, F4(h.x, h.y, h.z, b));
}

// Final assembly.
// i0 linear source, i1 depth (full), i2 airlight + texture in w (work), i3 halo
// + exposure balance in w (work), i4 shafts (work), i5 depth (work), i6 dust (full)
SY_FN void sy_b_composite(SY_ARGS) {
    int px = x + q.offX, py = y + q.offY, view = P->view;
    float u = ((float)px + 0.5f) / (float)P->width, v = ((float)py + 0.5f) / (float)P->height;
    if (P->insetView >= 0 && u >= P->insetX0 && u < P->insetX1 && v >= P->insetY0 && v < P->insetY1) {
        view = P->insetView;
        u = (u - P->insetX0) / (P->insetX1 - P->insetX0);
        v = (v - P->insetY0) / (P->insetY1 - P->insetY0);
        px = sy_iclamp((int)(u * (float)P->width), 0, P->width - 1);
        py = sy_iclamp((int)(v * (float)P->height), 0, P->height - 1);
    }
    sy_f4 src = sy_ld4(i0, P->width, P->height, px, py);
    sy_f3 c = F3(src.x, src.y, src.z);
    float z = sy_ldz(i1, P->width, P->height, px, py, 0), z01 = sy_ldz(i1, P->width, P->height, px, py, 1);
    float alpha = src.w;
    sy_f3 res;
    if (view == SY_VIEW_DEPTH) {
        res = F3(1.0f - z01, 1.0f - z01, 1.0f - z01);
        res = res * res; // roughly display linear, the encode below brings it back
    } else if (view == SY_VIEW_NORMALS) {
        float du = 1.0f / (float)P->width, dv = 1.0f / (float)P->height;
        float xa = sy_ldz(i1, P->width, P->height, px - 1, py, 0), xb = sy_ldz(i1, P->width, P->height, px + 1, py, 0);
        float ya = sy_ldz(i1, P->width, P->height, px, py - 1, 0), yb = sy_ldz(i1, P->width, P->height, px, py + 1, 0);
        // one-sided on the smoother side, so silhouettes stay clean
        sy_f3 c0 = sy_viewdir(P, u, v) * z;
        sy_f3 dx = fabs(xb - z) < fabs(xa - z) ? sy_viewdir(P, u + du, v) * xb - c0 : c0 - sy_viewdir(P, u - du, v) * xa;
        sy_f3 dy = fabs(yb - z) < fabs(ya - z) ? sy_viewdir(P, u, v + dv) * yb - c0 : c0 - sy_viewdir(P, u, v - dv) * ya;
        sy_f3 n = sy_norm3(F3(dy.y * dx.z - dy.z * dx.y, dy.z * dx.x - dy.x * dx.z, dy.x * dx.y - dy.y * dx.x));
        res = F3(0.5f - 0.5f * n.x, 0.5f - 0.5f * n.y, 0.5f - 0.5f * n.z);
        res = res * res;
    } else if (view == SY_VIEW_SOURCES) {
        res = c * sy_sourcemask(P, c, z01);
    } else if (view == SY_VIEW_INPUT) {
        res = c;
    } else {
        sy_f4 jw = sy_jointweights(i5, q.aw, q.ah, u, v, z);
        sy_f4 air = sy_jointup(i2, q.aw, q.ah, u, v, jw);
        sy_f4 hal = sy_bilin4(i3, q.aw, q.ah, u, v);
        sy_f4 sh = F4(0.0f, 0.0f, 0.0f, 0.0f);
        if (P->shaftMode != SY_SHAFT_OFF) sh = sy_jointup(i4, q.aw, q.ah, u, v, jw);
        float tau = sy_tau(P, z01) * air.w;
        sy_f3 a = F3(air.x, air.y, air.z);
        a = a * sy_veil(P, tau, air.w);
        float l = sy_luma(P, a);
        if (P->airTint) a = F3(P->airR, P->airG, P->airB) * l;
        a = sy_mix3(F3(l, l, l), a, P->saturation);
        sy_f3 r = F3(sh.x, sh.y, sh.z) * air.w;
        if (P->shaftTint && P->shaftMode != SY_SHAFT_WS_SPOT) r = F3(P->shaftR, P->shaftG, P->shaftB) * sy_luma(P, r);
        // the halo sits in front of surfaces by the amount of haze in front of them
        sy_f3 g = F3(hal.x, hal.y, hal.z) * sy_halogain(P, z01);
        float stop = sy_stop(hal.w);
        sy_f3 scatter = (a + g) * stop + r;
        if (P->dustAmount > 0.0f) {
            float dm = i6[py * P->width + px];
            float amb = 0.04f * P->density;
            scatter = scatter + (scatter + F3(amb, amb, amb)) * dm;
        }
        res = view == SY_VIEW_SCATTER ? scatter : c * (sy_through(P, tau, hal.w) * stop) + scatter;
        if (view == SY_VIEW_FINAL) res = sy_mix3(c, res, P->mixAmount);
    }
    for (int k = 0; k < P->lineCount; k++) {
        GL const SyLine* ln = &P->lines[k];
        float ax = (u - ln->x0) * P->aspect, ay = v - ln->y0;
        float bx = (ln->x1 - ln->x0) * P->aspect, by = ln->y1 - ln->y0;
        float t = sy_sat((ax * bx + ay * by) / sy_max(bx * bx + by * by, 1e-9f));
        float ex = ax - bx * t, ey = ay - by * t;
        float cov = 1.0f - sy_smooth(0.0008f, 0.0022f, sqrt(ex * ex + ey * ey));
        res = sy_mix3(res, F3(ln->r, ln->g, ln->b), cov * ln->on);
    }
    if (P->depthToAlpha) alpha = 1.0f - z01;
    GL float* o = out + (long)(y + q.outY) * q.strideOut + (x + q.outX) * q.compsOut;
    o[0] = sy_encode(P->curve, res.x); o[1] = sy_encode(P->curve, res.y); o[2] = sy_encode(P->curve, res.z);
    if (q.compsOut == 4) o[3] = alpha;
}

// ---------------------------------------------------------------- entry points

#define SY_KERNEL_LIST(X) X(ingest) X(extdepth) X(resample) X(guide) X(refine) X(morph) X(gauss) X(depth) X(depthdown) \
    X(extract) X(down) X(up) X(air) X(pack) X(emitters) X(shafts2d) X(shafts3d) X(denoise) X(dust) X(meter) X(hold) X(blit) X(composite)

#define SY_CALL(N) sy_b_##N(i0, i1, i2, i3, i4, i5, i6, out, P, q, x, y)
#if defined(__OPENCL_VERSION__) || defined(__OPENCL_C_VERSION__)
  #define SY_ENTRY(N) __kernel void k_##N(GL const float* i0, GL const float* i1, GL const float* i2, GL const float* i3, \
      GL const float* i4, GL const float* i5, GL const float* i6, GL float* out, GL const SyParams* P, SyPass q) \
      { int x = (int)get_global_id(0), y = (int)get_global_id(1); SY_CALL(N); }
  SY_KERNEL_LIST(SY_ENTRY)
#elif defined(__METAL_VERSION__)
  #define SY_ENTRY(N) kernel void k_##N(GL const float* i0 [[buffer(0)]], GL const float* i1 [[buffer(1)]], \
      GL const float* i2 [[buffer(2)]], GL const float* i3 [[buffer(3)]], GL const float* i4 [[buffer(4)]], \
      GL const float* i5 [[buffer(5)]], GL const float* i6 [[buffer(6)]], GL float* out [[buffer(7)]], \
      GL const SyParams* P [[buffer(8)]], constant SyPass& qq [[buffer(9)]], uint2 gid [[thread_position_in_grid]]) \
      { SyPass q = qq; int x = (int)gid.x, y = (int)gid.y; SY_CALL(N); }
  SY_KERNEL_LIST(SY_ENTRY)
#elif defined(__CUDACC__)
  #define SY_ENTRY(N) extern "C" __global__ void k_##N(const float* i0, const float* i1, const float* i2, const float* i3, \
      const float* i4, const float* i5, const float* i6, float* out, const SyParams* P, SyPass q) \
      { int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y; \
        if (x < q.w && y < q.h) SY_CALL(N); }
  SY_KERNEL_LIST(SY_ENTRY)
#endif
