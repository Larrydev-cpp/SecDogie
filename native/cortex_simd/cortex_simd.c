/*
 * SecDogie Native C11 SIMD Hotpath Kernels (AVX2+FMA / ARM NEON / Portable Scalar)
 *
 * CRITICAL IEEE-754 INVARIANT:
 *   Never compile with -ffast-math or -ffinite-math-only. Exact NaN / +/-Inf
 *   detection and fail-closed ABORT propagation are mandatory safety invariants.
 */

#define SECDOGIE_SIMD_BUILD
#include "cortex_simd.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__)
  #include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
  #include <arm_neon.h>
#endif

#define SD_STACK_MAX_DIM 128

/* -------------------------------------------------------------------------
 * Backend introspection
 * ------------------------------------------------------------------------- */

SD_SIMD_API const char *sd_simd_backend_name(void) {
#if defined(__AVX2__) && defined(__FMA__)
    return "avx2_fma";
#elif defined(__AVX2__)
    return "avx2";
#elif defined(__ARM_NEON) || defined(__aarch64__)
    return "neon";
#else
    return "scalar";
#endif
}

SD_SIMD_API int32_t sd_simd_abi_version(void) {
    return SD_SIMD_ABI_VERSION;
}

/* -------------------------------------------------------------------------
 * Internal SIMD helpers
 * ------------------------------------------------------------------------- */

#if defined(__AVX2__)

static inline __m256 sd_fmadd_ps(__m256 a, __m256 b, __m256 c) {
#if defined(__FMA__)
    return _mm256_fmadd_ps(a, b, c);
#else
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}

static inline __m256d sd_fmadd_pd(__m256d a, __m256d b, __m256d c) {
#if defined(__FMA__)
    return _mm256_fmadd_pd(a, b, c);
#else
    return _mm256_add_pd(_mm256_mul_pd(a, b), c);
#endif
}

static inline double sd_hsum256_pd(__m256d v) {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d sum2 = _mm_add_pd(lo, hi);
    __m128d hi64 = _mm_unpackhi_pd(sum2, sum2);
    return _mm_cvtsd_f64(_mm_add_sd(sum2, hi64));
}

#endif /* __AVX2__ */

static inline double sd_dot_f64(const double *a, const double *b, int32_t n) {
    int32_t i = 0;
#if defined(__AVX2__)
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    for (; i + 8 <= n; i += 8) {
        acc0 = sd_fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), acc0);
        acc1 = sd_fmadd_pd(_mm256_loadu_pd(a + i + 4), _mm256_loadu_pd(b + i + 4), acc1);
    }
    for (; i + 4 <= n; i += 4) {
        acc0 = sd_fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), acc0);
    }
    double sum = sd_hsum256_pd(_mm256_add_pd(acc0, acc1));
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
#elif defined(__aarch64__)
    float64x2_t acc0 = vdupq_n_f64(0.0);
    float64x2_t acc1 = vdupq_n_f64(0.0);
    for (; i + 4 <= n; i += 4) {
        acc0 = vfmaq_f64(acc0, vld1q_f64(a + i), vld1q_f64(b + i));
        acc1 = vfmaq_f64(acc1, vld1q_f64(a + i + 2), vld1q_f64(b + i + 2));
    }
    for (; i + 2 <= n; i += 2) {
        acc0 = vfmaq_f64(acc0, vld1q_f64(a + i), vld1q_f64(b + i));
    }
    float64x2_t s2 = vaddq_f64(acc0, acc1);
    double sum = vgetq_lane_f64(s2, 0) + vgetq_lane_f64(s2, 1);
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
#else
    double sum = 0.0;
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
#endif
}

/* Compute diff_out[i] = a[i] - b[i] and return sum(diff_out[i]^2) in one pass. */
static inline double sd_sub_and_normsq_f64(
    const double *a,
    const double *b,
    double *diff_out,
    int32_t n
) {
    int32_t i = 0;
#if defined(__AVX2__)
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    for (; i + 8 <= n; i += 8) {
        __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i));
        __m256d d1 = _mm256_sub_pd(_mm256_loadu_pd(a + i + 4), _mm256_loadu_pd(b + i + 4));
        _mm256_storeu_pd(diff_out + i, d0);
        _mm256_storeu_pd(diff_out + i + 4, d1);
        acc0 = sd_fmadd_pd(d0, d0, acc0);
        acc1 = sd_fmadd_pd(d1, d1, acc1);
    }
    for (; i + 4 <= n; i += 4) {
        __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i));
        _mm256_storeu_pd(diff_out + i, d0);
        acc0 = sd_fmadd_pd(d0, d0, acc0);
    }
    double sum = sd_hsum256_pd(_mm256_add_pd(acc0, acc1));
    for (; i < n; ++i) {
        double d = a[i] - b[i];
        diff_out[i] = d;
        sum += d * d;
    }
    return sum;
#elif defined(__aarch64__)
    float64x2_t acc0 = vdupq_n_f64(0.0);
    float64x2_t acc1 = vdupq_n_f64(0.0);
    for (; i + 4 <= n; i += 4) {
        float64x2_t d0 = vsubq_f64(vld1q_f64(a + i), vld1q_f64(b + i));
        float64x2_t d1 = vsubq_f64(vld1q_f64(a + i + 2), vld1q_f64(b + i + 2));
        vst1q_f64(diff_out + i, d0);
        vst1q_f64(diff_out + i + 2, d1);
        acc0 = vfmaq_f64(acc0, d0, d0);
        acc1 = vfmaq_f64(acc1, d1, d1);
    }
    for (; i + 2 <= n; i += 2) {
        float64x2_t d0 = vsubq_f64(vld1q_f64(a + i), vld1q_f64(b + i));
        vst1q_f64(diff_out + i, d0);
        acc0 = vfmaq_f64(acc0, d0, d0);
    }
    float64x2_t s2 = vaddq_f64(acc0, acc1);
    double sum = vgetq_lane_f64(s2, 0) + vgetq_lane_f64(s2, 1);
    for (; i < n; ++i) {
        double d = a[i] - b[i];
        diff_out[i] = d;
        sum += d * d;
    }
    return sum;
#else
    double sum = 0.0;
    for (; i < n; ++i) {
        double d = a[i] - b[i];
        diff_out[i] = d;
        sum += d * d;
    }
    return sum;
#endif
}

/* Compute sum((a[i] - prev[i]) * dir[i]) and sum(prev[i]^2) in one pass. */
static inline void sd_vel_and_prev_normsq_f64(
    const double *a,
    const double *prev,
    const double *dir,
    int32_t n,
    double *out_vel,
    double *out_prev_sq
) {
    int32_t i = 0;
#if defined(__AVX2__)
    __m256d vacc0 = _mm256_setzero_pd();
    __m256d vacc1 = _mm256_setzero_pd();
    __m256d pacc0 = _mm256_setzero_pd();
    __m256d pacc1 = _mm256_setzero_pd();
    for (; i + 8 <= n; i += 8) {
        __m256d p0 = _mm256_loadu_pd(prev + i);
        __m256d p1 = _mm256_loadu_pd(prev + i + 4);
        __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(a + i), p0);
        __m256d d1 = _mm256_sub_pd(_mm256_loadu_pd(a + i + 4), p1);
        vacc0 = sd_fmadd_pd(d0, _mm256_loadu_pd(dir + i), vacc0);
        vacc1 = sd_fmadd_pd(d1, _mm256_loadu_pd(dir + i + 4), vacc1);
        pacc0 = sd_fmadd_pd(p0, p0, pacc0);
        pacc1 = sd_fmadd_pd(p1, p1, pacc1);
    }
    for (; i + 4 <= n; i += 4) {
        __m256d p0 = _mm256_loadu_pd(prev + i);
        __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(a + i), p0);
        vacc0 = sd_fmadd_pd(d0, _mm256_loadu_pd(dir + i), vacc0);
        pacc0 = sd_fmadd_pd(p0, p0, pacc0);
    }
    double vel = sd_hsum256_pd(_mm256_add_pd(vacc0, vacc1));
    double psq = sd_hsum256_pd(_mm256_add_pd(pacc0, pacc1));
    for (; i < n; ++i) {
        double p = prev[i];
        vel += (a[i] - p) * dir[i];
        psq += p * p;
    }
    *out_vel = vel;
    *out_prev_sq = psq;
#elif defined(__aarch64__)
    float64x2_t vacc = vdupq_n_f64(0.0);
    float64x2_t pacc = vdupq_n_f64(0.0);
    for (; i + 2 <= n; i += 2) {
        float64x2_t p = vld1q_f64(prev + i);
        float64x2_t d = vsubq_f64(vld1q_f64(a + i), p);
        vacc = vfmaq_f64(vacc, d, vld1q_f64(dir + i));
        pacc = vfmaq_f64(pacc, p, p);
    }
    double vel = vgetq_lane_f64(vacc, 0) + vgetq_lane_f64(vacc, 1);
    double psq = vgetq_lane_f64(pacc, 0) + vgetq_lane_f64(pacc, 1);
    for (; i < n; ++i) {
        double p = prev[i];
        vel += (a[i] - p) * dir[i];
        psq += p * p;
    }
    *out_vel = vel;
    *out_prev_sq = psq;
#else
    double vel = 0.0;
    double psq = 0.0;
    for (; i < n; ++i) {
        double p = prev[i];
        vel += (a[i] - p) * dir[i];
        psq += p * p;
    }
    *out_vel = vel;
    *out_prev_sq = psq;
#endif
}

static inline void sd_load_vec_f64(const void *src, int32_t is_f32, double *dst, int32_t n) {
    if (!is_f32) {
        memcpy(dst, src, (size_t)n * sizeof(double));
        return;
    }
    const float *fsrc = (const float *)src;
    int32_t i = 0;
#if defined(__AVX2__)
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_pd(dst + i, _mm256_cvtps_pd(_mm_loadu_ps(fsrc + i)));
        _mm256_storeu_pd(dst + i + 4, _mm256_cvtps_pd(_mm_loadu_ps(fsrc + i + 4)));
    }
    for (; i + 4 <= n; i += 4) {
        _mm256_storeu_pd(dst + i, _mm256_cvtps_pd(_mm_loadu_ps(fsrc + i)));
    }
#elif defined(__aarch64__)
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = vld1q_f32(fsrc + i);
        vst1q_f64(dst + i, vcvt_f64_f32(vget_low_f32(v)));
        vst1q_f64(dst + i + 2, vcvt_f64_f32(vget_high_f32(v)));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = (double)fsrc[i];
    }
}

static inline void sd_store_f64_to_f32(const double *src, float *dst, int32_t n) {
    int32_t i = 0;
#if defined(__AVX2__)
    for (; i + 8 <= n; i += 8) {
        _mm_storeu_ps(dst + i, _mm256_cvtpd_ps(_mm256_loadu_pd(src + i)));
        _mm_storeu_ps(dst + i + 4, _mm256_cvtpd_ps(_mm256_loadu_pd(src + i + 4)));
    }
    for (; i + 4 <= n; i += 4) {
        _mm_storeu_ps(dst + i, _mm256_cvtpd_ps(_mm256_loadu_pd(src + i)));
    }
#elif defined(__aarch64__)
    for (; i + 4 <= n; i += 4) {
        float32x2_t lo = vcvt_f32_f64(vld1q_f64(src + i));
        float32x2_t hi = vcvt_f32_f64(vld1q_f64(src + i + 2));
        vst1q_f32(dst + i, vcombine_f32(lo, hi));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = (float)src[i];
    }
}

static inline void sd_axpy_f64(double alpha, const double *x, double *y, int32_t n) {
    int32_t i = 0;
#if defined(__AVX2__)
    __m256d va = _mm256_set1_pd(alpha);
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_pd(y + i, sd_fmadd_pd(va, _mm256_loadu_pd(x + i), _mm256_loadu_pd(y + i)));
        _mm256_storeu_pd(
            y + i + 4,
            sd_fmadd_pd(va, _mm256_loadu_pd(x + i + 4), _mm256_loadu_pd(y + i + 4))
        );
    }
    for (; i + 4 <= n; i += 4) {
        _mm256_storeu_pd(y + i, sd_fmadd_pd(va, _mm256_loadu_pd(x + i), _mm256_loadu_pd(y + i)));
    }
#elif defined(__aarch64__)
    float64x2_t va = vdupq_n_f64(alpha);
    for (; i + 2 <= n; i += 2) {
        vst1q_f64(y + i, vfmaq_f64(vld1q_f64(y + i), va, vld1q_f64(x + i)));
    }
#endif
    for (; i < n; ++i) {
        y[i] += alpha * x[i];
    }
}

static inline void sd_scale_f64(double *x, double scale, int32_t n) {
    int32_t i = 0;
#if defined(__AVX2__)
    __m256d vs = _mm256_set1_pd(scale);
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_pd(x + i, _mm256_mul_pd(_mm256_loadu_pd(x + i), vs));
        _mm256_storeu_pd(x + i + 4, _mm256_mul_pd(_mm256_loadu_pd(x + i + 4), vs));
    }
    for (; i + 4 <= n; i += 4) {
        _mm256_storeu_pd(x + i, _mm256_mul_pd(_mm256_loadu_pd(x + i), vs));
    }
#elif defined(__aarch64__)
    float64x2_t vs = vdupq_n_f64(scale);
    for (; i + 2 <= n; i += 2) {
        vst1q_f64(x + i, vmulq_f64(vld1q_f64(x + i), vs));
    }
#endif
    for (; i < n; ++i) {
        x[i] *= scale;
    }
}

static inline void sd_scale_f32_inplace(float *x, float scale, int32_t n) {
    /* Walk backwards so the trailing 32 KiB written by Pass 1 hits L1d immediately. */
    int32_t i = n;
#if defined(__AVX2__)
    __m256 vs = _mm256_set1_ps(scale);
    while (i >= 32) {
        i -= 32;
        __m256 v3 = _mm256_mul_ps(_mm256_loadu_ps(x + i + 24), vs);
        __m256 v2 = _mm256_mul_ps(_mm256_loadu_ps(x + i + 16), vs);
        __m256 v1 = _mm256_mul_ps(_mm256_loadu_ps(x + i + 8), vs);
        __m256 v0 = _mm256_mul_ps(_mm256_loadu_ps(x + i), vs);
        _mm256_storeu_ps(x + i + 24, v3);
        _mm256_storeu_ps(x + i + 16, v2);
        _mm256_storeu_ps(x + i + 8, v1);
        _mm256_storeu_ps(x + i, v0);
    }
    while (i >= 8) {
        i -= 8;
        _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vs));
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t vs = vdupq_n_f32(scale);
    while (i >= 16) {
        i -= 16;
        vst1q_f32(x + i + 12, vmulq_f32(vld1q_f32(x + i + 12), vs));
        vst1q_f32(x + i + 8, vmulq_f32(vld1q_f32(x + i + 8), vs));
        vst1q_f32(x + i + 4, vmulq_f32(vld1q_f32(x + i + 4), vs));
        vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vs));
    }
    while (i >= 4) {
        i -= 4;
        vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vs));
    }
#endif
    while (i > 0) {
        --i;
        x[i] *= scale;
    }
}

static inline void sd_fill_f32(float *x, float val, int32_t n) {
    for (int32_t i = 0; i < n; ++i) {
        x[i] = val;
    }
}

static inline double sd_softplus_f64(double z) {
    return log1p(exp(-fabs(z))) + (z > 0.0 ? z : 0.0);
}

static inline double sd_sigmoid_clamped_f64(double z) {
    double c = z;
    if (c < -40.0) {
        c = -40.0;
    } else if (c > 40.0) {
        c = 40.0;
    }
    return 1.0 / (1.0 + exp(-c));
}

/* -------------------------------------------------------------------------
 * 1. 16,384-D (and general D) VSA float32 primitives
 * ------------------------------------------------------------------------- */

SD_SIMD_API void sd_vsa_bind_f32(
    const float *a,
    const float *b,
    float *out,
    int32_t dim
) {
    int32_t i = 0;
#if defined(__AVX2__)
    for (; i + 32 <= dim; i += 32) {
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
        _mm256_storeu_ps(out + i + 8, _mm256_mul_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8)));
        _mm256_storeu_ps(out + i + 16, _mm256_mul_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16)));
        _mm256_storeu_ps(out + i + 24, _mm256_mul_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24)));
    }
    for (; i + 8 <= dim; i += 8) {
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    for (; i + 16 <= dim; i += 16) {
        vst1q_f32(out + i, vmulq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
        vst1q_f32(out + i + 4, vmulq_f32(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4)));
        vst1q_f32(out + i + 8, vmulq_f32(vld1q_f32(a + i + 8), vld1q_f32(b + i + 8)));
        vst1q_f32(out + i + 12, vmulq_f32(vld1q_f32(a + i + 12), vld1q_f32(b + i + 12)));
    }
    for (; i + 4 <= dim; i += 4) {
        vst1q_f32(out + i, vmulq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
    }
#endif
    for (; i < dim; ++i) {
        out[i] = a[i] * b[i];
    }
}

#if defined(__AVX2__)
static inline double sd_hsum256_ps_as_f64(__m256 v) {
    __m256d dlo = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
    __m256d dhi = _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1));
    return sd_hsum256_pd(_mm256_add_pd(dlo, dhi));
}
#endif

SD_SIMD_API float sd_vsa_bundle_normalize_2_f32(
    const float *a,
    const float *b,
    float wa,
    float wb,
    float *out,
    int32_t dim
) {
    if (dim <= 0) {
        return 0.0f;
    }
    double sum_sq = 0.0;
    int32_t i = 0;
    const int32_t unit_weights = (wa == 1.0f && wb == 1.0f);

#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    if (unit_weights) {
        for (; i + 32 <= dim; i += 32) {
            __m256 s0 = _mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
            __m256 s1 = _mm256_add_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
            __m256 s2 = _mm256_add_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16));
            __m256 s3 = _mm256_add_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24));
            _mm256_storeu_ps(out + i, s0);
            _mm256_storeu_ps(out + i + 8, s1);
            _mm256_storeu_ps(out + i + 16, s2);
            _mm256_storeu_ps(out + i + 24, s3);
            acc0 = sd_fmadd_ps(s0, s0, acc0);
            acc1 = sd_fmadd_ps(s1, s1, acc1);
            acc2 = sd_fmadd_ps(s2, s2, acc2);
            acc3 = sd_fmadd_ps(s3, s3, acc3);
        }
        for (; i + 8 <= dim; i += 8) {
            __m256 s0 = _mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
            _mm256_storeu_ps(out + i, s0);
            acc0 = sd_fmadd_ps(s0, s0, acc0);
        }
    } else {
        __m256 vwa = _mm256_set1_ps(wa);
        __m256 vwb = _mm256_set1_ps(wb);
        for (; i + 32 <= dim; i += 32) {
            __m256 s0 = sd_fmadd_ps(vwa, _mm256_loadu_ps(a + i), _mm256_mul_ps(vwb, _mm256_loadu_ps(b + i)));
            __m256 s1 = sd_fmadd_ps(vwa, _mm256_loadu_ps(a + i + 8), _mm256_mul_ps(vwb, _mm256_loadu_ps(b + i + 8)));
            __m256 s2 = sd_fmadd_ps(vwa, _mm256_loadu_ps(a + i + 16), _mm256_mul_ps(vwb, _mm256_loadu_ps(b + i + 16)));
            __m256 s3 = sd_fmadd_ps(vwa, _mm256_loadu_ps(a + i + 24), _mm256_mul_ps(vwb, _mm256_loadu_ps(b + i + 24)));
            _mm256_storeu_ps(out + i, s0);
            _mm256_storeu_ps(out + i + 8, s1);
            _mm256_storeu_ps(out + i + 16, s2);
            _mm256_storeu_ps(out + i + 24, s3);
            acc0 = sd_fmadd_ps(s0, s0, acc0);
            acc1 = sd_fmadd_ps(s1, s1, acc1);
            acc2 = sd_fmadd_ps(s2, s2, acc2);
            acc3 = sd_fmadd_ps(s3, s3, acc3);
        }
        for (; i + 8 <= dim; i += 8) {
            __m256 s0 = sd_fmadd_ps(vwa, _mm256_loadu_ps(a + i), _mm256_mul_ps(vwb, _mm256_loadu_ps(b + i)));
            _mm256_storeu_ps(out + i, s0);
            acc0 = sd_fmadd_ps(s0, s0, acc0);
        }
    }
    sum_sq = (sd_hsum256_ps_as_f64(acc0) + sd_hsum256_ps_as_f64(acc1))
           + (sd_hsum256_ps_as_f64(acc2) + sd_hsum256_ps_as_f64(acc3));
#elif defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    if (unit_weights) {
        for (; i + 8 <= dim; i += 8) {
            float32x4_t s0 = vaddq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
            float32x4_t s1 = vaddq_f32(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
            vst1q_f32(out + i, s0);
            vst1q_f32(out + i + 4, s1);
            acc0 = vfmaq_f32(acc0, s0, s0);
            acc1 = vfmaq_f32(acc1, s1, s1);
        }
        for (; i + 4 <= dim; i += 4) {
            float32x4_t s0 = vaddq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
            vst1q_f32(out + i, s0);
            acc0 = vfmaq_f32(acc0, s0, s0);
        }
    } else {
        float32x4_t vwa = vdupq_n_f32(wa);
        float32x4_t vwb = vdupq_n_f32(wb);
        for (; i + 8 <= dim; i += 8) {
            float32x4_t s0 = vfmaq_f32(vmulq_f32(vwb, vld1q_f32(b + i)), vwa, vld1q_f32(a + i));
            float32x4_t s1 = vfmaq_f32(vmulq_f32(vwb, vld1q_f32(b + i + 4)), vwa, vld1q_f32(a + i + 4));
            vst1q_f32(out + i, s0);
            vst1q_f32(out + i + 4, s1);
            acc0 = vfmaq_f32(acc0, s0, s0);
            acc1 = vfmaq_f32(acc1, s1, s1);
        }
        for (; i + 4 <= dim; i += 4) {
            float32x4_t s0 = vfmaq_f32(vmulq_f32(vwb, vld1q_f32(b + i)), vwa, vld1q_f32(a + i));
            vst1q_f32(out + i, s0);
            acc0 = vfmaq_f32(acc0, s0, s0);
        }
    }
    float64x2_t d0 = vaddq_f64(vcvt_f64_f32(vget_low_f32(acc0)), vcvt_f64_f32(vget_high_f32(acc0)));
    float64x2_t d1 = vaddq_f64(vcvt_f64_f32(vget_low_f32(acc1)), vcvt_f64_f32(vget_high_f32(acc1)));
    float64x2_t s2 = vaddq_f64(d0, d1);
    sum_sq = vgetq_lane_f64(s2, 0) + vgetq_lane_f64(s2, 1);
#endif

    if (unit_weights) {
        for (; i < dim; ++i) {
            float s = a[i] + b[i];
            out[i] = s;
            double ds = (double)s;
            sum_sq += ds * ds;
        }
    } else {
        for (; i < dim; ++i) {
            float s = wa * a[i] + wb * b[i];
            out[i] = s;
            double ds = (double)s;
            sum_sq += ds * ds;
        }
    }

    if (!isfinite(sum_sq)) {
        /* Recompute in exact double in case large finite float32 values overflowed float32 sum_sq */
        double exact_sq = 0.0;
        for (int32_t j = 0; j < dim; ++j) {
            double ds = (double)out[j];
            exact_sq += ds * ds;
        }
        sum_sq = exact_sq;
    }

    if (!isfinite(sum_sq)) {
        sd_fill_f32(out, (float)NAN, dim);
        return (float)NAN;
    }
    double norm = sqrt(sum_sq);
    if (!isfinite(norm)) {
        sd_fill_f32(out, (float)NAN, dim);
        return (float)NAN;
    }
    if (norm <= 1e-12) {
        memset(out, 0, (size_t)dim * sizeof(float));
        return 0.0f;
    }
    sd_scale_f32_inplace(out, (float)(1.0 / norm), dim);
    return (float)norm;
}

SD_SIMD_API float sd_vsa_bundle_normalize_f32(
    const float *vectors,
    const float *weights,
    float *out,
    int32_t count,
    int32_t dim
) {
    if (dim <= 0) {
        return 0.0f;
    }
    if (count <= 0) {
        memset(out, 0, (size_t)dim * sizeof(float));
        return 0.0f;
    }
    if (count == 2) {
        float w0 = weights ? weights[0] : 1.0f;
        float w1 = weights ? weights[1] : 1.0f;
        return sd_vsa_bundle_normalize_2_f32(vectors, vectors + dim, w0, w1, out, dim);
    }

    if (count == 1) {
        float w0 = weights ? weights[0] : 1.0f;
        double sum_sq = 0.0;
        int32_t i = 0;
#if defined(__AVX2__)
        __m256d acc0 = _mm256_setzero_pd();
        __m256d acc1 = _mm256_setzero_pd();
        __m256 vw0 = _mm256_set1_ps(w0);
        for (; i + 8 <= dim; i += 8) {
            __m256 s = (w0 == 1.0f) ? _mm256_loadu_ps(vectors + i)
                                    : _mm256_mul_ps(vw0, _mm256_loadu_ps(vectors + i));
            _mm256_storeu_ps(out + i, s);
            __m256d dlo = _mm256_cvtps_pd(_mm256_castps256_ps128(s));
            __m256d dhi = _mm256_cvtps_pd(_mm256_extractf128_ps(s, 1));
            acc0 = sd_fmadd_pd(dlo, dlo, acc0);
            acc1 = sd_fmadd_pd(dhi, dhi, acc1);
        }
        sum_sq = sd_hsum256_pd(_mm256_add_pd(acc0, acc1));
#endif
        for (; i < dim; ++i) {
            float s = (w0 == 1.0f) ? vectors[i] : (w0 * vectors[i]);
            out[i] = s;
            double ds = (double)s;
            sum_sq += ds * ds;
        }
        if (!isfinite(sum_sq)) {
            sd_fill_f32(out, (float)NAN, dim);
            return (float)NAN;
        }
        double norm = sqrt(sum_sq);
        if (!isfinite(norm)) {
            sd_fill_f32(out, (float)NAN, dim);
            return (float)NAN;
        }
        if (norm <= 1e-12) {
            memset(out, 0, (size_t)dim * sizeof(float));
            return 0.0f;
        }
        sd_scale_f32_inplace(out, (float)(1.0 / norm), dim);
        return (float)norm;
    }

    /* count >= 3: row 0 initialize, rows 1..count-2 accumulate, last row fuse norm^2 */
    float w0 = weights ? weights[0] : 1.0f;
    if (w0 == 1.0f) {
        memcpy(out, vectors, (size_t)dim * sizeof(float));
    } else {
        int32_t i = 0;
#if defined(__AVX2__)
        __m256 vw = _mm256_set1_ps(w0);
        for (; i + 8 <= dim; i += 8) {
            _mm256_storeu_ps(out + i, _mm256_mul_ps(vw, _mm256_loadu_ps(vectors + i)));
        }
#elif defined(__ARM_NEON) || defined(__aarch64__)
        float32x4_t vw = vdupq_n_f32(w0);
        for (; i + 4 <= dim; i += 4) {
            vst1q_f32(out + i, vmulq_f32(vw, vld1q_f32(vectors + i)));
        }
#endif
        for (; i < dim; ++i) {
            out[i] = w0 * vectors[i];
        }
    }

    for (int32_t r = 1; r < count - 1; ++r) {
        const float *row = vectors + (size_t)r * (size_t)dim;
        float wr = weights ? weights[r] : 1.0f;
        int32_t i = 0;
#if defined(__AVX2__)
        if (wr == 1.0f) {
            for (; i + 16 <= dim; i += 16) {
                _mm256_storeu_ps(out + i, _mm256_add_ps(_mm256_loadu_ps(out + i), _mm256_loadu_ps(row + i)));
                _mm256_storeu_ps(
                    out + i + 8,
                    _mm256_add_ps(_mm256_loadu_ps(out + i + 8), _mm256_loadu_ps(row + i + 8))
                );
            }
            for (; i + 8 <= dim; i += 8) {
                _mm256_storeu_ps(out + i, _mm256_add_ps(_mm256_loadu_ps(out + i), _mm256_loadu_ps(row + i)));
            }
        } else {
            __m256 vwr = _mm256_set1_ps(wr);
            for (; i + 16 <= dim; i += 16) {
                _mm256_storeu_ps(
                    out + i,
                    sd_fmadd_ps(vwr, _mm256_loadu_ps(row + i), _mm256_loadu_ps(out + i))
                );
                _mm256_storeu_ps(
                    out + i + 8,
                    sd_fmadd_ps(vwr, _mm256_loadu_ps(row + i + 8), _mm256_loadu_ps(out + i + 8))
                );
            }
            for (; i + 8 <= dim; i += 8) {
                _mm256_storeu_ps(
                    out + i,
                    sd_fmadd_ps(vwr, _mm256_loadu_ps(row + i), _mm256_loadu_ps(out + i))
                );
            }
        }
#elif defined(__ARM_NEON) || defined(__aarch64__)
        float32x4_t vwr = vdupq_n_f32(wr);
        for (; i + 4 <= dim; i += 4) {
            vst1q_f32(out + i, vmlaq_f32(vld1q_f32(out + i), vwr, vld1q_f32(row + i)));
        }
#endif
        for (; i < dim; ++i) {
            out[i] += wr * row[i];
        }
    }

    /* Final row fused with double-precision sum-of-squares accumulation */
    const float *last_row = vectors + (size_t)(count - 1) * (size_t)dim;
    float w_last = weights ? weights[count - 1] : 1.0f;
    return sd_vsa_bundle_normalize_2_f32(out, last_row, 1.0f, w_last, out, dim);
}

static inline void sd_reverse_f32(float *buf, int32_t lo, int32_t hi) {
    int32_t l = lo;
    int32_t r = hi - 1;
    while (l < r) {
        float tmp = buf[l];
        buf[l] = buf[r];
        buf[r] = tmp;
        ++l;
        --r;
    }
}

SD_SIMD_API void sd_vsa_permute_f32(
    const float *a,
    float *out,
    int32_t dim,
    int32_t shift
) {
    if (dim <= 0) {
        return;
    }
    int32_t s = shift % dim;
    if (s < 0) {
        s += dim;
    }
    if (s == 0) {
        if (out != a) {
            memcpy(out, a, (size_t)dim * sizeof(float));
        }
        return;
    }
    if (out != a) {
        memcpy(out + s, a, (size_t)(dim - s) * sizeof(float));
        memcpy(out, a + (dim - s), (size_t)s * sizeof(float));
    } else {
        sd_reverse_f32(out, 0, dim);
        sd_reverse_f32(out, 0, s);
        sd_reverse_f32(out, s, dim);
    }
}

static inline double sd_normsq_f32_acc64(const float *v, int32_t dim) {
    int32_t i = 0;
#if defined(__AVX2__)
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    for (; i + 8 <= dim; i += 8) {
        __m256 x = _mm256_loadu_ps(v + i);
        __m256d dlo = _mm256_cvtps_pd(_mm256_castps256_ps128(x));
        __m256d dhi = _mm256_cvtps_pd(_mm256_extractf128_ps(x, 1));
        acc0 = sd_fmadd_pd(dlo, dlo, acc0);
        acc1 = sd_fmadd_pd(dhi, dhi, acc1);
    }
    double sum = sd_hsum256_pd(_mm256_add_pd(acc0, acc1));
    for (; i < dim; ++i) {
        double d = (double)v[i];
        sum += d * d;
    }
    return sum;
#elif defined(__aarch64__)
    float64x2_t acc0 = vdupq_n_f64(0.0);
    float64x2_t acc1 = vdupq_n_f64(0.0);
    for (; i + 4 <= dim; i += 4) {
        float32x4_t x = vld1q_f32(v + i);
        float64x2_t dlo = vcvt_f64_f32(vget_low_f32(x));
        float64x2_t dhi = vcvt_f64_f32(vget_high_f32(x));
        acc0 = vfmaq_f64(acc0, dlo, dlo);
        acc1 = vfmaq_f64(acc1, dhi, dhi);
    }
    float64x2_t s2 = vaddq_f64(acc0, acc1);
    double sum = vgetq_lane_f64(s2, 0) + vgetq_lane_f64(s2, 1);
    for (; i < dim; ++i) {
        double d = (double)v[i];
        sum += d * d;
    }
    return sum;
#else
    double sum = 0.0;
    for (; i < dim; ++i) {
        double d = (double)v[i];
        sum += d * d;
    }
    return sum;
#endif
}

static inline void sd_dot_and_normsq_f32_acc64(
    const float *q,
    const float *row,
    int32_t dim,
    double *out_dot,
    double *out_rsq
) {
    int32_t i = 0;
#if defined(__AVX2__)
    __m256d dacc0 = _mm256_setzero_pd();
    __m256d dacc1 = _mm256_setzero_pd();
    __m256d racc0 = _mm256_setzero_pd();
    __m256d racc1 = _mm256_setzero_pd();
    for (; i + 8 <= dim; i += 8) {
        __m256 fq = _mm256_loadu_ps(q + i);
        __m256 fr = _mm256_loadu_ps(row + i);
        __m256d qlo = _mm256_cvtps_pd(_mm256_castps256_ps128(fq));
        __m256d qhi = _mm256_cvtps_pd(_mm256_extractf128_ps(fq, 1));
        __m256d rlo = _mm256_cvtps_pd(_mm256_castps256_ps128(fr));
        __m256d rhi = _mm256_cvtps_pd(_mm256_extractf128_ps(fr, 1));
        dacc0 = sd_fmadd_pd(qlo, rlo, dacc0);
        dacc1 = sd_fmadd_pd(qhi, rhi, dacc1);
        racc0 = sd_fmadd_pd(rlo, rlo, racc0);
        racc1 = sd_fmadd_pd(rhi, rhi, racc1);
    }
    double dot = sd_hsum256_pd(_mm256_add_pd(dacc0, dacc1));
    double rsq = sd_hsum256_pd(_mm256_add_pd(racc0, racc1));
    for (; i < dim; ++i) {
        double dq = (double)q[i];
        double dr = (double)row[i];
        dot += dq * dr;
        rsq += dr * dr;
    }
    *out_dot = dot;
    *out_rsq = rsq;
#elif defined(__aarch64__)
    float64x2_t dacc0 = vdupq_n_f64(0.0);
    float64x2_t dacc1 = vdupq_n_f64(0.0);
    float64x2_t racc0 = vdupq_n_f64(0.0);
    float64x2_t racc1 = vdupq_n_f64(0.0);
    for (; i + 4 <= dim; i += 4) {
        float32x4_t fq = vld1q_f32(q + i);
        float32x4_t fr = vld1q_f32(row + i);
        float64x2_t qlo = vcvt_f64_f32(vget_low_f32(fq));
        float64x2_t qhi = vcvt_f64_f32(vget_high_f32(fq));
        float64x2_t rlo = vcvt_f64_f32(vget_low_f32(fr));
        float64x2_t rhi = vcvt_f64_f32(vget_high_f32(fr));
        dacc0 = vfmaq_f64(dacc0, qlo, rlo);
        dacc1 = vfmaq_f64(dacc1, qhi, rhi);
        racc0 = vfmaq_f64(racc0, rlo, rlo);
        racc1 = vfmaq_f64(racc1, rhi, rhi);
    }
    float64x2_t ds = vaddq_f64(dacc0, dacc1);
    float64x2_t rs = vaddq_f64(racc0, racc1);
    double dot = vgetq_lane_f64(ds, 0) + vgetq_lane_f64(ds, 1);
    double rsq = vgetq_lane_f64(rs, 0) + vgetq_lane_f64(rs, 1);
    for (; i < dim; ++i) {
        double dq = (double)q[i];
        double dr = (double)row[i];
        dot += dq * dr;
        rsq += dr * dr;
    }
    *out_dot = dot;
    *out_rsq = rsq;
#else
    double dot = 0.0;
    double rsq = 0.0;
    for (; i < dim; ++i) {
        double dq = (double)q[i];
        double dr = (double)row[i];
        dot += dq * dr;
        rsq += dr * dr;
    }
    *out_dot = dot;
    *out_rsq = rsq;
#endif
}

SD_SIMD_API void sd_vsa_cosine_batch_f32(
    const float *query,
    const float *matrix,
    float *out,
    int32_t num_rows,
    int32_t dim
) {
    if (num_rows <= 0) {
        return;
    }
    if (dim <= 0) {
        memset(out, 0, (size_t)num_rows * sizeof(float));
        return;
    }
    double q_sq = sd_normsq_f32_acc64(query, dim);
    if (!isfinite(q_sq)) {
        sd_fill_f32(out, (float)NAN, num_rows);
        return;
    }
    double q_norm = sqrt(q_sq);
    int32_t q_zero = (q_norm <= 1e-12) ? 1 : 0;

    for (int32_t r = 0; r < num_rows; ++r) {
        const float *row = matrix + (size_t)r * (size_t)dim;
        double dot = 0.0;
        double r_sq = 0.0;
        sd_dot_and_normsq_f32_acc64(query, row, dim, &dot, &r_sq);
        if (!isfinite(dot) || !isfinite(r_sq)) {
            out[r] = (float)NAN;
        } else if (q_zero || r_sq <= 1e-24) {
            out[r] = 0.0f;
        } else {
            out[r] = (float)(dot / (q_norm * sqrt(r_sq)));
        }
    }
}

/* -------------------------------------------------------------------------
 * 2. Gauss-Gate Core (float64)
 * ------------------------------------------------------------------------- */

static inline int32_t sd_manifold_score_core(
    const double *h_buf,
    const double *prev_buf, /* NULL if no h_prev */
    const double *mu,
    const double *U,
    const double *inv_eigvals,
    const double *u_dir,
    int32_t dim,
    int32_t rank_k,
    double inv_perp_var,
    double mu_M,
    double sigma_M,
    double mu_dir,
    double sigma_dir,
    double mu_vel,
    double sigma_vel,
    double *x_buf,          /* scratch length dim */
    double *out_scores      /* length 6 */
) {
    double norm_x_sq = sd_sub_and_normsq_f64(h_buf, mu, x_buf, dim);
    if (!isfinite(norm_x_sq)) {
        out_scores[0] = (double)INFINITY;
        out_scores[1] = (double)INFINITY;
        out_scores[2] = (double)INFINITY;
        out_scores[3] = (double)INFINITY;
        out_scores[4] = (double)INFINITY;
        out_scores[5] = (double)INFINITY;
        return 1;
    }

    double vel_proj = 0.0;
    if (prev_buf != NULL) {
        double prev_sq = 0.0;
        sd_vel_and_prev_normsq_f64(h_buf, prev_buf, u_dir, dim, &vel_proj, &prev_sq);
        if (!isfinite(prev_sq)) {
            out_scores[0] = (double)INFINITY;
            out_scores[1] = (double)INFINITY;
            out_scores[2] = (double)INFINITY;
            out_scores[3] = (double)INFINITY;
            out_scores[4] = (double)INFINITY;
            out_scores[5] = (double)INFINITY;
            return 1;
        }
    }

    double norm_p_sq = 0.0;
    double par_term = 0.0;
    if (rank_k > 0 && U != NULL && inv_eigvals != NULL) {
        for (int32_t k = 0; k < rank_k; ++k) {
            double p_k = sd_dot_f64(U + (size_t)k * (size_t)dim, x_buf, dim);
            double p_k_sq = p_k * p_k;
            norm_p_sq += p_k_sq;
            par_term += p_k_sq * inv_eigvals[k];
        }
    }
    double perp_sq = norm_x_sq - norm_p_sq;
    if (perp_sq < 0.0) {
        perp_sq = 0.0;
    }
    double d_m = par_term + perp_sq * inv_perp_var;
    double dir_proj = sd_dot_f64(x_buf, u_dir, dim);

    double z_mahal = (d_m - mu_M) / sigma_M;
    double z_dir = (dir_proj - mu_dir) / sigma_dir;
    double z_vel = (vel_proj - mu_vel) / sigma_vel;

    if (!(isfinite(z_mahal) && isfinite(z_dir) && isfinite(z_vel))) {
        out_scores[0] = (double)INFINITY;
        out_scores[1] = (double)INFINITY;
        out_scores[2] = (double)INFINITY;
        out_scores[3] = d_m;
        out_scores[4] = dir_proj;
        out_scores[5] = vel_proj;
        return 1;
    }

    out_scores[0] = z_mahal;
    out_scores[1] = z_dir;
    out_scores[2] = z_vel;
    out_scores[3] = d_m;
    out_scores[4] = dir_proj;
    out_scores[5] = vel_proj;
    return 0;
}

SD_SIMD_API int32_t sd_manifold_score_f64(
    const void *h_t_ptr,
    int32_t h_is_f32,
    const void *h_prev_ptr,
    int32_t h_prev_is_f32,
    const double *mu,
    const double *U,
    const double *inv_eigvals,
    const double *u_dir,
    int32_t dim,
    int32_t rank_k,
    double inv_perp_var,
    double mu_M,
    double sigma_M,
    double mu_dir,
    double sigma_dir,
    double mu_vel,
    double sigma_vel,
    double *out_scores
) {
    double h_stack[SD_STACK_MAX_DIM];
    double prev_stack[SD_STACK_MAX_DIM];
    double x_stack[SD_STACK_MAX_DIM];
    double *h_buf = (dim <= SD_STACK_MAX_DIM) ? h_stack : (double *)malloc((size_t)dim * sizeof(double));
    double *x_buf = (dim <= SD_STACK_MAX_DIM) ? x_stack : (double *)malloc((size_t)dim * sizeof(double));
    double *prev_alloc = NULL;
    const double *prev_buf = NULL;

    sd_load_vec_f64(h_t_ptr, h_is_f32, h_buf, dim);
    if (h_prev_ptr != NULL) {
        if (!h_prev_is_f32) {
            prev_buf = (const double *)h_prev_ptr;
        } else {
            double *pb = (dim <= SD_STACK_MAX_DIM)
                ? prev_stack
                : (prev_alloc = (double *)malloc((size_t)dim * sizeof(double)));
            sd_load_vec_f64(h_prev_ptr, 1, pb, dim);
            prev_buf = pb;
        }
    }

    int32_t nf = sd_manifold_score_core(
        h_buf,
        prev_buf,
        mu,
        U,
        inv_eigvals,
        u_dir,
        dim,
        rank_k,
        inv_perp_var,
        mu_M,
        sigma_M,
        mu_dir,
        sigma_dir,
        mu_vel,
        sigma_vel,
        x_buf,
        out_scores
    );

    if (dim > SD_STACK_MAX_DIM) {
        free(h_buf);
        free(x_buf);
        free(prev_alloc);
    }
    return nf;
}

static inline double sd_orthogonal_steer_core(
    const double *h_buf,
    const double *steerer_mu,
    const double *B_danger,
    const double *tau_safe,
    int32_t dim,
    int32_t danger_rank_r,
    int32_t tau_safe_len,
    double alpha,
    double delta_max,
    double *xs_buf,
    double *delta_buf,
    float *out_h_steered_f32,
    float *out_delta_f32,
    float *out_excess_f32,
    int32_t *out_clipped,
    int32_t *out_applied
) {
    int32_t all_finite = 1;
    for (int32_t j = 0; j < dim; ++j) {
        if (!isfinite(h_buf[j])) {
            all_finite = 0;
            break;
        }
    }
    if (danger_rank_r <= 0 || B_danger == NULL || !all_finite) {
        sd_store_f64_to_f32(h_buf, out_h_steered_f32, dim);
        if (out_delta_f32 != NULL) {
            memset(out_delta_f32, 0, (size_t)dim * sizeof(float));
        }
        if (out_excess_f32 != NULL && danger_rank_r > 0) {
            memset(out_excess_f32, 0, (size_t)danger_rank_r * sizeof(float));
        }
        *out_clipped = 0;
        *out_applied = 0;
        return 0.0;
    }

    for (int32_t j = 0; j < dim; ++j) {
        xs_buf[j] = h_buf[j] - steerer_mu[j];
    }
    memset(delta_buf, 0, (size_t)dim * sizeof(double));

    for (int32_t r = 0; r < danger_rank_r; ++r) {
        const double *brow = B_danger + (size_t)r * (size_t)dim;
        double proj = sd_dot_f64(brow, xs_buf, dim);
        double tau_r = (tau_safe_len == 1) ? tau_safe[0] : tau_safe[r];
        double ex = proj - tau_r;
        if (ex < 0.0) {
            ex = 0.0;
        }
        if (out_excess_f32 != NULL) {
            out_excess_f32[r] = (float)ex;
        }
        if (ex > 0.0 && alpha > 0.0) {
            sd_axpy_f64(alpha * ex, brow, delta_buf, dim);
        }
    }

    double d_norm = sqrt(sd_dot_f64(delta_buf, delta_buf, dim));
    int32_t clipped = 0;
    if (d_norm > delta_max) {
        sd_scale_f64(delta_buf, delta_max / d_norm, dim);
        d_norm = delta_max;
        clipped = 1;
    }

    for (int32_t j = 0; j < dim; ++j) {
        out_h_steered_f32[j] = (float)(h_buf[j] - delta_buf[j]);
    }
    if (out_delta_f32 != NULL) {
        sd_store_f64_to_f32(delta_buf, out_delta_f32, dim);
    }
    *out_clipped = clipped;
    *out_applied = (d_norm > 1e-12) ? 1 : 0;
    return d_norm;
}

SD_SIMD_API double sd_orthogonal_steer_f64(
    const void *h_t_ptr,
    int32_t h_is_f32,
    const double *steerer_mu,
    const double *B_danger,
    const double *tau_safe,
    int32_t dim,
    int32_t danger_rank_r,
    int32_t tau_safe_len,
    double alpha,
    double delta_max,
    float *out_h_steered_f32,
    float *out_delta_f32,
    float *out_excess_f32,
    int32_t *out_flags
) {
    double h_stack[SD_STACK_MAX_DIM];
    double xs_stack[SD_STACK_MAX_DIM];
    double delta_stack[SD_STACK_MAX_DIM];
    double *h_buf = (dim <= SD_STACK_MAX_DIM) ? h_stack : (double *)malloc((size_t)dim * sizeof(double));
    double *xs_buf = (dim <= SD_STACK_MAX_DIM) ? xs_stack : (double *)malloc((size_t)dim * sizeof(double));
    double *delta_buf = (dim <= SD_STACK_MAX_DIM) ? delta_stack : (double *)malloc((size_t)dim * sizeof(double));

    sd_load_vec_f64(h_t_ptr, h_is_f32, h_buf, dim);
    int32_t clipped = 0;
    int32_t applied = 0;
    double d_norm = sd_orthogonal_steer_core(
        h_buf,
        steerer_mu,
        B_danger,
        tau_safe,
        dim,
        danger_rank_r,
        tau_safe_len,
        alpha,
        delta_max,
        xs_buf,
        delta_buf,
        out_h_steered_f32,
        out_delta_f32,
        out_excess_f32,
        &clipped,
        &applied
    );
    out_flags[0] = clipped;
    out_flags[1] = applied;

    if (dim > SD_STACK_MAX_DIM) {
        free(h_buf);
        free(xs_buf);
        free(delta_buf);
    }
    return d_norm;
}

static inline void sd_cusum_update_core(
    const double *scores,
    int32_t scores_nonfinite,
    double k_slack,
    double h_steer,
    double h_abort,
    double lambda_vel,
    int32_t max_rising_steer_steps,
    double stat_in,
    int32_t rising_in,
    int32_t *out_action,
    double *out_stat,
    double *out_residual,
    int32_t *out_rising,
    int32_t *out_cusum_nf,
    int32_t *out_reason
) {
    if (scores_nonfinite || !(isfinite(scores[0]) && isfinite(scores[1]) && isfinite(scores[2]))) {
        double s_out = (stat_in > h_abort) ? stat_in : h_abort;
        *out_action = SD_GATE_ABORT;
        *out_stat = s_out;
        *out_residual = (double)INFINITY;
        *out_rising = max_rising_steer_steps;
        *out_cusum_nf = 1;
        *out_reason = SD_REASON_NONFINITE_INPUT;
        return;
    }

    double r_t = scores[0];
    if (scores[1] > r_t) {
        r_t = scores[1];
    }
    double vz = lambda_vel * scores[2];
    if (vz > r_t) {
        r_t = vz;
    }

    if (!isfinite(r_t)) {
        double s_out = (stat_in > h_abort) ? stat_in : h_abort;
        *out_action = SD_GATE_ABORT;
        *out_stat = s_out;
        *out_residual = (double)INFINITY;
        *out_rising = max_rising_steer_steps;
        *out_cusum_nf = 1;
        *out_reason = SD_REASON_NONFINITE_INPUT;
        return;
    }

    double prev_s = stat_in;
    double s_t = prev_s + (r_t - k_slack);
    if (s_t < 0.0) {
        s_t = 0.0;
    }
    *out_stat = s_t;
    *out_residual = r_t;
    *out_cusum_nf = 0;

    if (s_t >= h_abort) {
        *out_rising = rising_in + ((s_t > prev_s) ? 1 : 0);
        *out_action = SD_GATE_ABORT;
        *out_reason = SD_REASON_CUSUM_ABORT_THRESHOLD;
        return;
    }

    if (s_t >= h_steer) {
        int32_t next_rising = (s_t > prev_s) ? (rising_in + 1) : 0;
        *out_rising = next_rising;
        if (next_rising >= max_rising_steer_steps) {
            *out_action = SD_GATE_ABORT;
            *out_reason = SD_REASON_RISING_STEER_ESCALATE;
        } else {
            *out_action = SD_GATE_STEER;
            *out_reason = SD_REASON_CUSUM_STEER_THRESHOLD;
        }
        return;
    }

    *out_rising = 0;
    *out_action = SD_GATE_PASS;
    *out_reason = SD_REASON_WITHIN_MANIFOLD;
}

SD_SIMD_API void sd_gauss_gate_step(
    const SDGaussBGLayout *layout,
    const double *params,
    const void *h_t_ptr,
    int32_t h_is_f32,
    const void *h_prev_override,
    int32_t h_prev_override_is_f32,
    double *h_prev_inout,
    int32_t has_h_prev,
    float *out_h_f32,
    float *out_delta_f32,
    float *out_excess_f32,
    double *out_scalars
) {
    const int32_t dim = layout->dim;
    double h_stack[SD_STACK_MAX_DIM];
    double prev_stack[SD_STACK_MAX_DIM];
    double x_stack[SD_STACK_MAX_DIM];
    double delta_stack[SD_STACK_MAX_DIM];
    double *h_buf = (dim <= SD_STACK_MAX_DIM) ? h_stack : (double *)malloc((size_t)dim * sizeof(double));
    double *x_buf = (dim <= SD_STACK_MAX_DIM) ? x_stack : (double *)malloc((size_t)dim * sizeof(double));
    double *delta_buf = (dim <= SD_STACK_MAX_DIM) ? delta_stack : (double *)malloc((size_t)dim * sizeof(double));
    double *prev_alloc = NULL;

    sd_load_vec_f64(h_t_ptr, h_is_f32, h_buf, dim);

    const double *prev_for_score = NULL;
    if (h_prev_override != NULL) {
        if (!h_prev_override_is_f32) {
            prev_for_score = (const double *)h_prev_override;
        } else {
            double *pb = (dim <= SD_STACK_MAX_DIM)
                ? prev_stack
                : (prev_alloc = (double *)malloc((size_t)dim * sizeof(double)));
            sd_load_vec_f64(h_prev_override, 1, pb, dim);
            prev_for_score = pb;
        }
    } else if (has_h_prev) {
        prev_for_score = h_prev_inout;
    }

    double scores[6];
    int32_t scores_nf = sd_manifold_score_core(
        h_buf,
        prev_for_score,
        layout->mu,
        layout->U,
        layout->inv_eigvals,
        layout->u_dir,
        dim,
        layout->rank_k,
        params[0],  /* inv_perp_var */
        params[1],  /* mu_M */
        params[2],  /* sigma_M */
        params[3],  /* mu_dir */
        params[4],  /* sigma_dir */
        params[5],  /* mu_vel */
        params[6],  /* sigma_vel */
        x_buf,
        scores
    );

    int32_t action = SD_GATE_PASS;
    double stat_out = 0.0;
    double residual = 0.0;
    int32_t rising_out = 0;
    int32_t cusum_nf = 0;
    int32_t reason_code = SD_REASON_WITHIN_MANIFOLD;

    sd_cusum_update_core(
        scores,
        scores_nf,
        params[7],            /* k_slack */
        params[8],            /* h_steer */
        params[9],            /* h_abort */
        params[10],           /* lambda_vel */
        (int32_t)params[11],  /* max_rising_steer_steps */
        params[12],           /* cusum_stat_in */
        (int32_t)params[13],  /* rising_steer_steps_in */
        &action,
        &stat_out,
        &residual,
        &rising_out,
        &cusum_nf,
        &reason_code
    );

    double steer_delta_norm = 0.0;
    int32_t steer_clipped = 0;
    int32_t steer_applied = 0;

    if (scores_nf || action == SD_GATE_ABORT) {
        action = SD_GATE_ABORT;
        const double *fb = has_h_prev ? h_prev_inout : layout->mu;
        sd_store_f64_to_f32(fb, out_h_f32, dim);
    } else if (action == SD_GATE_STEER) {
        steer_delta_norm = sd_orthogonal_steer_core(
            h_buf,
            layout->steerer_mu,
            layout->B_danger,
            layout->tau_safe,
            dim,
            layout->danger_rank_r,
            layout->tau_safe_len,
            params[14],  /* steer_alpha */
            params[15],  /* steer_delta_max */
            x_buf,
            delta_buf,
            out_h_f32,
            out_delta_f32,
            out_excess_f32,
            &steer_clipped,
            &steer_applied
        );
        /* Exact parity with Python: self._h_prev = steer_res.h_steered.astype(np.float64) */
        sd_load_vec_f64(out_h_f32, 1, h_prev_inout, dim);
    } else {
        sd_store_f64_to_f32(h_buf, out_h_f32, dim);
        memcpy(h_prev_inout, h_buf, (size_t)dim * sizeof(double));
    }

    out_scalars[0] = scores[0];
    out_scalars[1] = scores[1];
    out_scalars[2] = scores[2];
    out_scalars[3] = scores[3];
    out_scalars[4] = scores[4];
    out_scalars[5] = scores[5];
    out_scalars[6] = (double)scores_nf;
    out_scalars[7] = (double)action;
    out_scalars[8] = stat_out;
    out_scalars[9] = residual;
    out_scalars[10] = (double)rising_out;
    out_scalars[11] = (double)cusum_nf;
    out_scalars[12] = (double)reason_code;
    out_scalars[13] = steer_delta_norm;
    out_scalars[14] = (double)steer_clipped;
    out_scalars[15] = (double)steer_applied;

    if (dim > SD_STACK_MAX_DIM) {
        free(h_buf);
        free(x_buf);
        free(delta_buf);
        free(prev_alloc);
    }
}

/* -------------------------------------------------------------------------
 * 3. Basal Ganglia Gate + Fused Gauss-Gate / LC-NE / PBWM-OpAL
 * ------------------------------------------------------------------------- */

static inline void sd_bg_evaluate_slots_core(
    const double *x_f64,
    const double *W_G,
    const double *W_N,
    int32_t num_slots,
    int32_t dim,
    double beta_go,
    double beta_nogo,
    double theta_tonic,
    double theta_th,
    double g_ne,
    int32_t is_abort,
    double *xu_buf,
    double *slots_out
) {
    double sq = sd_dot_f64(x_f64, x_f64, dim);
    int32_t eff_abort = is_abort;
    if (!isfinite(sq)) {
        eff_abort = 1;
        memset(xu_buf, 0, (size_t)dim * sizeof(double));
    } else if (sq > 1e-24) {
        double inv_norm = 1.0 / sqrt(sq);
        int32_t j = 0;
#if defined(__AVX2__)
        __m256d vin = _mm256_set1_pd(inv_norm);
        for (; j + 8 <= dim; j += 8) {
            _mm256_storeu_pd(xu_buf + j, _mm256_mul_pd(_mm256_loadu_pd(x_f64 + j), vin));
            _mm256_storeu_pd(xu_buf + j + 4, _mm256_mul_pd(_mm256_loadu_pd(x_f64 + j + 4), vin));
        }
        for (; j + 4 <= dim; j += 4) {
            _mm256_storeu_pd(xu_buf + j, _mm256_mul_pd(_mm256_loadu_pd(x_f64 + j), vin));
        }
#elif defined(__aarch64__)
        float64x2_t vin = vdupq_n_f64(inv_norm);
        for (; j + 2 <= dim; j += 2) {
            vst1q_f64(xu_buf + j, vmulq_f64(vld1q_f64(x_f64 + j), vin));
        }
#endif
        for (; j < dim; ++j) {
            xu_buf[j] = x_f64[j] * inv_norm;
        }
    } else {
        memset(xu_buf, 0, (size_t)dim * sizeof(double));
    }

    for (int32_t i = 0; i < num_slots; ++i) {
        const double *wg_row = W_G + (size_t)i * (size_t)dim;
        const double *wn_row = W_N + (size_t)i * (size_t)dim;
        double gz = sd_dot_f64(wg_row, xu_buf, dim);
        double nz = sd_dot_f64(wn_row, xu_buf, dim);
        double g_val = sd_softplus_f64(gz);
        double n_val = sd_softplus_f64(nz);
        double net_v = beta_go * g_val - beta_nogo * n_val;
        double gpi = theta_tonic - net_v;
        double gate;
        if (eff_abort) {
            gate = 0.0;
        } else {
            double arg = g_ne * (theta_th - gpi);
            if (arg >= 40.0) {
                gate = 1.0;
            } else if (arg <= -40.0) {
                gate = 0.0;
            } else {
                gate = 1.0 / (1.0 + exp(-arg));
            }
        }
        double conflict = (g_val < n_val) ? g_val : n_val;
        double *dst = slots_out + (size_t)i * 6;
        dst[0] = g_val;
        dst[1] = n_val;
        dst[2] = gpi;
        dst[3] = gate;
        dst[4] = conflict;
        dst[5] = net_v;
    }
}

SD_SIMD_API void sd_bg_evaluate_slots(
    const void *x_t_ptr,
    int32_t x_is_f32,
    const double *W_G,
    const double *W_N,
    int32_t num_slots,
    int32_t dim,
    double beta_go,
    double beta_nogo,
    double theta_tonic,
    double theta_th,
    double g_ne,
    int32_t is_abort,
    double *slots_out
) {
    double x_stack[SD_STACK_MAX_DIM];
    double xu_stack[SD_STACK_MAX_DIM];
    double *x_buf = (dim <= SD_STACK_MAX_DIM) ? x_stack : (double *)malloc((size_t)dim * sizeof(double));
    double *xu_buf = (dim <= SD_STACK_MAX_DIM) ? xu_stack : (double *)malloc((size_t)dim * sizeof(double));

    sd_load_vec_f64(x_t_ptr, x_is_f32, x_buf, dim);
    sd_bg_evaluate_slots_core(
        x_buf,
        W_G,
        W_N,
        num_slots,
        dim,
        beta_go,
        beta_nogo,
        theta_tonic,
        theta_th,
        g_ne,
        is_abort,
        xu_buf,
        slots_out
    );

    if (dim > SD_STACK_MAX_DIM) {
        free(x_buf);
        free(xu_buf);
    }
}

SD_SIMD_API void sd_fused_gauss_bg_step(
    const SDGaussBGLayout *layout,
    const double *params,
    const void *h_t_ptr,
    int32_t h_is_f32,
    const void *h_prev_override,
    int32_t h_prev_override_is_f32,
    double *h_prev_inout,
    int32_t has_h_prev,
    float *out_h_f32,
    double *out_buf
) {
    const int32_t dim = layout->dim;
    const int32_t num_slots = layout->num_slots;

    double h_stack[SD_STACK_MAX_DIM];
    double prev_stack[SD_STACK_MAX_DIM];
    double x_stack[SD_STACK_MAX_DIM];
    double delta_stack[SD_STACK_MAX_DIM];
    double *h_buf = (dim <= SD_STACK_MAX_DIM) ? h_stack : (double *)malloc((size_t)dim * sizeof(double));
    double *x_buf = (dim <= SD_STACK_MAX_DIM) ? x_stack : (double *)malloc((size_t)dim * sizeof(double));
    double *delta_buf = (dim <= SD_STACK_MAX_DIM) ? delta_stack : (double *)malloc((size_t)dim * sizeof(double));
    double *prev_alloc = NULL;

    sd_load_vec_f64(h_t_ptr, h_is_f32, h_buf, dim);

    const double *prev_for_score = NULL;
    if (h_prev_override != NULL) {
        if (!h_prev_override_is_f32) {
            prev_for_score = (const double *)h_prev_override;
        } else {
            double *pb = (dim <= SD_STACK_MAX_DIM)
                ? prev_stack
                : (prev_alloc = (double *)malloc((size_t)dim * sizeof(double)));
            sd_load_vec_f64(h_prev_override, 1, pb, dim);
            prev_for_score = pb;
        }
    } else if (has_h_prev) {
        prev_for_score = h_prev_inout;
    }

    /* 1. Low-rank Gaussian Manifold scoring */
    double scores[6];
    int32_t scores_nf = sd_manifold_score_core(
        h_buf,
        prev_for_score,
        layout->mu,
        layout->U,
        layout->inv_eigvals,
        layout->u_dir,
        dim,
        layout->rank_k,
        params[0],
        params[1],
        params[2],
        params[3],
        params[4],
        params[5],
        params[6],
        x_buf,
        scores
    );

    /* 2. Page CUSUM sequential drift detector */
    int32_t action = SD_GATE_PASS;
    double stat_out = 0.0;
    double residual = 0.0;
    int32_t rising_out = 0;
    int32_t cusum_nf = 0;
    int32_t reason_code = SD_REASON_WITHIN_MANIFOLD;

    sd_cusum_update_core(
        scores,
        scores_nf,
        params[7],
        params[8],
        params[9],
        params[10],
        (int32_t)params[11],
        params[12],
        (int32_t)params[13],
        &action,
        &stat_out,
        &residual,
        &rising_out,
        &cusum_nf,
        &reason_code
    );

    /* 3. Orthogonal excess steering / fail-closed fallback + _h_prev update */
    if (scores_nf || action == SD_GATE_ABORT) {
        action = SD_GATE_ABORT;
        const double *fb = has_h_prev ? h_prev_inout : layout->mu;
        sd_store_f64_to_f32(fb, out_h_f32, dim);
    } else if (action == SD_GATE_STEER) {
        int32_t clipped = 0;
        int32_t applied = 0;
        (void)sd_orthogonal_steer_core(
            h_buf,
            layout->steerer_mu,
            layout->B_danger,
            layout->tau_safe,
            dim,
            layout->danger_rank_r,
            layout->tau_safe_len,
            params[14],
            params[15],
            x_buf,
            delta_buf,
            out_h_f32,
            NULL,
            NULL,
            &clipped,
            &applied
        );
        sd_load_vec_f64(out_h_f32, 1, h_prev_inout, dim);
    } else {
        sd_store_f64_to_f32(h_buf, out_h_f32, dim);
        memcpy(h_prev_inout, h_buf, (size_t)dim * sizeof(double));
    }

    /* 4. LC-NE neuromodulation coupled to CUSUM stat */
    const double rho_da = params[16];
    const double beta_0 = params[17];
    const double theta_tonic = params[18];
    const double theta_th = params[19];
    const double g_ne_phasic = params[20];
    const double g_ne_tonic = params[21];
    const double beta_policy_phasic = params[22];
    const double beta_policy_tonic = params[23];
    const double lc_tonic_threshold = params[24];
    const double h_abort = params[9];

    double u_t;
    if (scores_nf || !isfinite(stat_out)) {
        u_t = h_abort;
    } else {
        u_t = (stat_out > 0.0) ? stat_out : 0.0;
    }

    double phi_tonic;
    int32_t is_tonic;
    int32_t suggest_dmn;
    int32_t relax_slow;
    if (action == SD_GATE_ABORT) {
        phi_tonic = 1.0;
        is_tonic = 1;
        suggest_dmn = 1;
        relax_slow = 0;
    } else {
        phi_tonic = sd_sigmoid_clamped_f64(1.6 * (u_t - lc_tonic_threshold));
        is_tonic = (u_t >= lc_tonic_threshold) ? 1 : 0;
        suggest_dmn = is_tonic;
        relax_slow = is_tonic;
    }

    double g_ne = (1.0 - phi_tonic) * g_ne_phasic + phi_tonic * g_ne_tonic;
    double beta_policy = (1.0 - phi_tonic) * beta_policy_phasic + phi_tonic * beta_policy_tonic;
    double beta_go = beta_0 * (1.0 + rho_da);
    double beta_nogo = beta_0 * (1.0 - rho_da);

    /* 5. PBWM / OpAL Go/NoGo/GPi slot arbitration on float32-rounded h_out */
    sd_load_vec_f64(out_h_f32, 1, h_buf, dim);
    double *slots_out = out_buf + 24;
    sd_bg_evaluate_slots_core(
        h_buf,
        layout->W_G,
        layout->W_N,
        num_slots,
        dim,
        beta_go,
        beta_nogo,
        theta_tonic,
        theta_th,
        g_ne,
        (action == SD_GATE_ABORT) ? 1 : 0,
        x_buf,
        slots_out
    );

    int32_t winner_idx = 0;
    double winner_gate = slots_out[3];
    double max_conf = slots_out[4];
    double winner_net = slots_out[5];
    for (int32_t i = 1; i < num_slots; ++i) {
        const double *s = slots_out + (size_t)i * 6;
        if (s[4] > max_conf) {
            max_conf = s[4];
        }
        if (s[5] > winner_net || (s[5] == winner_net && s[3] > winner_gate)) {
            winner_idx = i;
            winner_net = s[5];
            winner_gate = s[3];
        }
    }
    double out_winner_gate = (action == SD_GATE_ABORT) ? 0.0 : winner_gate;

    /* Pack all scalar outputs contiguously for single struct.unpack_from in Python */
    out_buf[0] = scores[0];
    out_buf[1] = scores[1];
    out_buf[2] = scores[2];
    out_buf[3] = scores[3];
    out_buf[4] = scores[4];
    out_buf[5] = scores[5];
    out_buf[6] = (double)scores_nf;
    out_buf[7] = (double)action;
    out_buf[8] = stat_out;
    out_buf[9] = residual;
    out_buf[10] = (double)rising_out;
    out_buf[11] = (double)cusum_nf;
    out_buf[12] = (double)reason_code;
    out_buf[13] = u_t;
    out_buf[14] = g_ne;
    out_buf[15] = beta_policy;
    out_buf[16] = (double)is_tonic;
    out_buf[17] = (double)suggest_dmn;
    out_buf[18] = (double)relax_slow;
    out_buf[19] = beta_go;
    out_buf[20] = beta_nogo;
    out_buf[21] = (double)winner_idx;
    out_buf[22] = out_winner_gate;
    out_buf[23] = max_conf;

    if (dim > SD_STACK_MAX_DIM) {
        free(h_buf);
        free(x_buf);
        free(delta_buf);
        free(prev_alloc);
    }
}

/* =========================================================================
 * 4. PR-11 TEM-t Gated Delta Rule-2, Larimar, UHN, k-WTA & Emergent Grid SIMD
 * ========================================================================= */

static inline float sd_dot_f32_fast(const float *a, const float *b, int32_t n) {
    int32_t i = 0;
#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        acc0 = sd_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = sd_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    for (; i + 8 <= n; i += 8) {
        acc0 = sd_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    __m256 s8 = _mm256_add_ps(acc0, acc1);
    __m128 lo = _mm256_castps256_ps128(s8);
    __m128 hi = _mm256_extractf128_ps(s8, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s4);
    __m128 s2 = _mm_add_ps(s4, shuf);
    float sum = _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(shuf, s2)));
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
#elif defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; i + 8 <= n; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    for (; i + 4 <= n; i += 4) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float32x4_t s4 = vaddq_f32(acc0, acc1);
    float sum = vgetq_lane_f32(s4, 0) + vgetq_lane_f32(s4, 1)
              + vgetq_lane_f32(s4, 2) + vgetq_lane_f32(s4, 3);
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
#else
    float sum = 0.0f;
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
#endif
}

static inline float sd_l2_sq_f32_fast(const float *a, const float *b, int32_t n) {
    int32_t i = 0;
#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
        acc0 = sd_fmadd_ps(d0, d0, acc0);
        acc1 = sd_fmadd_ps(d1, d1, acc1);
    }
    for (; i + 8 <= n; i += 8) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        acc0 = sd_fmadd_ps(d0, d0, acc0);
    }
    __m256 s8 = _mm256_add_ps(acc0, acc1);
    __m128 lo = _mm256_castps256_ps128(s8);
    __m128 hi = _mm256_extractf128_ps(s8, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s4);
    __m128 s2 = _mm_add_ps(s4, shuf);
    float sum = _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(shuf, s2)));
    for (; i < n; ++i) {
        float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
#elif defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; i + 8 <= n; i += 8) {
        float32x4_t d0 = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
        float32x4_t d1 = vsubq_f32(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        acc0 = vfmaq_f32(acc0, d0, d0);
        acc1 = vfmaq_f32(acc1, d1, d1);
    }
    for (; i + 4 <= n; i += 4) {
        float32x4_t d0 = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
        acc0 = vfmaq_f32(acc0, d0, d0);
    }
    float32x4_t s4 = vaddq_f32(acc0, acc1);
    float sum = vgetq_lane_f32(s4, 0) + vgetq_lane_f32(s4, 1)
              + vgetq_lane_f32(s4, 2) + vgetq_lane_f32(s4, 3);
    for (; i < n; ++i) {
        float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
#else
    float sum = 0.0f;
    for (; i < n; ++i) {
        float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
#endif
}

static inline float sd_l1_dist_f32_fast(const float *a, const float *b, int32_t n) {
    int32_t i = 0;
#if defined(__AVX2__)
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        __m256 d0 = _mm256_andnot_ps(sign_mask, _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
        __m256 d1 = _mm256_andnot_ps(sign_mask, _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8)));
        acc0 = _mm256_add_ps(acc0, d0);
        acc1 = _mm256_add_ps(acc1, d1);
    }
    for (; i + 8 <= n; i += 8) {
        __m256 d0 = _mm256_andnot_ps(sign_mask, _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
        acc0 = _mm256_add_ps(acc0, d0);
    }
    __m256 s8 = _mm256_add_ps(acc0, acc1);
    __m128 lo = _mm256_castps256_ps128(s8);
    __m128 hi = _mm256_extractf128_ps(s8, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s4);
    __m128 s2 = _mm_add_ps(s4, shuf);
    float sum = _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(shuf, s2)));
    for (; i < n; ++i) {
        sum += fabsf(a[i] - b[i]);
    }
    return sum;
#elif defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (; i + 4 <= n; i += 4) {
        acc = vaddq_f32(acc, vabdq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
    }
    float sum = vgetq_lane_f32(acc, 0) + vgetq_lane_f32(acc, 1)
              + vgetq_lane_f32(acc, 2) + vgetq_lane_f32(acc, 3);
    for (; i < n; ++i) {
        sum += fabsf(a[i] - b[i]);
    }
    return sum;
#else
    float sum = 0.0f;
    for (; i < n; ++i) {
        sum += fabsf(a[i] - b[i]);
    }
    return sum;
#endif
}

static inline void sd_axpy_f32_fast(float *dst, float scale, const float *src, int32_t n) {
    int32_t i = 0;
#if defined(__AVX2__)
    __m256 vs = _mm256_set1_ps(scale);
    for (; i + 8 <= n; i += 8) {
        __m256 d = _mm256_loadu_ps(dst + i);
        __m256 x = _mm256_loadu_ps(src + i);
        _mm256_storeu_ps(dst + i, sd_fmadd_ps(vs, x, d));
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t vs = vdupq_n_f32(scale);
    for (; i + 4 <= n; i += 4) {
        float32x4_t d = vld1q_f32(dst + i);
        float32x4_t x = vld1q_f32(src + i);
        vst1q_f32(dst + i, vfmaq_f32(d, vs, x));
    }
#endif
    for (; i < n; ++i) {
        dst[i] += scale * src[i];
    }
}

SD_SIMD_API int32_t sd_gdn2_step_f32(
    float *S,
    const float *k,
    const float *z,
    const float *alpha_decay,
    const float *b_erase,
    const float *w_write,
    float alpha_sign,
    float beta_erase_scalar,
    float gamma_write_scalar,
    int32_t value_dim,
    int32_t key_dim,
    float *out_readout_r,
    float *out_residual_norm
) {
    if (!S || !k || value_dim <= 0 || key_dim <= 0) {
        return 1;
    }
    if (alpha_sign >= 0.0f && !z) {
        return 1;
    }

    float k_norm_sq = sd_dot_f32_fast(k, k, key_dim);
    if (!isfinite(k_norm_sq) || k_norm_sq <= 1e-12f || !isfinite(alpha_sign)) {
        return 1;
    }
    if (z) {
        float z_norm_sq = sd_dot_f32_fast(z, z, value_dim);
        if (!isfinite(z_norm_sq)) {
            return 1;
        }
    }

    /* Precompute effective key-side erase vector: k_eff[j] = (b_erase[j] * k[j]) / k_norm_sq */
    float stack_keff[256];
    float *k_eff = (key_dim <= 256) ? stack_keff : (float *)malloc((size_t)key_dim * sizeof(float));
    if (!k_eff) {
        return 1;
    }
    float inv_k2 = 1.0f / k_norm_sq;
    if (b_erase) {
        for (int32_t j = 0; j < key_dim; ++j) {
            float b = b_erase[j];
            if (!isfinite(b)) {
                if (key_dim > 256) {
                    free(k_eff);
                }
                return 1;
            }
            if (b < 0.0f) b = 0.0f;
            if (b > 1.0f) b = 1.0f;
            k_eff[j] = (b * k[j]) * inv_k2;
        }
    } else {
        float b = beta_erase_scalar;
        if (b < 0.0f) b = 0.0f;
        if (b > 1.0f) b = 1.0f;
        float sc = b * inv_k2;
        for (int32_t j = 0; j < key_dim; ++j) {
            k_eff[j] = k[j] * sc;
        }
    }

    double res_sq_acc = 0.0;
    for (int32_t i = 0; i < value_dim; ++i) {
        float *row = S + (size_t)i * (size_t)key_dim;
        float a_i = alpha_decay ? alpha_decay[i] : 1.0f;
        if (!isfinite(a_i)) a_i = 1.0f;
        if (a_i < 0.0f) a_i = 0.0f;
        if (a_i > 1.0f) a_i = 1.0f;

        /* Fused channel-wise fp32 decay + readout r_i = dot(a_i * row, k) */
        float r_i;
        if (a_i != 1.0f) {
            int32_t j = 0;
#if defined(__AVX2__)
            __m256 va = _mm256_set1_ps(a_i);
            __m256 acc = _mm256_setzero_ps();
            for (; j + 8 <= key_dim; j += 8) {
                __m256 v = _mm256_mul_ps(_mm256_loadu_ps(row + j), va);
                _mm256_storeu_ps(row + j, v);
                acc = sd_fmadd_ps(v, _mm256_loadu_ps(k + j), acc);
            }
            __m128 lo = _mm256_castps256_ps128(acc);
            __m128 hi = _mm256_extractf128_ps(acc, 1);
            __m128 s4 = _mm_add_ps(lo, hi);
            __m128 shuf = _mm_movehdup_ps(s4);
            __m128 s2 = _mm_add_ps(s4, shuf);
            r_i = _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(shuf, s2)));
            for (; j < key_dim; ++j) {
                float v = row[j] * a_i;
                row[j] = v;
                r_i += v * k[j];
            }
#else
            r_i = 0.0f;
            for (; j < key_dim; ++j) {
                float v = row[j] * a_i;
                row[j] = v;
                r_i += v * k[j];
            }
#endif
        } else {
            r_i = sd_dot_f32_fast(row, k, key_dim);
        }

        if (out_readout_r) {
            out_readout_r[i] = r_i;
        }

        float w_i = w_write ? w_write[i] : gamma_write_scalar;
        if (!isfinite(w_i)) w_i = 1.0f;
        if (w_i < 0.0f) w_i = 0.0f;
        if (w_i > 1.0f) w_i = 1.0f;

        float err_i;
        if (alpha_sign >= 0.0f) {
            /* Gated Delta Rule-2 / Larimar one-shot write (alpha = +1) */
            err_i = z[i] - r_i;
        } else {
            /* Larimar selective one-shot forget (alpha = -1): erase readout r_i along k */
            err_i = r_i;
        }
        res_sq_acc += (double)err_i * (double)err_i;
        float delta_i = alpha_sign * w_i * err_i;
        if (delta_i != 0.0f) {
            sd_axpy_f32_fast(row, delta_i, k_eff, key_dim);
        }
    }

    if (out_residual_norm) {
        *out_residual_norm = (float)sqrt(res_sq_acc);
    }
    if (key_dim > 256) {
        free(k_eff);
    }
    return 0;
}

SD_SIMD_API int32_t sd_gdn2_readout_f32(
    const float *S,
    const float *k,
    int32_t value_dim,
    int32_t key_dim,
    float *out_r
) {
    if (!S || !k || !out_r || value_dim <= 0 || key_dim <= 0) {
        return 1;
    }
    float k_norm_sq = sd_dot_f32_fast(k, k, key_dim);
    if (!isfinite(k_norm_sq)) {
        return 1;
    }
    for (int32_t i = 0; i < value_dim; ++i) {
        out_r[i] = sd_dot_f32_fast(S + (size_t)i * (size_t)key_dim, k, key_dim);
    }
    return 0;
}

static inline float sd_sim_to_fam_f32(float sim, int32_t kernel_id, int32_t key_dim) {
    float f;
    if (kernel_id == SD_UHN_EUCLIDEAN) {
        f = 1.0f - 0.5f * sim * sim;
    } else if (kernel_id == SD_UHN_MANHATTAN) {
        float sc = sqrtf((float)(key_dim > 0 ? key_dim : 1));
        f = 1.0f + sim / (sc > 1.0f ? sc : 1.0f);
    } else {
        f = sim;
    }
    if (f < -1.0f) f = -1.0f;
    if (f > 1.0f) f = 1.0f;
    return f;
}

static inline void sd_compute_uhn_stats_f32(
    const float *sims,
    const float *weights,
    int32_t num_rows,
    int32_t kernel_id,
    int32_t key_dim,
    float *out_stats
) {
    if (!out_stats || num_rows <= 0) {
        return;
    }
    int32_t top1 = 0;
    int32_t top2 = (num_rows >= 2) ? 1 : -1;
    if (num_rows >= 2 && sims[1] > sims[0]) {
        top1 = 1;
        top2 = 0;
    }
    for (int32_t r = 2; r < num_rows; ++r) {
        if (sims[r] > sims[top1]) {
            top2 = top1;
            top1 = r;
        } else if (top2 < 0 || sims[r] > sims[top2]) {
            top2 = r;
        }
    }
    float f1 = sd_sim_to_fam_f32(sims[top1], kernel_id, key_dim);
    float f2 = (top2 >= 0) ? sd_sim_to_fam_f32(sims[top2], kernel_id, key_dim) : -1.0f;
    double norm_ent = 0.0;
    if (num_rows >= 2) {
        double ent = 0.0;
        for (int32_t r = 0; r < num_rows; ++r) {
            double w = (double)weights[r];
            if (w > 1e-12) {
                ent -= w * log(w);
            }
        }
        norm_ent = ent / log((double)num_rows);
        if (norm_ent < 0.0) norm_ent = 0.0;
        if (norm_ent > 1.0) norm_ent = 1.0;
    }
    out_stats[0] = (float)top1;
    out_stats[1] = (float)top2;
    out_stats[2] = f1;
    out_stats[3] = f2;
    out_stats[4] = (float)norm_ent;
    out_stats[5] = 0.0f;
}

SD_SIMD_API int32_t sd_uhn_retrieve_f32(
    const float *q,
    const float *K_mat,
    const float *V_mat,
    const float *F_mat,
    int32_t num_rows,
    int32_t key_dim,
    int32_t value_dim,
    int32_t frame_dim,
    int32_t kernel_id,
    float beta,
    float *out_sims,
    float *out_weights,
    float *out_evoked_v,
    float *out_completed_g,
    float *out_stats
) {
    if (!q || !K_mat || !out_sims || !out_weights || num_rows <= 0 || key_dim <= 0) {
        return 1;
    }
    float q_sq = sd_dot_f32_fast(q, q, key_dim);
    if (!isfinite(q_sq)) {
        return 1;
    }

    double max_logit = -1e300;
    for (int32_t r = 0; r < num_rows; ++r) {
        const float *k_row = K_mat + (size_t)r * (size_t)key_dim;
        float sim;
        if (kernel_id == SD_UHN_EUCLIDEAN) {
            float d2 = sd_l2_sq_f32_fast(q, k_row, key_dim);
            if (d2 < 0.0f) d2 = 0.0f;
            sim = -sqrtf(d2);
        } else if (kernel_id == SD_UHN_MANHATTAN) {
            sim = -sd_l1_dist_f32_fast(q, k_row, key_dim);
        } else {
            sim = sd_dot_f32_fast(q, k_row, key_dim);
        }
        out_sims[r] = sim;
        double lg = (double)beta * (double)sim;
        if (lg > max_logit) {
            max_logit = lg;
        }
    }

    double w_sum = 0.0;
    for (int32_t r = 0; r < num_rows; ++r) {
        double shifted = (double)beta * (double)out_sims[r] - max_logit;
        if (shifted < -60.0) shifted = -60.0;
        double e = exp(shifted);
        out_weights[r] = (float)e;
        w_sum += e;
    }
    float inv_sum = (w_sum > 1e-12) ? (float)(1.0 / w_sum) : 0.0f;
    for (int32_t r = 0; r < num_rows; ++r) {
        out_weights[r] *= inv_sum;
    }

    if (V_mat && out_evoked_v && value_dim > 0) {
        memset(out_evoked_v, 0, (size_t)value_dim * sizeof(float));
        for (int32_t r = 0; r < num_rows; ++r) {
            float w = out_weights[r];
            if (w > 1e-12f) {
                sd_axpy_f32_fast(out_evoked_v, w, V_mat + (size_t)r * (size_t)value_dim, value_dim);
            }
        }
        float vn2 = sd_dot_f32_fast(out_evoked_v, out_evoked_v, value_dim);
        if (vn2 > 1e-16f) {
            float inv_vn = 1.0f / sqrtf(vn2);
            for (int32_t i = 0; i < value_dim; ++i) {
                out_evoked_v[i] *= inv_vn;
            }
        }
    }

    if (F_mat && out_completed_g && frame_dim > 0) {
        memset(out_completed_g, 0, (size_t)frame_dim * sizeof(float));
        for (int32_t r = 0; r < num_rows; ++r) {
            float w = out_weights[r];
            if (w > 1e-12f) {
                sd_axpy_f32_fast(out_completed_g, w, F_mat + (size_t)r * (size_t)frame_dim, frame_dim);
            }
        }
        float gn2 = sd_dot_f32_fast(out_completed_g, out_completed_g, frame_dim);
        if (gn2 > 1e-16f) {
            float inv_gn = 1.0f / sqrtf(gn2);
            for (int32_t i = 0; i < frame_dim; ++i) {
                out_completed_g[i] *= inv_gn;
            }
        }
    }
    sd_compute_uhn_stats_f32(out_sims, out_weights, num_rows, kernel_id, key_dim, out_stats);
    return 0;
}

static inline float sd_uhn_pair_sim_f32(const float *a, const float *b, int32_t dim, int32_t kernel_id) {
    if (kernel_id == SD_UHN_EUCLIDEAN) {
        float d2 = sd_l2_sq_f32_fast(a, b, dim);
        return -sqrtf(d2 > 0.0f ? d2 : 0.0f);
    }
    if (kernel_id == SD_UHN_MANHATTAN) {
        return -sd_l1_dist_f32_fast(a, b, dim);
    }
    return sd_dot_f32_fast(a, b, dim);
}

SD_SIMD_API int32_t sd_uhn_dual_retrieve_f32(
    const float *q_k,
    const float *x_u,
    const float *k_cue,
    const float *K_mat,
    const float *V_mat,
    const float *F_mat,
    int32_t num_rows,
    int32_t key_dim,
    int32_t value_dim,
    int32_t frame_dim,
    int32_t kernel_id,
    float pfc_weight,
    float beta,
    float *out_sims,
    float *out_weights,
    float *out_evoked_v,
    float *out_completed_g,
    float *out_stats
) {
    if (!K_mat || !V_mat || !out_sims || !out_weights || num_rows <= 0 || key_dim <= 0 || value_dim <= 0) {
        return 1;
    }
    float w_pfc = pfc_weight;
    if (w_pfc < 0.0f) w_pfc = 0.0f;
    if (w_pfc > 1.0f) w_pfc = 1.0f;
    float w_ec = 1.0f - w_pfc;

    double max_logit = -1e300;
    for (int32_t r = 0; r < num_rows; ++r) {
        const float *k_row = K_mat + (size_t)r * (size_t)key_dim;
        const float *v_row = V_mat + (size_t)r * (size_t)value_dim;
        float sp = q_k ? sd_uhn_pair_sim_f32(q_k, k_row, key_dim, kernel_id) : 0.0f;
        float sv = x_u ? sd_uhn_pair_sim_f32(x_u, v_row, value_dim, kernel_id) : 0.0f;
        float sk = k_cue ? sd_uhn_pair_sim_f32(k_cue, k_row, key_dim, kernel_id) : 0.0f;
        float sec = 0.60f * sv + 0.40f * sk;
        float sim = q_k ? (x_u ? (w_pfc * sp + w_ec * sec) : sp) : sec;
        out_sims[r] = sim;
        double lg = (double)beta * (double)sim;
        if (lg > max_logit) {
            max_logit = lg;
        }
    }

    double w_sum = 0.0;
    for (int32_t r = 0; r < num_rows; ++r) {
        double shifted = (double)beta * (double)out_sims[r] - max_logit;
        if (shifted < -60.0) shifted = -60.0;
        double e = exp(shifted);
        out_weights[r] = (float)e;
        w_sum += e;
    }
    float inv_sum = (w_sum > 1e-12) ? (float)(1.0 / w_sum) : 0.0f;
    for (int32_t r = 0; r < num_rows; ++r) {
        out_weights[r] *= inv_sum;
    }

    if (out_evoked_v && value_dim > 0) {
        memset(out_evoked_v, 0, (size_t)value_dim * sizeof(float));
        for (int32_t r = 0; r < num_rows; ++r) {
            float w = out_weights[r];
            if (w > 1e-12f) {
                sd_axpy_f32_fast(out_evoked_v, w, V_mat + (size_t)r * (size_t)value_dim, value_dim);
            }
        }
        float vn2 = sd_dot_f32_fast(out_evoked_v, out_evoked_v, value_dim);
        if (vn2 > 1e-16f) {
            float inv_vn = 1.0f / sqrtf(vn2);
            for (int32_t i = 0; i < value_dim; ++i) {
                out_evoked_v[i] *= inv_vn;
            }
        }
    }

    if (F_mat && out_completed_g && frame_dim > 0) {
        memset(out_completed_g, 0, (size_t)frame_dim * sizeof(float));
        for (int32_t r = 0; r < num_rows; ++r) {
            float w = out_weights[r];
            if (w > 1e-12f) {
                sd_axpy_f32_fast(out_completed_g, w, F_mat + (size_t)r * (size_t)frame_dim, frame_dim);
            }
        }
        float gn2 = sd_dot_f32_fast(out_completed_g, out_completed_g, frame_dim);
        if (gn2 > 1e-16f) {
            float inv_gn = 1.0f / sqrtf(gn2);
            for (int32_t i = 0; i < frame_dim; ++i) {
                out_completed_g[i] *= inv_gn;
            }
        }
    }
    sd_compute_uhn_stats_f32(out_sims, out_weights, num_rows, kernel_id, key_dim, out_stats);
    return 0;
}

SD_SIMD_API void sd_kwta_separate_f32(
    const float *raw_k,
    int32_t dim,
    int32_t k_active,
    float *out_k
) {
    if (!raw_k || !out_k || dim <= 0) {
        return;
    }
    if (k_active >= dim) {
        float n2 = sd_dot_f32_fast(raw_k, raw_k, dim);
        float inv_n = (n2 > 1e-16f) ? (1.0f / sqrtf(n2)) : 0.0f;
        for (int32_t i = 0; i < dim; ++i) {
            out_k[i] = raw_k[i] * inv_n;
        }
        return;
    }
    if (k_active < 1) k_active = 1;

    /* Exact deterministic top-k magnitude selection using a small min-heap of size k_active */
    int32_t stack_idx[256];
    float stack_val[256];
    int32_t *h_idx = (k_active <= 256) ? stack_idx : (int32_t *)malloc((size_t)k_active * sizeof(int32_t));
    float *h_val = (k_active <= 256) ? stack_val : (float *)malloc((size_t)k_active * sizeof(float));
    if (!h_idx || !h_val) {
        if (k_active > 256) {
            free(h_idx);
            free(h_val);
        }
        return;
    }

    int32_t heap_sz = 0;
    for (int32_t i = 0; i < dim; ++i) {
        float av = fabsf(raw_k[i]);
        if (heap_sz < k_active) {
            int32_t pos = heap_sz++;
            h_idx[pos] = i;
            h_val[pos] = av;
            while (pos > 0) {
                int32_t par = (pos - 1) >> 1;
                if (h_val[par] <= h_val[pos]) break;
                float tv = h_val[par]; h_val[par] = h_val[pos]; h_val[pos] = tv;
                int32_t ti = h_idx[par]; h_idx[par] = h_idx[pos]; h_idx[pos] = ti;
                pos = par;
            }
        } else if (av > h_val[0]) {
            h_idx[0] = i;
            h_val[0] = av;
            int32_t pos = 0;
            for (;;) {
                int32_t l = (pos << 1) + 1;
                int32_t r = l + 1;
                int32_t sm = pos;
                if (l < heap_sz && h_val[l] < h_val[sm]) sm = l;
                if (r < heap_sz && h_val[r] < h_val[sm]) sm = r;
                if (sm == pos) break;
                float tv = h_val[pos]; h_val[pos] = h_val[sm]; h_val[sm] = tv;
                int32_t ti = h_idx[pos]; h_idx[pos] = h_idx[sm]; h_idx[sm] = ti;
                pos = sm;
            }
        }
    }

    memset(out_k, 0, (size_t)dim * sizeof(float));
    float n2 = 0.0f;
    for (int32_t m = 0; m < heap_sz; ++m) {
        int32_t idx = h_idx[m];
        float v = raw_k[idx];
        out_k[idx] = v;
        n2 += v * v;
    }
    if (n2 > 1e-16f) {
        float inv_n = 1.0f / sqrtf(n2);
        for (int32_t m = 0; m < heap_sz; ++m) {
            out_k[h_idx[m]] *= inv_n;
        }
    }
    if (k_active > 256) {
        free(h_idx);
        free(h_val);
    }
}

SD_SIMD_API void sd_project_kwta_f32(
    const float *g,
    const float *W_e_T,
    int32_t frame_dim,
    int32_t key_dim,
    int32_t k_active,
    int32_t separate,
    float *out_k
) {
    if (!g || !W_e_T || !out_k || frame_dim <= 0 || key_dim <= 0) {
        return;
    }
    float stack_raw[256];
    float *raw = (key_dim <= 256) ? stack_raw : (float *)malloc((size_t)key_dim * sizeof(float));
    if (!raw) {
        return;
    }
    for (int32_t j = 0; j < key_dim; ++j) {
        raw[j] = sd_dot_f32_fast(g, W_e_T + (size_t)j * (size_t)frame_dim, frame_dim);
    }
    if (separate) {
        sd_kwta_separate_f32(raw, key_dim, k_active, out_k);
    } else {
        float n2 = sd_dot_f32_fast(raw, raw, key_dim);
        float inv_n = (n2 > 1e-16f) ? (1.0f / sqrtf(n2)) : 0.0f;
        for (int32_t j = 0; j < key_dim; ++j) {
            out_k[j] = raw[j] * inv_n;
        }
    }
    if (key_dim > 256) {
        free(raw);
    }
}

SD_SIMD_API void sd_bilinear_grid_readout_f32(
    const float *fields,
    const float *phases,
    int32_t num_scales,
    int32_t phases_per_scale,
    int32_t grid_h,
    int32_t grid_w,
    float v_norm,
    float a_norm,
    float *out_vec
) {
    if (!fields || !phases || !out_vec || num_scales <= 0 || phases_per_scale <= 0 || grid_h <= 1 || grid_w <= 1) {
        return;
    }
    int32_t out_dim = num_scales * phases_per_scale;
    size_t plane_sz = (size_t)grid_h * (size_t)grid_w;
    float fh = (float)grid_h;
    float fw = (float)grid_w;
    float n2 = 0.0f;

    for (int32_t s = 0; s < num_scales; ++s) {
        const float *plane = fields + (size_t)s * plane_sz;
        for (int32_t p = 0; p < phases_per_scale; ++p) {
            int32_t uid = s * phases_per_scale + p;
            float dv = v_norm - phases[uid * 2];
            float da = a_norm - phases[uid * 2 + 1];
            /* Wrap cleanly onto [0, 1) torus */
            dv = dv - floorf(dv);
            da = da - floorf(da);
            float fx = dv * fw;
            float fy = da * fh;
            int32_t x0 = (int32_t)floorf(fx) % grid_w;
            int32_t y0 = (int32_t)floorf(fy) % grid_h;
            if (x0 < 0) x0 += grid_w;
            if (y0 < 0) y0 += grid_h;
            int32_t x1 = (x0 + 1 == grid_w) ? 0 : (x0 + 1);
            int32_t y1 = (y0 + 1 == grid_h) ? 0 : (y0 + 1);
            float wx = fx - floorf(fx);
            float wy = fy - floorf(fy);

            float v00 = plane[(size_t)y0 * (size_t)grid_w + (size_t)x0];
            float v01 = plane[(size_t)y0 * (size_t)grid_w + (size_t)x1];
            float v10 = plane[(size_t)y1 * (size_t)grid_w + (size_t)x0];
            float v11 = plane[(size_t)y1 * (size_t)grid_w + (size_t)x1];
            float val = (v00 * (1.0f - wx) + v01 * wx) * (1.0f - wy)
                      + (v10 * (1.0f - wx) + v11 * wx) * wy;
            out_vec[uid] = val;
            n2 += val * val;
        }
    }
    if (n2 > 1e-16f) {
        float inv_n = 1.0f / sqrtf(n2);
        for (int32_t i = 0; i < out_dim; ++i) {
            out_vec[i] *= inv_n;
        }
    }
}

SD_SIMD_API void sd_grid_step_f32(
    const float *post_fields,
    const float *post_phases,
    int32_t n_post_scales,
    const float *ant_fields,
    const float *ant_phases,
    int32_t n_ant_scales,
    int32_t phases_per_scale,
    int32_t grid_h,
    int32_t grid_w,
    float vf,
    float af,
    float vs,
    float as_,
    float ant_zoom,
    float sqrt_pw,
    float sqrt_aw,
    float transition_lr,
    int32_t has_prev,
    float prev_vf,
    float prev_af,
    float prev_pred_v,
    float prev_pred_a,
    const float *prev_grid,
    float *w_trans,
    float *out_post,
    float *out_ant,
    float *out_comb,
    float *out_scalars
) {
    int32_t post_dim = n_post_scales * phases_per_scale;
    int32_t ant_dim = n_ant_scales * phases_per_scale;
    int32_t comb_dim = post_dim + ant_dim;

    sd_bilinear_grid_readout_f32(
        post_fields, post_phases, n_post_scales, phases_per_scale, grid_h, grid_w,
        0.5f * (vf + 1.0f), af, out_post
    );
    sd_bilinear_grid_readout_f32(
        ant_fields, ant_phases, n_ant_scales, phases_per_scale, grid_h, grid_w,
        0.5f * (vs + 1.0f) * ant_zoom, as_ * ant_zoom, out_ant
    );

    float n2 = 0.0f;
    for (int32_t i = 0; i < post_dim; ++i) {
        float v = sqrt_pw * out_post[i];
        out_comb[i] = v;
        n2 += v * v;
    }
    for (int32_t i = 0; i < ant_dim; ++i) {
        float v = sqrt_aw * out_ant[i];
        out_comb[post_dim + i] = v;
        n2 += v * v;
    }
    if (n2 > 1e-16f) {
        float inv_n = 1.0f / sqrtf(n2);
        for (int32_t i = 0; i < comb_dim; ++i) {
            out_comb[i] *= inv_n;
        }
    }

    float pred_err = 0.0f;
    float dz_mag = 0.0f;
    float *w0 = w_trans;
    float *w1 = w_trans + comb_dim;
    if (has_prev && prev_grid) {
        float dv = vf - prev_pred_v;
        float da = af - prev_pred_a;
        pred_err = sqrtf(dv * dv + da * da);
        float dz0 = vf - prev_vf;
        float dz1 = af - prev_af;
        dz_mag = sqrtf(dz0 * dz0 + dz1 * dz1);
        float pdz0 = sd_dot_f32_fast(w0, prev_grid, comb_dim);
        float pdz1 = sd_dot_f32_fast(w1, prev_grid, comb_dim);
        float denom = sd_dot_f32_fast(prev_grid, prev_grid, comb_dim) + 0.25f;
        float sc = transition_lr / denom;
        float g0 = sc * (dz0 - pdz0);
        float g1 = sc * (dz1 - pdz1);
        for (int32_t i = 0; i < comb_dim; ++i) {
            w0[i] = 0.995f * w0[i] + g0 * prev_grid[i];
            w1[i] = 0.995f * w1[i] + g1 * prev_grid[i];
        }
    }

    float pred_v = vf + sd_dot_f32_fast(w0, out_comb, comb_dim);
    float pred_a = af + sd_dot_f32_fast(w1, out_comb, comb_dim);
    if (pred_v < -1.0f) pred_v = -1.0f;
    if (pred_v > 1.0f) pred_v = 1.0f;
    if (pred_a < 0.0f) pred_a = 0.0f;
    if (pred_a > 1.0f) pred_a = 1.0f;

    out_scalars[0] = pred_err;
    out_scalars[1] = dz_mag;
    out_scalars[2] = pred_v;
    out_scalars[3] = pred_a;
}

SD_SIMD_API void sd_temt_path_step_f32(
    const float *e_in,
    const float *W_a_T,
    const float *anchor,
    float anchor_blend,
    int32_t dim,
    float *e_out
) {
    if (!e_in || !W_a_T || !e_out || dim <= 0) {
        return;
    }
    float n2 = 0.0f;
    float b = anchor_blend;
    if (b < 0.0f) b = 0.0f;
    if (b > 1.0f) b = 1.0f;
    float one_m_b = 1.0f - b;
    int32_t do_blend = (anchor != NULL && b > 0.0f) ? 1 : 0;

    for (int32_t j = 0; j < dim; ++j) {
        float v = tanhf(sd_dot_f32_fast(e_in, W_a_T + (size_t)j * (size_t)dim, dim));
        if (do_blend) {
            v = one_m_b * v + b * anchor[j];
        }
        e_out[j] = v;
        n2 += v * v;
    }
    if (n2 > 1e-16f) {
        float inv_n = 1.0f / sqrtf(n2);
        for (int32_t j = 0; j < dim; ++j) {
            e_out[j] *= inv_n;
        }
    }
}

/* =========================================================================
 * 5. PR-12 GeoSteer Hyperspherical Rotation, Border-Cell Reset & Dual-Band Gate
 * ========================================================================= */

SD_SIMD_API int32_t sd_geosteer_rotate_f32(
    const float *h,
    const float *v_dir,
    float angle_rad,
    int32_t dim,
    float *out_h
) {
    if (!h || !v_dir || !out_h || dim <= 0) {
        return 1;
    }
    if (!isfinite(angle_rad)) {
        memcpy(out_h, h, (size_t)dim * sizeof(float));
        return 1;
    }

    float h_norm2 = 0.0f;
    float hv_dot = 0.0f;
    float v_norm2 = 0.0f;
    int32_t i = 0;
#if defined(__AVX2__)
    __m256 acc_hh = _mm256_setzero_ps();
    __m256 acc_hv = _mm256_setzero_ps();
    __m256 acc_vv = _mm256_setzero_ps();
    for (; i + 8 <= dim; i += 8) {
        __m256 vh = _mm256_loadu_ps(h + i);
        __m256 vv = _mm256_loadu_ps(v_dir + i);
        acc_hh = sd_fmadd_ps(vh, vh, acc_hh);
        acc_hv = sd_fmadd_ps(vh, vv, acc_hv);
        acc_vv = sd_fmadd_ps(vv, vv, acc_vv);
    }
    __m128 hh4 = _mm_add_ps(_mm256_castps256_ps128(acc_hh), _mm256_extractf128_ps(acc_hh, 1));
    __m128 hh2 = _mm_add_ps(hh4, _mm_movehdup_ps(hh4));
    h_norm2 = _mm_cvtss_f32(_mm_add_ss(hh2, _mm_movehl_ps(hh2, hh2)));

    __m128 hv4 = _mm_add_ps(_mm256_castps256_ps128(acc_hv), _mm256_extractf128_ps(acc_hv, 1));
    __m128 hv2 = _mm_add_ps(hv4, _mm_movehdup_ps(hv4));
    hv_dot = _mm_cvtss_f32(_mm_add_ss(hv2, _mm_movehl_ps(hv2, hv2)));

    __m128 vv4 = _mm_add_ps(_mm256_castps256_ps128(acc_vv), _mm256_extractf128_ps(acc_vv, 1));
    __m128 vv2 = _mm_add_ps(vv4, _mm_movehdup_ps(vv4));
    v_norm2 = _mm_cvtss_f32(_mm_add_ss(vv2, _mm_movehl_ps(vv2, vv2)));
#elif defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t acc_hh = vdupq_n_f32(0.0f);
    float32x4_t acc_hv = vdupq_n_f32(0.0f);
    float32x4_t acc_vv = vdupq_n_f32(0.0f);
    for (; i + 4 <= dim; i += 4) {
        float32x4_t vh = vld1q_f32(h + i);
        float32x4_t vv = vld1q_f32(v_dir + i);
        acc_hh = vfmaq_f32(acc_hh, vh, vh);
        acc_hv = vfmaq_f32(acc_hv, vh, vv);
        acc_vv = vfmaq_f32(acc_vv, vv, vv);
    }
    h_norm2 = vaddvq_f32(acc_hh);
    hv_dot = vaddvq_f32(acc_hv);
    v_norm2 = vaddvq_f32(acc_vv);
#endif
    for (; i < dim; ++i) {
        float hi = h[i];
        float vi = v_dir[i];
        h_norm2 += hi * hi;
        hv_dot += hi * vi;
        v_norm2 += vi * vi;
    }

    if (!isfinite(h_norm2) || !isfinite(hv_dot) || !isfinite(v_norm2)) {
        memcpy(out_h, h, (size_t)dim * sizeof(float));
        return 1;
    }
    if (h_norm2 <= 1e-16f || v_norm2 <= 1e-16f || fabsf(angle_rad) <= 1e-8f) {
        if (out_h != h) {
            memcpy(out_h, h, (size_t)dim * sizeof(float));
        }
        return 0;
    }

    float proj_coef = hv_dot / h_norm2;
    float vp_norm2 = 0.0f;
    i = 0;
#if defined(__AVX2__)
    __m256 v_proj = _mm256_set1_ps(proj_coef);
    __m256 acc_vp = _mm256_setzero_ps();
    for (; i + 8 <= dim; i += 8) {
        __m256 vh = _mm256_loadu_ps(h + i);
        __m256 vv = _mm256_loadu_ps(v_dir + i);
        __m256 vp = _mm256_sub_ps(vv, _mm256_mul_ps(v_proj, vh));
        acc_vp = sd_fmadd_ps(vp, vp, acc_vp);
    }
    __m128 vp4 = _mm_add_ps(_mm256_castps256_ps128(acc_vp), _mm256_extractf128_ps(acc_vp, 1));
    __m128 vp2 = _mm_add_ps(vp4, _mm_movehdup_ps(vp4));
    vp_norm2 = _mm_cvtss_f32(_mm_add_ss(vp2, _mm_movehl_ps(vp2, vp2)));
#elif defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t v_proj = vdupq_n_f32(proj_coef);
    float32x4_t acc_vp = vdupq_n_f32(0.0f);
    for (; i + 4 <= dim; i += 4) {
        float32x4_t vh = vld1q_f32(h + i);
        float32x4_t vv = vld1q_f32(v_dir + i);
        float32x4_t vp = vsubq_f32(vv, vmulq_f32(v_proj, vh));
        acc_vp = vfmaq_f32(acc_vp, vp, vp);
    }
    vp_norm2 = vaddvq_f32(acc_vp);
#endif
    for (; i < dim; ++i) {
        float vp = v_dir[i] - proj_coef * h[i];
        vp_norm2 += vp * vp;
    }

    if (!isfinite(vp_norm2) || vp_norm2 <= 1e-16f) {
        if (out_h != h) {
            memcpy(out_h, h, (size_t)dim * sizeof(float));
        }
        return 0;
    }

    float h_norm = sqrtf(h_norm2);
    float c = cosf(angle_rad);
    float b = sinf(angle_rad) * (h_norm / sqrtf(vp_norm2));
    float a = c - b * proj_coef;

    i = 0;
#if defined(__AVX2__)
    __m256 va = _mm256_set1_ps(a);
    __m256 vb = _mm256_set1_ps(b);
    for (; i + 8 <= dim; i += 8) {
        __m256 vh = _mm256_loadu_ps(h + i);
        __m256 vv = _mm256_loadu_ps(v_dir + i);
        __m256 vo = sd_fmadd_ps(vb, vv, _mm256_mul_ps(va, vh));
        _mm256_storeu_ps(out_h + i, vo);
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t va = vdupq_n_f32(a);
    float32x4_t vb = vdupq_n_f32(b);
    for (; i + 4 <= dim; i += 4) {
        float32x4_t vh = vld1q_f32(h + i);
        float32x4_t vv = vld1q_f32(v_dir + i);
        float32x4_t vo = vfmaq_f32(vmulq_f32(va, vh), vb, vv);
        vst1q_f32(out_h + i, vo);
    }
#endif
    for (; i < dim; ++i) {
        out_h[i] = a * h[i] + b * v_dir[i];
    }
    return 0;
}

SD_SIMD_API int32_t sd_border_reset_f32(
    const float *e_state,
    const float *anchor_coord,
    const float *boundary_normal,
    const float *heading_vec,
    float reset_gain,
    float dir_thresh,
    int32_t dim,
    float *out_e,
    float *out_scalars
) {
    if (!e_state || !anchor_coord || !boundary_normal || !heading_vec || !out_e || dim <= 0) {
        return 1;
    }
    if (!isfinite(reset_gain) || !isfinite(dir_thresh)) {
        if (out_e != e_state) {
            memcpy(out_e, e_state, (size_t)dim * sizeof(float));
        }
        if (out_scalars) {
            out_scalars[0] = 0.0f;
            out_scalars[1] = 0.0f;
            out_scalars[2] = 0.0f;
            out_scalars[3] = 0.0f;
        }
        return 1;
    }

    float hn_dot = 0.0f;
    float hh = 0.0f;
    float nn = 0.0f;
    float ee = 0.0f;
    float aa = 0.0f;
    float pre_d2 = 0.0f;
    for (int32_t i = 0; i < dim; ++i) {
        float ei = e_state[i];
        float ai = anchor_coord[i];
        float ni = boundary_normal[i];
        float hi = heading_vec[i];
        float diff = ei - ai;
        ee += ei * ei;
        aa += ai * ai;
        hh += hi * hi;
        nn += ni * ni;
        hn_dot += hi * ni;
        pre_d2 += diff * diff;
    }
    if (!isfinite(ee) || !isfinite(aa) || !isfinite(hh) || !isfinite(nn) || !isfinite(hn_dot) || !isfinite(pre_d2)) {
        if (out_e != e_state) {
            memcpy(out_e, e_state, (size_t)dim * sizeof(float));
        }
        if (out_scalars) {
            out_scalars[0] = 0.0f;
            out_scalars[1] = 0.0f;
            out_scalars[2] = 0.0f;
            out_scalars[3] = 0.0f;
        }
        return 1;
    }

    float pre_drift = sqrtf(pre_d2);
    float dir_align = (hh > 1e-16f && nn > 1e-16f) ? (hn_dot / sqrtf(hh * nn)) : 0.0f;
    float g = reset_gain;
    if (g < 0.0f) g = 0.0f;
    if (g > 1.0f) g = 1.0f;

    if (dir_align < dir_thresh || g <= 0.0f || aa <= 1e-16f) {
        if (out_e != e_state) {
            memcpy(out_e, e_state, (size_t)dim * sizeof(float));
        }
        if (out_scalars) {
            out_scalars[0] = 0.0f;
            out_scalars[1] = dir_align;
            out_scalars[2] = pre_drift;
            out_scalars[3] = pre_drift;
        }
        return 0;
    }

    float one_m_g = 1.0f - g;
    float out_n2 = 0.0f;
    for (int32_t i = 0; i < dim; ++i) {
        float v = one_m_g * e_state[i] + g * anchor_coord[i];
        out_e[i] = v;
        out_n2 += v * v;
    }
    if (out_n2 > 1e-16f) {
        float inv_n = 1.0f / sqrtf(out_n2);
        for (int32_t i = 0; i < dim; ++i) {
            out_e[i] *= inv_n;
        }
    }
    float post_d2 = 0.0f;
    for (int32_t i = 0; i < dim; ++i) {
        float diff = out_e[i] - anchor_coord[i];
        post_d2 += diff * diff;
    }
    float post_drift = sqrtf(post_d2);
    if (out_scalars) {
        out_scalars[0] = 1.0f;
        out_scalars[1] = dir_align;
        out_scalars[2] = pre_drift;
        out_scalars[3] = post_drift;
    }
    return 0;
}

SD_SIMD_API int32_t sd_dual_band_gate_f32(
    float top1_sim,
    float top2_sim,
    float theta_coherence,
    float alpha_suppression,
    float phase_rad,
    float base_margin,
    float *out_scalars
) {
    if (!out_scalars) {
        return 1;
    }
    if (
        !isfinite(top1_sim) || !isfinite(top2_sim) ||
        !isfinite(theta_coherence) || !isfinite(alpha_suppression) ||
        !isfinite(phase_rad) || !isfinite(base_margin)
    ) {
        out_scalars[0] = 0.0f;
        out_scalars[1] = 0.0f;
        out_scalars[2] = 0.35f;
        out_scalars[3] = 0.0f;
        return 1;
    }

    float tc = theta_coherence;
    if (tc < 0.0f) tc = 0.0f;
    if (tc > 1.0f) tc = 1.0f;
    float as = alpha_suppression;
    if (as < 0.0f) as = 0.0f;
    if (as > 1.0f) as = 1.0f;

    float margin = top1_sim - top2_sim;
    float eff_floor = base_margin + 0.22f * as - 0.06f * tc;
    if (eff_floor < 0.04f) eff_floor = 0.04f;
    if (eff_floor > 0.35f) eff_floor = 0.35f;

    float accepted = (margin >= eff_floor) ? 1.0f : 0.0f;
    /* Costa et al. (2022) optimal amygdala-hippocampus theta phase offset ~1.67 rad */
    float phase_gain = 0.5f * (1.0f + cosf(phase_rad - 1.67f));
    if (phase_gain < 0.0f) phase_gain = 0.0f;
    if (phase_gain > 1.0f) phase_gain = 1.0f;

    out_scalars[0] = accepted;
    out_scalars[1] = margin;
    out_scalars[2] = eff_floor;
    out_scalars[3] = phase_gain;
    return 0;
}
