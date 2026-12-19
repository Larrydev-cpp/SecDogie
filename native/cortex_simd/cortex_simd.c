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
