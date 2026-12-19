#ifndef SECDOGIE_CORTEX_SIMD_H
#define SECDOGIE_CORTEX_SIMD_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) || defined(__CYGWIN__)
  #ifdef SECDOGIE_SIMD_BUILD
    #define SD_SIMD_API __declspec(dllexport)
  #else
    #define SD_SIMD_API __declspec(dllimport)
  #endif
#elif defined(__GNUC__) || defined(__clang__)
  #define SD_SIMD_API __attribute__((visibility("default")))
#else
  #define SD_SIMD_API
#endif

#define SD_SIMD_ABI_VERSION 1

/* GateAction codes matching Python secdogie_citadel.cortex.gauss_gate_core.GateAction */
#define SD_GATE_PASS  0
#define SD_GATE_STEER 1
#define SD_GATE_ABORT 2

/* CUSUM decision reason codes */
#define SD_REASON_WITHIN_MANIFOLD        0
#define SD_REASON_CUSUM_STEER_THRESHOLD  1
#define SD_REASON_RISING_STEER_ESCALATE  2
#define SD_REASON_CUSUM_ABORT_THRESHOLD  3
#define SD_REASON_NONFINITE_INPUT        4

/* Backend capability introspection */
SD_SIMD_API const char *sd_simd_backend_name(void);
SD_SIMD_API int32_t sd_simd_abi_version(void);

/* -------------------------------------------------------------------------
 * 1. 16,384-D (and general D) VSA float32 primitives
 * ------------------------------------------------------------------------- */

SD_SIMD_API void sd_vsa_bind_f32(
    const float *a,
    const float *b,
    float *out,
    int32_t dim
);

SD_SIMD_API float sd_vsa_bundle_normalize_2_f32(
    const float *a,
    const float *b,
    float wa,
    float wb,
    float *out,
    int32_t dim
);

SD_SIMD_API float sd_vsa_bundle_normalize_f32(
    const float *vectors,
    const float *weights,
    float *out,
    int32_t count,
    int32_t dim
);

SD_SIMD_API void sd_vsa_permute_f32(
    const float *a,
    float *out,
    int32_t dim,
    int32_t shift
);

SD_SIMD_API void sd_vsa_cosine_batch_f32(
    const float *query,
    const float *matrix,
    float *out,
    int32_t num_rows,
    int32_t dim
);

/* -------------------------------------------------------------------------
 * 2. Gauss-Gate Core (float64 AVX2 / NEON / scalar, IEEE-754 exact NaN/Inf)
 * ------------------------------------------------------------------------- */

/*
 * Manifold scoring output layout (6 doubles):
 *   [0] z_mahal, [1] z_dir, [2] z_vel, [3] mahal_dist, [4] dir_proj, [5] vel_proj
 * Returns 1 if non-finite, 0 if finite.
 */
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
);

/*
 * OrthogonalExcessSteerer kernel:
 *   out_flags[0] = clipped (0 or 1)
 *   out_flags[1] = applied (0 or 1)
 * Returns delta_norm.
 */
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
);

/*
 * Structural pointer/dimension descriptor for Gauss-Gate and Fused Gauss+BG kernels.
 */
typedef struct {
    const double *mu;
    const double *U;
    const double *inv_eigvals;
    const double *u_dir;
    const double *steerer_mu;
    const double *B_danger;
    const double *tau_safe;
    const double *W_G;
    const double *W_N;
    int32_t dim;
    int32_t rank_k;
    int32_t danger_rank_r;
    int32_t tau_safe_len;
    int32_t num_slots;
    int32_t _pad;
} SDGaussBGLayout;

/*
 * Standalone GaussGateKernel.step:
 *   params: length >= 16 doubles (see cortex_simd.c layout)
 *   out_scalars: length 16 doubles
 */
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
);

/* -------------------------------------------------------------------------
 * 3. Basal Ganglia Gate + Fused Gauss-Gate / LC-NE / PBWM-OpAL
 * ------------------------------------------------------------------------- */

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
);

/*
 * Single fused Gauss-Gate + LC-NE + PBWM/OpAL tick:
 *   params: length 26 doubles
 *   out_buf: length 24 + num_slots * 6 doubles
 */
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
);

#ifdef __cplusplus
}
#endif

#endif /* SECDOGIE_CORTEX_SIMD_H */
