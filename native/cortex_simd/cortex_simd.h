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

/* -------------------------------------------------------------------------
 * 4. PR-11 TEM-t Gated Delta Rule-2, Larimar, UHN, k-WTA & Emergent Grid SIMD
 * ------------------------------------------------------------------------- */

/* UHN similarity kernel IDs */
#define SD_UHN_EUCLIDEAN  0
#define SD_UHN_MANHATTAN  1
#define SD_UHN_DOT        2

/*
 * Gated Delta Rule-2 (arXiv:2605.22791v2) & Larimar (arXiv:2403.11901)
 * decoupled erase/write rank-1 memory update / selective one-shot forget.
 * Returns 0 on success, 1 on non-finite/degenerate key input (zero mutation).
 */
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
);

/* Fast SIMD matrix-vector readout: out_r = S @ k (value_dim x key_dim). */
SD_SIMD_API int32_t sd_gdn2_readout_f32(
    const float *S,
    const float *k,
    int32_t value_dim,
    int32_t key_dim,
    float *out_r
);

/*
 * Universal Hopfield Network (Millidge et al. 2023) retrieval with fused
 * exponential separation (softmax), Value/Frame readout, and stats summary:
 *   out_stats[6] (optional): [top1_idx, top2_idx, top1_fam, top2_fam, norm_entropy, unused]
 * Returns 0 on success, 1 on non-finite query.
 */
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
);

/*
 * Fused dual-path PFC + EC Universal Hopfield Network retrieval in one SIMD pass:
 *   sim_i = pfc_weight * UHN(q_k, K_i) + (1 - pfc_weight) * (0.6*UHN(x_u, V_i) + 0.4*UHN(k_cue, K_i))
 * Computes softmax(beta * sim), unit-normalized evoked_v, completed_g, and out_stats[6].
 */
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
);

/* Dentate-Gyrus k-WTA sparse pattern separation + L2 unit normalization. */
SD_SIMD_API void sd_kwta_separate_f32(
    const float *raw_k,
    int32_t dim,
    int32_t k_active,
    float *out_k
);

/* Fused frame projection (g @ W_e) + optional k-WTA sparse separation + unit norm. */
SD_SIMD_API void sd_project_kwta_f32(
    const float *g,
    const float *W_e_T,
    int32_t frame_dim,
    int32_t key_dim,
    int32_t k_active,
    int32_t separate,
    float *out_k
);

/* Toroidal 2D bilinear readout across emergent Sorscher grid fields + unit norm. */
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
);

/*
 * Fused HippocampalLongAxisGrid step:
 *   Evaluates posterior + anterior bilinear readouts, combines & normalizes g_affect,
 *   updates online transition weights W_trans (2 x combined_dim), and forecasts next (V, A).
 *   out_scalars[4]: [pred_err_norm, dz_mag, pred_v, pred_a].
 */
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
);

/* Recursive entorhinal path integrator: e_out = norm(tanh(e_in @ W_a)) + anchor blend. */
SD_SIMD_API void sd_temt_path_step_f32(
    const float *e_in,
    const float *W_a_T,
    const float *anchor,
    float anchor_blend,
    int32_t dim,
    float *e_out
);

/* -------------------------------------------------------------------------
 * 5. PR-12 GeoSteer Hyperspherical Rotation, Border-Cell Reset & Dual-Band Gate
 * ------------------------------------------------------------------------- */

/*
 * Norm-preserving hyperspherical geodesic rotation (GeoSteer, arXiv:2609.10658v1):
 *   Rotates h along the great circle toward orthogonalized v_dir by angle_rad,
 *   preserving ||out_h||_2 == ||h||_2 (and RMSNorm) to float32 precision.
 * Returns 0 on success, 1 on non-finite input (copies h unchanged fail-closed).
 */
SD_SIMD_API int32_t sd_geosteer_rotate_f32(
    const float *h,
    const float *v_dir,
    float angle_rad,
    int32_t dim,
    float *out_h
);

/*
 * Direction-dependent Border-Cell Reset (Hardcastle et al. 2015 / Peng et al. 2025):
 *   Triggers phase/attractor snap toward anchor_coord ONLY when
 *   cos(heading_vec, boundary_normal) >= dir_thresh.
 *   out_scalars[4] (optional): [triggered (0/1), dir_align, pre_drift, post_drift].
 * Returns 0 on success, 1 on non-finite input (fail-closed, zero mutation).
 */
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
);

/*
 * Amygdala-Hippocampus Dual-Band Pattern Separation & Phase Gate
 * (Zheng et al. 2019 theta/alpha multiplexing + Costa et al. 2022 1.67 rad phase):
 *   out_scalars[4]: [accepted (0/1), margin, eff_floor, phase_remember_gain].
 * Returns 0 on success, 1 on non-finite input (fail-closed reject).
 */
SD_SIMD_API int32_t sd_dual_band_gate_f32(
    float top1_sim,
    float top2_sim,
    float theta_coherence,
    float alpha_suppression,
    float phase_rad,
    float base_margin,
    float *out_scalars
);

#ifdef __cplusplus
}
#endif

#endif /* SECDOGIE_CORTEX_SIMD_H */
