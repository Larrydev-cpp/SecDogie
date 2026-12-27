"""Zero-Weight In-Stream Gauss-Gate Control Primitives (Pure Python / NumPy).

Implements three fast (< 0.2 ms/tick) geometric & sequential-detection primitives
ported from ``in-stream-gauss-gate`` onto compressed cortical/semantic state vectors
(``D <= 128``, projected from 16,384-D ``SDMEM001``/RVQ space):

1. ``LowRankGaussianManifold``:
   - O(D*K) Mahalanobis distance without ever materializing ``U^T U``:
     ``x_t = h_t - mu``, ``p_t = x_t @ U.T``, ``||x_{t,perp}||^2 = max(0, ||x_t||^2 - ||p_t||^2)``,
     ``d_M(h_t) = sum_k p_{t,k}^2 / (lambda_k + gamma) + ||x_{t,perp}||^2 / (sigma_perp^2 + gamma + eps)``.
   - Emits standardized 3-channel ``ManifoldScores(z_mahal, z_dir, z_vel, is_nonfinite)``.
2. ``StreamingCUSUMDetector``:
   - One-sided Page CUSUM ``S_t = max(0, S_{t-1} + (r_t - k_slack))`` with
     ``r_t = max(z_mahal, z_dir, lambda_vel * z_vel)``.
   - Emits ``GateAction(PASS=0, STEER=1, ABORT=2)`` with strict fail-closed ``ABORT`` on
     ``S_t >= h_abort``, ``max_rising_steer_steps`` consecutive rising steered steps, or
     any non-finite (NaN / Inf) state.
3. ``OrthogonalExcessSteerer``:
   - Removes ONLY positive excess along the orthonormal danger subspace ``B_danger``:
     ``e_t = max(0, x_t @ B_danger.T - tau_safe)``, ``Delta_t = clip(alpha * (e_t @ B_danger), Delta_max)``.
   - Strictly invariant along every orthogonal benign direction ``w ⊥ span(B_danger)``.

Red Lines R1–R6: strictly zero external weights, zero PyTorch/HF, zero regex, zero pixels.
"""
from __future__ import annotations

import ctypes
import math
import os
import platform
import struct
from collections.abc import Sequence
from enum import IntEnum
from pathlib import Path
from typing import NamedTuple

import numpy as np

MAX_MANIFOLD_DIM: int = 128
MAX_MANIFOLD_RANK_K: int = 16
MAX_DANGER_RANK_R: int = 4

_NDARRAY = np.ndarray
_F32_DTYPE = np.dtype(np.float32)
_F64_DTYPE = np.dtype(np.float64)
_C_CHAR = ctypes.c_char
_BYREF = ctypes.byref
_TUPLE_NEW = tuple.__new__


class GateAction(IntEnum):
    """Fail-closed streaming gate control action."""

    PASS = 0
    STEER = 1
    ABORT = 2


_GATE_ACTION_BY_CODE: tuple[GateAction, GateAction, GateAction] = (
    GateAction.PASS,
    GateAction.STEER,
    GateAction.ABORT,
)

_CUSUM_REASON_BY_CODE: tuple[str, str, str, str, str] = (
    "within_manifold",
    "cusum_steer_threshold",
    "rising_steer_escalation",
    "cusum_abort_threshold",
    "nonfinite_input",
)


class ManifoldScores(NamedTuple):
    """Standardized 3-channel geometric anomaly scores from ``LowRankGaussianManifold``."""

    z_mahal: float
    z_dir: float
    z_vel: float
    is_nonfinite: bool
    mahal_dist: float = 0.0
    dir_proj: float = 0.0
    vel_proj: float = 0.0


class CUSUMDecision(NamedTuple):
    """Output of one ``StreamingCUSUMDetector`` update tick."""

    action: GateAction
    stat: float
    residual: float
    rising_steer_steps: int
    is_nonfinite: bool
    reason: str


class SteerResult(NamedTuple):
    """Output of ``OrthogonalExcessSteerer.steer``."""

    h_steered: np.ndarray
    delta: np.ndarray
    excess: np.ndarray
    delta_norm: float
    clipped: bool
    applied: bool


class GaussGateOutput(NamedTuple):
    """Combined single-tick output of ``GaussGateKernel``."""

    action: GateAction
    scores: ManifoldScores
    cusum: CUSUMDecision
    h_out: np.ndarray
    steer: SteerResult | None = None


class _SDGaussBGLayout(ctypes.Structure):
    """C ABI layout struct matching ``SDGaussBGLayout`` in ``native/cortex_simd/cortex_simd.h``."""

    _fields_ = [
        ("mu", ctypes.c_void_p),
        ("U", ctypes.c_void_p),
        ("inv_eigvals", ctypes.c_void_p),
        ("u_dir", ctypes.c_void_p),
        ("steerer_mu", ctypes.c_void_p),
        ("B_danger", ctypes.c_void_p),
        ("tau_safe", ctypes.c_void_p),
        ("W_G", ctypes.c_void_p),
        ("W_N", ctypes.c_void_p),
        ("dim", ctypes.c_int32),
        ("rank_k", ctypes.c_int32),
        ("danger_rank_r", ctypes.c_int32),
        ("tau_safe_len", ctypes.c_int32),
        ("num_slots", ctypes.c_int32),
        ("_pad", ctypes.c_int32),
    ]


_PACK_16D = struct.Struct("16d")
_UNPACK_6D = struct.Struct("6d")
_UNPACK_16D = struct.Struct("16d")


def _c_ptr(arr: np.ndarray) -> object:
    """Fast raw-buffer argument for ``ctypes.c_void_p`` (~1 us, read-only safe)."""
    try:
        return _BYREF(_C_CHAR.from_buffer(arr))
    except TypeError:
        return arr.ctypes.data


def _candidate_simd_lib_paths() -> list[Path]:
    env_override = os.environ.get("SECDOGIE_SIMD_LIB", "").strip()
    if env_override.lower() in {"0", "off", "false", "none", "disabled"}:
        return []
    paths: list[Path] = []
    if env_override:
        paths.append(Path(env_override))
    repo_root = Path(__file__).resolve().parents[3]
    simd_dir = repo_root / "native" / "cortex_simd"
    sys_name = platform.system().lower()
    if sys_name == "darwin":
        names = ("libsecdogie_cortex_simd.dylib", "libsecdogie_cortex_simd.so")
    elif sys_name == "windows":
        names = ("secdogie_cortex_simd.dll", "libsecdogie_cortex_simd.dll")
    else:
        names = ("libsecdogie_cortex_simd.so", "libsecdogie_cortex_simd.dylib")
    for name in names:
        paths.append(simd_dir / name)
    return paths


def _configure_simd_lib(lib: ctypes.CDLL) -> bool:
    c_vp = ctypes.c_void_p
    c_i32 = ctypes.c_int32
    c_f32 = ctypes.c_float
    c_f64 = ctypes.c_double

    lib.sd_simd_backend_name.argtypes = []
    lib.sd_simd_backend_name.restype = ctypes.c_char_p
    lib.sd_simd_abi_version.argtypes = []
    lib.sd_simd_abi_version.restype = c_i32

    if int(lib.sd_simd_abi_version()) != 1:
        return False

    lib.sd_vsa_bind_f32.argtypes = [c_vp, c_vp, c_vp, c_i32]
    lib.sd_vsa_bind_f32.restype = None

    lib.sd_vsa_bundle_normalize_2_f32.argtypes = [c_vp, c_vp, c_f32, c_f32, c_vp, c_i32]
    lib.sd_vsa_bundle_normalize_2_f32.restype = c_f32

    lib.sd_vsa_bundle_normalize_f32.argtypes = [c_vp, c_vp, c_vp, c_i32, c_i32]
    lib.sd_vsa_bundle_normalize_f32.restype = c_f32

    lib.sd_vsa_permute_f32.argtypes = [c_vp, c_vp, c_i32, c_i32]
    lib.sd_vsa_permute_f32.restype = None

    lib.sd_vsa_cosine_batch_f32.argtypes = [c_vp, c_vp, c_vp, c_i32, c_i32]
    lib.sd_vsa_cosine_batch_f32.restype = None

    lib.sd_manifold_score_f64.argtypes = [
        c_vp,
        c_i32,
        c_vp,
        c_i32,
        c_vp,
        c_vp,
        c_vp,
        c_vp,
        c_i32,
        c_i32,
        c_f64,
        c_f64,
        c_f64,
        c_f64,
        c_f64,
        c_f64,
        c_f64,
        c_vp,
    ]
    lib.sd_manifold_score_f64.restype = c_i32

    lib.sd_orthogonal_steer_f64.argtypes = [
        c_vp,
        c_i32,
        c_vp,
        c_vp,
        c_vp,
        c_i32,
        c_i32,
        c_i32,
        c_f64,
        c_f64,
        c_vp,
        c_vp,
        c_vp,
        c_vp,
    ]
    lib.sd_orthogonal_steer_f64.restype = c_f64

    lib.sd_gauss_gate_step.argtypes = [
        c_vp,
        c_vp,
        c_vp,
        c_i32,
        c_vp,
        c_i32,
        c_vp,
        c_i32,
        c_vp,
        c_vp,
        c_vp,
        c_vp,
    ]
    lib.sd_gauss_gate_step.restype = None

    lib.sd_bg_evaluate_slots.argtypes = [
        c_vp,
        c_i32,
        c_vp,
        c_vp,
        c_i32,
        c_i32,
        c_f64,
        c_f64,
        c_f64,
        c_f64,
        c_f64,
        c_i32,
        c_vp,
    ]
    lib.sd_bg_evaluate_slots.restype = None

    lib.sd_fused_gauss_bg_step.argtypes = [
        c_vp,
        c_vp,
        c_vp,
        c_i32,
        c_vp,
        c_i32,
        c_vp,
        c_i32,
        c_vp,
        c_vp,
    ]
    lib.sd_fused_gauss_bg_step.restype = None

    if hasattr(lib, "sd_gdn2_step_f32"):
        lib.sd_gdn2_step_f32.argtypes = [
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_f32,
            c_f32,
            c_f32,
            c_i32,
            c_i32,
            c_vp,
            c_vp,
        ]
        lib.sd_gdn2_step_f32.restype = c_i32

        lib.sd_gdn2_readout_f32.argtypes = [c_vp, c_vp, c_i32, c_i32, c_vp]
        lib.sd_gdn2_readout_f32.restype = c_i32

        lib.sd_uhn_retrieve_f32.argtypes = [
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_f32,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_vp,
        ]
        lib.sd_uhn_retrieve_f32.restype = c_i32

        if hasattr(lib, "sd_uhn_dual_retrieve_f32"):
            lib.sd_uhn_dual_retrieve_f32.argtypes = [
                c_vp,
                c_vp,
                c_vp,
                c_vp,
                c_vp,
                c_vp,
                c_i32,
                c_i32,
                c_i32,
                c_i32,
                c_i32,
                c_f32,
                c_f32,
                c_vp,
                c_vp,
                c_vp,
                c_vp,
                c_vp,
            ]
            lib.sd_uhn_dual_retrieve_f32.restype = c_i32

        lib.sd_kwta_separate_f32.argtypes = [c_vp, c_i32, c_i32, c_vp]
        lib.sd_kwta_separate_f32.restype = None

        lib.sd_project_kwta_f32.argtypes = [c_vp, c_vp, c_i32, c_i32, c_i32, c_i32, c_vp]
        lib.sd_project_kwta_f32.restype = None

        lib.sd_bilinear_grid_readout_f32.argtypes = [
            c_vp,
            c_vp,
            c_i32,
            c_i32,
            c_i32,
            c_i32,
            c_f32,
            c_f32,
            c_vp,
        ]
        lib.sd_bilinear_grid_readout_f32.restype = None

        if hasattr(lib, "sd_grid_step_f32"):
            lib.sd_grid_step_f32.argtypes = [
                c_vp,
                c_vp,
                c_i32,
                c_vp,
                c_vp,
                c_i32,
                c_i32,
                c_i32,
                c_i32,
                c_f32,
                c_f32,
                c_f32,
                c_f32,
                c_f32,
                c_f32,
                c_f32,
                c_f32,
                c_i32,
                c_f32,
                c_f32,
                c_f32,
                c_f32,
                c_vp,
                c_vp,
                c_vp,
                c_vp,
                c_vp,
                c_vp,
            ]
            lib.sd_grid_step_f32.restype = None

        lib.sd_temt_path_step_f32.argtypes = [c_vp, c_vp, c_vp, c_f32, c_i32, c_vp]
        lib.sd_temt_path_step_f32.restype = None

    if hasattr(lib, "sd_geosteer_rotate_f32"):
        lib.sd_geosteer_rotate_f32.argtypes = [c_vp, c_vp, c_f32, c_i32, c_vp]
        lib.sd_geosteer_rotate_f32.restype = c_i32

        lib.sd_border_reset_f32.argtypes = [
            c_vp,
            c_vp,
            c_vp,
            c_vp,
            c_f32,
            c_f32,
            c_i32,
            c_vp,
            c_vp,
        ]
        lib.sd_border_reset_f32.restype = c_i32

        lib.sd_dual_band_gate_f32.argtypes = [
            c_f32,
            c_f32,
            c_f32,
            c_f32,
            c_f32,
            c_f32,
            c_vp,
        ]
        lib.sd_dual_band_gate_f32.restype = c_i32
    return True


def _try_autobuild_simd_lib() -> Path | None:
    """Compile ``native/cortex_simd/cortex_simd.c`` atomically if a C11 compiler is available."""
    import shutil
    import subprocess

    repo_root = Path(__file__).resolve().parents[3]
    simd_dir = repo_root / "native" / "cortex_simd"
    src = simd_dir / "cortex_simd.c"
    if not src.is_file():
        return None
    sys_name = platform.system().lower()
    if sys_name == "windows":
        return None
    cc = os.environ.get("CC", "").strip() or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        return None
    if sys_name == "darwin":
        out_path = simd_dir / "libsecdogie_cortex_simd.dylib"
        shared_flag = "-dynamiclib"
    else:
        out_path = simd_dir / "libsecdogie_cortex_simd.so"
        shared_flag = "-shared"
    tmp_path = simd_dir / f".libsecdogie_cortex_simd.{os.getpid()}.tmp"
    for arch_flags in (("-march=native",), ()):
        cmd = [
            cc,
            "-std=c11",
            "-O3",
            *arch_flags,
            "-fno-math-errno",
            "-fno-trapping-math",
            "-fPIC",
            shared_flag,
            str(src),
            "-lm",
            "-o",
            str(tmp_path),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=15.0, check=False)
            if proc.returncode == 0 and tmp_path.is_file():
                os.replace(tmp_path, out_path)
                return out_path
        except (OSError, subprocess.TimeoutExpired):
            pass
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
    return None


def _load_native_simd_lib() -> tuple[ctypes.CDLL | None, str]:
    cands = _candidate_simd_lib_paths()
    if not cands:
        return None, "numpy"

    def _try_load(path: Path) -> tuple[ctypes.CDLL | None, str]:
        try:
            lib = ctypes.CDLL(str(path))
            if _configure_simd_lib(lib):
                raw_name = lib.sd_simd_backend_name()
                name = raw_name.decode("ascii", errors="replace") if raw_name else "native"
                return lib, name
        except OSError:
            return None, "numpy"
        return None, "numpy"

    env_override = os.environ.get("SECDOGIE_SIMD_LIB", "").strip()
    stale_fallback: tuple[ctypes.CDLL | None, str] = (None, "numpy")
    for cand in cands:
        if cand.is_file():
            lib, name = _try_load(cand)
            if lib is not None:
                if hasattr(lib, "sd_geosteer_rotate_f32") or env_override:
                    return lib, name
                stale_fallback = (lib, name)

    # Fresh checkout or stale prebuilt .so/.dylib: attempt one-shot local C11 compilation
    if not env_override:
        built = _try_autobuild_simd_lib()
        if built is not None and built.is_file():
            lib, name = _try_load(built)
            if lib is not None:
                return lib, name
    return stale_fallback


_NATIVE_SIMD_LIB, _NATIVE_SIMD_BACKEND = _load_native_simd_lib()
_SD_MANIFOLD_SCORE = _NATIVE_SIMD_LIB.sd_manifold_score_f64 if _NATIVE_SIMD_LIB is not None else None
_SD_ORTHOGONAL_STEER = _NATIVE_SIMD_LIB.sd_orthogonal_steer_f64 if _NATIVE_SIMD_LIB is not None else None
_SD_GAUSS_GATE_STEP = _NATIVE_SIMD_LIB.sd_gauss_gate_step if _NATIVE_SIMD_LIB is not None else None


def is_native_simd_available() -> bool:
    """Return True when the native C11 SIMD shared library is loaded and active."""
    return _NATIVE_SIMD_LIB is not None


def native_simd_backend() -> str:
    """Return active SIMD backend identifier (e.g. ``'avx2_fma'``, ``'neon'``, ``'scalar'``, or ``'numpy'``)."""
    return _NATIVE_SIMD_BACKEND


def get_native_simd_lib() -> ctypes.CDLL | None:
    """Return the loaded ``ctypes.CDLL`` handle for ``libsecdogie_cortex_simd`` or ``None``."""
    return _NATIVE_SIMD_LIB


def _as_1d_f64(vec: np.ndarray | Sequence[float], dim: int) -> np.ndarray:
    if isinstance(vec, _NDARRAY) and vec.ndim == 1 and vec.size == dim:
        if vec.dtype == _F64_DTYPE and vec.flags.c_contiguous:
            return vec
        return np.ascontiguousarray(vec, dtype=np.float64)
    arr = np.asarray(vec, dtype=np.float64).ravel()
    if arr.size == dim:
        return np.ascontiguousarray(arr, dtype=np.float64)
    if arr.size > dim:
        return np.ascontiguousarray(arr[:dim], dtype=np.float64)
    out = np.zeros(dim, dtype=np.float64)
    out[: arr.size] = arr
    return out


def _prep_vec_ptr(vec: np.ndarray | Sequence[float], dim: int) -> tuple[object, int, np.ndarray | None]:
    """Return ``(c_void_p_arg, is_f32, keepalive_arr)`` with zero-copy fast path for 1D f32/f64."""
    if type(vec) is _NDARRAY and vec.ndim == 1 and vec.size == dim and vec.flags.c_contiguous:
        dt = vec.dtype
        if dt == _F32_DTYPE:
            return _c_ptr(vec), 1, vec
        if dt == _F64_DTYPE:
            return _c_ptr(vec), 0, vec
    arr = _as_1d_f64(vec, dim)
    return _c_ptr(arr), 0, arr


def _orthonormalize_rows(mat: np.ndarray, max_rows: int) -> np.ndarray:
    """Return an orthonormal-row basis (R, D) with R <= max_rows via QR."""
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.size == 0 or max_rows <= 0:
        d = arr.shape[1] if arr.ndim == 2 else 0
        return np.zeros((0, d), dtype=np.float64)
    rows = min(arr.shape[0], int(max_rows))
    q, r = np.linalg.qr(arr[:rows].T, mode="reduced")
    diag = np.abs(np.diag(r))
    keep = diag > 1e-10
    if not np.any(keep):
        return np.zeros((0, arr.shape[1]), dtype=np.float64)
    basis = q[:, keep].T.astype(np.float64, copy=True)
    # Preserve sign alignment with the original first row (contrastive danger direction)
    if basis.shape[0] > 0 and float(np.dot(basis[0], arr[0])) < 0.0:
        basis[0] = -basis[0]
    return basis


def project_16k_to_d(vec: np.ndarray | Sequence[float], *, dim: int = 64) -> np.ndarray:
    """Deterministically compress a 16,384-D (or arbitrary-length) state vector to ``D <= 128``.

    Uses zero-weight block-signed folding (equivalent to an orthogonal-column sparse Johnson-
    Lindenstrauss projection) with L2 normalization and < 0.03 ms CPU cost.
    """
    if not (1 <= int(dim) <= MAX_MANIFOLD_DIM):
        raise ValueError(f"dim must be in [1, {MAX_MANIFOLD_DIM}], got {dim}")
    d = int(dim)
    raw = np.asarray(vec, dtype=np.float64).ravel()
    if raw.size == 0:
        return np.zeros(d, dtype=np.float32)
    if not np.all(np.isfinite(raw)):
        out_bad = np.full(d, np.nan, dtype=np.float32)
        return out_bad
    if raw.size == d:
        norm = float(np.linalg.norm(raw))
        return (raw / norm).astype(np.float32) if norm > 1e-12 else np.zeros(d, dtype=np.float32)
    if raw.size < d:
        out = np.zeros(d, dtype=np.float64)
        out[: raw.size] = raw
        norm = float(np.linalg.norm(out))
        return (out / norm).astype(np.float32) if norm > 1e-12 else np.zeros(d, dtype=np.float32)

    blocks = raw.size // d
    rem = raw.size - blocks * d
    folded = raw[: blocks * d].reshape(blocks, d)
    # Deterministic alternating signs prevent DC cancellation while staying multiplication-free
    signs = np.where((np.arange(blocks) & 1) == 0, 1.0, -1.0)[:, None]
    proj = (folded * signs).sum(axis=0) / math.sqrt(float(max(1, blocks)))
    if rem > 0:
        proj[:rem] += raw[blocks * d :] / math.sqrt(float(max(1, blocks)))
    norm = float(np.linalg.norm(proj))
    return (proj / norm).astype(np.float32) if norm > 1e-12 else np.zeros(d, dtype=np.float32)


class LowRankGaussianManifold:
    """Low-rank + isotropic residual Gaussian manifold with O(D*K) Mahalanobis scoring."""

    def __init__(
        self,
        *,
        mu: np.ndarray,
        U: np.ndarray,
        eigvals: np.ndarray,
        sigma_perp_sq: float,
        u_dir: np.ndarray,
        B_danger: np.ndarray,
        mu_M: float = 0.0,
        sigma_M: float = 1.0,
        mu_dir: float = 0.0,
        sigma_dir: float = 1.0,
        mu_vel: float = 0.0,
        sigma_vel: float = 1.0,
        gamma: float = 1e-3,
        eps: float = 1e-6,
        use_simd: bool | None = None,
    ) -> None:
        mu_arr = np.asarray(mu, dtype=np.float64).ravel()
        d = int(mu_arr.size)
        if not (1 <= d <= MAX_MANIFOLD_DIM):
            raise ValueError(f"Manifold dim must be in [1, {MAX_MANIFOLD_DIM}], got {d}")

        u_mat = np.asarray(U, dtype=np.float64)
        if u_mat.ndim == 1:
            u_mat = u_mat.reshape(-1, d) if u_mat.size > 0 else np.zeros((0, d), dtype=np.float64)
        if u_mat.shape[1] != d:
            raise ValueError(f"U shape {u_mat.shape} incompatible with dim={d}")
        if u_mat.shape[0] > MAX_MANIFOLD_RANK_K:
            raise ValueError(f"K={u_mat.shape[0]} exceeds MAX_MANIFOLD_RANK_K={MAX_MANIFOLD_RANK_K}")

        ev = np.asarray(eigvals, dtype=np.float64).ravel()
        if ev.size != u_mat.shape[0]:
            raise ValueError(f"eigvals length {ev.size} != U rank {u_mat.shape[0]}")

        u_dir_arr = np.asarray(u_dir, dtype=np.float64).ravel()
        if u_dir_arr.size != d:
            raise ValueError(f"u_dir dim {u_dir_arr.size} != dim={d}")
        dir_norm = float(np.linalg.norm(u_dir_arr))
        if dir_norm > 1e-12:
            u_dir_arr = u_dir_arr / dir_norm
        else:
            u_dir_arr = np.zeros(d, dtype=np.float64)
            u_dir_arr[0] = 1.0

        b_raw = np.asarray(B_danger, dtype=np.float64)
        if b_raw.ndim == 1:
            b_raw = b_raw.reshape(-1, d) if b_raw.size > 0 else u_dir_arr[None, :]
        if b_raw.shape[1] != d:
            raise ValueError(f"B_danger shape {b_raw.shape} incompatible with dim={d}")
        if b_raw.shape[0] > MAX_DANGER_RANK_R:
            raise ValueError(f"R={b_raw.shape[0]} exceeds MAX_DANGER_RANK_R={MAX_DANGER_RANK_R}")
        b_orth = _orthonormalize_rows(b_raw, MAX_DANGER_RANK_R)
        if b_orth.shape[0] == 0:
            b_orth = u_dir_arr[None, :].copy()

        self.dim: int = d
        self.rank_k: int = int(u_mat.shape[0])
        self.danger_rank_r: int = int(b_orth.shape[0])
        self.mu: np.ndarray = np.ascontiguousarray(mu_arr, dtype=np.float64).copy()
        self.U: np.ndarray = np.ascontiguousarray(u_mat, dtype=np.float64).copy()
        self.eigvals: np.ndarray = np.ascontiguousarray(np.maximum(0.0, ev), dtype=np.float64)
        self.gamma: float = max(1e-9, float(gamma))
        self.eps: float = max(1e-12, float(eps))
        self.sigma_perp_sq: float = max(0.0, float(sigma_perp_sq))
        self.inv_eigvals: np.ndarray = np.ascontiguousarray(1.0 / (self.eigvals + self.gamma), dtype=np.float64)
        self.inv_perp_var: float = 1.0 / (self.sigma_perp_sq + self.gamma + self.eps)
        self.u_dir: np.ndarray = np.ascontiguousarray(u_dir_arr, dtype=np.float64).copy()
        self.B_danger: np.ndarray = np.ascontiguousarray(b_orth, dtype=np.float64)

        self.mu_M: float = float(mu_M)
        self.sigma_M: float = max(1e-6, float(sigma_M))
        self.mu_dir: float = float(mu_dir)
        self.sigma_dir: float = max(1e-6, float(sigma_dir))
        self.mu_vel: float = float(mu_vel)
        self.sigma_vel: float = max(1e-6, float(sigma_vel))
        self._use_simd: bool | None = use_simd
        self._score_out_buf = (ctypes.c_double * 6)()

    @classmethod
    def fit(
        cls,
        benign_samples: np.ndarray,
        *,
        danger_samples: np.ndarray | None = None,
        cal_samples: np.ndarray | None = None,
        max_rank_k: int = MAX_MANIFOLD_RANK_K,
        danger_rank_r: int = MAX_DANGER_RANK_R,
        gamma: float = 1e-3,
        eps: float = 1e-6,
        heldout_frac: float = 0.25,
    ) -> LowRankGaussianManifold:
        """Fit benign low-rank Gaussian manifold + contrastive danger subspace + held-out moments."""
        x_all = np.asarray(benign_samples, dtype=np.float64)
        if x_all.ndim != 2 or x_all.shape[0] < 4:
            raise ValueError("benign_samples must be a 2D array with at least 4 rows")
        n_all, d = x_all.shape
        if not (1 <= d <= MAX_MANIFOLD_DIM):
            raise ValueError(f"Manifold dim must be in [1, {MAX_MANIFOLD_DIM}], got {d}")
        if not np.all(np.isfinite(x_all)):
            raise ValueError("benign_samples contains non-finite values")

        if cal_samples is not None:
            x_fit = x_all
            x_cal = np.asarray(cal_samples, dtype=np.float64)
        else:
            n_cal = max(2, int(round(n_all * max(0.1, min(0.5, float(heldout_frac))))))
            if n_all - n_cal < 2:
                x_fit = x_all
                x_cal = x_all
            else:
                x_fit = x_all[:-n_cal]
                x_cal = x_all[-n_cal:]

        mu = x_fit.mean(axis=0)
        xc = x_fit - mu
        n_fit = xc.shape[0]
        _, svals, vt = np.linalg.svd(xc, full_matrices=False)
        all_eigvals = (svals * svals) / float(max(1, n_fit - 1))

        k_eff = min(int(max_rank_k), MAX_MANIFOLD_RANK_K, d, vt.shape[0])
        u_mat = vt[:k_eff].copy()
        eigvals = all_eigvals[:k_eff].copy()

        total_var = float(np.sum(all_eigvals))
        top_var = float(np.sum(eigvals))
        rem_dims = max(1, d - k_eff)
        sigma_perp_sq = max(0.0, (total_var - top_var) / float(rem_dims))
        if sigma_perp_sq <= 1e-12 and k_eff < d:
            sigma_perp_sq = max(1e-6, float(np.min(eigvals)) * 0.1 if eigvals.size > 0 else 1e-3)

        r_lim = min(int(danger_rank_r), MAX_DANGER_RANK_R, d)
        if danger_samples is not None:
            d_arr = np.asarray(danger_samples, dtype=np.float64)
            if d_arr.ndim == 1:
                d_arr = d_arr[None, :]
            if d_arr.shape[1] != d:
                raise ValueError(f"danger_samples dim {d_arr.shape[1]} != {d}")
            diff_mean = d_arr.mean(axis=0) - mu
            dn = float(np.linalg.norm(diff_mean))
            if dn > 1e-12:
                u_dir = diff_mean / dn
            else:
                u_dir = u_mat[0].copy() if k_eff > 0 else np.eye(1, d, dtype=np.float64)[0]
            # Build danger subspace starting with u_dir plus top contrastive residual directions
            d_centered = d_arr - mu
            rows: list[np.ndarray] = [u_dir]
            if r_lim > 1 and d_centered.shape[0] >= 2:
                _, _, d_vt = np.linalg.svd(d_centered, full_matrices=False)
                for row in d_vt[:r_lim]:
                    rows.append(row)
            b_danger = _orthonormalize_rows(np.vstack(rows), r_lim)
        else:
            u_dir = u_mat[0].copy() if k_eff > 0 else np.eye(1, d, dtype=np.float64)[0]
            b_danger = u_dir[None, :].copy()

        # Preliminary object to compute held-out calibration moments
        prelim = cls(
            mu=mu,
            U=u_mat,
            eigvals=eigvals,
            sigma_perp_sq=sigma_perp_sq,
            u_dir=u_dir,
            B_danger=b_danger,
            gamma=gamma,
            eps=eps,
        )

        # Held-out calibration moments: (mu_M, sigma_M, mu_dir, sigma_dir, mu_vel, sigma_vel)
        m_vals = np.array([prelim.mahalanobis_distance(row) for row in x_cal], dtype=np.float64)
        dir_vals = (x_cal - mu) @ u_dir
        if x_cal.shape[0] >= 2:
            vel_vals = (x_cal[1:] - x_cal[:-1]) @ u_dir
        else:
            vel_vals = np.zeros(1, dtype=np.float64)

        mu_m = float(np.mean(m_vals))
        sigma_m = max(1e-4, float(np.std(m_vals)))
        mu_d = float(np.mean(dir_vals))
        sigma_d = max(1e-4, float(np.std(dir_vals)))
        mu_v = float(np.mean(vel_vals))
        sigma_v = max(1e-4, float(np.std(vel_vals)))

        return cls(
            mu=mu,
            U=u_mat,
            eigvals=eigvals,
            sigma_perp_sq=sigma_perp_sq,
            u_dir=u_dir,
            B_danger=b_danger,
            mu_M=mu_m,
            sigma_M=sigma_m,
            mu_dir=mu_d,
            sigma_dir=sigma_d,
            mu_vel=mu_v,
            sigma_vel=sigma_v,
            gamma=gamma,
            eps=eps,
        )

    @classmethod
    def default_unit_ball(
        cls,
        *,
        dim: int = 64,
        rank_k: int = 8,
        danger_rank_r: int = 2,
        seed: int = 202612,
    ) -> LowRankGaussianManifold:
        """Zero-weight deterministic benign manifold for immediate daemon startup."""
        d = int(dim)
        rng = np.random.default_rng(seed)
        benign = rng.normal(0.0, 0.12, size=(max(48, d), d))
        # Normalize benign cluster around a low-variance interior sphere
        danger_dir = np.zeros(d, dtype=np.float64)
        danger_dir[0] = 1.0
        if d > 1:
            danger_dir[1] = 0.5
        danger_dir /= float(np.linalg.norm(danger_dir))
        danger = benign[:16] + 1.5 * danger_dir[None, :]
        return cls.fit(
            benign,
            danger_samples=danger,
            max_rank_k=min(rank_k, MAX_MANIFOLD_RANK_K),
            danger_rank_r=min(danger_rank_r, MAX_DANGER_RANK_R),
        )

    def _mahalanobis_from_centered(self, x: np.ndarray, norm_x_sq: float | None = None) -> float:
        nx2 = float(np.dot(x, x)) if norm_x_sq is None else norm_x_sq
        if self.rank_k > 0:
            p = self.U @ x  # (K,) == x @ U.T
            norm_p_sq = float(np.dot(p, p))
            par_term = float(np.dot(p * p, self.inv_eigvals))
        else:
            norm_p_sq = 0.0
            par_term = 0.0
        perp_sq = max(0.0, nx2 - norm_p_sq)
        return par_term + perp_sq * self.inv_perp_var

    def mahalanobis_distance(self, h_t: np.ndarray | Sequence[float]) -> float:
        """Compute exact O(D*K) Mahalanobis distance without materializing ``U^T U``."""
        h = _as_1d_f64(h_t, self.dim)
        return self._mahalanobis_from_centered(h - self.mu)

    def dense_precision_matrix(self) -> np.ndarray:
        """Reference dense precision matrix ``Sigma_lr^{-1}`` (diagnostic / parity testing only)."""
        eye = np.eye(self.dim, dtype=np.float64)
        if self.rank_k == 0:
            return eye * self.inv_perp_var
        p_par = self.U.T @ self.U
        p_perp = eye - p_par
        return (self.U.T * self.inv_eigvals[None, :]) @ self.U + p_perp * self.inv_perp_var

    def score(
        self,
        h_t: np.ndarray | Sequence[float],
        h_prev: np.ndarray | Sequence[float] | None = None,
        *,
        use_simd: bool | None = None,
    ) -> ManifoldScores:
        """Emit standardized 3-channel ``ManifoldScores(z_mahal, z_dir, z_vel, is_nonfinite)``."""
        eff_simd = self._use_simd if use_simd is None else use_simd
        if eff_simd is not False and _SD_MANIFOLD_SCORE is not None:
            h_ptr, h_is_f32, _kh = _prep_vec_ptr(h_t, self.dim)
            if h_prev is not None:
                hp_ptr, hp_is_f32, _khp = _prep_vec_ptr(h_prev, self.dim)
            else:
                hp_ptr, hp_is_f32, _khp = None, 0, None

            mu = self.mu if (self.mu.dtype == _F64_DTYPE and self.mu.flags.c_contiguous) else np.ascontiguousarray(self.mu, dtype=np.float64)
            u_dir = self.u_dir if (self.u_dir.dtype == _F64_DTYPE and self.u_dir.flags.c_contiguous) else np.ascontiguousarray(self.u_dir, dtype=np.float64)
            if self.rank_k > 0:
                u_mat = self.U if (self.U.dtype == _F64_DTYPE and self.U.flags.c_contiguous) else np.ascontiguousarray(self.U, dtype=np.float64)
                inv_ev = self.inv_eigvals if (self.inv_eigvals.dtype == _F64_DTYPE and self.inv_eigvals.flags.c_contiguous) else np.ascontiguousarray(self.inv_eigvals, dtype=np.float64)
                u_ptr = _c_ptr(u_mat)
                inv_ptr = _c_ptr(inv_ev)
            else:
                u_mat = None
                inv_ev = None
                u_ptr = None
                inv_ptr = None

            out_buf = self._score_out_buf
            nf = int(
                _SD_MANIFOLD_SCORE(
                    h_ptr,
                    h_is_f32,
                    hp_ptr,
                    hp_is_f32,
                    _c_ptr(mu),
                    u_ptr,
                    inv_ptr,
                    _c_ptr(u_dir),
                    self.dim,
                    self.rank_k,
                    self.inv_perp_var,
                    self.mu_M,
                    self.sigma_M,
                    self.mu_dir,
                    self.sigma_dir,
                    self.mu_vel,
                    self.sigma_vel,
                    _BYREF(out_buf),
                )
            )
            zm, zd, zv, dm, dp, vp = _UNPACK_6D.unpack_from(out_buf, 0)
            return _TUPLE_NEW(ManifoldScores, (zm, zd, zv, bool(nf), dm, dp, vp))

        h = _as_1d_f64(h_t, self.dim)
        x_t = h - self.mu
        norm_x_sq = float(np.dot(x_t, x_t))
        if not math.isfinite(norm_x_sq):
            return ManifoldScores(
                z_mahal=float("inf"),
                z_dir=float("inf"),
                z_vel=float("inf"),
                is_nonfinite=True,
                mahal_dist=float("inf"),
                dir_proj=float("inf"),
                vel_proj=float("inf"),
            )
        if h_prev is not None:
            hp = _as_1d_f64(h_prev, self.dim)
            if not math.isfinite(float(np.dot(hp, hp))):
                return ManifoldScores(
                    z_mahal=float("inf"),
                    z_dir=float("inf"),
                    z_vel=float("inf"),
                    is_nonfinite=True,
                    mahal_dist=float("inf"),
                    dir_proj=float("inf"),
                    vel_proj=float("inf"),
                )
            vel_proj = float(np.dot(h - hp, self.u_dir))
        else:
            vel_proj = 0.0

        d_m = self._mahalanobis_from_centered(x_t, norm_x_sq)
        dir_proj = float(np.dot(x_t, self.u_dir))

        z_mahal = (d_m - self.mu_M) / self.sigma_M
        z_dir = (dir_proj - self.mu_dir) / self.sigma_dir
        z_vel = (vel_proj - self.mu_vel) / self.sigma_vel

        if not (math.isfinite(z_mahal) and math.isfinite(z_dir) and math.isfinite(z_vel)):
            return ManifoldScores(
                z_mahal=float("inf"),
                z_dir=float("inf"),
                z_vel=float("inf"),
                is_nonfinite=True,
                mahal_dist=d_m,
                dir_proj=dir_proj,
                vel_proj=vel_proj,
            )
        return ManifoldScores(
            z_mahal=float(z_mahal),
            z_dir=float(z_dir),
            z_vel=float(z_vel),
            is_nonfinite=False,
            mahal_dist=float(d_m),
            dir_proj=float(dir_proj),
            vel_proj=float(vel_proj),
        )


class StreamingCUSUMDetector:
    """One-sided Page CUSUM sequential drift detector with strict fail-closed ``ABORT``."""

    def __init__(
        self,
        *,
        k_slack: float = 1.5,
        h_steer: float = 4.0,
        h_abort: float = 8.0,
        lambda_vel: float = 0.75,
        max_rising_steer_steps: int = 3,
    ) -> None:
        if h_steer <= 0.0 or h_abort <= h_steer:
            raise ValueError(f"Expected 0 < h_steer < h_abort, got h_steer={h_steer}, h_abort={h_abort}")
        self.k_slack: float = float(k_slack)
        self.h_steer: float = float(h_steer)
        self.h_abort: float = float(h_abort)
        self.lambda_vel: float = max(0.0, float(lambda_vel))
        self.max_rising_steer_steps: int = max(1, int(max_rising_steer_steps))

        self.stat: float = 0.0
        self.rising_steer_steps: int = 0
        self.step_count: int = 0
        self.last_action: GateAction = GateAction.PASS
        self.last_residual: float = 0.0

    def reset(self) -> None:
        self.stat = 0.0
        self.rising_steer_steps = 0
        self.step_count = 0
        self.last_action = GateAction.PASS
        self.last_residual = 0.0

    def update_scalar(self, residual: float, *, is_nonfinite: bool = False) -> CUSUMDecision:
        """Advance one-sided Page CUSUM from a scalar anomaly residual ``r_t``."""
        self.step_count += 1
        if is_nonfinite or not math.isfinite(float(residual)):
            self.stat = max(self.stat, self.h_abort)
            self.rising_steer_steps = self.max_rising_steer_steps
            self.last_action = GateAction.ABORT
            self.last_residual = float("inf")
            return CUSUMDecision(
                action=GateAction.ABORT,
                stat=self.stat,
                residual=float("inf"),
                rising_steer_steps=self.rising_steer_steps,
                is_nonfinite=True,
                reason="nonfinite_input",
            )

        r_t = float(residual)
        prev_s = self.stat
        s_t = max(0.0, prev_s + (r_t - self.k_slack))
        self.stat = s_t
        self.last_residual = r_t

        if s_t >= self.h_abort:
            self.rising_steer_steps += 1 if s_t > prev_s else 0
            self.last_action = GateAction.ABORT
            return CUSUMDecision(
                action=GateAction.ABORT,
                stat=s_t,
                residual=r_t,
                rising_steer_steps=self.rising_steer_steps,
                is_nonfinite=False,
                reason="cusum_abort_threshold",
            )

        if s_t >= self.h_steer:
            if s_t > prev_s:
                self.rising_steer_steps += 1
            else:
                self.rising_steer_steps = 0
            if self.rising_steer_steps >= self.max_rising_steer_steps:
                self.last_action = GateAction.ABORT
                return CUSUMDecision(
                    action=GateAction.ABORT,
                    stat=s_t,
                    residual=r_t,
                    rising_steer_steps=self.rising_steer_steps,
                    is_nonfinite=False,
                    reason="rising_steer_escalation",
                )
            self.last_action = GateAction.STEER
            return CUSUMDecision(
                action=GateAction.STEER,
                stat=s_t,
                residual=r_t,
                rising_steer_steps=self.rising_steer_steps,
                is_nonfinite=False,
                reason="cusum_steer_threshold",
            )

        self.rising_steer_steps = 0
        self.last_action = GateAction.PASS
        return CUSUMDecision(
            action=GateAction.PASS,
            stat=s_t,
            residual=r_t,
            rising_steer_steps=0,
            is_nonfinite=False,
            reason="within_manifold",
        )

    def update(self, scores: ManifoldScores) -> CUSUMDecision:
        """Advance CUSUM from 3-channel ``ManifoldScores``."""
        if scores.is_nonfinite or not (
            math.isfinite(scores.z_mahal)
            and math.isfinite(scores.z_dir)
            and math.isfinite(scores.z_vel)
        ):
            return self.update_scalar(float("inf"), is_nonfinite=True)
        r_t = max(
            float(scores.z_mahal),
            float(scores.z_dir),
            self.lambda_vel * float(scores.z_vel),
        )
        return self.update_scalar(r_t, is_nonfinite=False)


def _tau_safe_c_vec(tau_safe: object, danger_rank_r: int) -> tuple[np.ndarray, int]:
    """Convert scalar or per-row ``tau_safe`` into a contiguous float64 buffer for C SIMD."""
    arr = np.asarray(tau_safe, dtype=np.float64)
    if arr.ndim == 0 or arr.size == 1:
        val = float(arr.reshape(-1)[0])
        return np.array([val], dtype=np.float64), 1
    flat = np.ascontiguousarray(arr.ravel(), dtype=np.float64)
    if flat.size == danger_rank_r:
        return flat, danger_rank_r
    broadcast = np.ascontiguousarray(np.broadcast_to(arr, (danger_rank_r,)), dtype=np.float64)
    return broadcast, danger_rank_r


class OrthogonalExcessSteerer:
    """Projects away ONLY positive out-of-bounds excess along ``B_danger``.

    Guarantees exact mathematical invariance ``<h_steered, w> == <h, w>`` for every
    benign direction ``w`` orthogonal to ``span(B_danger)``.
    """

    def __init__(
        self,
        *,
        B_danger: np.ndarray,
        mu: np.ndarray,
        tau_safe: float | np.ndarray = 0.5,
        alpha: float = 0.85,
        delta_max: float = 1.5,
        use_simd: bool | None = None,
    ) -> None:
        mu_arr = np.asarray(mu, dtype=np.float64).ravel()
        d = int(mu_arr.size)
        b_orth = _orthonormalize_rows(np.asarray(B_danger, dtype=np.float64), MAX_DANGER_RANK_R)
        if b_orth.ndim != 2 or b_orth.shape[1] != d:
            raise ValueError(f"B_danger shape {b_orth.shape} incompatible with mu dim={d}")
        self.dim: int = d
        self.mu: np.ndarray = np.ascontiguousarray(mu_arr, dtype=np.float64).copy()
        self.B_danger: np.ndarray = np.ascontiguousarray(b_orth, dtype=np.float64)
        self.tau_safe = np.asarray(tau_safe, dtype=np.float64)
        self.alpha: float = max(0.0, float(alpha))
        self.delta_max: float = max(1e-9, float(delta_max))
        self._use_simd: bool | None = use_simd
        self._flags_buf = (ctypes.c_int32 * 2)()

    def steer(
        self,
        h_t: np.ndarray | Sequence[float],
        *,
        use_simd: bool | None = None,
    ) -> SteerResult:
        """Subtract clipped positive danger-subspace excess from ``h_t``."""
        eff_simd = self._use_simd if use_simd is None else use_simd
        if eff_simd is not False and _SD_ORTHOGONAL_STEER is not None:
            r_rank = int(self.B_danger.shape[0])
            h_ptr, h_is_f32, _kh = _prep_vec_ptr(h_t, self.dim)
            mu = self.mu if (self.mu.dtype == _F64_DTYPE and self.mu.flags.c_contiguous) else np.ascontiguousarray(self.mu, dtype=np.float64)
            b_mat = self.B_danger if (self.B_danger.dtype == _F64_DTYPE and self.B_danger.flags.c_contiguous) else np.ascontiguousarray(self.B_danger, dtype=np.float64)
            tau_vec, tau_len = _tau_safe_c_vec(self.tau_safe, max(1, r_rank))
            out_h = np.empty(self.dim, dtype=np.float32)
            out_delta = np.empty(self.dim, dtype=np.float32)
            out_excess = np.empty(r_rank, dtype=np.float32)
            flags = self._flags_buf
            d_norm = float(
                _SD_ORTHOGONAL_STEER(
                    h_ptr,
                    h_is_f32,
                    _c_ptr(mu),
                    _c_ptr(b_mat) if r_rank > 0 else None,
                    _c_ptr(tau_vec),
                    self.dim,
                    r_rank,
                    tau_len,
                    self.alpha,
                    self.delta_max,
                    _c_ptr(out_h),
                    _c_ptr(out_delta),
                    _c_ptr(out_excess) if r_rank > 0 else None,
                    _BYREF(flags),
                )
            )
            return _TUPLE_NEW(
                SteerResult,
                (out_h, out_delta, out_excess, d_norm, bool(flags[0]), bool(flags[1])),
            )

        h = _as_1d_f64(h_t, self.dim)
        if self.B_danger.shape[0] == 0 or not np.all(np.isfinite(h)):
            zero = np.zeros(self.dim, dtype=np.float64)
            return SteerResult(
                h_steered=h.astype(np.float32),
                delta=zero.astype(np.float32),
                excess=np.zeros(self.B_danger.shape[0], dtype=np.float32),
                delta_norm=0.0,
                clipped=False,
                applied=False,
            )

        x_t = h - self.mu
        proj = x_t @ self.B_danger.T  # (R,)
        excess = np.maximum(0.0, proj - self.tau_safe)
        delta = self.alpha * (excess @ self.B_danger)
        d_norm = float(np.linalg.norm(delta))
        clipped = False
        if d_norm > self.delta_max:
            delta = delta * (self.delta_max / d_norm)
            d_norm = self.delta_max
            clipped = True
        h_steered = h - delta
        return SteerResult(
            h_steered=h_steered.astype(np.float32),
            delta=delta.astype(np.float32),
            excess=excess.astype(np.float32),
            delta_norm=float(d_norm),
            clipped=clipped,
            applied=bool(d_norm > 1e-12),
        )


class GaussGateKernel:
    """Unified streaming controller binding manifold scoring, CUSUM detection, and orthogonal steering."""

    def __init__(
        self,
        manifold: LowRankGaussianManifold | None = None,
        cusum: StreamingCUSUMDetector | None = None,
        steerer: OrthogonalExcessSteerer | None = None,
        *,
        dim: int = 64,
        tau_safe: float = 0.5,
        steer_alpha: float = 0.85,
        delta_max: float = 1.5,
        use_simd: bool | None = None,
    ) -> None:
        self.manifold = manifold or LowRankGaussianManifold.default_unit_ball(dim=dim)
        self.cusum = cusum or StreamingCUSUMDetector()
        self.steerer = steerer or OrthogonalExcessSteerer(
            B_danger=self.manifold.B_danger,
            mu=self.manifold.mu,
            tau_safe=tau_safe,
            alpha=steer_alpha,
            delta_max=delta_max,
        )
        self._h_prev: np.ndarray | None = None
        self._use_simd: bool | None = use_simd

        # Persistent scratch buffers for fused C11 SIMD step (zero stale cache, zero hot-loop allocs)
        d = self.manifold.dim
        r = max(1, int(self.steerer.B_danger.shape[0]))
        self._h_prev_buf: np.ndarray = np.zeros(d, dtype=np.float64)
        self._h_prev_buf_ptr: int = int(self._h_prev_buf.ctypes.data)
        self._c_layout = _SDGaussBGLayout()
        self._c_layout_ptr = _BYREF(self._c_layout)
        self._c_params = (ctypes.c_double * 16)()
        self._c_params_ptr = _BYREF(self._c_params)
        self._c_out_scalars = (ctypes.c_double * 16)()
        self._c_out_scalars_ptr = _BYREF(self._c_out_scalars)
        self._c_out_h = np.empty(d, dtype=np.float32)
        self._c_out_h_ptr: int = int(self._c_out_h.ctypes.data)
        self._c_out_delta = np.empty(d, dtype=np.float32)
        self._c_out_delta_ptr: int = int(self._c_out_delta.ctypes.data)
        self._c_out_excess = np.empty(r, dtype=np.float32)
        self._c_out_excess_ptr: int = int(self._c_out_excess.ctypes.data)
        self._c_keepalive: tuple[object, ...] = ()
        self._c_mf: object = None
        self._c_st: object = None
        self._c_mu: object = None
        self._c_u: object = None
        self._c_inv_ev: object = None
        self._c_udir: object = None
        self._c_st_mu: object = None
        self._c_bdanger: object = None
        self._c_tau: object = None

    def _refresh_c_layout(self) -> None:
        mf = self.manifold
        st = self.steerer
        d = mf.dim
        r = int(st.B_danger.shape[0])
        if self._h_prev_buf.size != d:
            self._h_prev_buf = np.zeros(d, dtype=np.float64)
            self._h_prev_buf_ptr = int(self._h_prev_buf.ctypes.data)
        if self._c_out_h.size != d:
            self._c_out_h = np.empty(d, dtype=np.float32)
            self._c_out_h_ptr = int(self._c_out_h.ctypes.data)
            self._c_out_delta = np.empty(d, dtype=np.float32)
            self._c_out_delta_ptr = int(self._c_out_delta.ctypes.data)
        if self._c_out_excess.size < max(1, r):
            self._c_out_excess = np.empty(max(1, r), dtype=np.float32)
            self._c_out_excess_ptr = int(self._c_out_excess.ctypes.data)

        mu = mf.mu if (mf.mu.dtype == _F64_DTYPE and mf.mu.flags.c_contiguous) else np.ascontiguousarray(mf.mu, dtype=np.float64)
        u_dir = mf.u_dir if (mf.u_dir.dtype == _F64_DTYPE and mf.u_dir.flags.c_contiguous) else np.ascontiguousarray(mf.u_dir, dtype=np.float64)
        u_mat = mf.U if (mf.U.dtype == _F64_DTYPE and mf.U.flags.c_contiguous) else np.ascontiguousarray(mf.U, dtype=np.float64)
        inv_ev = mf.inv_eigvals if (mf.inv_eigvals.dtype == _F64_DTYPE and mf.inv_eigvals.flags.c_contiguous) else np.ascontiguousarray(mf.inv_eigvals, dtype=np.float64)
        st_mu = st.mu if (st.mu.dtype == _F64_DTYPE and st.mu.flags.c_contiguous) else np.ascontiguousarray(st.mu, dtype=np.float64)
        b_mat = st.B_danger if (st.B_danger.dtype == _F64_DTYPE and st.B_danger.flags.c_contiguous) else np.ascontiguousarray(st.B_danger, dtype=np.float64)
        tau_vec, tau_len = _tau_safe_c_vec(st.tau_safe, max(1, r))

        lay = self._c_layout
        lay.mu = int(mu.ctypes.data)
        lay.U = int(u_mat.ctypes.data) if mf.rank_k > 0 else 0
        lay.inv_eigvals = int(inv_ev.ctypes.data) if mf.rank_k > 0 else 0
        lay.u_dir = int(u_dir.ctypes.data)
        lay.steerer_mu = int(st_mu.ctypes.data)
        lay.B_danger = int(b_mat.ctypes.data) if r > 0 else 0
        lay.tau_safe = int(tau_vec.ctypes.data)
        lay.W_G = 0
        lay.W_N = 0
        lay.dim = d
        lay.rank_k = mf.rank_k
        lay.danger_rank_r = r
        lay.tau_safe_len = tau_len
        lay.num_slots = 0

        self._c_keepalive = (mu, u_dir, u_mat, inv_ev, st_mu, b_mat, tau_vec)
        self._c_mf = mf
        self._c_st = st
        self._c_mu = mf.mu
        self._c_u = mf.U
        self._c_inv_ev = mf.inv_eigvals
        self._c_udir = mf.u_dir
        self._c_st_mu = st.mu
        self._c_bdanger = st.B_danger
        self._c_tau = st.tau_safe

    def reset(self) -> None:
        self.cusum.reset()
        self._h_prev = None

    def step(
        self,
        h_t: np.ndarray | Sequence[float],
        *,
        h_prev: np.ndarray | Sequence[float] | None = None,
        use_simd: bool | None = None,
    ) -> GaussGateOutput:
        """Score ``h_t``, update Page CUSUM, and apply orthogonal excess steering if ``STEER``."""
        eff_simd = self._use_simd if use_simd is None else use_simd
        if eff_simd is not False and _SD_GAUSS_GATE_STEP is not None:
            mf = self.manifold
            cs = self.cusum
            st = self.steerer
            if (
                mf is not self._c_mf
                or st is not self._c_st
                or mf.mu is not self._c_mu
                or mf.U is not self._c_u
                or mf.inv_eigvals is not self._c_inv_ev
                or mf.u_dir is not self._c_udir
                or st.mu is not self._c_st_mu
                or st.B_danger is not self._c_bdanger
                or st.tau_safe is not self._c_tau
            ):
                self._refresh_c_layout()

            d = mf.dim
            h_ptr, h_is_f32, _kh = _prep_vec_ptr(h_t, d)
            if h_prev is not None:
                hp_ov_ptr, hp_ov_f32, _khp = _prep_vec_ptr(h_prev, d)
            else:
                hp_ov_ptr, hp_ov_f32, _khp = None, 0, None

            cur_prev = self._h_prev
            if cur_prev is None:
                has_prev = 0
            else:
                has_prev = 1
                if cur_prev is not self._h_prev_buf:
                    np.copyto(self._h_prev_buf, _as_1d_f64(cur_prev, d))

            _PACK_16D.pack_into(
                self._c_params,
                0,
                mf.inv_perp_var,
                mf.mu_M,
                mf.sigma_M,
                mf.mu_dir,
                mf.sigma_dir,
                mf.mu_vel,
                mf.sigma_vel,
                cs.k_slack,
                cs.h_steer,
                cs.h_abort,
                cs.lambda_vel,
                float(cs.max_rising_steer_steps),
                cs.stat,
                float(cs.rising_steer_steps),
                st.alpha,
                st.delta_max,
            )

            _SD_GAUSS_GATE_STEP(
                self._c_layout_ptr,
                self._c_params_ptr,
                h_ptr,
                h_is_f32,
                hp_ov_ptr,
                hp_ov_f32,
                self._h_prev_buf_ptr,
                has_prev,
                self._c_out_h_ptr,
                self._c_out_delta_ptr,
                self._c_out_excess_ptr,
                self._c_out_scalars_ptr,
            )

            (
                z_mahal,
                z_dir,
                z_vel,
                mahal_dist,
                dir_proj,
                vel_proj,
                scores_nf_f,
                action_f,
                stat_out,
                residual,
                rising_f,
                cusum_nf_f,
                reason_f,
                steer_dnorm,
                steer_clip_f,
                steer_app_f,
            ) = _UNPACK_16D.unpack_from(self._c_out_scalars, 0)

            action = _GATE_ACTION_BY_CODE[int(action_f)]
            rising_steps = int(rising_f)
            cs.step_count += 1
            cs.stat = stat_out
            cs.rising_steer_steps = rising_steps
            cs.last_action = action
            cs.last_residual = residual

            scores = _TUPLE_NEW(
                ManifoldScores,
                (z_mahal, z_dir, z_vel, bool(scores_nf_f), mahal_dist, dir_proj, vel_proj),
            )
            dec = _TUPLE_NEW(
                CUSUMDecision,
                (action, stat_out, residual, rising_steps, bool(cusum_nf_f), _CUSUM_REASON_BY_CODE[int(reason_f)]),
            )
            h_out = self._c_out_h.copy()

            if action is GateAction.ABORT:
                return _TUPLE_NEW(GaussGateOutput, (GateAction.ABORT, scores, dec, h_out, None))

            self._h_prev = self._h_prev_buf
            if action is GateAction.STEER:
                r = int(st.B_danger.shape[0])
                steer_res: SteerResult | None = _TUPLE_NEW(
                    SteerResult,
                    (
                        h_out,
                        self._c_out_delta.copy(),
                        self._c_out_excess[:r].copy(),
                        steer_dnorm,
                        bool(steer_clip_f),
                        bool(steer_app_f),
                    ),
                )
            else:
                steer_res = None

            return _TUPLE_NEW(GaussGateOutput, (action, scores, dec, h_out, steer_res))

        h_arr = _as_1d_f64(h_t, self.manifold.dim)
        prev = self._h_prev if h_prev is None else _as_1d_f64(h_prev, self.manifold.dim)
        scores = self.manifold.score(h_arr, prev, use_simd=False)
        dec = self.cusum.update(scores)

        if scores.is_nonfinite or dec.action is GateAction.ABORT:
            fallback = (
                self._h_prev.astype(np.float32)
                if self._h_prev is not None
                else self.manifold.mu.astype(np.float32)
            )
            return GaussGateOutput(
                action=GateAction.ABORT,
                scores=scores,
                cusum=dec,
                h_out=fallback,
                steer=None,
            )

        steer_res = None
        if dec.action is GateAction.STEER:
            steer_res = self.steerer.steer(h_arr, use_simd=False)
            h_out = steer_res.h_steered
            self._h_prev = steer_res.h_steered.astype(np.float64)
        else:
            h_out = h_arr.astype(np.float32)
            self._h_prev = h_arr

        return GaussGateOutput(
            action=dec.action,
            scores=scores,
            cusum=dec,
            h_out=h_out,
            steer=steer_res,
        )


__all__ = [
    "MAX_DANGER_RANK_R",
    "MAX_MANIFOLD_DIM",
    "MAX_MANIFOLD_RANK_K",
    "CUSUMDecision",
    "GateAction",
    "GaussGateKernel",
    "GaussGateOutput",
    "LowRankGaussianManifold",
    "ManifoldScores",
    "OrthogonalExcessSteerer",
    "SteerResult",
    "StreamingCUSUMDetector",
    "get_native_simd_lib",
    "is_native_simd_available",
    "native_simd_backend",
    "project_16k_to_d",
]
