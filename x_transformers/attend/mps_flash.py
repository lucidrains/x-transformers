from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import torch
from torch import Tensor

from einops import rearrange
from torch_einops_utils import cast_tensor
from torch_einops_utils.shape import shape, size, exists, default, divisible_by

from x_transformers.attend.flash_utils import (
    COG_MODE_NONE,
    CogSignedSpec,
    DualPolarPosEmb,
    DualRotaryPosEmb,
    LOG2E,
    PreparedCogSigned,
    PreparedPosEmb,
    PreparedScoreMode,
    SCORE_MODE_DOT,
    DIST_MODE_ANTIPODAL_EUCLIDEAN,
    DIST_MODE_ANTIPODAL_MINKOWSKI,
    default_score_scale,
    is_minkowski_score_mode,
    add_optional,
    apply_pos_emb_fallback,
    assert_valid_pos_cutoff,
    ceil_div,
    check_flash_shapes,
    check_lucid_shapes,
    compute_sink_grad,
    detach_optional,
    dummy_buffers,
    dummy_i32_buffer,
    eval_jvp_via_vjp,
    eval_vjp,
    needs_autograd,
    needs_higher_order,
    normalize_flash_mask,
    normalize_pope_bias,
    normalize_sink,
    normalize_talking_heads,
    pos_emb_buffers,
    prepare_cog_signed,
    prepare_lucid_decode,
    prepare_pos_emb,
    prepare_score_mode,
    raw_kernel_context,
    restore_curv_grad,
    restore_grad,
    round_up_multiple,
    tensor_meta,
    unpack_dual_polar_biases,
    unpack_polar_pair,
    unwrap_optional_primal,
    unwrap_primal,
    validate_flash_qkv,
    zero_output_with_grad
)

from x_transformers.attend.grad_mask import (
    GM_NONE,
    GradMask,
    GradMaskInput,
    all_valid_grad_masks,
    has_any_grad_mask,
    pack_grad_masks,
    resolve_grad_masks
)

# constants

DTYPE_TO_MSL = {
    torch.float16:  ('half', 2),
    torch.bfloat16: ('bfloat', 2),
    torch.float32:  ('float', 4),
}

MAX_SRAM_BYTES = 16384

MSL_PRELUDE = """
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#define SYNC()    threadgroup_barrier(mem_flags::mem_threadgroup)
#define SG_SYNC() simdgroup_barrier(mem_flags::mem_threadgroup)

constant float LOG2E_F = 1.4426950408889634f;
constant float ANTIPODAL_EPS = 1e-6f;
"""

# compile specs & kernel bundles

@dataclass(frozen = True)
class TileSpec:
    num_simds: int
    block_inner: int
    alias_sram: bool
    dual_pope: bool = False

@dataclass(frozen = True)
class FlashSpec:
    dtype: torch.dtype
    dim_qk: int
    dim_v: int
    causal: bool
    has_window: bool
    has_key_mask: bool
    has_full_mask: bool
    has_softclamp: bool
    has_sink: bool
    sink_per_query: bool
    gqa_mod_layout: bool
    has_rotary: bool = False
    has_dual_rotary: bool = False
    has_pope: bool = False
    has_dual_pope: bool = False
    has_pope_bias: bool = False
    has_pope_inter_bias: bool = False
    pope_intra_bias_mode: int = 0
    num_intra_biases: int = 0
    has_rel_proj: bool = False
    q_pos_batched: bool = False
    k_pos_batched: bool = False
    q_span_batched: bool = False
    k_span_batched: bool = False
    q_bias_batched: bool = False
    rel_r: int = 0
    has_pos_cutoff: bool = False
    score_mode: int = SCORE_MODE_DOT
    curv_is_tensor: bool = False
    curv_per_head: bool = False
    cog_mode: int = COG_MODE_NONE
    gm_q_mode: int = GM_NONE
    gm_k_mode: int = GM_NONE
    gm_v_mode: int = GM_NONE
    gm_bias_mode: int = GM_NONE

@dataclass(frozen = True)
class TalkingHeadsSpec(FlashSpec):
    heads: int = 1
    has_pre: bool = False
    has_post: bool = False
    has_pre_scale_post: bool = False

@dataclass(frozen = True)
class FlashKernels:
    lib: object
    split_dkv: bool
    fwd_threads: int
    fwd_block_q: int
    bwd_threads: int
    bwd_block_q: int
    bwd_block_kv: int

@dataclass(frozen = True)
class TalkingHeadsKernels:
    lib: object
    threads: int
    block_outer: int
    block_inner: int

@dataclass(frozen = True)
class LucidSpec:
    dtype: torch.dtype
    dim_k_pad: int
    dim_v_pad: int
    has_beta: bool
    has_key_mask: bool

@dataclass(frozen = True)
class LucidKernels:
    lib: object
    solve_threads: int
    bwd_dk_block: int
    bwd_dk_threads: int

@dataclass(frozen = True)
class LucidDecodeSpec:
    dtype: torch.dtype
    dim_pad: int
    gqa_bucket: int
    gqa_mod_layout: bool

# helpers & capability checks

def msl_bool(flag: bool) -> str:
    return 'true' if flag else 'false'

def ensure_aligned(tensor: Tensor) -> Tensor:
    tensor = tensor.contiguous()
    if torch._C._functorch.is_functorch_wrapped_tensor(tensor):
        return tensor
    return tensor if (tensor.data_ptr() % 16) == 0 else tensor.clone()

def is_mps_flash_available() -> bool:
    return (
        hasattr(torch.backends, 'mps')
        and torch.backends.mps.is_available()
        and hasattr(torch.mps, 'compile_shader')
    )

def assert_mps_flash_available():
    assert is_mps_flash_available(), 'MPS with torch.mps.compile_shader is required for MPS flash attention'

def reduce_talking_heads_grad(partials: Tensor, meta: tuple[torch.Size, torch.dtype]) -> Tensor:
    return restore_grad(partials.sum(dim = 0), meta)

def can_use_talking_heads_tile(heads: int, dim_qk: int, dim_v: int, dtype: torch.dtype, has_pope: bool) -> bool:
    eff_dim_qk = dim_qk * 2 if has_pope else dim_qk
    if not (1 <= heads <= 32) or eff_dim_qk > 256:
        return False

    _, elem_bytes = DTYPE_TO_MSL[dtype]
    return exists(select_talking_heads_tile(heads, round_up_multiple(eff_dim_qk, 8), round_up_multiple(dim_v, 8), elem_bytes))

def can_use_mps_flash(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    mask: Tensor | None = None,
    attn_bias: Tensor | None = None,
    dropout: float = 0.,
    training: bool = False,
    talking_heads: bool = False,
    l2_distance: bool = False,
    l2_distance_antipodal: bool = False,
    minkowski_curvature: float | Tensor | None = None,
    minkowski_geodesic: bool = False,
    minkowski_antipodal: bool = False,
    cog_signed: CogSignedSpec = False,
    rotary_pos_emb = None,
    context_rotary_pos_emb = None,
    polar_pos_emb = None,
    rel_proj_pos_bias = None,
    dual_rotary_pos_emb: DualRotaryPosEmb | None = None,
    dual_polar_pos_emb: DualPolarPosEmb | None = None,
    rel_pos_emb_max_past: int | None = None,
    pos_emb_prefix_kv: int = 0,
    causal: bool | None = None,
    grad_mask: GradMaskInput = None,
    grad_mask_q: GradMaskInput = None,
    grad_mask_k: GradMaskInput = None,
    grad_mask_v: GradMaskInput = None,
    grad_mask_bias: GradMaskInput = None
) -> bool:
    if exists(rel_pos_emb_max_past) and causal is False:
        return False

    if not is_mps_flash_available() or (training and dropout > 0.) or exists(attn_bias):
        return False

    if any(t.device.type != 'mps' for t in (q, k, v)) or q.dtype not in DTYPE_TO_MSL or not (k.dtype == q.dtype == v.dtype):
        return False

    dims = check_flash_shapes(
        q, k, v,
        max_dim = 256,
        max_talking_heads = 32,
        talking_heads = talking_heads,
        mask = mask,
        allow_bias = False,
        allow_rel_proj_talking = False,
        l2_distance = l2_distance,
        l2_distance_antipodal = l2_distance_antipodal,
        minkowski_curvature = minkowski_curvature,
        minkowski_geodesic = minkowski_geodesic,
        minkowski_antipodal = minkowski_antipodal,
        cog_signed = cog_signed,
        rotary_pos_emb = rotary_pos_emb,
        context_rotary_pos_emb = context_rotary_pos_emb,
        polar_pos_emb = polar_pos_emb,
        rel_proj_pos_bias = rel_proj_pos_bias,
        dual_rotary_pos_emb = dual_rotary_pos_emb,
        dual_polar_pos_emb = dual_polar_pos_emb,
        rel_pos_emb_max_past = rel_pos_emb_max_past,
        pos_emb_prefix_kv = pos_emb_prefix_kv
    )
    if not exists(dims):
        return False

    batch, heads, q_len, dim_qk, dim_v = dims
    k_len = k.shape[-2]
    if not all_valid_grad_masks((grad_mask, grad_mask_q, grad_mask_k, grad_mask_v, grad_mask_bias), batch, heads, q_len, k_len, q.device):
        return False
    if exists(dual_polar_pos_emb) and exists(rel_pos_emb_max_past) and dim_qk > 128:
        return False
    return not talking_heads or can_use_talking_heads_tile(heads, dim_qk, dim_v, q.dtype, exists(polar_pos_emb))

def can_use_mps_lucid(k: Tensor, v: Tensor) -> bool:
    return (
        is_mps_flash_available()
        and k.device.type == 'mps'
        and v.device == k.device
        and k.dtype == v.dtype
        and k.dtype in DTYPE_TO_MSL
        and check_lucid_shapes(k, v, max_dim = 128)
    )

# flash attention 2-4 (metal / mps)
# <= 16 KB threadgroup sram, FA4 conditional rescaling (tau = 8 in log2), LPT causal scheduling, zero atomics

def select_flash_tiles(
    dim_qk_pad: int,
    dim_v_pad: int,
    elem_bytes: int,
    has_pope: bool = False,
    has_dual_rotary: bool = False,
    has_dual_pope: bool = False,
    has_qk_pos_cutoff: bool = False,
    score_mode: int = SCORE_MODE_DOT
) -> tuple[TileSpec, TileSpec, bool, TileSpec]:
    dim_max = max(dim_qk_pad, dim_v_pad)
    assert dim_max <= 256, f'mps_flash_attention supports head_dim <= 256, got {dim_max}'

    any_pope = has_pope or has_dual_pope
    any_dual = has_dual_rotary or has_dual_pope
    bank_pad = 8 if elem_bytes == 2 else 4
    qk_row_bytes = (dim_qk_pad + bank_pad) * elem_bytes
    v_row_bytes = (dim_v_pad + bank_pad) * elem_bytes
    max_row_bytes = max(qk_row_bytes, v_row_bytes)
    stat_bytes = 0 if score_mode == SCORE_MODE_DOT else (8 if is_minkowski_score_mode(score_mode) else 4)

    def make_tile(num_simds, block_inner, extra_bytes, has_diag = False):
        sg_scratch = max(8 * (block_inner + 4) * elem_bytes, 256 if has_diag else 0)
        span_bytes = ((num_simds * 8 + block_inner) * 4) if any_dual else 0
        fixed = num_simds * sg_scratch + extra_bytes + span_bytes
        if any_pope:
            if block_inner * (2 * qk_row_bytes + v_row_bytes) + fixed <= MAX_SRAM_BYTES:
                return TileSpec(num_simds, block_inner, False, True)
            if block_inner * (max_row_bytes + qk_row_bytes) + fixed <= MAX_SRAM_BYTES:
                return TileSpec(num_simds, block_inner, True, True)
        fits_sep = block_inner * (qk_row_bytes + v_row_bytes) + fixed <= MAX_SRAM_BYTES
        return TileSpec(num_simds, block_inner, not fits_sep, False)

    if dim_max <= 64:
        fwd_simds, fwd_inner = (8, 32) if elem_bytes == 2 else (4, 16)
        bwd_simds, bwd_inner, split_dkv = 4, 16, (any_pope or any_dual or has_qk_pos_cutoff)
    elif dim_max <= 128:
        fwd_simds, fwd_inner = 4, 16
        bwd_simds, bwd_inner, split_dkv = 4, 16, True
    else:
        fwd_simds, fwd_inner = (2, 16) if elem_bytes == 2 else (2, 8)
        bwd_simds, bwd_inner, split_dkv = fwd_simds, fwd_inner, True

    fwd = make_tile(fwd_simds, fwd_inner, fwd_inner + fwd_inner * stat_bytes, has_diag = True)
    dq  = make_tile(bwd_simds, bwd_inner, bwd_inner + bwd_inner * stat_bytes + (bwd_simds * 4 if is_minkowski_score_mode(score_mode) else 0))
    dkv = make_tile(bwd_simds, bwd_inner, 2 * bwd_inner * 4 + bwd_inner * stat_bytes)

    assert split_dkv or not dkv.alias_sram
    return fwd, dq, split_dkv, dkv

def tile_defs_msl(prefix: str, tile: TileSpec) -> str:
    return (
        f'constant constexpr uint {prefix}_NSG = {tile.num_simds}, {prefix}_TG = {tile.num_simds * 32}, '
        f'{prefix}_BO = {tile.num_simds * 8}, {prefix}_BI = {tile.block_inner}, '
        f'{prefix}_BT = {tile.block_inner // 8}, {prefix}_SS = {tile.block_inner + 4};\n'
        f'constant constexpr bool {prefix}_ALIAS = {msl_bool(tile.alias_sram)};\n'
        f'constant constexpr bool {prefix}_DUAL_POPE = {msl_bool(tile.dual_pope)};'
    )

def load_tile_body_msl(dim_exact: int, dim_pad: int, elem_bytes: int) -> str:
    if dim_exact != dim_pad or not divisible_by(dim_pad, 4):
        return (
            'for (uint idx = tid; idx < ROWS * PADDED; idx += TG) {\n'
            '        uint r = idx / PADDED, c = idx - r * PADDED, gr = base_row + r;\n'
            '        dst[r * STRIDE + c] = (gr < max_rows && c < EXACT) ? src[(ulong)gr * EXACT + c] : T(0.0f);\n'
            '    }'
        )
    if elem_bytes == 2 and divisible_by(dim_pad, 8):
        return (
            'constexpr uint VPR = PADDED / 8u;\n'
            '    const bool full = (base_row + ROWS <= max_rows);\n'
            '    for (uint idx = tid; idx < ROWS * VPR; idx += TG) {\n'
            '        uint r = idx / VPR, c = (idx - r * VPR) * 8u, gr = base_row + r;\n'
            '        *(threadgroup uint4*)(dst + r * STRIDE + c) = (full || gr < max_rows) ? *(device const uint4*)(src + (ulong)gr * EXACT + c) : uint4(0);\n'
            '    }'
        )
    return (
        'constexpr uint VPR = PADDED / 4u;\n'
        '    const vec<T, 4> zero4 = vec<T, 4>(T(0.0f));\n'
        '    const bool full = (base_row + ROWS <= max_rows);\n'
        '    for (uint idx = tid; idx < ROWS * VPR; idx += TG) {\n'
        '        uint r = idx / VPR, c = (idx - r * VPR) * 4u, gr = base_row + r;\n'
        '        *(threadgroup vec<T, 4>*)(dst + r * STRIDE + c) = (full || gr < max_rows) ? *(device const vec<T, 4>*)(src + (ulong)gr * EXACT + c) : zero4;\n'
        '    }'
    )

def build_flash_common_msl(spec: FlashSpec, dim_qk_pad: int, dim_v_pad: int, extra_defs: str) -> str:
    msl_type, elem_bytes = DTYPE_TO_MSL[spec.dtype]
    bank_pad = 8 if elem_bytes == 2 else 4
    qk_stride = dim_qk_pad + bank_pad
    v_stride = dim_v_pad + bank_pad
    qk_load_body = load_tile_body_msl(spec.dim_qk, dim_qk_pad, elem_bytes)
    v_load_body = load_tile_body_msl(spec.dim_v, dim_v_pad, elem_bytes)
    has_qk_pos_cutoff = spec.has_pos_cutoff and (spec.has_rotary or spec.has_dual_rotary or spec.has_pope or spec.has_dual_pope)

    return f"""{MSL_PRELUDE}
typedef {msl_type} T;

constant constexpr uint D_QK = {spec.dim_qk}, D_QK_PAD = {dim_qk_pad}, D_QK_STRIDE = {qk_stride}, DK_QK = {dim_qk_pad // 8};
constant constexpr uint D_V  = {spec.dim_v},  D_V_PAD  = {dim_v_pad},  D_V_STRIDE  = {v_stride},  DK_V  = {dim_v_pad // 8};
constant constexpr uint D_MAX_STRIDE = {max(qk_stride, v_stride)};

{extra_defs}

constant constexpr bool HAS_CAUSAL     = {msl_bool(spec.causal)};
constant constexpr bool HAS_WINDOW     = {msl_bool(spec.has_window)};
constant constexpr bool HAS_KEY_MASK   = {msl_bool(spec.has_key_mask)};
constant constexpr bool HAS_FULL_MASK  = {msl_bool(spec.has_full_mask)};
constant constexpr bool HAS_SOFTCLAMP  = {msl_bool(spec.has_softclamp)};
constant constexpr bool HAS_SINK       = {msl_bool(spec.has_sink)};
constant constexpr bool SINK_PER_QUERY = {msl_bool(spec.sink_per_query)};
constant constexpr bool GQA_MOD_LAYOUT = {msl_bool(spec.gqa_mod_layout)};
constant constexpr bool HAS_ROTARY     = {msl_bool(spec.has_rotary)};
constant constexpr bool HAS_DUAL_ROTARY = {msl_bool(spec.has_dual_rotary)};
constant constexpr bool HAS_POPE       = {msl_bool(spec.has_pope)};
constant constexpr bool HAS_DUAL_POPE  = {msl_bool(spec.has_dual_pope)};
constant constexpr bool HAS_POPE_BIAS  = {msl_bool(spec.has_pope_bias)};
constant constexpr bool HAS_POPE_INTER_BIAS = {msl_bool(spec.has_pope_inter_bias)};
constant constexpr uint POPE_INTRA_BIAS_MODE = {spec.pope_intra_bias_mode}u;
constant constexpr uint NUM_INTRA_BIASES = {spec.num_intra_biases}u;
constant constexpr bool HAS_REL_PROJ   = {msl_bool(spec.has_rel_proj)};
constant constexpr bool HAS_POS_CUTOFF = {msl_bool(spec.has_pos_cutoff)};
constant constexpr bool USE_TAIL_BIAS  = (HAS_POPE && HAS_POPE_BIAS) || (HAS_DUAL_POPE && HAS_POPE_INTER_BIAS);
constant constexpr bool Q_POS_BATCHED  = {msl_bool(spec.q_pos_batched)};
constant constexpr bool K_POS_BATCHED  = {msl_bool(spec.k_pos_batched)};
constant constexpr bool Q_SPAN_BATCHED = {msl_bool(spec.q_span_batched)};
constant constexpr bool K_SPAN_BATCHED = {msl_bool(spec.k_span_batched)};
constant constexpr bool Q_BIAS_BATCHED = {msl_bool(spec.q_bias_batched)};
constant constexpr uint REL_R          = {spec.rel_r};
constant constexpr uint SCORE_MODE     = {spec.score_mode};
constant constexpr bool HAS_MINKOWSKI  = (SCORE_MODE == 2u) || (SCORE_MODE == 4u) || (SCORE_MODE == 5u);
constant constexpr bool CURV_IS_TENSOR = {msl_bool(spec.curv_is_tensor)};
constant constexpr bool CURV_PER_HEAD  = {msl_bool(spec.curv_per_head)};
constant constexpr uint COG_MODE       = {spec.cog_mode};
constant constexpr uint GM_Q_MODE      = {spec.gm_q_mode}u;
constant constexpr uint GM_K_MODE      = {spec.gm_k_mode}u;
constant constexpr uint GM_V_MODE      = {spec.gm_v_mode}u;
constant constexpr uint GM_BIAS_MODE   = {spec.gm_bias_mode}u;
#define USE_POPE {int(spec.has_pope)}
#define USE_DUAL_ROTARY {int(spec.has_dual_rotary)}
#define USE_DUAL_POPE {int(spec.has_dual_pope)}
#define USE_QK_POS_CUTOFF {int(has_qk_pos_cutoff)}

template <bool IS_V> struct Dim {{
    static constant constexpr uint EXACT = D_QK, PADDED = D_QK_PAD, STRIDE = D_QK_STRIDE, TILES = DK_QK;
}};
template <> struct Dim<true> {{
    static constant constexpr uint EXACT = D_V, PADDED = D_V_PAD, STRIDE = D_V_STRIDE, TILES = DK_V;
}};

// apple silicon 8x8 simdgroup_matrix lane layout: four 4x4 quadrants, 2 contiguous columns per lane

inline uint2 sg_lane_coord(uint lane) {{
    uint quad_row = (lane / 16u) * 4u;
    uint quad_col = ((lane / 8u) % 2u) * 4u;
    uint sub_row  = (lane % 8u) / 2u;
    uint sub_col  = (lane % 2u) * 2u;
    return uint2(quad_row + sub_row, quad_col + sub_col);
}}

// row reductions across the 4 lanes holding an 8-element row (pair toggle xor 1, quadrant toggle xor 8)

inline float sg_row_max(float v) {{
    v = max(v, simd_shuffle_xor(v, 1));
    return max(v, simd_shuffle_xor(v, 8));
}}

inline float sg_row_sum(float v) {{
    v += simd_shuffle_xor(v, 1);
    return v + simd_shuffle_xor(v, 8);
}}

// column reduction across the 8 lanes holding an 8-element column (sub-row xor 2/4, quadrant xor 16)

inline float sg_col_sum(float v) {{
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 4);
    return v + simd_shuffle_xor(v, 16);
}}

inline float softplus_f(float x) {{
    return (x > 20.0f) ? x : (max(x, 0.0f) + fast::log(1.0f + fast::exp(-abs(x))));
}}

inline float sigmoid_f(float x) {{
    return 1.0f / (1.0f + fast::exp(-x));
}}

inline void fast_sincos(float phi, thread float& s, thread float& c) {{
    float k = rint(phi * 0.15915494309189535f);
    phi = fma(k, -6.283203125f, phi);
    phi = fma(k, 1.781782041352307e-5f, phi);
    s = fast::sin(phi);
    c = fast::cos(phi);
}}

inline void atomic_add_f32(device float* addr, float val) {{
    atomic_fetch_add_explicit((device atomic<float>*)addr, val, memory_order_relaxed);
}}

inline uint lpt_q_block(uint tg_x, uint N_q, uint block_q) {{
    uint num_blocks = (N_q + block_q - 1u) / block_q;
    return HAS_CAUSAL ? (num_blocks - 1u - tg_x) : tg_x;
}}

inline uint map_q_to_kv(uint head_q, uint H_kv, uint group_size) {{
    return GQA_MOD_LAYOUT ? (head_q % H_kv) : (head_q / group_size);
}}

inline uint map_kv_to_q(uint head_kv, uint group_idx, uint H_kv, uint group_size) {{
    return GQA_MOD_LAYOUT ? (group_idx * H_kv + head_kv) : (head_kv * group_size + group_idx);
}}

template <uint N_TILES>
inline void zero_acc(thread simdgroup_matrix<float, 8, 8> acc[N_TILES]) {{
    #pragma unroll
    for (uint i = 0; i < N_TILES; ++i)
        acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
}}

// type-safe global -> threadgroup tile load (specialized at compile time, zero dead branches)

template <uint ROWS, uint TG, bool IS_V>
struct TileLoad;

template <uint ROWS, uint TG>
struct TileLoad<ROWS, TG, false> {{
    static inline void run(device const T* src, threadgroup T* dst, uint base_row, uint max_rows, uint tid) {{
        constexpr uint EXACT = D_QK, PADDED = D_QK_PAD, STRIDE = D_QK_STRIDE;
        {qk_load_body}
    }}
}};

template <uint ROWS, uint TG>
struct TileLoad<ROWS, TG, true> {{
    static inline void run(device const T* src, threadgroup T* dst, uint base_row, uint max_rows, uint tid) {{
        constexpr uint EXACT = D_V, PADDED = D_V_PAD, STRIDE = D_V_STRIDE;
        {v_load_body}
    }}
}};

template <uint ROWS, uint TG, bool IS_V>
inline void load_tile(device const T* src, threadgroup T* dst, uint base_row, uint max_rows, uint tid) {{
    TileLoad<ROWS, TG, IS_V>::run(src, dst, base_row, max_rows, tid);
}}

template <uint BI, bool IS_V = false>
inline void load_sg_slice(
    threadgroup T* smem,
    thread simdgroup_matrix<T, 8, 8> frags[Dim<IS_V>::TILES],
    uint sg_row, uint off
) {{
    if (sg_row < off || sg_row >= off + BI) return;

    constexpr uint STRIDE = Dim<IS_V>::STRIDE, TILES = Dim<IS_V>::TILES;
    uint local_row = sg_row - off;

    #pragma unroll
    for (uint dk = 0; dk < TILES; ++dk)
        simdgroup_load(frags[dk], smem + local_row * STRIDE + dk * 8u, STRIDE);
}}

template <uint BO, uint BI, uint TG, bool IS_V>
inline void load_sg_frags(
    device const T* src,
    threadgroup T* smem,
    thread simdgroup_matrix<T, 8, 8> frags[Dim<IS_V>::TILES],
    uint base_row, uint max_rows, uint sg, uint tid
) {{
    const uint sg_row = sg * 8u;

    for (uint off = 0; off < BO; off += BI) {{
        load_tile<BI, TG, IS_V>(src, smem, base_row + off, max_rows, tid);
        SYNC();
        load_sg_slice<BI, IS_V>(smem, frags, sg_row, off);
        SYNC();
    }}
}}

template <uint ROWS, uint TG>
inline void load_tile_tail_k(device const T* src, threadgroup T* dst, uint base_row, uint max_rows, uint tid) {{
    if (HAS_POPE || HAS_DUAL_POPE) {{
        for (uint idx = tid; idx < ROWS * D_QK_PAD; idx += TG) {{
            uint r = idx / D_QK_PAD;
            uint c = idx - r * D_QK_PAD;
            uint gr = base_row + r;
            float val = (gr < max_rows && c < D_QK) ? softplus_f(float(src[(ulong)gr * D_QK + c])) : 0.0f;
            dst[r * D_QK_STRIDE + c] = T(val);
        }}
    }} else {{
        load_tile<ROWS, TG, false>(src, dst, base_row, max_rows, tid);
    }}
}}

template <uint BO, uint BI, uint TG>
inline void load_sg_frags_tail_k(
    device const T* src,
    threadgroup T* smem,
    thread simdgroup_matrix<T, 8, 8> frags[DK_QK],
    uint base_row, uint max_rows, uint sg, uint tid
) {{
    const uint sg_row = sg * 8u;
    for (uint off = 0; off < BO; off += BI) {{
        load_tile_tail_k<BI, TG>(src, smem, base_row + off, max_rows, tid);
        SYNC();
        load_sg_slice<BI, false>(smem, frags, sg_row, off);
        SYNC();
    }}
}}

template <uint ROWS, uint TG>
inline void load_tile_tail_q(
    device const T* src,
    device const float* tail_pos0,
    device const float* tail_pos1,
    device const float* tail_bias,
    threadgroup T* dst,
    uint base_row, uint max_rows, uint tid
) {{
    if (HAS_POPE || HAS_DUAL_POPE) {{
        for (uint idx = tid; idx < ROWS * D_QK_PAD; idx += TG) {{
            uint r = idx / D_QK_PAD;
            uint c = idx - r * D_QK_PAD;
            uint gr = base_row + r;
            float val = 0.0f;
            if (gr < max_rows && c < D_QK) {{
                float mu = softplus_f(float(src[(ulong)gr * D_QK + c]));
                float sv, cv;
                fast_sincos(tail_pos0[c] - (USE_TAIL_BIAS ? tail_bias[c] : 0.0f), sv, cv);
                val = mu * cv;
            }}
            dst[r * D_QK_STRIDE + c] = T(val);
        }}
    }} else {{
        constexpr uint HALF_PAD = D_QK_PAD / 2u;
        for (uint idx = tid; idx < ROWS * HALF_PAD; idx += TG) {{
            uint r = idx / HALF_PAD;
            uint m = idx - r * HALF_PAD;
            uint gr = base_row + r;
            uint c0 = m * 2u;
            uint s_off = r * D_QK_STRIDE + c0;
            if (gr >= max_rows) {{
                dst[s_off] = T(0.0f);
                dst[s_off + 1u] = T(0.0f);
                continue;
            }}
            device const T* row_src = src + (ulong)gr * D_QK;
            float x0 = (c0 < D_QK) ? float(row_src[c0]) : 0.0f;
            float x1 = (c0 + 1u < D_QK) ? float(row_src[c0 + 1u]) : 0.0f;
            float cv = tail_pos0[m];
            float sv = tail_pos1[m];
            dst[s_off]      = T(x0 * cv - x1 * sv);
            dst[s_off + 1u] = T(x1 * cv + x0 * sv);
        }}
    }}
}}

template <uint BO, uint BI, uint TG>
inline void load_sg_frags_tail_q(
    device const T* src,
    device const float* tail_pos0,
    device const float* tail_pos1,
    device const float* tail_bias,
    threadgroup T* smem,
    thread simdgroup_matrix<T, 8, 8> frags[DK_QK],
    uint base_row, uint max_rows, uint sg, uint tid
) {{
    const uint sg_row = sg * 8u;
    for (uint off = 0; off < BO; off += BI) {{
        load_tile_tail_q<BI, TG>(src, tail_pos0, tail_pos1, tail_bias, smem, base_row + off, max_rows, tid);
        SYNC();
        load_sg_slice<BI, false>(smem, frags, sg_row, off);
        SYNC();
    }}
}}

inline void load_key_mask_tile(device const uchar* mask_ptr, threadgroup uchar* smem_mask, int start, uint N_k, uint len, uint tid) {{
    if (!HAS_KEY_MASK || tid >= len) return;
    uint gk = (uint)start + tid;
    smem_mask[tid] = (gk < N_k) ? mask_ptr[gk] : 0;
}}

// fused positional embedding tile load / store helpers (Rotary, PoPE, Inkling RelProj)

inline device const float* batch_pos_ptr(device const float* ptr, bool batched, uint batch_idx, uint seq_len, bool has_tail = false) {{
    const uint pos_dim = (HAS_POPE || HAS_DUAL_POPE) ? D_QK : (D_QK_PAD / 2u);
    const ulong lane_mult = (HAS_DUAL_ROTARY || HAS_DUAL_POPE) ? 2ul : 1ul;
    const ulong rows = lane_mult * (ulong)seq_len + (has_tail ? 1ul : 0ul);
    return ptr + (batched ? (ulong)batch_idx * rows * pos_dim : 0);
}}

inline ulong k_tail_offset(uint N_k) {{
    const ulong lane_mult = (HAS_DUAL_ROTARY || HAS_DUAL_POPE) ? 2ul : 1ul;
    const ulong pos_dim = (HAS_POPE || HAS_DUAL_POPE) ? (ulong)D_QK : (ulong)(D_QK_PAD / 2u);
    return lane_mult * (ulong)N_k * pos_dim;
}}

inline device const float* tail_bias_ptr(device const float* pos_q1, device const float* pos_k1, uint head_q) {{
    if (!USE_TAIL_BIAS) return nullptr;
    return (HAS_POPE ? pos_q1 : pos_k1) + (ulong)head_q * D_QK;
}}

inline device const int* batch_span_ptr(device const int* ptr, bool batched, uint batch_idx, uint seq_len) {{
    return ptr + (batched ? (ulong)batch_idx * seq_len : 0);
}}

inline void load_span_tile(device const int* src, threadgroup int* dst, uint base, uint max_rows, uint len, uint tid) {{
    if (tid < len) {{
        uint r = base + tid;
        dst[tid] = (r < max_rows) ? src[r] : -1;
    }}
}}

inline int2 span_minmax(threadgroup const int* s, uint len) {{
    int mn = s[0], mx = s[0];
    for (uint i = 1u; i < len; ++i) {{
        int v = s[i];
        mn = min(mn, v);
        mx = max(mx, v);
    }}
    return int2(mn, mx);
}}

inline device const float* q_pos1_ptr(device const float* pos_q1, uint batch_idx, uint head_q, uint N_q) {{
    if (HAS_POPE)
        return HAS_POPE_BIAS ? (pos_q1 + (ulong)head_q * D_QK) : nullptr;
    if (HAS_DUAL_POPE) {{
        if (POPE_INTRA_BIAS_MODE == 1u) return pos_q1 + (ulong)head_q * D_QK;
        if (POPE_INTRA_BIAS_MODE == 2u) return pos_q1;
        return nullptr;
    }}
    return batch_pos_ptr(pos_q1, Q_POS_BATCHED, batch_idx, N_q);
}}

template <uint ROWS, uint TG>
inline void load_tile_rotary(
    device const T* src,
    device const float* cos_ptr,
    device const float* sin_ptr,
    threadgroup T* dst,
    uint base_row, uint max_rows, uint tid
) {{
    constexpr uint HALF_PAD = D_QK_PAD / 2u;

    for (uint idx = tid; idx < ROWS * HALF_PAD; idx += TG) {{
        uint r = idx / HALF_PAD;
        uint m = idx - r * HALF_PAD;
        uint gr = base_row + r;
        uint c0 = m * 2u;

        if (gr >= max_rows) {{
            dst[r * D_QK_STRIDE + c0]      = T(0.0f);
            dst[r * D_QK_STRIDE + c0 + 1u] = T(0.0f);
            continue;
        }}

        float x0 = (c0 < D_QK) ? float(src[(ulong)gr * D_QK + c0]) : 0.0f;
        float x1 = (c0 + 1u < D_QK) ? float(src[(ulong)gr * D_QK + c0 + 1u]) : 0.0f;
        ulong pos_idx = (ulong)gr * HALF_PAD + m;
        float cv = cos_ptr[pos_idx];
        float sv = sin_ptr[pos_idx];

        dst[r * D_QK_STRIDE + c0]      = T(x0 * cv - x1 * sv);
        dst[r * D_QK_STRIDE + c0 + 1u] = T(x1 * cv + x0 * sv);
    }}
}}

template <uint BO, uint BI, uint TG>
inline void load_sg_frags_rotary(
    device const T* src,
    device const float* cos_ptr,
    device const float* sin_ptr,
    threadgroup T* smem,
    thread simdgroup_matrix<T, 8, 8> frags[DK_QK],
    uint base_row, uint max_rows, uint sg, uint tid
) {{
    const uint sg_row = sg * 8u;

    for (uint off = 0; off < BO; off += BI) {{
        load_tile_rotary<BI, TG>(src, cos_ptr, sin_ptr, smem, base_row + off, max_rows, tid);
        SYNC();
        load_sg_slice<BI>(smem, frags, sg_row, off);
        SYNC();
    }}
}}

template <bool HAS_TAIL = false, bool TAIL_HAS_PHASE = false>
inline void store_sg_tile_rotary(
    thread const simdgroup_matrix<float, 8, 8> acc[DK_QK],
    thread const simdgroup_matrix<float, 8, 8> acc_tail[DK_QK],
    device const T* src,
    device T* dst,
    device const float* cos_ptr,
    device const float* sin_ptr,
    uint row_base, uint max_rows, uint2 coord, float post_scale, float row_coef = 0.0f,
    device const float* tail_cos = nullptr,
    device const float* tail_sin = nullptr
) {{
    constexpr uint HALF_PAD = D_QK_PAD / 2u;
    const uint global_row = row_base + coord.x;
    if (global_row >= max_rows) return;

    device const T* row_src = src + (ulong)global_row * D_QK;
    device T* row_dst = dst + (ulong)global_row * D_QK;
    device const float* c_row = cos_ptr + (ulong)global_row * HALF_PAD;
    device const float* s_row = sin_ptr + (ulong)global_row * HALF_PAD;

    #pragma unroll
    for (uint dk = 0; dk < DK_QK; ++dk) {{
        uint col = dk * 8u + coord.y;
        uint m = col >> 1u;
        float g0 = acc[dk].thread_elements()[0];
        float g1 = acc[dk].thread_elements()[1];
        float cv = c_row[m];
        float sv = s_row[m];
        float r0 = g0 * cv + g1 * sv;
        float r1 = g1 * cv - g0 * sv;

        if (HAS_TAIL) {{
            float gt0 = acc_tail[dk].thread_elements()[0];
            float gt1 = acc_tail[dk].thread_elements()[1];
            if (TAIL_HAS_PHASE) {{
                float cw = tail_cos[m], sw = tail_sin[m];
                r0 += gt0 * cw + gt1 * sw;
                r1 += gt1 * cw - gt0 * sw;
            }} else {{
                r0 += gt0;
                r1 += gt1;
            }}
        }}

        if (SCORE_MODE != 0u) {{
            float c_eff = row_coef * fma(cv, cv, sv * sv);
            if (col < D_QK)      r0 = fma(-c_eff, float(row_src[col]), r0);
            if (col + 1u < D_QK) r1 = fma(-c_eff, float(row_src[col + 1u]), r1);
        }}

        if (col < D_QK)      row_dst[col]      = T(r0 * post_scale);
        if (col + 1u < D_QK) row_dst[col + 1u] = T(r1 * post_scale);
    }}
}}

template <bool HAS_TAIL = false, bool TAIL_HAS_PHASE = false>
inline void store_sg_tile_dual_rotary(
    thread const simdgroup_matrix<float, 8, 8> acc_intra[DK_QK],
    thread const simdgroup_matrix<float, 8, 8> acc_inter[DK_QK],
    thread const simdgroup_matrix<float, 8, 8> acc_tail[DK_QK],
    device const T* src,
    device T* dst,
    device const float* cos_intra, device const float* sin_intra,
    device const float* cos_inter, device const float* sin_inter,
    uint row_base, uint max_rows, uint2 coord, float post_scale, float row_coef = 0.0f,
    device const float* tail_cos = nullptr,
    device const float* tail_sin = nullptr
) {{
    constexpr uint HALF_PAD = D_QK_PAD / 2u;
    const uint global_row = row_base + coord.x;
    if (global_row >= max_rows) return;

    device const T* row_src = src + (ulong)global_row * D_QK;
    device T* row_dst = dst + (ulong)global_row * D_QK;
    device const float* ci_row = cos_intra + (ulong)global_row * HALF_PAD;
    device const float* si_row = sin_intra + (ulong)global_row * HALF_PAD;
    device const float* ce_row = cos_inter + (ulong)global_row * HALF_PAD;
    device const float* se_row = sin_inter + (ulong)global_row * HALF_PAD;

    #pragma unroll
    for (uint dk = 0; dk < DK_QK; ++dk) {{
        uint col = dk * 8u + coord.y;
        uint m = col >> 1u;
        float gi0 = acc_intra[dk].thread_elements()[0];
        float gi1 = acc_intra[dk].thread_elements()[1];
        float ge0 = acc_inter[dk].thread_elements()[0];
        float ge1 = acc_inter[dk].thread_elements()[1];
        float ci = ci_row[m], si = si_row[m];
        float ce = ce_row[m], se = se_row[m];
        float r0 = (gi0 * ci + gi1 * si) + (ge0 * ce + ge1 * se);
        float r1 = (gi1 * ci - gi0 * si) + (ge1 * ce - ge0 * se);

        if (HAS_TAIL) {{
            float gt0 = acc_tail[dk].thread_elements()[0];
            float gt1 = acc_tail[dk].thread_elements()[1];
            if (TAIL_HAS_PHASE) {{
                float cw = tail_cos[m], sw = tail_sin[m];
                r0 += gt0 * cw + gt1 * sw;
                r1 += gt1 * cw - gt0 * sw;
            }} else {{
                r0 += gt0;
                r1 += gt1;
            }}
        }}

        if (SCORE_MODE != 0u) {{
            if (col < D_QK)      r0 = fma(-row_coef, float(row_src[col]), r0);
            if (col + 1u < D_QK) r1 = fma(-row_coef, float(row_src[col + 1u]), r1);
        }}

        if (col < D_QK)      row_dst[col]      = T(r0 * post_scale);
        if (col + 1u < D_QK) row_dst[col + 1u] = T(r1 * post_scale);
    }}
}}

template <uint ROWS, uint TG, uint MODE, uint BIAS_MODE>
inline void load_tile_pope_ex(
    device const T* src,
    device const float* freqs_ptr,
    device const float* bias_ptr,
    device const int* bias_ids_ptr,
    uint head_q, uint H_q,
    threadgroup T* dst_c,
    threadgroup T* dst_s,
    uint base_row, uint max_rows, uint tid
) {{
    for (uint idx = tid; idx < ROWS * D_QK_PAD; idx += TG) {{
        uint r = idx / D_QK_PAD;
        uint c = idx - r * D_QK_PAD;
        uint gr = base_row + r;
        uint s_off = r * D_QK_STRIDE + c;

        if (gr >= max_rows || c >= D_QK) {{
            if (MODE != 1u) dst_c[s_off] = T(0.0f);
            if (MODE != 0u) dst_s[s_off] = T(0.0f);
            continue;
        }}

        ulong pos = (ulong)gr * D_QK + c;
        float mu = softplus_f(float(src[pos]));
        float bv = 0.0f;
        if (BIAS_MODE == 1u) {{
            bv = bias_ptr[c];
        }} else if (BIAS_MODE == 2u) {{
            int bid = bias_ids_ptr[gr];
            bv = (bid >= 0) ? bias_ptr[((ulong)bid * H_q + head_q) * D_QK + c] : 0.0f;
        }}
        float phi = freqs_ptr[pos] - bv;
        float sv, cv;
        fast_sincos(phi, sv, cv);
        if (MODE != 1u) dst_c[s_off] = T(mu * cv);
        if (MODE != 0u) dst_s[s_off] = T(mu * sv);
    }}
}}

template <uint ROWS, uint TG, uint MODE, bool USE_BIAS>
inline void load_tile_pope(
    device const T* src,
    device const float* freqs_ptr,
    device const float* bias_row,
    threadgroup T* dst_c,
    threadgroup T* dst_s,
    uint base_row, uint max_rows, uint tid
) {{
    load_tile_pope_ex<ROWS, TG, MODE, USE_BIAS ? 1u : 0u>(
        src, freqs_ptr, bias_row, nullptr, 0u, 1u, dst_c, dst_s, base_row, max_rows, tid
    );
}}

template <uint BI, uint TG, bool USE_BIAS, bool DUAL_SMEM>
inline void load_qk_tile(
    device const T* src,
    device const float* pos0,
    device const float* pos1,
    threadgroup T* smem_a,
    threadgroup T* smem_ps,
    uint start, uint max_rows, uint tid
) {{
    if (HAS_POPE) {{
        load_tile_pope<BI, TG, DUAL_SMEM ? 2u : 0u, USE_BIAS>(src, pos0, pos1, smem_a, smem_ps, start, max_rows, tid);
        return;
    }}

    if (HAS_ROTARY) {{
        load_tile_rotary<BI, TG>(src, pos0, pos1, smem_a, start, max_rows, tid);
        return;
    }}

    load_tile<BI, TG, false>(src, smem_a, start, max_rows, tid);
}}

template <uint BO, uint BI, uint TG, uint BIAS_MODE, bool DUAL_SMEM>
inline void load_sg_frags_pope_ex(
    device const T* src,
    device const float* freqs_ptr,
    device const float* bias_ptr,
    device const int* bias_ids_ptr,
    uint head_q, uint H_q,
    threadgroup T* smem_c,
    threadgroup T* smem_s,
    thread simdgroup_matrix<T, 8, 8> frags_c[DK_QK],
    thread simdgroup_matrix<T, 8, 8> frags_s[DK_QK],
    uint base_row, uint max_rows, uint sg, uint tid
) {{
    const uint sg_row = sg * 8u;

    for (uint off = 0; off < BO; off += BI) {{
        if (DUAL_SMEM) {{
            load_tile_pope_ex<BI, TG, 2u, BIAS_MODE>(src, freqs_ptr, bias_ptr, bias_ids_ptr, head_q, H_q, smem_c, smem_s, base_row + off, max_rows, tid);
            SYNC();
            load_sg_slice<BI>(smem_c, frags_c, sg_row, off);
            load_sg_slice<BI>(smem_s, frags_s, sg_row, off);
            SYNC();
            continue;
        }}

        load_tile_pope_ex<BI, TG, 0u, BIAS_MODE>(src, freqs_ptr, bias_ptr, bias_ids_ptr, head_q, H_q, smem_c, smem_c, base_row + off, max_rows, tid);
        SYNC();
        load_sg_slice<BI>(smem_c, frags_c, sg_row, off);
        SYNC();

        load_tile_pope_ex<BI, TG, 1u, BIAS_MODE>(src, freqs_ptr, bias_ptr, bias_ids_ptr, head_q, H_q, smem_c, smem_c, base_row + off, max_rows, tid);
        SYNC();
        load_sg_slice<BI>(smem_c, frags_s, sg_row, off);
        SYNC();
    }}
}}

template <uint BO, uint BI, uint TG, bool USE_BIAS, bool DUAL_SMEM>
inline void load_sg_frags_pope(
    device const T* src,
    device const float* freqs_ptr,
    device const float* bias_row,
    threadgroup T* smem_c,
    threadgroup T* smem_s,
    thread simdgroup_matrix<T, 8, 8> frags_c[DK_QK],
    thread simdgroup_matrix<T, 8, 8> frags_s[DK_QK],
    uint base_row, uint max_rows, uint sg, uint tid
) {{
    load_sg_frags_pope_ex<BO, BI, TG, USE_BIAS ? 1u : 0u, DUAL_SMEM>(
        src, freqs_ptr, bias_row, nullptr, 0u, 1u, smem_c, smem_s, frags_c, frags_s, base_row, max_rows, sg, tid
    );
}}

template <bool USE_BIAS, bool HAS_TAIL = false, bool TAIL_HAS_PHASE = false>
inline void store_sg_tile_pope(
    thread const simdgroup_matrix<float, 8, 8> acc_c[DK_QK],
    thread const simdgroup_matrix<float, 8, 8> acc_s[DK_QK],
    thread const simdgroup_matrix<float, 8, 8> acc_tail[DK_QK],
    device const T* src,
    device const float* freqs_ptr,
    device const float* bias_row,
    device T* dst,
    device float* d_bias_row,
    uint row_base, uint max_rows, uint2 coord, float post_scale,
    bool do_dx, bool do_dbias, float row_coef = 0.0f,
    device const float* tail_phi = nullptr
) {{
    if (row_base >= max_rows) return;
    const uint global_row = row_base + coord.x;
    const bool row_ok = (global_row < max_rows);

    #pragma unroll
    for (uint dk = 0; dk < DK_QK; ++dk) {{
        #pragma unroll
        for (uint e = 0; e < 2u; ++e) {{
            uint col = dk * 8u + coord.y + e;
            float db = 0.0f;
            if (row_ok && col < D_QK) {{
                ulong idx = (ulong)global_row * D_QK + col;
                float x = float(src[idx]);
                float bv = USE_BIAS ? bias_row[col] : 0.0f;
                float phi = freqs_ptr[idx] - bv;
                float sv, cv;
                fast_sincos(phi, sv, cv);
                float mu = softplus_f(x);
                float gc = acc_c[dk].thread_elements()[e] * post_scale;
                float gs = acc_s[dk].thread_elements()[e] * post_scale;
                float gt = HAS_TAIL ? (acc_tail[dk].thread_elements()[e] * post_scale) : 0.0f;
                float st = 0.0f, ct = 1.0f;
                if (HAS_TAIL && TAIL_HAS_PHASE)
                    fast_sincos(tail_phi[col] - bv, st, ct);
                if (do_dx) {{
                    float proj = gc * cv + gs * sv;
                    if (HAS_TAIL) proj = fma(gt, ct, proj);
                    if (SCORE_MODE != 0u) proj = fma(-(row_coef * post_scale), mu, proj);
                    dst[idx] = T(sigmoid_f(x) * proj);
                }}
                if (USE_BIAS && do_dbias) {{
                    db = mu * (gc * sv - gs * cv);
                    if (HAS_TAIL && TAIL_HAS_PHASE) db = fma(mu * gt, st, db);
                }}
            }}
            if (USE_BIAS && do_dbias) {{
                db = sg_col_sum(db);
                if (coord.x == 0u && col < D_QK)
                    atomic_add_f32(d_bias_row + col, db);
            }}
        }}
    }}
}}

template <bool HAS_TAIL = false>
inline void store_sg_tile_dual_pope_q(
    thread const simdgroup_matrix<float, 8, 8> acc_ic[DK_QK],
    thread const simdgroup_matrix<float, 8, 8> acc_is[DK_QK],
    thread const simdgroup_matrix<float, 8, 8> acc_ec[DK_QK],
    thread const simdgroup_matrix<float, 8, 8> acc_es[DK_QK],
    thread const simdgroup_matrix<float, 8, 8> acc_tail[DK_QK],
    device const T* src,
    device const float* freqs_i, device const float* freqs_e,
    device const float* bias_i_ptr, device const int* bias_ids_ptr, device const float* bias_e_row,
    device T* dst,
    device float* d_bias_base,
    uint head_q, uint H_q,
    uint row_base, uint max_rows, uint2 coord, float post_scale,
    bool do_dq, bool do_intra_bias, bool do_inter_bias, float row_coef = 0.0f,
    device const float* tail_phi = nullptr
) {{
    if (row_base >= max_rows) return;
    const uint global_row = row_base + coord.x;
    const bool row_ok = (global_row < max_rows);
    const int bid = (POPE_INTRA_BIAS_MODE == 2u && row_ok) ? bias_ids_ptr[global_row] : -1;

    #pragma unroll
    for (uint dk = 0; dk < DK_QK; ++dk) {{
        #pragma unroll
        for (uint e = 0; e < 2u; ++e) {{
            uint col = dk * 8u + coord.y + e;
            float db_i = 0.0f, db_e = 0.0f;
            if (row_ok && col < D_QK) {{
                ulong idx = (ulong)global_row * D_QK + col;
                float x = float(src[idx]);
                float mu = softplus_f(x);
                float bi = 0.0f;
                if (POPE_INTRA_BIAS_MODE == 1u) bi = bias_i_ptr[col];
                else if (POPE_INTRA_BIAS_MODE == 2u && bid >= 0) bi = bias_i_ptr[((ulong)bid * H_q + head_q) * D_QK + col];
                float be = HAS_POPE_INTER_BIAS ? bias_e_row[col] : 0.0f;
                float si, ci, se, ce;
                fast_sincos(freqs_i[idx] - bi, si, ci);
                fast_sincos(freqs_e[idx] - be, se, ce);
                float gic = acc_ic[dk].thread_elements()[e] * post_scale;
                float gis = acc_is[dk].thread_elements()[e] * post_scale;
                float gec = acc_ec[dk].thread_elements()[e] * post_scale;
                float ges = acc_es[dk].thread_elements()[e] * post_scale;
                float gt = HAS_TAIL ? (acc_tail[dk].thread_elements()[e] * post_scale) : 0.0f;
                float st = 0.0f, ct = 1.0f;
                if (HAS_TAIL)
                    fast_sincos(tail_phi[col] - be, st, ct);
                if (do_dq) {{
                    float proj = (gic * ci + gis * si) + (gec * ce + ges * se);
                    if (HAS_TAIL) proj = fma(gt, ct, proj);
                    if (SCORE_MODE != 0u) proj = fma(-(row_coef * post_scale), mu, proj);
                    dst[idx] = T(sigmoid_f(x) * proj);
                }}
                if (POPE_INTRA_BIAS_MODE != 0u && do_intra_bias)
                    db_i = mu * (gic * si - gis * ci);
                if (HAS_POPE_INTER_BIAS && do_inter_bias) {{
                    db_e = mu * (gec * se - ges * ce);
                    if (HAS_TAIL) db_e = fma(mu * gt, st, db_e);
                }}
            }}
            if (POPE_INTRA_BIAS_MODE == 1u && do_intra_bias) {{
                float s = sg_col_sum(db_i);
                if (coord.x == 0u && col < D_QK)
                    atomic_add_f32(d_bias_base + (ulong)head_q * D_QK + col, s);
            }} else if (POPE_INTRA_BIAS_MODE == 2u && do_intra_bias) {{
                for (uint m = 0u; m < NUM_INTRA_BIASES; ++m) {{
                    float s = sg_col_sum((bid == (int)m) ? db_i : 0.0f);
                    if (coord.x == 0u && col < D_QK && s != 0.0f)
                        atomic_add_f32(d_bias_base + ((ulong)m * H_q + head_q) * D_QK + col, s);
                }}
            }}
            if (HAS_POPE_INTER_BIAS && do_inter_bias) {{
                float s = sg_col_sum(db_e);
                if (coord.x == 0u && col < D_QK)
                    atomic_add_f32(d_bias_base + ((ulong)NUM_INTRA_BIASES * H_q + head_q) * D_QK + col, s);
            }}
        }}
    }}
}}

template <bool HAS_TAIL = false>
inline void store_sg_tile_dual_pope_k(
    thread const simdgroup_matrix<float, 8, 8> acc_ic[DK_QK],
    thread const simdgroup_matrix<float, 8, 8> acc_is[DK_QK],
    thread const simdgroup_matrix<float, 8, 8> acc_ec[DK_QK],
    thread const simdgroup_matrix<float, 8, 8> acc_es[DK_QK],
    thread const simdgroup_matrix<float, 8, 8> acc_tail[DK_QK],
    device const T* src,
    device const float* freqs_i, device const float* freqs_e,
    device T* dst,
    uint row_base, uint max_rows, uint2 coord, float post_scale, float row_coef = 0.0f
) {{
    const uint global_row = row_base + coord.x;
    if (global_row >= max_rows) return;

    #pragma unroll
    for (uint dk = 0; dk < DK_QK; ++dk) {{
        #pragma unroll
        for (uint e = 0; e < 2u; ++e) {{
            uint col = dk * 8u + coord.y + e;
            if (col < D_QK) {{
                ulong idx = (ulong)global_row * D_QK + col;
                float x = float(src[idx]);
                float mu = softplus_f(x);
                float si, ci, se, ce;
                fast_sincos(freqs_i[idx], si, ci);
                fast_sincos(freqs_e[idx], se, ce);
                float gic = acc_ic[dk].thread_elements()[e] * post_scale;
                float gis = acc_is[dk].thread_elements()[e] * post_scale;
                float gec = acc_ec[dk].thread_elements()[e] * post_scale;
                float ges = acc_es[dk].thread_elements()[e] * post_scale;
                float proj = (gic * ci + gis * si) + (gec * ce + ges * se);
                if (HAS_TAIL) proj = fma(acc_tail[dk].thread_elements()[e], post_scale, proj);
                if (SCORE_MODE != 0u) proj = fma(-(row_coef * post_scale), mu, proj);
                dst[idx] = T(sigmoid_f(x) * proj);
            }}
        }}
    }}
}}

inline float eval_rel_proj(
    device const float* rel_w,
    device const float* rel_bank,
    ulong q_row_idx,
    int gq, int gk,
    int causal_offset, uint rel_max_dist, uint prefix_kv, uint pos_max_past = 0u
) {{
    if (!HAS_REL_PROJ) return 0.0f;
    if (gk < (int)prefix_kv) return 0.0f;
    int dist = gq + causal_offset - gk;
    if (dist < 0 || dist >= (int)rel_max_dist || (HAS_POS_CUTOFF && dist > (int)pos_max_past)) return 0.0f;
    device const float* w_row = rel_w + q_row_idx * REL_R;
    float acc = 0.0f;
    for (uint r = 0; r < REL_R; ++r)
        acc = fma(w_row[r], rel_bank[(ulong)r * rel_max_dist + (uint)dist], acc);
    return acc;
}}

// simdgroup matrix multiply helpers

template <uint TILES_OUT, bool IS_V, bool ACCUM = false>
inline void mma_nt(
    thread const simdgroup_matrix<T, 8, 8> a[Dim<IS_V>::TILES],
    threadgroup T* b_smem,
    thread simdgroup_matrix<float, 8, 8> out[TILES_OUT]
) {{
    constexpr uint STRIDE = Dim<IS_V>::STRIDE, TILES = Dim<IS_V>::TILES;

    #pragma unroll
    for (uint t = 0; t < TILES_OUT; ++t) {{
        simdgroup_matrix<float, 8, 8> acc;
        if (ACCUM) {{
            acc = out[t];
        }} else {{
            acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }}
        #pragma unroll
        for (uint dk = 0; dk < TILES; ++dk) {{
            simdgroup_matrix<T, 8, 8> b_frag;
            simdgroup_load(b_frag, b_smem + (t * 8u) * STRIDE + dk * 8u, STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a[dk], b_frag, acc);
        }}
        out[t] = acc;
    }}
}}

template <uint TILES_IN, uint SS, bool IS_V>
inline void mma_nn_acc(
    threadgroup T* p_smem,
    threadgroup T* b_smem,
    thread simdgroup_matrix<float, 8, 8> acc[Dim<IS_V>::TILES]
) {{
    constexpr uint STRIDE = Dim<IS_V>::STRIDE, TILES = Dim<IS_V>::TILES;
    SG_SYNC();

    #pragma unroll
    for (uint t = 0; t < TILES_IN; ++t) {{
        simdgroup_matrix<T, 8, 8> p_frag;
        simdgroup_load(p_frag, p_smem + t * 8u, SS);
        #pragma unroll
        for (uint dk = 0; dk < TILES; ++dk) {{
            simdgroup_matrix<T, 8, 8> b_frag;
            simdgroup_load(b_frag, b_smem + (t * 8u) * STRIDE + dk * 8u, STRIDE);
            simdgroup_multiply_accumulate(acc[dk], p_frag, b_frag, acc[dk]);
        }}
    }}
    SG_SYNC();
}}

template <uint BT, uint BI, uint TG, uint BIAS_MODE, bool DUAL_SMEM>
inline void mma_qk_pope_sin_ex(
    thread const simdgroup_matrix<T, 8, 8> a_s[DK_QK],
    device const T* b_src,
    device const float* b_pos0,
    device const float* b_pos1,
    device const int* b_bias_ids,
    uint head_q, uint H_q,
    threadgroup T* smem_a,
    threadgroup T* smem_ps,
    thread simdgroup_matrix<float, 8, 8> s_frag[BT],
    uint start, uint max_rows, uint tid
) {{
    if (DUAL_SMEM) {{
        mma_nt<BT, false, true>(a_s, smem_ps, s_frag);
        return;
    }}

    SYNC();
    load_tile_pope_ex<BI, TG, 1u, BIAS_MODE>(b_src, b_pos0, b_pos1, b_bias_ids, head_q, H_q, smem_a, smem_a, start, max_rows, tid);
    SYNC();
    mma_nt<BT, false, true>(a_s, smem_a, s_frag);
}}

template <uint BT, uint BI, uint TG, bool USE_BIAS, bool DUAL_SMEM>
inline void mma_qk_pope_sin(
    thread const simdgroup_matrix<T, 8, 8> a_s[DK_QK],
    device const T* b_src,
    device const float* b_pos0,
    device const float* b_pos1,
    threadgroup T* smem_a,
    threadgroup T* smem_ps,
    thread simdgroup_matrix<float, 8, 8> s_frag[BT],
    uint start, uint max_rows, uint tid
) {{
    mma_qk_pope_sin_ex<BT, BI, TG, USE_BIAS ? 1u : 0u, DUAL_SMEM>(
        a_s, b_src, b_pos0, b_pos1, nullptr, 0u, 1u, smem_a, smem_ps, s_frag, start, max_rows, tid
    );
}}

template <uint BT, uint BI, uint TG, uint SS, uint BIAS_MODE, bool DUAL_SMEM>
inline void accum_dqk_pope_ex(
    threadgroup T* p_sg,
    device const T* b_src,
    device const float* b_pos0,
    device const float* b_pos1,
    device const int* b_bias_ids,
    uint head_q, uint H_q,
    threadgroup T* smem_a,
    threadgroup T* smem_ps,
    thread simdgroup_matrix<float, 8, 8> acc_c[DK_QK],
    thread simdgroup_matrix<float, 8, 8> acc_s[DK_QK],
    uint start, uint max_rows, uint tid
) {{
    if (DUAL_SMEM) {{
        mma_nn_acc<BT, SS, false>(p_sg, smem_a, acc_c);
        mma_nn_acc<BT, SS, false>(p_sg, smem_ps, acc_s);
        return;
    }}

    mma_nn_acc<BT, SS, false>(p_sg, smem_a, acc_s);
    SYNC();
    load_tile_pope_ex<BI, TG, 0u, BIAS_MODE>(b_src, b_pos0, b_pos1, b_bias_ids, head_q, H_q, smem_a, smem_a, start, max_rows, tid);
    SYNC();
    mma_nn_acc<BT, SS, false>(p_sg, smem_a, acc_c);
}}

template <uint BT, uint BI, uint TG, uint SS, bool USE_BIAS, bool DUAL_SMEM>
inline void accum_dqk_pope(
    threadgroup T* p_sg,
    device const T* b_src,
    device const float* b_pos0,
    device const float* b_pos1,
    threadgroup T* smem_a,
    threadgroup T* smem_ps,
    thread simdgroup_matrix<float, 8, 8> acc_c[DK_QK],
    thread simdgroup_matrix<float, 8, 8> acc_s[DK_QK],
    uint start, uint max_rows, uint tid
) {{
    accum_dqk_pope_ex<BT, BI, TG, SS, USE_BIAS ? 1u : 0u, DUAL_SMEM>(
        p_sg, b_src, b_pos0, b_pos1, nullptr, 0u, 1u, smem_a, smem_ps, acc_c, acc_s, start, max_rows, tid
    );
}}

template <uint BT, uint BI>
inline void accum_rel_proj_grads(
    thread const float ds_vals[BT * 2],
    device const float* rel_w,
    device const float* rel_bank,
    device float* d_rel_w,
    device float* d_rel_bank,
    ulong q_off, uint q_start, uint sg, uint q_row, int k_start,
    uint N_q, uint N_k, int causal_offset, uint rel_max_dist, uint prefix_kv,
    uint2 coord, bool do_rel_w, bool do_rel_bank, uint pos_max_past = 0u
) {{
    if (!HAS_REL_PROJ || !(do_rel_w || do_rel_bank)) return;

    const int eff_max_dist = HAS_POS_CUTOFF ? min((int)rel_max_dist, (int)pos_max_past + 1) : (int)rel_max_dist;
    const int sg_q0 = (int)(q_start + sg * 8u);
    const int d_min = sg_q0 + causal_offset - (k_start + (int)BI - 1);
    const int d_max = sg_q0 + 7 + causal_offset - max(k_start, (int)prefix_kv);
    if (k_start + (int)BI <= (int)prefix_kv || d_max < 0 || d_min >= eff_max_dist) return;

    for (uint r = 0; r < REL_R; ++r) {{
        float dw_acc = 0.0f;
        const float w_qr = (do_rel_bank && q_row < N_q) ? rel_w[(q_off + q_row) * REL_R + r] : 0.0f;

        #pragma unroll
        for (uint t = 0; t < BT; ++t) {{
            #pragma unroll
            for (uint e = 0; e < 2u; ++e) {{
                int gk = k_start + (int)(t * 8u + coord.y + e);
                int dist = (int)q_row + causal_offset - gk;
                if (q_row >= N_q || gk < (int)prefix_kv || gk >= (int)N_k || dist < 0 || dist >= eff_max_dist) continue;

                float dsv = ds_vals[t * 2u + e];
                ulong bank_idx = (ulong)r * rel_max_dist + (uint)dist;
                if (do_rel_w) dw_acc = fma(dsv, rel_bank[bank_idx], dw_acc);
                if (do_rel_bank && dsv != 0.0f) atomic_add_f32(d_rel_bank + bank_idx, dsv * w_qr);
            }}
        }}

        if (!do_rel_w) continue;

        dw_acc = sg_row_sum(dw_acc);
        if (coord.y == 0u && q_row < N_q)
            d_rel_w[(q_off + q_row) * REL_R + r] += dw_acc;
    }}
}}

template <bool IS_V>
inline void store_sg_tile(
    thread const simdgroup_matrix<float, 8, 8> acc[Dim<IS_V>::TILES],
    device T* dst, uint row_base, uint max_rows, uint2 coord, float post_scale
) {{
    constexpr uint EXACT = Dim<IS_V>::EXACT, TILES = Dim<IS_V>::TILES;
    const uint global_row = row_base + coord.x;
    if (global_row >= max_rows) return;

    device T* row_dst = dst + (ulong)global_row * EXACT;

    #pragma unroll
    for (uint dk = 0; dk < TILES; ++dk) {{
        uint col = dk * 8u + coord.y;
        float v0 = acc[dk].thread_elements()[0] * post_scale;
        float v1 = acc[dk].thread_elements()[1] * post_scale;
        if (col < EXACT) row_dst[col] = T(v0);
        if (col + 1u < EXACT) row_dst[col + 1u] = T(v1);
    }}
}}

inline void store_sg_tile_qk(
    thread const simdgroup_matrix<float, 8, 8> acc[DK_QK],
    device const T* src, device T* dst,
    uint row_base, uint max_rows, uint2 coord, float post_scale, float row_coef
) {{
    const uint global_row = row_base + coord.x;
    if (global_row >= max_rows) return;

    device const T* row_src = src + (ulong)global_row * D_QK;
    device T* row_dst = dst + (ulong)global_row * D_QK;

    #pragma unroll
    for (uint dk = 0; dk < DK_QK; ++dk) {{
        uint col = dk * 8u + coord.y;
        float a0 = acc[dk].thread_elements()[0];
        float a1 = acc[dk].thread_elements()[1];
        if (SCORE_MODE != 0u) {{
            if (col < D_QK)      a0 = fma(-row_coef, float(row_src[col]), a0);
            if (col + 1u < D_QK) a1 = fma(-row_coef, float(row_src[col + 1u]), a1);
        }}
        if (col < D_QK)      row_dst[col]      = T(a0 * post_scale);
        if (col + 1u < D_QK) row_dst[col + 1u] = T(a1 * post_scale);
    }}
}}

// euclidean & minkowski hyperbolic score helpers

inline float flash_asinh_over_x(float z) {{
    if (z < 1e-3f) {{
        float z2 = z * z;
        return 1.0f - z2 * (1.0f / 6.0f) + (z2 * z2) * (3.0f / 40.0f);
    }}
    return asinh(z) / z;
}}

inline float flash_geod_dd_dc(float d_l, float z, float c, float inv_r) {{
    if (z < 0.1f) {{
        float z2 = z * z;
        float poly = 1.0f - z2 * (0.9f - z2 * (0.80357143f - z2 * 0.72916667f));
        return -(d_l * d_l * d_l) * (1.0f / 24.0f) * poly;
    }}
    return (d_l / (2.0f * c)) * (inv_r - asinh(z) / z);
}}

inline float get_curv(device const float* curv_ptr, uint head_q, float curv_scalar) {{
    if (!HAS_MINKOWSKI) return 0.0f;
    return CURV_IS_TENSOR ? curv_ptr[CURV_PER_HEAD ? head_q : 0u] : curv_scalar;
}}

inline float eval_raw_score(float dot, float a_sq, float u_a, float b_sq, float u_b, float curv) {{
    if (SCORE_MODE == 1u)
        return fma(2.0f, dot, -(a_sq + b_sq));
    if (SCORE_MODE == 2u) {{
        float num = fma(curv * a_sq, b_sq, a_sq + b_sq);
        float den = fma(u_a, u_b, 1.0f);
        return dot - num / den;
    }}
    if (SCORE_MODE == 3u) {{
        float sum_sq = a_sq + b_sq;
        float two_dot = 2.0f * dot;
        float d_plus  = sqrt(max(sum_sq + two_dot, 0.0f) + ANTIPODAL_EPS);
        float d_minus = sqrt(max(sum_sq - two_dot, 0.0f) + ANTIPODAL_EPS);
        return d_plus - d_minus;
    }}
    if (SCORE_MODE == 4u || SCORE_MODE == 5u) {{
        float num = fma(curv * a_sq, b_sq, a_sq + b_sq);
        float den = fma(u_a, u_b, 1.0f);
        float two_hyp = 2.0f * (num / den);
        float two_dot = 2.0f * dot;
        float d_minus = sqrt(max(two_hyp - two_dot, 0.0f) + ANTIPODAL_EPS);
        float half_sc = 0.5f * sqrt(curv);
        float g_minus = d_minus * flash_asinh_over_x(half_sc * d_minus);
        if (SCORE_MODE == 5u) return -g_minus;
        float d_plus = sqrt(max(two_hyp + two_dot, 0.0f) + ANTIPODAL_EPS);
        return d_plus * flash_asinh_over_x(half_sc * d_plus) - g_minus;
    }}
    return dot;
}}

inline float2 antipodal_bwd_weights(float dot, float a_sq, float b_sq) {{
    float sum_sq = a_sq + b_sq;
    float two_dot = 2.0f * dot;
    float sp = sum_sq + two_dot;
    float sm = sum_sq - two_dot;
    float gp = (sp > 0.0f) ? rsqrt(sp + ANTIPODAL_EPS) : 0.0f;
    float gm = (sm > 0.0f) ? rsqrt(sm + ANTIPODAL_EPS) : 0.0f;
    return float2(gp + gm, gm - gp);
}}

inline float minkowski_dc_factor(float a_sq, float u_a, float b_sq, float u_b) {{
    float diff = fma(a_sq, u_b, -b_sq * u_a);
    float prod = u_a * u_b;
    float p1 = prod + 1.0f;
    return (diff * diff) / (2.0f * prod * p1 * p1);
}}

inline float3 geod_minkowski_bwd_weights(
    float dot, float a_sq, float u_a, float b_sq, float u_b, float curv, bool is_antipodal, bool need_dc
) {{
    float num = fma(curv * a_sq, b_sq, a_sq + b_sq);
    float den = fma(u_a, u_b, 1.0f);
    float two_hyp = 2.0f * (num / den);
    float two_dot = 2.0f * dot;
    float sm = two_hyp - two_dot;
    float dm = sqrt(max(sm, 0.0f) + ANTIPODAL_EPS);
    float half_sc = 0.5f * sqrt(curv);
    float zm = half_sc * dm;
    float inv_rm = rsqrt(1.0f + zm * zm);
    float gm = (sm > 0.0f) ? (inv_rm / dm) : 0.0f;

    if (!is_antipodal) {{
        float dc = need_dc ? fma(gm, minkowski_dc_factor(a_sq, u_a, b_sq, u_b),
                                 -flash_geod_dd_dc(dm, zm, curv, inv_rm))
                           : 0.0f;
        return float3(gm, gm * u_b, dc);
    }}

    float sp = two_hyp + two_dot;
    float dp = sqrt(max(sp, 0.0f) + ANTIPODAL_EPS);
    float zp = half_sc * dp;
    float inv_rp = rsqrt(1.0f + zp * zp);
    float gp = (sp > 0.0f) ? (inv_rp / dp) : 0.0f;
    float g_self = gm - gp;
    float dc = need_dc ? fma(g_self, minkowski_dc_factor(a_sq, u_a, b_sq, u_b),
                             flash_geod_dd_dc(dp, zp, curv, inv_rp) - flash_geod_dd_dc(dm, zm, curv, inv_rm))
                       : 0.0f;
    return float3(gp + gm, g_self * u_b, dc);
}}

inline float3 eval_score_bwd_weights(
    float dot, float a_sq, float u_a, float b_sq, float u_b, float curv, bool need_dc
) {{
    if (SCORE_MODE == 3u) {{
        float2 aw = antipodal_bwd_weights(dot, a_sq, b_sq);
        return float3(aw.x, aw.y, 0.0f);
    }}
    if (SCORE_MODE == 4u || SCORE_MODE == 5u)
        return geod_minkowski_bwd_weights(dot, a_sq, u_a, b_sq, u_b, curv, SCORE_MODE == 4u, need_dc);
    return float3(1.0f, 0.0f, 0.0f);
}}

inline void load_stat_tile(
    device const float* sq_ptr, threadgroup float* smem_sq, threadgroup float* smem_u,
    int start, uint max_rows, uint len, float curv, uint tid
) {{
    if (SCORE_MODE == 0u || tid >= len) return;
    uint gr = (uint)start + tid;
    float sq = (gr < max_rows) ? sq_ptr[gr] : 0.0f;
    smem_sq[tid] = sq;
    if (HAS_MINKOWSKI)
        smem_u[tid] = sqrt(fma(curv, sq, 1.0f));
}}

// rowwise squared L2 norm (supports plain, rotary/xpos, and pope)

kernel void flash_row_norm_sq(
    device const T* X [[buffer(0)]],
    device const float* pos0 [[buffer(1)]],
    device const float* pos1 [[buffer(2)]],
    device float* out_sq [[buffer(3)]],
    constant ulong4& cfg [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    const uint N = (uint)cfg.x, H = (uint)cfg.y, pos_mode = (uint)cfg.z;
    const bool pos_batched = (cfg.w != 0ul);
    if (tg.x >= N) return;

    const uint row = tg.x, head = tg.y, batch = tg.z;
    const ulong row_idx = (ulong)(batch * H + head) * N + row;
    device const T* x_row = X + row_idx * D_QK;
    float sum_sq = 0.0f;

    if (pos_mode == 2u) {{
        for (uint d = lane; d < D_QK; d += 32u) {{
            float mu = softplus_f(float(x_row[d]));
            sum_sq = fma(mu, mu, sum_sq);
        }}
    }} else if (pos_mode == 1u) {{
        constexpr uint HALF_PAD = D_QK_PAD / 2u;
        const ulong pos_off = (pos_batched ? (ulong)batch * N * HALF_PAD : 0ul) + (ulong)row * HALF_PAD;
        for (uint m = lane; m < HALF_PAD; m += 32u) {{
            uint c0 = m * 2u;
            if (c0 >= D_QK) break;
            float x0 = float(x_row[c0]);
            float x1 = (c0 + 1u < D_QK) ? float(x_row[c0 + 1u]) : 0.0f;
            float cv = pos0[pos_off + m];
            float sv = pos1[pos_off + m];
            float scale_sq = fma(cv, cv, sv * sv);
            sum_sq = fma(scale_sq, fma(x0, x0, x1 * x1), sum_sq);
        }}
    }} else {{
        for (uint d = lane; d < D_QK; d += 32u) {{
            float v = float(x_row[d]);
            sum_sq = fma(v, v, sum_sq);
        }}
    }}

    sum_sq = simd_sum(sum_sq);
    if (lane == 0u) out_sq[row_idx] = sum_sq;
}}

// diagonal 8x8 matrix multiply rescale (keeps accumulators in hardware matrix registers)

template <uint N_TILES>
inline void rescale_acc_rows(
    thread simdgroup_matrix<float, 8, 8> acc[N_TILES],
    threadgroup float* diag64, uint2 coord, uint lane, float alpha
) {{
    diag64[lane] = 0.0f;
    diag64[lane + 32u] = 0.0f;
    SG_SYNC();

    if (coord.y == 0u) diag64[coord.x * 9u] = alpha;
    SG_SYNC();

    simdgroup_matrix<float, 8, 8> diag_mat;
    simdgroup_load(diag_mat, diag64, 8);

    #pragma unroll
    for (uint i = 0; i < N_TILES; ++i) {{
        simdgroup_matrix<float, 8, 8> rescaled;
        simdgroup_multiply(rescaled, diag_mat, acc[i]);
        acc[i] = rescaled;
    }}
    SG_SYNC();
}}

// score, probability, and bounds helpers

inline float cog_sign_f(float x) {{
    return (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f);
}}

inline bool is_head_cog(uint h, device const uchar* cog_mask) {{
    return (COG_MODE == 1u) || ((COG_MODE == 2u) && (cog_mask[h] != 0));
}}

inline float cog_mag(float sc, bool is_cog) {{
    return is_cog ? fabs(sc) : sc;
}}

inline float cog_signed_prob(float sc, float lse, bool is_cog) {{
    float p = fast::exp2(cog_mag(sc, is_cog) - lse);
    return is_cog ? (cog_sign_f(sc) * p) : p;
}}

inline float cog_ds(float p_sec2, float dp, float delta, bool is_cog) {{
    return is_cog ? fma(fabs(p_sec2), dp, -p_sec2 * delta) : (p_sec2 * (dp - delta));
}}

inline float score_log2(float raw, float score_scale, float softclamp, float inv_softclamp, float bias = 0.0f) {{
    float scaled = raw * score_scale;
    if (HAS_REL_PROJ) scaled += bias;
    if (HAS_SOFTCLAMP) return (softclamp * tanh(scaled * inv_softclamp)) * LOG2E_F;
    return HAS_REL_PROJ ? (scaled * LOG2E_F) : scaled;
}}

inline float prob_and_sec2(
    float raw, float lse, float score_scale, float softclamp, float inv_softclamp,
    thread float& sec2, float bias = 0.0f, bool is_cog = false
) {{
    if (HAS_SOFTCLAMP) {{
        float scaled = raw * score_scale + (HAS_REL_PROJ ? bias : 0.0f);
        float t = tanh(scaled * inv_softclamp);
        sec2 = 1.0f - t * t;
        float s = softclamp * t;
        if (!is_cog) return fast::exp2(fma(s, LOG2E_F, -lse));
        return cog_sign_f(s) * fast::exp2(fma(fabs(s), LOG2E_F, -lse));
    }}
    sec2 = 1.0f;
    if (HAS_REL_PROJ) {{
        float scaled = raw * score_scale + bias;
        if (!is_cog) return fast::exp2(fma(scaled, LOG2E_F, -lse));
        return cog_sign_f(scaled) * fast::exp2(fma(fabs(scaled), LOG2E_F, -lse));
    }}
    if (!is_cog) return fast::exp2(fma(raw, score_scale, -lse));
    return cog_signed_prob(raw * score_scale, lse, true);
}}

inline bool qk_in_bounds(int gq, int gk, int causal_offset, uint win) {{
    return (!HAS_CAUSAL || gk <= gq + causal_offset) && (!HAS_WINDOW || gk >= gq + causal_offset - (int)win + 1);
}}

inline bool qk_valid(int gq, int gk, uint c, uint N_q, uint N_k, int causal_offset, uint win, threadgroup const uchar* smem_mask) {{
    return (gq < (int)N_q) && (gk < (int)N_k) && qk_in_bounds(gq, gk, causal_offset, win) && (!HAS_KEY_MASK || smem_mask[c] != 0);
}}

inline bool full_mask_ok(device const uchar* mask, uint b, uint h, uint gq, uint gk, ulong mask_sb, ulong mask_sh, ulong mask_sq) {{
    return !HAS_FULL_MASK || (mask[(ulong)b * mask_sb + (ulong)h * mask_sh + (ulong)gq * mask_sq + gk] != 0);
}}

inline bool qk_full_valid(
    bool interior, uint q_row, int gk, uint c, uint N_q, uint N_k,
    int causal_offset, uint win, threadgroup const uchar* smem_mask,
    device const uchar* key_mask, ulong full_mask_row
) {{
    if (interior) return true;
    if (!qk_valid((int)q_row, gk, c, N_q, N_k, causal_offset, win, smem_mask)) return false;
    return !HAS_FULL_MASK || (key_mask[full_mask_row + (uint)gk] != 0);
}}

inline bool kq_full_valid(
    bool interior, bool k_valid, int gq, uint k_row, uint N_q,
    int causal_offset, uint win, device const uchar* key_mask,
    uint batch_idx, uint head_q, ulong mask_sb, ulong mask_sh, ulong mask_sq
) {{
    if (interior) return true;
    if (!k_valid || gq >= (int)N_q) return false;
    if (!qk_in_bounds(gq, (int)k_row, causal_offset, win)) return false;
    return full_mask_ok(key_mask, batch_idx, head_q, (uint)gq, k_row, mask_sb, mask_sh, mask_sq);
}}

inline bool tile_interior(int qb, uint bq, int kb, uint bk, uint N_q, uint N_k, int causal_offset, uint win) {{
    if (HAS_KEY_MASK || HAS_FULL_MASK) return false;
    bool ok = (qb + (int)bq <= (int)N_q) && (kb + (int)bk <= (int)N_k);
    if (HAS_CAUSAL) ok = ok && (kb + (int)bk - 1 <= qb + causal_offset);
    if (HAS_WINDOW) ok = ok && (kb >= qb + (int)bq - 1 + causal_offset - (int)win + 1);
    return ok;
}}

inline int2 k_loop_bounds(uint q_start, uint BO, uint BI, uint N_q, uint N_k, int causal_offset, uint win) {{
    int lo = HAS_WINDOW ? (max(0, (int)q_start + causal_offset - (int)win + 1) / (int)BI) * (int)BI : 0;
    int hi = HAS_CAUSAL ? min((int)N_k, (int)min(q_start + BO, N_q) - 1 + causal_offset + 1) : (int)N_k;
    return int2(lo, hi);
}}

inline int2 q_loop_bounds(uint k_start, uint BO, uint BI, uint N_q, uint N_k, int causal_offset, uint win) {{
    int lo = HAS_CAUSAL ? (max(0, (int)k_start - causal_offset) / (int)BI) * (int)BI : 0;
    int hi = HAS_WINDOW ? min((int)N_q, (int)min(k_start + BO, N_k) - 1 - causal_offset + (int)win) : (int)N_q;
    return int2(lo, hi);
}}

// composable 2-buffer GradMask bytecode evaluator (compiled out when MODE == 0)

inline ulong gm_u62(device const int* ibuf, uint idx) {{
    return ulong(uint(ibuf[idx])) | (ulong(uint(ibuf[idx + 1u])) << 31ul);
}}

inline float gm_track_f(device const int* ibuf, device const float* fbuf, uint meta_base, uint tid, uint b, uint h, uint gq, uint gk) {{
    uint t = meta_base + tid * 10u;
    ulong off = gm_u62(ibuf, t)
              + (ulong)b  * gm_u62(ibuf, t + 2u)
              + (ulong)h  * gm_u62(ibuf, t + 4u)
              + (ulong)gq * gm_u62(ibuf, t + 6u)
              + (ulong)gk * gm_u62(ibuf, t + 8u);
    return fbuf[off];
}}

inline int gm_track_seg(device const int* ibuf, uint meta_base, uint tid, uint b, uint pos) {{
    uint t = meta_base + tid * 10u;
    ulong sp = gm_u62(ibuf, t + 6u) + gm_u62(ibuf, t + 8u);
    ulong off = gm_u62(ibuf, t) + (ulong)b * gm_u62(ibuf, t + 2u) + (ulong)pos * sp;
    return ibuf[off];
}}

inline float gm_eval_seg_rule(device const int* ibuf, device const float* fbuf, uint meta_base, uint q_tid, uint k_tid, uint r_tid, uint b, uint gq, uint gk) {{
    int qs = gm_track_seg(ibuf, meta_base, q_tid, b, gq);
    int ks = gm_track_seg(ibuf, meta_base, k_tid, b, gk);
    uint rt = meta_base + r_tid * 10u;
    ulong r_base = gm_u62(ibuf, rt);
    ulong r_s = gm_u62(ibuf, rt + 6u);
    if (qs < 0 || ks < 0 || (ulong)qs >= r_s || (ulong)ks >= r_s) return 0.0f;
    return fbuf[r_base + (ulong)qs * r_s + (ulong)ks];
}}

template <uint SLOT, uint MODE>
inline float eval_grad_mask(
    device const int* ibuf, device const float* fbuf,
    uint b, uint h, uint gq, uint gk, int causal_offset
) {{
    if (MODE == 0u) return 1.0f;
    const uint meta_base = (uint)ibuf[16];
    const uint slot_a = (uint)ibuf[SLOT * 4u + 1u];
    if (MODE == 3u)
        return gm_track_f(ibuf, fbuf, meta_base, slot_a, b, h, gq, gk);

    const uint op_count = (uint)ibuf[SLOT * 4u + 2u];
    uint bstack = 0u;
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    for (uint ip = 0u; ip < op_count; ++ip) {{
        uint p = slot_a + ip * 4u;
        int op = ibuf[p], a0 = ibuf[p + 1u], a1 = ibuf[p + 2u], a2 = ibuf[p + 3u];
        if (op == 0) {{
            bstack = (bstack << 1u) | 1u;
        }} else if (op == 1) {{
            bstack = bstack << 1u;
        }} else if (op == 2) {{
            bstack = (bstack << 1u) | uint((int)gq >= a0 && (int)gq < a1);
        }} else if (op == 3) {{
            bstack = (bstack << 1u) | uint((int)gk >= a0 && (int)gk < a1);
        }} else if (op == 4) {{
            int dist = (int)gq + (a2 != 0 ? causal_offset : 0) - (int)gk;
            bstack = (bstack << 1u) | uint(dist >= a0 && dist <= a1);
        }} else if (op == 5) {{
            bstack = (bstack << 1u) | uint((int)h >= a0 && (int)h < a1);
        }} else if (op == 6) {{
            bstack = (bstack << 1u) | uint((int)b >= a0 && (int)b < a1);
        }} else if (op == 7) {{
            float v = gm_track_f(ibuf, fbuf, meta_base, (uint)a0, b, h, gq, gk);
            bstack = (bstack << 1u) | uint(v != 0.0f);
        }} else if (op == 8) {{
            int qs = gm_track_seg(ibuf, meta_base, (uint)a0, b, gq);
            int ks = gm_track_seg(ibuf, meta_base, (uint)a1, b, gk);
            bool c = (a2 == 0) ? (qs >= 0 && qs == ks)
                   : (a2 == 1) ? (qs != ks)
                   : (a2 == 2) ? (qs >= 0 && ks >= 0 && ks <= qs)
                               : (qs >= 0 && ks >= 0 && ks < qs);
            bstack = (bstack << 1u) | uint(c);
        }} else if (op == 9) {{
            float rv = gm_eval_seg_rule(ibuf, fbuf, meta_base, (uint)a0, (uint)a1, (uint)a2, b, gq, gk);
            bstack = (bstack << 1u) | uint(rv != 0.0f);
        }} else if (op == 10) {{
            bstack ^= 1u;
        }} else if (op == 11) {{
            bstack = ((bstack >> 1u) & ~1u) | ((bstack & (bstack >> 1u)) & 1u);
        }} else if (op == 12) {{
            bstack = ((bstack >> 1u) & ~1u) | ((bstack | (bstack >> 1u)) & 1u);
        }} else if (op == 13) {{
            bstack = ((bstack >> 1u) & ~1u) | ((bstack ^ (bstack >> 1u)) & 1u);
        }} else if (MODE == 2u) {{
            if (op == 14) {{
                f3 = f2; f2 = f1; f1 = f0; f0 = fbuf[a0];
            }} else if (op == 15) {{
                bool bit = (bstack & 1u) != 0u; bstack >>= 1u;
                f3 = f2; f2 = f1; f1 = f0; f0 = bit ? fbuf[a0] : 0.0f;
            }} else if (op == 16) {{
                f3 = f2; f2 = f1; f1 = f0; f0 = gm_track_f(ibuf, fbuf, meta_base, (uint)a0, b, h, gq, gk);
            }} else if (op == 17) {{
                f3 = f2; f2 = f1; f1 = f0; f0 = gm_eval_seg_rule(ibuf, fbuf, meta_base, (uint)a0, (uint)a1, (uint)a2, b, gq, gk);
            }} else if (op == 18) {{
                f0 = f1 + f0; f1 = f2; f2 = f3;
            }} else if (op == 19) {{
                f0 = f1 - f0; f1 = f2; f2 = f3;
            }} else if (op == 20) {{
                f0 = f1 * f0; f1 = f2; f2 = f3;
            }} else if (op == 21) {{
                f0 = -f0;
            }} else if (op == 22) {{
                bool bit = (bstack & 1u) != 0u; bstack >>= 1u;
                f0 = bit ? f1 : f0; f1 = f2; f2 = f3;
            }} else if (op == 23) {{
                f0 = max(f0, fbuf[a0]);
            }} else if (op == 24) {{
                f0 = min(f0, fbuf[a0]);
            }}
        }}
    }}

    if (MODE == 1u) {{
        uint f_idx = (uint)ibuf[SLOT * 4u + 3u];
        return ((bstack & 1u) != 0u) ? fbuf[f_idx] : fbuf[f_idx + 1u];
    }}
    return f0;
}}
"""

def build_flash_metal_source(
    spec: FlashSpec,
    dim_qk_pad: int,
    dim_v_pad: int,
    fwd_tile: TileSpec,
    dq_tile: TileSpec,
    split_dkv: bool,
    dkv_tile: TileSpec
) -> str:
    extra_defs = '\n'.join((
        f'#define SPLIT_DKV {int(split_dkv)}',
        tile_defs_msl('FWD', fwd_tile),
        tile_defs_msl('DQ',  dq_tile),
        tile_defs_msl('DKV', dkv_tile)
    ))

    return f"""{build_flash_common_msl(spec, dim_qk_pad, dim_v_pad, extra_defs)}

// forward kernel: online softmax with FA4 conditional rescaling (tau = 8 in log2)

kernel void flash_fwd(
    device const T* Q [[buffer(0)]], device const T* K [[buffer(1)]], device const T* V [[buffer(2)]],
    device T* O [[buffer(3)]], device float* L [[buffer(4)]],
    device const uchar* key_mask [[buffer(5)]], device const float* sink [[buffer(6)]],
    device const float* pos_q0 [[buffer(7)]], device const float* pos_q1 [[buffer(8)]],
    device const float* pos_k0 [[buffer(9)]], device const float* pos_k1 [[buffer(10)]],
    device const float* rel_w [[buffer(11)]], device const float* rel_bank [[buffer(12)]],
    device const float* Q_sq [[buffer(13)]], device const float* K_sq [[buffer(14)]], device const float* curv_ptr [[buffer(15)]],
    constant ulong4& dims [[buffer(16)]], constant ulong4& mask_cfg [[buffer(17)]],
    constant ulong4& aux_cfg [[buffer(18)]], constant float4& f_cfg [[buffer(19)]],
    device const uchar* cog_mask [[buffer(20)]],
    device const int* q_span_ids [[buffer(21)]], device const int* k_span_ids [[buffer(22)]],
    device const int* q_bias_ids [[buffer(23)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {{
    const uint N_q = (uint)dims.x, N_k = (uint)dims.y, H_q = (uint)dims.z, H_kv = (uint)dims.w;
    const uint window_size = (uint)mask_cfg.x;
    const ulong mask_sb = mask_cfg.y, mask_sh = mask_cfg.z, mask_sq = mask_cfg.w;
    const uint rel_max_dist = (uint)aux_cfg.x, prefix_kv = (uint)aux_cfg.y, pos_max_past = (uint)aux_cfg.z;
    const float scale = f_cfg.x, softclamp = f_cfg.y, curv_scalar = f_cfg.z;

    const uint q_start = lpt_q_block(tg.x, N_q, FWD_BO) * FWD_BO;
    if (q_start >= N_q) return;

    const uint head_q = tg.y, batch_idx = tg.z;
    const uint head_kv = map_q_to_kv(head_q, H_kv, H_q / H_kv);
    const ulong q_off = (ulong)(batch_idx * H_q + head_q) * N_q;
    const ulong kv_off = (ulong)(batch_idx * H_kv + head_kv) * N_k;

    device const T* Q_ptr = Q + q_off * D_QK;
    device const T* K_ptr = K + kv_off * D_QK;
    device const T* V_ptr = V + kv_off * D_V;
    device T* O_ptr = O + q_off * D_V;
    device float* L_ptr = L + q_off;
    device const uchar* mask_ptr = key_mask + (HAS_KEY_MASK ? (ulong)batch_idx * N_k : 0);

    device const float* q_pos0 = batch_pos_ptr(pos_q0, Q_POS_BATCHED, batch_idx, N_q);
    device const float* q_pos1 = q_pos1_ptr(pos_q1, batch_idx, head_q, N_q);
    device const float* k_pos0 = batch_pos_ptr(pos_k0, K_POS_BATCHED, batch_idx, N_k, USE_QK_POS_CUTOFF != 0);
    device const float* k_pos1 = batch_pos_ptr(pos_k1, K_POS_BATCHED, batch_idx, N_k, USE_QK_POS_CUTOFF != 0);
#if USE_QK_POS_CUTOFF
    const ulong k_tail_off = k_tail_offset(N_k);
    device const float* tail_pos0 = k_pos0 + k_tail_off;
    device const float* tail_pos1 = k_pos1 + k_tail_off;
    device const float* tail_bias = tail_bias_ptr(pos_q1, pos_k1, head_q);
#endif

    alignas(16) threadgroup T smem_a[FWD_BI * (FWD_ALIAS ? D_MAX_STRIDE : D_QK_STRIDE)];
    alignas(16) threadgroup T smem_b[FWD_ALIAS ? 1 : FWD_BI * D_V_STRIDE];
    alignas(16) threadgroup T smem_ps[((HAS_POPE || HAS_DUAL_POPE) && FWD_DUAL_POPE) ? (FWD_BI * D_QK_STRIDE) : 1];
    threadgroup T* smem_v = FWD_ALIAS ? smem_a : smem_b;
    threadgroup uchar smem_mask[HAS_KEY_MASK ? FWD_BI : 1];
    threadgroup float smem_k_sq[(SCORE_MODE != 0u) ? FWD_BI : 1];
    threadgroup float smem_u_k[HAS_MINKOWSKI ? FWD_BI : 1];
    threadgroup int smem_q_span[(HAS_DUAL_ROTARY || HAS_DUAL_POPE) ? FWD_BO : 1];
    threadgroup int smem_k_span[(HAS_DUAL_ROTARY || HAS_DUAL_POPE) ? FWD_BI : 1];
    threadgroup union {{ T probs[8 * FWD_SS]; float diag[64]; }} sg_scratch[FWD_NSG];

    simdgroup_matrix<T, 8, 8> q_frag[DK_QK];
#if USE_POPE
    simdgroup_matrix<T, 8, 8> q_frag_s[DK_QK];
    load_sg_frags_pope<FWD_BO, FWD_BI, FWD_TG, HAS_POPE_BIAS, FWD_DUAL_POPE>(Q_ptr, q_pos0, q_pos1, smem_a, smem_ps, q_frag, q_frag_s, q_start, N_q, sg, tid);
#elif USE_DUAL_POPE
    const ulong q_lane_stride = (ulong)N_q * D_QK;
    const ulong k_lane_stride = (ulong)N_k * D_QK;
    device const float* q_pos0_e = q_pos0 + q_lane_stride;
    device const float* k_pos0_e = k_pos0 + k_lane_stride;
    device const float* q_inter_bias = HAS_POPE_INTER_BIAS ? (pos_k1 + (ulong)head_q * D_QK) : nullptr;
    device const int* q_sp_ptr = batch_span_ptr(q_span_ids, Q_SPAN_BATCHED, batch_idx, N_q);
    device const int* k_sp_ptr = batch_span_ptr(k_span_ids, K_SPAN_BATCHED, batch_idx, N_k);
    device const int* q_bid_ptr = batch_span_ptr(q_bias_ids, Q_BIAS_BATCHED, batch_idx, N_q);
    load_span_tile(q_sp_ptr, smem_q_span, q_start, N_q, FWD_BO, tid);
    simdgroup_matrix<T, 8, 8> q_frag_s[DK_QK], q_frag_e[DK_QK], q_frag_es[DK_QK];
    load_sg_frags_pope_ex<FWD_BO, FWD_BI, FWD_TG, POPE_INTRA_BIAS_MODE, FWD_DUAL_POPE>(Q_ptr, q_pos0, q_pos1, q_bid_ptr, head_q, H_q, smem_a, smem_ps, q_frag, q_frag_s, q_start, N_q, sg, tid);
    load_sg_frags_pope_ex<FWD_BO, FWD_BI, FWD_TG, HAS_POPE_INTER_BIAS ? 1u : 0u, FWD_DUAL_POPE>(Q_ptr, q_pos0_e, q_inter_bias, nullptr, 0u, 1u, smem_a, smem_ps, q_frag_e, q_frag_es, q_start, N_q, sg, tid);
    const int2 q_mm = span_minmax(smem_q_span, FWD_BO);
#elif USE_DUAL_ROTARY
    const ulong q_lane_stride = (ulong)N_q * (D_QK_PAD / 2u);
    const ulong k_lane_stride = (ulong)N_k * (D_QK_PAD / 2u);
    device const float* q_pos0_e = q_pos0 + q_lane_stride;
    device const float* q_pos1_e = q_pos1 + q_lane_stride;
    device const float* k_pos0_e = k_pos0 + k_lane_stride;
    device const float* k_pos1_e = k_pos1 + k_lane_stride;
    device const int* q_sp_ptr = batch_span_ptr(q_span_ids, Q_SPAN_BATCHED, batch_idx, N_q);
    device const int* k_sp_ptr = batch_span_ptr(k_span_ids, K_SPAN_BATCHED, batch_idx, N_k);
    load_span_tile(q_sp_ptr, smem_q_span, q_start, N_q, FWD_BO, tid);
    simdgroup_matrix<T, 8, 8> q_frag_e[DK_QK];
    load_sg_frags_rotary<FWD_BO, FWD_BI, FWD_TG>(Q_ptr, q_pos0, q_pos1, smem_a, q_frag, q_start, N_q, sg, tid);
    load_sg_frags_rotary<FWD_BO, FWD_BI, FWD_TG>(Q_ptr, q_pos0_e, q_pos1_e, smem_a, q_frag_e, q_start, N_q, sg, tid);
    const int2 q_mm = span_minmax(smem_q_span, FWD_BO);
#else
    if (HAS_ROTARY)
        load_sg_frags_rotary<FWD_BO, FWD_BI, FWD_TG>(Q_ptr, q_pos0, q_pos1, smem_a, q_frag, q_start, N_q, sg, tid);
    else
        load_sg_frags<FWD_BO, FWD_BI, FWD_TG, false>(Q_ptr, smem_a, q_frag, q_start, N_q, sg, tid);
#endif
#if USE_QK_POS_CUTOFF
    simdgroup_matrix<T, 8, 8> q_frag_tail[DK_QK];
    load_sg_frags_tail_q<FWD_BO, FWD_BI, FWD_TG>(Q_ptr, tail_pos0, tail_pos1, tail_bias, smem_a, q_frag_tail, q_start, N_q, sg, tid);
#endif
    simdgroup_matrix<float, 8, 8> o_frag[DK_V];
    zero_acc<DK_V>(o_frag);

    const uint2 coord = sg_lane_coord(lane);
    const uint q_row = q_start + sg * 8u + coord.x;
#if USE_DUAL_ROTARY || USE_DUAL_POPE
    const int q_span_val = smem_q_span[sg * 8u + coord.x];
#endif
    const ulong full_mask_row = HAS_FULL_MASK ? ((ulong)batch_idx * mask_sb + (ulong)head_q * mask_sh + (ulong)min(q_row, N_q - 1u) * mask_sq) : 0;
    const float curv = get_curv(curv_ptr, head_q, curv_scalar);
    const float a_sq = (SCORE_MODE != 0u && q_row < N_q) ? Q_sq[q_off + q_row] : 0.0f;
    const float u_q = HAS_MINKOWSKI ? sqrt(fma(curv, a_sq, 1.0f)) : 1.0f;
    const bool head_cog = is_head_cog(head_q, cog_mask);
    float run_max = -INFINITY, run_sum = 0.0f;

    if (HAS_SINK && q_row < N_q) {{
        float sink_val = SINK_PER_QUERY ? sink[q_off + q_row] : sink[head_q];
        float sink_eff = cog_mag(sink_val, head_cog);
        if (sink_eff > -INFINITY) {{
            run_max = sink_eff * LOG2E_F;
            run_sum = 1.0f;
        }}
    }}

    const int causal_offset = (int)N_k - (int)N_q;
    const int2 k_bounds = k_loop_bounds(q_start, FWD_BO, FWD_BI, N_q, N_k, causal_offset, window_size);
    const float score_scale = (HAS_SOFTCLAMP || HAS_REL_PROJ) ? scale : (scale * LOG2E_F);
    const float inv_softclamp = HAS_SOFTCLAMP ? (1.0f / softclamp) : 0.0f;
    threadgroup T* p_row = sg_scratch[sg].probs + coord.x * FWD_SS + coord.y;

    for (int k_start = k_bounds.x; k_start < k_bounds.y; k_start += FWD_BI) {{
#if USE_QK_POS_CUTOFF
        const int cutoff_max_dist = (int)q_start + (int)FWD_BO - 1 + causal_offset - k_start;
        const int cutoff_min_dist = (int)q_start + causal_offset - (k_start + (int)FWD_BI - 1);
        const bool cutoff_pure_tail = (cutoff_min_dist > (int)pos_max_past);
        const bool cutoff_mixed = !cutoff_pure_tail && (cutoff_max_dist > (int)pos_max_past);
        simdgroup_matrix<float, 8, 8> s_frag_tail[FWD_BT];
#else
        constexpr bool cutoff_pure_tail = false;
        constexpr bool cutoff_mixed = false;
#endif
        bool is_mixed = false;
        simdgroup_matrix<float, 8, 8> s_frag[FWD_BT];
#if USE_DUAL_ROTARY || USE_DUAL_POPE
        simdgroup_matrix<float, 8, 8> s_frag_e[FWD_BT];
#endif
#if USE_QK_POS_CUTOFF
        if (cutoff_pure_tail) {{
            load_tile_tail_k<FWD_BI, FWD_TG>(K_ptr, smem_a, (uint)k_start, N_k, tid);
            if (!FWD_ALIAS) load_tile<FWD_BI, FWD_TG, true>(V_ptr, smem_v, (uint)k_start, N_k, tid);
            load_key_mask_tile(mask_ptr, smem_mask, k_start, N_k, FWD_BI, tid);
            load_stat_tile(K_sq + kv_off, smem_k_sq, smem_u_k, k_start, N_k, FWD_BI, curv, tid);
            SYNC();
            mma_nt<FWD_BT, false, false>(q_frag_tail, smem_a, s_frag);
        }} else
#endif
        {{
#if USE_DUAL_POPE
            load_span_tile(k_sp_ptr, smem_k_span, (uint)k_start, N_k, FWD_BI, tid);
            if (!FWD_ALIAS) load_tile<FWD_BI, FWD_TG, true>(V_ptr, smem_v, (uint)k_start, N_k, tid);
            load_key_mask_tile(mask_ptr, smem_mask, k_start, N_k, FWD_BI, tid);
            load_stat_tile(K_sq + kv_off, smem_k_sq, smem_u_k, k_start, N_k, FWD_BI, curv, tid);
            SYNC();

            const int2 k_mm = span_minmax(smem_k_span, FWD_BI);
            const bool pure_intra = (q_mm.x >= 0) && (q_mm.x == q_mm.y) && (k_mm.x == q_mm.x) && (k_mm.y == q_mm.x);
            const bool pure_inter = (q_mm.y < 0) || (k_mm.y < 0) || (q_mm.y < k_mm.x) || (k_mm.y < q_mm.x);
            is_mixed = !pure_intra && !pure_inter;

            if (pure_intra) {{
                load_tile_pope_ex<FWD_BI, FWD_TG, FWD_DUAL_POPE ? 2u : 0u, 0u>(K_ptr, k_pos0, nullptr, nullptr, 0u, 1u, smem_a, FWD_DUAL_POPE ? smem_ps : smem_a, (uint)k_start, N_k, tid);
                SYNC();
                mma_nt<FWD_BT, false, false>(q_frag, smem_a, s_frag);
                mma_qk_pope_sin_ex<FWD_BT, FWD_BI, FWD_TG, 0u, FWD_DUAL_POPE>(q_frag_s, K_ptr, k_pos0, nullptr, nullptr, 0u, 1u, smem_a, smem_ps, s_frag, (uint)k_start, N_k, tid);
            }} else if (pure_inter) {{
                load_tile_pope_ex<FWD_BI, FWD_TG, FWD_DUAL_POPE ? 2u : 0u, 0u>(K_ptr, k_pos0_e, nullptr, nullptr, 0u, 1u, smem_a, FWD_DUAL_POPE ? smem_ps : smem_a, (uint)k_start, N_k, tid);
                SYNC();
                mma_nt<FWD_BT, false, false>(q_frag_e, smem_a, s_frag);
                mma_qk_pope_sin_ex<FWD_BT, FWD_BI, FWD_TG, 0u, FWD_DUAL_POPE>(q_frag_es, K_ptr, k_pos0_e, nullptr, nullptr, 0u, 1u, smem_a, smem_ps, s_frag, (uint)k_start, N_k, tid);
            }} else {{
                load_tile_pope_ex<FWD_BI, FWD_TG, FWD_DUAL_POPE ? 2u : 0u, 0u>(K_ptr, k_pos0, nullptr, nullptr, 0u, 1u, smem_a, FWD_DUAL_POPE ? smem_ps : smem_a, (uint)k_start, N_k, tid);
                SYNC();
                mma_nt<FWD_BT, false, false>(q_frag, smem_a, s_frag);
                mma_qk_pope_sin_ex<FWD_BT, FWD_BI, FWD_TG, 0u, FWD_DUAL_POPE>(q_frag_s, K_ptr, k_pos0, nullptr, nullptr, 0u, 1u, smem_a, smem_ps, s_frag, (uint)k_start, N_k, tid);
                SYNC();
                load_tile_pope_ex<FWD_BI, FWD_TG, FWD_DUAL_POPE ? 2u : 0u, 0u>(K_ptr, k_pos0_e, nullptr, nullptr, 0u, 1u, smem_a, FWD_DUAL_POPE ? smem_ps : smem_a, (uint)k_start, N_k, tid);
                SYNC();
                mma_nt<FWD_BT, false, false>(q_frag_e, smem_a, s_frag_e);
                mma_qk_pope_sin_ex<FWD_BT, FWD_BI, FWD_TG, 0u, FWD_DUAL_POPE>(q_frag_es, K_ptr, k_pos0_e, nullptr, nullptr, 0u, 1u, smem_a, smem_ps, s_frag_e, (uint)k_start, N_k, tid);
            }}
#elif USE_DUAL_ROTARY
            load_span_tile(k_sp_ptr, smem_k_span, (uint)k_start, N_k, FWD_BI, tid);
            if (!FWD_ALIAS) load_tile<FWD_BI, FWD_TG, true>(V_ptr, smem_v, (uint)k_start, N_k, tid);
            load_key_mask_tile(mask_ptr, smem_mask, k_start, N_k, FWD_BI, tid);
            load_stat_tile(K_sq + kv_off, smem_k_sq, smem_u_k, k_start, N_k, FWD_BI, curv, tid);
            SYNC();

            const int2 k_mm = span_minmax(smem_k_span, FWD_BI);
            const bool pure_intra = (q_mm.x >= 0) && (q_mm.x == q_mm.y) && (k_mm.x == q_mm.x) && (k_mm.y == q_mm.x);
            const bool pure_inter = (q_mm.y < 0) || (k_mm.y < 0) || (q_mm.y < k_mm.x) || (k_mm.y < q_mm.x);
            is_mixed = !pure_intra && !pure_inter;

            if (pure_intra) {{
                load_tile_rotary<FWD_BI, FWD_TG>(K_ptr, k_pos0, k_pos1, smem_a, (uint)k_start, N_k, tid);
                SYNC();
                mma_nt<FWD_BT, false, false>(q_frag, smem_a, s_frag);
            }} else if (pure_inter) {{
                load_tile_rotary<FWD_BI, FWD_TG>(K_ptr, k_pos0_e, k_pos1_e, smem_a, (uint)k_start, N_k, tid);
                SYNC();
                mma_nt<FWD_BT, false, false>(q_frag_e, smem_a, s_frag);
            }} else {{
                load_tile_rotary<FWD_BI, FWD_TG>(K_ptr, k_pos0, k_pos1, smem_a, (uint)k_start, N_k, tid);
                SYNC();
                mma_nt<FWD_BT, false, false>(q_frag, smem_a, s_frag);
                SYNC();
                load_tile_rotary<FWD_BI, FWD_TG>(K_ptr, k_pos0_e, k_pos1_e, smem_a, (uint)k_start, N_k, tid);
                SYNC();
                mma_nt<FWD_BT, false, false>(q_frag_e, smem_a, s_frag_e);
            }}
#else
            load_qk_tile<FWD_BI, FWD_TG, false, FWD_DUAL_POPE>(K_ptr, k_pos0, k_pos1, smem_a, smem_ps, (uint)k_start, N_k, tid);
            if (!FWD_ALIAS) load_tile<FWD_BI, FWD_TG, true>(V_ptr, smem_v, (uint)k_start, N_k, tid);
            load_key_mask_tile(mask_ptr, smem_mask, k_start, N_k, FWD_BI, tid);
            load_stat_tile(K_sq + kv_off, smem_k_sq, smem_u_k, k_start, N_k, FWD_BI, curv, tid);
            SYNC();

            mma_nt<FWD_BT, false, false>(q_frag, smem_a, s_frag);
#if USE_POPE
            mma_qk_pope_sin<FWD_BT, FWD_BI, FWD_TG, false, FWD_DUAL_POPE>(q_frag_s, K_ptr, k_pos0, nullptr, smem_a, smem_ps, s_frag, (uint)k_start, N_k, tid);
#endif
#endif
#if USE_QK_POS_CUTOFF
            if (cutoff_mixed) {{
                SYNC();
                load_tile_tail_k<FWD_BI, FWD_TG>(K_ptr, smem_a, (uint)k_start, N_k, tid);
                SYNC();
                mma_nt<FWD_BT, false, false>(q_frag_tail, smem_a, s_frag_tail);
            }}
#endif
        }}

        if (FWD_ALIAS) {{
            SYNC();
            load_tile<FWD_BI, FWD_TG, true>(V_ptr, smem_v, (uint)k_start, N_k, tid);
        }}

        const bool interior = tile_interior((int)q_start, FWD_BO, k_start, FWD_BI, N_q, N_k, causal_offset, window_size);
        const bool fast_path = interior && !is_mixed && !cutoff_mixed && !HAS_SOFTCLAMP && !HAS_REL_PROJ && (SCORE_MODE == 0u) && !head_cog;
        float local_max = -INFINITY;
        float tile_scores[FWD_BT * 2];

        if (fast_path) {{
            #pragma unroll
            for (uint t = 0; t < FWD_BT; ++t)
                local_max = max(local_max, max(s_frag[t].thread_elements()[0], s_frag[t].thread_elements()[1]));
            local_max *= score_scale;
        }} else {{
            #pragma unroll
            for (uint t = 0; t < FWD_BT; ++t) {{
                #pragma unroll
                for (uint e = 0; e < 2u; ++e) {{
                    uint c = t * 8u + coord.y + e;
                    int gk = k_start + (int)c;
                    if (!qk_full_valid(interior, q_row, gk, c, N_q, N_k, causal_offset, window_size, smem_mask, key_mask, full_mask_row)) {{
                        tile_scores[t * 2u + e] = -INFINITY;
                        continue;
                    }}
#if USE_DUAL_ROTARY || USE_DUAL_POPE
                    float dot = is_mixed
                        ? (((q_span_val >= 0) && (q_span_val == smem_k_span[c])) ? s_frag[t].thread_elements()[e] : s_frag_e[t].thread_elements()[e])
                        : s_frag[t].thread_elements()[e];
#else
                    float dot = s_frag[t].thread_elements()[e];
#endif
#if USE_QK_POS_CUTOFF
                    if (cutoff_mixed && ((int)q_row + causal_offset - gk) > (int)pos_max_past)
                        dot = s_frag_tail[t].thread_elements()[e];
#endif
                    float raw = eval_raw_score(
                        dot, a_sq, u_q,
                        (SCORE_MODE != 0u) ? smem_k_sq[c] : 0.0f,
                        HAS_MINKOWSKI ? smem_u_k[c] : 1.0f, curv
                    );
                    float bias = eval_rel_proj(rel_w, rel_bank, q_off + q_row, (int)q_row, gk, causal_offset, rel_max_dist, prefix_kv, pos_max_past);
                    float sc = score_log2(raw, score_scale, softclamp, inv_softclamp, bias);
                    tile_scores[t * 2u + e] = sc;
                    local_max = max(local_max, cog_mag(sc, head_cog));
                }}
            }}
        }}

        const float tile_max = sg_row_max(local_max);
        const float cand_max = max(run_max, tile_max);
        const bool need_rescale = simd_any(run_max != -INFINITY && (cand_max - run_max) > 8.0f);

        if (need_rescale) {{
            float alpha = (run_max == -INFINITY || cand_max == run_max) ? 1.0f : fast::exp2(run_max - cand_max);
            rescale_acc_rows<DK_V>(o_frag, sg_scratch[sg].diag, coord, lane, alpha);
            run_sum *= alpha;
            run_max = cand_max;
        }} else if (run_max == -INFINITY && tile_max > -INFINITY) {{
            run_max = tile_max;
        }}

        float local_sum = 0.0f;

        if (fast_path) {{
            #pragma unroll
            for (uint t = 0; t < FWD_BT; ++t) {{
                float p0 = fast::exp2(fma(s_frag[t].thread_elements()[0], score_scale, -run_max));
                float p1 = fast::exp2(fma(s_frag[t].thread_elements()[1], score_scale, -run_max));
                p_row[t * 8u] = T(p0);
                p_row[t * 8u + 1u] = T(p1);
                local_sum += p0 + p1;
            }}
        }} else {{
            #pragma unroll
            for (uint t = 0; t < FWD_BT; ++t) {{
                #pragma unroll
                for (uint e = 0; e < 2u; ++e) {{
                    float sc = tile_scores[t * 2u + e];
                    float prob = (sc > -INFINITY) ? fast::exp2(cog_mag(sc, head_cog) - run_max) : 0.0f;
                    p_row[t * 8u + e] = T(head_cog ? (cog_sign_f(sc) * prob) : prob);
                    local_sum += prob;
                }}
            }}
        }}
        run_sum += sg_row_sum(local_sum);

        if (FWD_ALIAS) SYNC();
        mma_nn_acc<FWD_BT, FWD_SS, true>(sg_scratch[sg].probs, smem_v, o_frag);
        SYNC();
    }}

    if (coord.y == 0u && q_row < N_q)
        L_ptr[q_row] = (run_sum > 0.0f) ? (run_max + log2(run_sum)) : INFINITY;

    const float inv_sum = (run_sum > 0.0f) ? (1.0f / run_sum) : 0.0f;
    store_sg_tile<true>(o_frag, O_ptr, q_start + sg * 8u, N_q, coord, inv_sum);
}}

// backward preprocess: delta[b, h, i] = sum_d(O * dO)

kernel void flash_bwd_delta(
    device const T* O [[buffer(0)]], device const T* dO [[buffer(1)]], device float* D_out [[buffer(2)]],
    constant uint& N_q [[buffer(3)]], constant uint& H_q [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {{
    if (tg.x >= N_q) return;

    const ulong row_idx = (ulong)(tg.z * H_q + tg.y) * N_q + tg.x;
    float sum = 0.0f;

    for (uint d = lane; d < D_V; d += 32u)
        sum += float(O[row_idx * D_V + d]) * float(dO[row_idx * D_V + d]);

    sum = simd_sum(sum);
    if (lane == 0u) D_out[row_idx] = sum;
}}

// backward dQ (parallel across query blocks -> zero atomics on dQ, d_rel_w, and d_curv)

kernel void flash_bwd_dq(
    device const T* Q [[buffer(0)]], device const T* K [[buffer(1)]], device const T* V [[buffer(2)]],
    device const T* dO [[buffer(3)]], device const float* L [[buffer(4)]], device const float* D_vec [[buffer(5)]],
    device T* dQ [[buffer(6)]], device const uchar* key_mask [[buffer(7)]],
    device const float* pos_q0 [[buffer(8)]], device const float* pos_q1 [[buffer(9)]],
    device const float* pos_k0 [[buffer(10)]], device const float* pos_k1 [[buffer(11)]],
    device const float* rel_w [[buffer(12)]], device const float* rel_bank [[buffer(13)]],
    device float* d_pope_bias [[buffer(14)]], device float* d_rel_w [[buffer(15)]], device float* d_rel_bank [[buffer(16)]],
    device const float* Q_sq [[buffer(17)]], device const float* K_sq [[buffer(18)]],
    device const float* curv_ptr [[buffer(19)]], device float* d_curv_partials [[buffer(20)]],
    constant ulong4& dims [[buffer(21)]], constant ulong4& mask_cfg [[buffer(22)]],
    constant ulong4& aux_cfg [[buffer(23)]], constant float4& f_cfg [[buffer(24)]],
    device const uchar* cog_mask [[buffer(25)]],
    device const int* q_span_ids [[buffer(26)]], device const int* k_span_ids [[buffer(27)]],
    device const int* q_bias_ids [[buffer(28)]],
    device const int* gm_ibuf [[buffer(29)]], device const float* gm_fbuf [[buffer(30)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {{
    const uint N_q = (uint)dims.x, N_k = (uint)dims.y, H_q = (uint)dims.z, H_kv = (uint)dims.w;
    const uint window_size = (uint)mask_cfg.x;
    const ulong mask_sb = mask_cfg.y, mask_sh = mask_cfg.z, mask_sq = mask_cfg.w;
    const uint rel_max_dist = (uint)aux_cfg.x, prefix_kv = (uint)aux_cfg.y, grad_flags = (uint)aux_cfg.z, pos_max_past = (uint)aux_cfg.w;
    const float scale = f_cfg.x, softclamp = f_cfg.y, curv_scalar = f_cfg.z;

    const uint num_q_blocks = (N_q + DQ_BO - 1u) / DQ_BO;
    const uint q_block = lpt_q_block(tg.x, N_q, DQ_BO);
    const uint q_start = q_block * DQ_BO;
    if (q_start >= N_q) return;

    const bool do_dq        = (grad_flags & 1u) != 0u;
    const bool do_pope_bias = HAS_POPE_BIAS && ((grad_flags & 2u) != 0u);
    const bool do_rel_w     = HAS_REL_PROJ  && ((grad_flags & 4u) != 0u);
    const bool do_rel_bank  = HAS_REL_PROJ  && ((grad_flags & 8u) != 0u);
    const bool do_dcurv     = HAS_MINKOWSKI && ((grad_flags & 16u) != 0u);
    const bool do_pope_inter_bias = HAS_POPE_INTER_BIAS && ((grad_flags & 32u) != 0u);

    const uint head_q = tg.y, batch_idx = tg.z;
    const uint head_kv = map_q_to_kv(head_q, H_kv, H_q / H_kv);
    const ulong q_off = (ulong)(batch_idx * H_q + head_q) * N_q;
    const ulong kv_off = (ulong)(batch_idx * H_kv + head_kv) * N_k;

    device const T* Q_ptr = Q + q_off * D_QK;
    device const T* dO_ptr = dO + q_off * D_V;
    device const T* K_ptr = K + kv_off * D_QK;
    device const T* V_ptr = V + kv_off * D_V;
    device T* dQ_ptr = dQ + q_off * D_QK;
    device const uchar* mask_ptr = key_mask + (HAS_KEY_MASK ? (ulong)batch_idx * N_k : 0);

    device const float* q_pos0 = batch_pos_ptr(pos_q0, Q_POS_BATCHED, batch_idx, N_q);
    device const float* q_pos1 = q_pos1_ptr(pos_q1, batch_idx, head_q, N_q);
    device const float* k_pos0 = batch_pos_ptr(pos_k0, K_POS_BATCHED, batch_idx, N_k, USE_QK_POS_CUTOFF != 0);
    device const float* k_pos1 = batch_pos_ptr(pos_k1, K_POS_BATCHED, batch_idx, N_k, USE_QK_POS_CUTOFF != 0);
#if USE_QK_POS_CUTOFF
    const ulong k_tail_off = k_tail_offset(N_k);
    device const float* tail_pos0 = k_pos0 + k_tail_off;
    device const float* tail_pos1 = k_pos1 + k_tail_off;
    device const float* tail_bias = tail_bias_ptr(pos_q1, pos_k1, head_q);
#endif

    alignas(16) threadgroup T smem_a[DQ_BI * (DQ_ALIAS ? D_MAX_STRIDE : D_QK_STRIDE)];
    alignas(16) threadgroup T smem_b[DQ_ALIAS ? 1 : DQ_BI * D_V_STRIDE];
    alignas(16) threadgroup T smem_ps[((HAS_POPE || HAS_DUAL_POPE) && DQ_DUAL_POPE) ? (DQ_BI * D_QK_STRIDE) : 1];
    threadgroup T* smem_v = DQ_ALIAS ? smem_a : smem_b;
    threadgroup uchar smem_mask[HAS_KEY_MASK ? DQ_BI : 1];
    threadgroup float smem_k_sq[(SCORE_MODE != 0u) ? DQ_BI : 1];
    threadgroup float smem_u_k[HAS_MINKOWSKI ? DQ_BI : 1];
    threadgroup float smem_dc[HAS_MINKOWSKI ? DQ_NSG : 1];
    threadgroup int smem_q_span[(HAS_DUAL_ROTARY || HAS_DUAL_POPE) ? DQ_BO : 1];
    threadgroup int smem_k_span[(HAS_DUAL_ROTARY || HAS_DUAL_POPE) ? DQ_BI : 1];
    threadgroup T smem_p[DQ_NSG * 8 * DQ_SS];

    simdgroup_matrix<T, 8, 8> q_frag[DK_QK], do_frag[DK_V];
    simdgroup_matrix<float, 8, 8> dq_acc[DK_QK];
#if USE_POPE
    simdgroup_matrix<T, 8, 8> q_frag_s[DK_QK];
    simdgroup_matrix<float, 8, 8> dq_s_acc[DK_QK];
    load_sg_frags_pope<DQ_BO, DQ_BI, DQ_TG, HAS_POPE_BIAS, DQ_DUAL_POPE>(Q_ptr, q_pos0, q_pos1, smem_a, smem_ps, q_frag, q_frag_s, q_start, N_q, sg, tid);
    zero_acc<DK_QK>(dq_s_acc);
#elif USE_DUAL_POPE
    const ulong q_lane_stride = (ulong)N_q * D_QK;
    const ulong k_lane_stride = (ulong)N_k * D_QK;
    device const float* q_pos0_e = q_pos0 + q_lane_stride;
    device const float* k_pos0_e = k_pos0 + k_lane_stride;
    device const float* q_inter_bias = HAS_POPE_INTER_BIAS ? (pos_k1 + (ulong)head_q * D_QK) : nullptr;
    device const int* q_sp_ptr = batch_span_ptr(q_span_ids, Q_SPAN_BATCHED, batch_idx, N_q);
    device const int* k_sp_ptr = batch_span_ptr(k_span_ids, K_SPAN_BATCHED, batch_idx, N_k);
    device const int* q_bid_ptr = batch_span_ptr(q_bias_ids, Q_BIAS_BATCHED, batch_idx, N_q);
    load_span_tile(q_sp_ptr, smem_q_span, q_start, N_q, DQ_BO, tid);
    simdgroup_matrix<T, 8, 8> q_frag_s[DK_QK], q_frag_e[DK_QK], q_frag_es[DK_QK];
    simdgroup_matrix<float, 8, 8> dq_s_acc[DK_QK], dq_e_acc[DK_QK], dq_es_acc[DK_QK];
    load_sg_frags_pope_ex<DQ_BO, DQ_BI, DQ_TG, POPE_INTRA_BIAS_MODE, DQ_DUAL_POPE>(Q_ptr, q_pos0, q_pos1, q_bid_ptr, head_q, H_q, smem_a, smem_ps, q_frag, q_frag_s, q_start, N_q, sg, tid);
    load_sg_frags_pope_ex<DQ_BO, DQ_BI, DQ_TG, HAS_POPE_INTER_BIAS ? 1u : 0u, DQ_DUAL_POPE>(Q_ptr, q_pos0_e, q_inter_bias, nullptr, 0u, 1u, smem_a, smem_ps, q_frag_e, q_frag_es, q_start, N_q, sg, tid);
    zero_acc<DK_QK>(dq_s_acc);
    zero_acc<DK_QK>(dq_e_acc);
    zero_acc<DK_QK>(dq_es_acc);
    const int2 q_mm = span_minmax(smem_q_span, DQ_BO);
#elif USE_DUAL_ROTARY
    const ulong q_lane_stride = (ulong)N_q * (D_QK_PAD / 2u);
    const ulong k_lane_stride = (ulong)N_k * (D_QK_PAD / 2u);
    device const float* q_pos0_e = q_pos0 + q_lane_stride;
    device const float* q_pos1_e = q_pos1 + q_lane_stride;
    device const float* k_pos0_e = k_pos0 + k_lane_stride;
    device const float* k_pos1_e = k_pos1 + k_lane_stride;
    device const int* q_sp_ptr = batch_span_ptr(q_span_ids, Q_SPAN_BATCHED, batch_idx, N_q);
    device const int* k_sp_ptr = batch_span_ptr(k_span_ids, K_SPAN_BATCHED, batch_idx, N_k);
    load_span_tile(q_sp_ptr, smem_q_span, q_start, N_q, DQ_BO, tid);
    simdgroup_matrix<T, 8, 8> q_frag_e[DK_QK];
    simdgroup_matrix<float, 8, 8> dq_e_acc[DK_QK];
    load_sg_frags_rotary<DQ_BO, DQ_BI, DQ_TG>(Q_ptr, q_pos0, q_pos1, smem_a, q_frag, q_start, N_q, sg, tid);
    load_sg_frags_rotary<DQ_BO, DQ_BI, DQ_TG>(Q_ptr, q_pos0_e, q_pos1_e, smem_a, q_frag_e, q_start, N_q, sg, tid);
    zero_acc<DK_QK>(dq_e_acc);
    const int2 q_mm = span_minmax(smem_q_span, DQ_BO);
#else
    if (HAS_ROTARY)
        load_sg_frags_rotary<DQ_BO, DQ_BI, DQ_TG>(Q_ptr, q_pos0, q_pos1, smem_a, q_frag, q_start, N_q, sg, tid);
    else
        load_sg_frags<DQ_BO, DQ_BI, DQ_TG, false>(Q_ptr, smem_a, q_frag, q_start, N_q, sg, tid);
#endif
#if USE_QK_POS_CUTOFF
    simdgroup_matrix<T, 8, 8> q_frag_tail[DK_QK];
    simdgroup_matrix<float, 8, 8> dq_tail_acc[DK_QK];
    load_sg_frags_tail_q<DQ_BO, DQ_BI, DQ_TG>(Q_ptr, tail_pos0, tail_pos1, tail_bias, smem_a, q_frag_tail, q_start, N_q, sg, tid);
    zero_acc<DK_QK>(dq_tail_acc);
#endif
    load_sg_frags<DQ_BO, DQ_BI, DQ_TG, true>(dO_ptr, smem_v, do_frag, q_start, N_q, sg, tid);
    zero_acc<DK_QK>(dq_acc);

    const uint2 coord = sg_lane_coord(lane);
    const uint q_row = q_start + sg * 8u + coord.x;
#if USE_DUAL_ROTARY || USE_DUAL_POPE
    const int q_span_val = smem_q_span[sg * 8u + coord.x];
#endif
    const ulong full_mask_row = HAS_FULL_MASK ? ((ulong)batch_idx * mask_sb + (ulong)head_q * mask_sh + (ulong)min(q_row, N_q - 1u) * mask_sq) : 0;
    const float lse_i = (q_row < N_q) ? L[q_off + q_row] : INFINITY;
    const float delta_i = (q_row < N_q) ? D_vec[q_off + q_row] : 0.0f;
    const float curv = get_curv(curv_ptr, head_q, curv_scalar);
    const float a_sq = (SCORE_MODE != 0u && q_row < N_q) ? Q_sq[q_off + q_row] : 0.0f;
    const float u_q = HAS_MINKOWSKI ? sqrt(fma(curv, a_sq, 1.0f)) : 1.0f;
    const bool head_cog = is_head_cog(head_q, cog_mask);
    float row_coef_local = 0.0f;
    float dcurv_local = 0.0f;

    const int causal_offset = (int)N_k - (int)N_q;
    const int2 k_bounds = k_loop_bounds(q_start, DQ_BO, DQ_BI, N_q, N_k, causal_offset, window_size);
    const float score_scale = (HAS_SOFTCLAMP || HAS_REL_PROJ) ? scale : (scale * LOG2E_F);
    const float inv_softclamp = HAS_SOFTCLAMP ? (1.0f / softclamp) : 0.0f;
    threadgroup T* p_sg = smem_p + sg * 8u * DQ_SS;
    threadgroup T* p_row = p_sg + coord.x * DQ_SS + coord.y;

    for (int k_start = k_bounds.x; k_start < k_bounds.y; k_start += DQ_BI) {{
#if USE_QK_POS_CUTOFF
        const int cutoff_max_dist = (int)q_start + (int)DQ_BO - 1 + causal_offset - k_start;
        const int cutoff_min_dist = (int)q_start + causal_offset - (k_start + (int)DQ_BI - 1);
        const bool cutoff_pure_tail = (cutoff_min_dist > (int)pos_max_past);
        const bool cutoff_mixed = !cutoff_pure_tail && (cutoff_max_dist > (int)pos_max_past);
        simdgroup_matrix<float, 8, 8> s_frag_tail[DQ_BT];
#else
        constexpr bool cutoff_pure_tail = false;
        constexpr bool cutoff_mixed = false;
#endif
        load_tile<DQ_BI, DQ_TG, true>(V_ptr, smem_v, (uint)k_start, N_k, tid);
#if USE_DUAL_ROTARY || USE_DUAL_POPE
        if (!cutoff_pure_tail)
            load_span_tile(k_sp_ptr, smem_k_span, (uint)k_start, N_k, DQ_BI, tid);
#else
        if (!DQ_ALIAS) {{
            if (cutoff_pure_tail)
                load_tile_tail_k<DQ_BI, DQ_TG>(K_ptr, smem_a, (uint)k_start, N_k, tid);
            else
                load_qk_tile<DQ_BI, DQ_TG, false, DQ_DUAL_POPE>(K_ptr, k_pos0, k_pos1, smem_a, smem_ps, (uint)k_start, N_k, tid);
        }}
#endif
        load_key_mask_tile(mask_ptr, smem_mask, k_start, N_k, DQ_BI, tid);
        load_stat_tile(K_sq + kv_off, smem_k_sq, smem_u_k, k_start, N_k, DQ_BI, curv, tid);
        SYNC();

        simdgroup_matrix<float, 8, 8> dp_frag[DQ_BT], s_frag[DQ_BT];
        mma_nt<DQ_BT, true, false>(do_frag, smem_v, dp_frag);

#if USE_DUAL_ROTARY || USE_DUAL_POPE
        bool pure_intra = false, pure_inter = false, is_mixed = false;
        simdgroup_matrix<float, 8, 8> s_frag_e[DQ_BT];
#endif
#if USE_QK_POS_CUTOFF
        if (cutoff_pure_tail) {{
#if USE_DUAL_ROTARY || USE_DUAL_POPE
            if (DQ_ALIAS) SYNC();
            load_tile_tail_k<DQ_BI, DQ_TG>(K_ptr, smem_a, (uint)k_start, N_k, tid);
            SYNC();
#else
            if (DQ_ALIAS) {{
                SYNC();
                load_tile_tail_k<DQ_BI, DQ_TG>(K_ptr, smem_a, (uint)k_start, N_k, tid);
                SYNC();
            }}
#endif
            mma_nt<DQ_BT, false, false>(q_frag_tail, smem_a, s_frag);
        }} else
#endif
        {{
#if USE_DUAL_POPE
            if (DQ_ALIAS) SYNC();
            const int2 k_mm = span_minmax(smem_k_span, DQ_BI);
            pure_intra = (q_mm.x >= 0) && (q_mm.x == q_mm.y) && (k_mm.x == q_mm.x) && (k_mm.y == q_mm.x);
            pure_inter = (q_mm.y < 0) || (k_mm.y < 0) || (q_mm.y < k_mm.x) || (k_mm.y < q_mm.x);
            is_mixed = !pure_intra && !pure_inter;

            if (pure_intra) {{
                load_tile_pope_ex<DQ_BI, DQ_TG, DQ_DUAL_POPE ? 2u : 0u, 0u>(K_ptr, k_pos0, nullptr, nullptr, 0u, 1u, smem_a, DQ_DUAL_POPE ? smem_ps : smem_a, (uint)k_start, N_k, tid);
                SYNC();
                mma_nt<DQ_BT, false, false>(q_frag, smem_a, s_frag);
                mma_qk_pope_sin_ex<DQ_BT, DQ_BI, DQ_TG, 0u, DQ_DUAL_POPE>(q_frag_s, K_ptr, k_pos0, nullptr, nullptr, 0u, 1u, smem_a, smem_ps, s_frag, (uint)k_start, N_k, tid);
            }} else if (pure_inter) {{
                load_tile_pope_ex<DQ_BI, DQ_TG, DQ_DUAL_POPE ? 2u : 0u, 0u>(K_ptr, k_pos0_e, nullptr, nullptr, 0u, 1u, smem_a, DQ_DUAL_POPE ? smem_ps : smem_a, (uint)k_start, N_k, tid);
                SYNC();
                mma_nt<DQ_BT, false, false>(q_frag_e, smem_a, s_frag);
                mma_qk_pope_sin_ex<DQ_BT, DQ_BI, DQ_TG, 0u, DQ_DUAL_POPE>(q_frag_es, K_ptr, k_pos0_e, nullptr, nullptr, 0u, 1u, smem_a, smem_ps, s_frag, (uint)k_start, N_k, tid);
            }} else {{
                load_tile_pope_ex<DQ_BI, DQ_TG, DQ_DUAL_POPE ? 2u : 0u, 0u>(K_ptr, k_pos0, nullptr, nullptr, 0u, 1u, smem_a, DQ_DUAL_POPE ? smem_ps : smem_a, (uint)k_start, N_k, tid);
                SYNC();
                mma_nt<DQ_BT, false, false>(q_frag, smem_a, s_frag);
                mma_qk_pope_sin_ex<DQ_BT, DQ_BI, DQ_TG, 0u, DQ_DUAL_POPE>(q_frag_s, K_ptr, k_pos0, nullptr, nullptr, 0u, 1u, smem_a, smem_ps, s_frag, (uint)k_start, N_k, tid);
                SYNC();
                load_tile_pope_ex<DQ_BI, DQ_TG, DQ_DUAL_POPE ? 2u : 0u, 0u>(K_ptr, k_pos0_e, nullptr, nullptr, 0u, 1u, smem_a, DQ_DUAL_POPE ? smem_ps : smem_a, (uint)k_start, N_k, tid);
                SYNC();
                mma_nt<DQ_BT, false, false>(q_frag_e, smem_a, s_frag_e);
                mma_qk_pope_sin_ex<DQ_BT, DQ_BI, DQ_TG, 0u, DQ_DUAL_POPE>(q_frag_es, K_ptr, k_pos0_e, nullptr, nullptr, 0u, 1u, smem_a, smem_ps, s_frag_e, (uint)k_start, N_k, tid);
            }}
#elif USE_DUAL_ROTARY
            if (DQ_ALIAS) SYNC();
            const int2 k_mm = span_minmax(smem_k_span, DQ_BI);
            pure_intra = (q_mm.x >= 0) && (q_mm.x == q_mm.y) && (k_mm.x == q_mm.x) && (k_mm.y == q_mm.x);
            pure_inter = (q_mm.y < 0) || (k_mm.y < 0) || (q_mm.y < k_mm.x) || (k_mm.y < q_mm.x);
            is_mixed = !pure_intra && !pure_inter;

            if (pure_intra) {{
                load_tile_rotary<DQ_BI, DQ_TG>(K_ptr, k_pos0, k_pos1, smem_a, (uint)k_start, N_k, tid);
                SYNC();
                mma_nt<DQ_BT, false, false>(q_frag, smem_a, s_frag);
            }} else if (pure_inter) {{
                load_tile_rotary<DQ_BI, DQ_TG>(K_ptr, k_pos0_e, k_pos1_e, smem_a, (uint)k_start, N_k, tid);
                SYNC();
                mma_nt<DQ_BT, false, false>(q_frag_e, smem_a, s_frag);
            }} else {{
                load_tile_rotary<DQ_BI, DQ_TG>(K_ptr, k_pos0, k_pos1, smem_a, (uint)k_start, N_k, tid);
                SYNC();
                mma_nt<DQ_BT, false, false>(q_frag, smem_a, s_frag);
                SYNC();
                load_tile_rotary<DQ_BI, DQ_TG>(K_ptr, k_pos0_e, k_pos1_e, smem_a, (uint)k_start, N_k, tid);
                SYNC();
                mma_nt<DQ_BT, false, false>(q_frag_e, smem_a, s_frag_e);
            }}
#else
            if (DQ_ALIAS) {{
                SYNC();
                load_qk_tile<DQ_BI, DQ_TG, false, DQ_DUAL_POPE>(K_ptr, k_pos0, k_pos1, smem_a, smem_ps, (uint)k_start, N_k, tid);
                SYNC();
            }}

            mma_nt<DQ_BT, false, false>(q_frag, smem_a, s_frag);
#if USE_POPE
            mma_qk_pope_sin<DQ_BT, DQ_BI, DQ_TG, false, DQ_DUAL_POPE>(q_frag_s, K_ptr, k_pos0, nullptr, smem_a, smem_ps, s_frag, (uint)k_start, N_k, tid);
#endif
#endif
#if USE_QK_POS_CUTOFF
            if (cutoff_mixed) {{
                SYNC();
                load_tile_tail_k<DQ_BI, DQ_TG>(K_ptr, smem_a, (uint)k_start, N_k, tid);
                SYNC();
                mma_nt<DQ_BT, false, false>(q_frag_tail, smem_a, s_frag_tail);
            }}
#endif
        }}

        const bool interior = tile_interior((int)q_start, DQ_BO, k_start, DQ_BI, N_q, N_k, causal_offset, window_size);
        float ds_vals[DQ_BT * 2];
#if USE_DUAL_ROTARY || USE_DUAL_POPE || USE_QK_POS_CUTOFF
        float ds_aw_vals[DQ_BT * 2];
#endif

        #pragma unroll
        for (uint t = 0; t < DQ_BT; ++t) {{
            #pragma unroll
            for (uint e = 0; e < 2u; ++e) {{
                uint c = t * 8u + coord.y + e;
                int gk = k_start + (int)c;
                if (!qk_full_valid(interior, q_row, gk, c, N_q, N_k, causal_offset, window_size, smem_mask, key_mask, full_mask_row)) {{
                    p_row[t * 8u + e] = T(0.0f);
                    ds_vals[t * 2u + e] = 0.0f;
#if USE_DUAL_ROTARY || USE_DUAL_POPE || USE_QK_POS_CUTOFF
                    ds_aw_vals[t * 2u + e] = 0.0f;
#endif
                    continue;
                }}
                float b_sq = (SCORE_MODE != 0u) ? smem_k_sq[c] : 0.0f;
                float u_k = HAS_MINKOWSKI ? smem_u_k[c] : 1.0f;
#if USE_DUAL_ROTARY || USE_DUAL_POPE
                bool same_sp = (!cutoff_pure_tail) && (q_span_val >= 0) && (q_span_val == smem_k_span[c]);
                float dot = is_mixed ? (same_sp ? s_frag[t].thread_elements()[e] : s_frag_e[t].thread_elements()[e]) : s_frag[t].thread_elements()[e];
#else
                float dot = s_frag[t].thread_elements()[e];
#endif
#if USE_QK_POS_CUTOFF
                bool in_pos = ((int)q_row + causal_offset - gk) <= (int)pos_max_past;
                if (cutoff_mixed && !in_pos) dot = s_frag_tail[t].thread_elements()[e];
#endif
                float raw = eval_raw_score(dot, a_sq, u_q, b_sq, u_k, curv);
                float sec2;
                float bias = eval_rel_proj(rel_w, rel_bank, q_off + q_row, (int)q_row, gk, causal_offset, rel_max_dist, prefix_kv, pos_max_past);
                float prob = prob_and_sec2(raw, lse_i, score_scale, softclamp, inv_softclamp, sec2, bias, head_cog);
                float ds = cog_ds(prob * sec2, dp_frag[t].thread_elements()[e], delta_i, head_cog);
                float mq = eval_grad_mask<0u, GM_Q_MODE>(gm_ibuf, gm_fbuf, batch_idx, head_q, q_row, (uint)gk, causal_offset);
                float mb = eval_grad_mask<3u, GM_BIAS_MODE>(gm_ibuf, gm_fbuf, batch_idx, head_q, q_row, (uint)gk, causal_offset);
                float ds_q = ds * mq;
                float ds_b = ds * mb;
                float3 aw = eval_score_bwd_weights(dot, a_sq, u_q, b_sq, u_k, curv, do_dcurv);
                float ds_aw = ds_q * aw.x;
#if USE_DUAL_ROTARY || USE_DUAL_POPE || USE_QK_POS_CUTOFF
                ds_aw_vals[t * 2u + e] = ds_aw;
#endif
#if USE_QK_POS_CUTOFF
                if (cutoff_mixed) {{
                    p_row[t * 8u + e] = in_pos ? T(0.0f) : T(ds_aw);
                }} else
#endif
#if USE_DUAL_ROTARY || USE_DUAL_POPE
                p_row[t * 8u + e] = is_mixed ? (same_sp ? T(0.0f) : T(ds_aw)) : T(ds_aw);
#else
                p_row[t * 8u + e] = T(ds_aw);
#endif
                ds_vals[t * 2u + e] = ds_b;

                if (SCORE_MODE == 1u) {{
                    row_coef_local += ds_q;
                }} else if (SCORE_MODE == 2u) {{
                    row_coef_local = fma(ds_q, u_k, row_coef_local);
                    if (do_dcurv)
                        dcurv_local = fma(ds_b, minkowski_dc_factor(a_sq, u_q, b_sq, u_k), dcurv_local);
                }} else if (SCORE_MODE >= 3u) {{
                    row_coef_local = fma(ds_q, aw.y, row_coef_local);
                    if (HAS_MINKOWSKI && do_dcurv)
                        dcurv_local = fma(ds_b, aw.z, dcurv_local);
                }}
            }}
        }}

        accum_rel_proj_grads<DQ_BT, DQ_BI>(
            ds_vals, rel_w, rel_bank, d_rel_w, d_rel_bank,
            q_off, q_start, sg, q_row, k_start, N_q, N_k, causal_offset, rel_max_dist, prefix_kv,
            coord, do_rel_w, do_rel_bank, pos_max_past
        );

#if USE_QK_POS_CUTOFF
        const bool need_dq_tail = do_dq || (USE_POPE && do_pope_bias) || (USE_DUAL_POPE && do_pope_inter_bias);
        if (cutoff_pure_tail) {{
            if (need_dq_tail)
                mma_nn_acc<DQ_BT, DQ_SS, false>(p_sg, smem_a, dq_tail_acc);
        }} else {{
            if (cutoff_mixed) {{
                if (need_dq_tail)
                    mma_nn_acc<DQ_BT, DQ_SS, false>(p_sg, smem_a, dq_tail_acc);
                SYNC();
#if USE_POPE
                if (do_dq || do_pope_bias)
                    load_tile_pope<DQ_BI, DQ_TG, DQ_DUAL_POPE ? 0u : 1u, false>(K_ptr, k_pos0, nullptr, smem_a, smem_a, (uint)k_start, N_k, tid);
#elif USE_DUAL_POPE
                if (do_dq || do_pope_bias || do_pope_inter_bias) {{
                    if (pure_intra)
                        load_tile_pope_ex<DQ_BI, DQ_TG, DQ_DUAL_POPE ? 0u : 1u, 0u>(K_ptr, k_pos0, nullptr, nullptr, 0u, 1u, smem_a, smem_a, (uint)k_start, N_k, tid);
                    else
                        load_tile_pope_ex<DQ_BI, DQ_TG, DQ_DUAL_POPE ? 0u : 1u, 0u>(K_ptr, k_pos0_e, nullptr, nullptr, 0u, 1u, smem_a, smem_a, (uint)k_start, N_k, tid);
                }}
#elif USE_DUAL_ROTARY
                if (do_dq) {{
                    if (pure_intra)
                        load_tile_rotary<DQ_BI, DQ_TG>(K_ptr, k_pos0, k_pos1, smem_a, (uint)k_start, N_k, tid);
                    else
                        load_tile_rotary<DQ_BI, DQ_TG>(K_ptr, k_pos0_e, k_pos1_e, smem_a, (uint)k_start, N_k, tid);
                }}
#else
                if (do_dq)
                    load_tile_rotary<DQ_BI, DQ_TG>(K_ptr, k_pos0, k_pos1, smem_a, (uint)k_start, N_k, tid);
#endif
                #pragma unroll
                for (uint t = 0; t < DQ_BT; ++t) {{
                    #pragma unroll
                    for (uint e = 0; e < 2u; ++e) {{
                        uint c = t * 8u + coord.y + e;
                        int gk = k_start + (int)c;
                        bool in_pos = ((int)q_row + causal_offset - gk) <= (int)pos_max_past;
#if USE_DUAL_ROTARY || USE_DUAL_POPE
                        bool same_sp = (q_span_val >= 0) && (q_span_val == smem_k_span[c]);
                        bool keep = in_pos && (!is_mixed || !same_sp);
#else
                        bool keep = in_pos;
#endif
                        p_row[t * 8u + e] = keep ? T(ds_aw_vals[t * 2u + e]) : T(0.0f);
                    }}
                }}
                SYNC();
            }}
#endif
#if USE_POPE
        if (do_dq || do_pope_bias)
            accum_dqk_pope<DQ_BT, DQ_BI, DQ_TG, DQ_SS, false, DQ_DUAL_POPE>(
                p_sg, K_ptr, k_pos0, nullptr, smem_a, smem_ps, dq_acc, dq_s_acc, (uint)k_start, N_k, tid
            );
#elif USE_DUAL_POPE
        if (do_dq || do_pope_bias || do_pope_inter_bias) {{
            if (pure_intra) {{
                accum_dqk_pope_ex<DQ_BT, DQ_BI, DQ_TG, DQ_SS, 0u, DQ_DUAL_POPE>(
                    p_sg, K_ptr, k_pos0, nullptr, nullptr, 0u, 1u, smem_a, smem_ps, dq_acc, dq_s_acc, (uint)k_start, N_k, tid
                );
            }} else if (pure_inter) {{
                accum_dqk_pope_ex<DQ_BT, DQ_BI, DQ_TG, DQ_SS, 0u, DQ_DUAL_POPE>(
                    p_sg, K_ptr, k_pos0_e, nullptr, nullptr, 0u, 1u, smem_a, smem_ps, dq_e_acc, dq_es_acc, (uint)k_start, N_k, tid
                );
            }} else {{
                accum_dqk_pope_ex<DQ_BT, DQ_BI, DQ_TG, DQ_SS, 0u, DQ_DUAL_POPE>(
                    p_sg, K_ptr, k_pos0_e, nullptr, nullptr, 0u, 1u, smem_a, smem_ps, dq_e_acc, dq_es_acc, (uint)k_start, N_k, tid
                );
                SYNC();
                load_tile_pope_ex<DQ_BI, DQ_TG, DQ_DUAL_POPE ? 2u : 1u, 0u>(
                    K_ptr, k_pos0, nullptr, nullptr, 0u, 1u, smem_a, DQ_DUAL_POPE ? smem_ps : smem_a, (uint)k_start, N_k, tid
                );
                #pragma unroll
                for (uint t = 0; t < DQ_BT; ++t) {{
                    #pragma unroll
                    for (uint e = 0; e < 2u; ++e) {{
                        uint c = t * 8u + coord.y + e;
                        bool same_sp = (q_span_val >= 0) && (q_span_val == smem_k_span[c]);
                        bool ok = same_sp && (!cutoff_mixed || ((int)q_row + causal_offset - (k_start + (int)c)) <= (int)pos_max_past);
                        p_row[t * 8u + e] = ok ? T(ds_aw_vals[t * 2u + e]) : T(0.0f);
                    }}
                }}
                SYNC();
                accum_dqk_pope_ex<DQ_BT, DQ_BI, DQ_TG, DQ_SS, 0u, DQ_DUAL_POPE>(
                    p_sg, K_ptr, k_pos0, nullptr, nullptr, 0u, 1u, smem_a, smem_ps, dq_acc, dq_s_acc, (uint)k_start, N_k, tid
                );
            }}
        }}
#elif USE_DUAL_ROTARY
        if (do_dq) {{
            if (pure_intra) {{
                mma_nn_acc<DQ_BT, DQ_SS, false>(p_sg, smem_a, dq_acc);
            }} else if (pure_inter) {{
                mma_nn_acc<DQ_BT, DQ_SS, false>(p_sg, smem_a, dq_e_acc);
            }} else {{
                // smem_a currently holds K_inter; p_row holds inter-only ds_aw
                mma_nn_acc<DQ_BT, DQ_SS, false>(p_sg, smem_a, dq_e_acc);
                SYNC();
                load_tile_rotary<DQ_BI, DQ_TG>(K_ptr, k_pos0, k_pos1, smem_a, (uint)k_start, N_k, tid);
                #pragma unroll
                for (uint t = 0; t < DQ_BT; ++t) {{
                    #pragma unroll
                    for (uint e = 0; e < 2u; ++e) {{
                        uint c = t * 8u + coord.y + e;
                        bool same_sp = (q_span_val >= 0) && (q_span_val == smem_k_span[c]);
                        bool ok = same_sp && (!cutoff_mixed || ((int)q_row + causal_offset - (k_start + (int)c)) <= (int)pos_max_past);
                        p_row[t * 8u + e] = ok ? T(ds_aw_vals[t * 2u + e]) : T(0.0f);
                    }}
                }}
                SYNC();
                mma_nn_acc<DQ_BT, DQ_SS, false>(p_sg, smem_a, dq_acc);
            }}
        }}
#else
        if (do_dq)
            mma_nn_acc<DQ_BT, DQ_SS, false>(p_sg, smem_a, dq_acc);
#endif
#if USE_QK_POS_CUTOFF
        }}
#endif
        SYNC();
    }}

    const float post_scale = (SCORE_MODE == 1u) ? (2.0f * scale) : scale;
    const float row_coef = (SCORE_MODE == 0u) ? 0.0f : (HAS_MINKOWSKI ? (sg_row_sum(row_coef_local) / u_q) : sg_row_sum(row_coef_local));

#if USE_POPE
    if (do_dq || do_pope_bias)
#if USE_QK_POS_CUTOFF
        store_sg_tile_pope<HAS_POPE_BIAS, true, true>(
            dq_acc, dq_s_acc, dq_tail_acc, Q_ptr, q_pos0, q_pos1, dQ_ptr,
            HAS_POPE_BIAS ? (d_pope_bias + (ulong)head_q * D_QK) : nullptr,
            q_start + sg * 8u, N_q, coord, post_scale, do_dq, do_pope_bias, row_coef, tail_pos0
        );
#else
        store_sg_tile_pope<HAS_POPE_BIAS, false, false>(
            dq_acc, dq_s_acc, dq_acc, Q_ptr, q_pos0, q_pos1, dQ_ptr,
            HAS_POPE_BIAS ? (d_pope_bias + (ulong)head_q * D_QK) : nullptr,
            q_start + sg * 8u, N_q, coord, post_scale, do_dq, do_pope_bias, row_coef
        );
#endif
#elif USE_DUAL_POPE
    if (do_dq || do_pope_bias || do_pope_inter_bias)
#if USE_QK_POS_CUTOFF
        store_sg_tile_dual_pope_q<true>(
            dq_acc, dq_s_acc, dq_e_acc, dq_es_acc, dq_tail_acc, Q_ptr,
            q_pos0, q_pos0_e, q_pos1, q_bid_ptr, q_inter_bias,
            dQ_ptr, d_pope_bias, head_q, H_q,
            q_start + sg * 8u, N_q, coord, post_scale, do_dq, do_pope_bias, do_pope_inter_bias, row_coef, tail_pos0
        );
#else
        store_sg_tile_dual_pope_q<false>(
            dq_acc, dq_s_acc, dq_e_acc, dq_es_acc, dq_acc, Q_ptr,
            q_pos0, q_pos0_e, q_pos1, q_bid_ptr, q_inter_bias,
            dQ_ptr, d_pope_bias, head_q, H_q,
            q_start + sg * 8u, N_q, coord, post_scale, do_dq, do_pope_bias, do_pope_inter_bias, row_coef
        );
#endif
#elif USE_DUAL_ROTARY
    if (do_dq)
#if USE_QK_POS_CUTOFF
        store_sg_tile_dual_rotary<true, true>(
            dq_acc, dq_e_acc, dq_tail_acc, Q_ptr, dQ_ptr,
            q_pos0, q_pos1, q_pos0_e, q_pos1_e,
            q_start + sg * 8u, N_q, coord, post_scale, row_coef, tail_pos0, tail_pos1
        );
#else
        store_sg_tile_dual_rotary<false, false>(
            dq_acc, dq_e_acc, dq_acc, Q_ptr, dQ_ptr,
            q_pos0, q_pos1, q_pos0_e, q_pos1_e,
            q_start + sg * 8u, N_q, coord, post_scale, row_coef
        );
#endif
#else
    if (do_dq) {{
        if (HAS_ROTARY)
#if USE_QK_POS_CUTOFF
            store_sg_tile_rotary<true, true>(dq_acc, dq_tail_acc, Q_ptr, dQ_ptr, q_pos0, q_pos1, q_start + sg * 8u, N_q, coord, post_scale, row_coef, tail_pos0, tail_pos1);
#else
            store_sg_tile_rotary<false, false>(dq_acc, dq_acc, Q_ptr, dQ_ptr, q_pos0, q_pos1, q_start + sg * 8u, N_q, coord, post_scale, row_coef);
#endif
        else
            store_sg_tile_qk(dq_acc, Q_ptr, dQ_ptr, q_start + sg * 8u, N_q, coord, post_scale, row_coef);
    }}
#endif

    if (HAS_MINKOWSKI && do_dcurv) {{
        float dc_sg = simd_sum(dcurv_local) * scale;
        if (lane == 0u) smem_dc[sg] = dc_sg;
        SYNC();
        if (tid == 0u) {{
            float total = 0.0f;
            for (uint s = 0; s < DQ_NSG; ++s) total += smem_dc[s];
            d_curv_partials[((ulong)batch_idx * num_q_blocks + q_block) * H_q + head_q] = total;
        }}
    }}
}}

// backward dK / dV (parallel across KV blocks -> zero atomics; combined for D <= 64 non-PoPE, split for D > 64 or PoPE)

#if !SPLIT_DKV

kernel void flash_bwd_dkv(
    device const T* Q [[buffer(0)]], device const T* K [[buffer(1)]], device const T* V [[buffer(2)]],
    device const T* dO [[buffer(3)]], device const float* L [[buffer(4)]], device const float* D_vec [[buffer(5)]],
    device T* dK [[buffer(6)]], device T* dV [[buffer(7)]], device const uchar* key_mask [[buffer(8)]],
    device const float* pos_q0 [[buffer(9)]], device const float* pos_q1 [[buffer(10)]],
    device const float* pos_k0 [[buffer(11)]], device const float* pos_k1 [[buffer(12)]],
    device const float* rel_w [[buffer(13)]], device const float* rel_bank [[buffer(14)]],
    device const float* Q_sq [[buffer(15)]], device const float* K_sq [[buffer(16)]], device const float* curv_ptr [[buffer(17)]],
    constant ulong4& dims [[buffer(18)]], constant ulong4& mask_cfg [[buffer(19)]],
    constant ulong4& aux_cfg [[buffer(20)]], constant float4& f_cfg [[buffer(21)]],
    device const uchar* cog_mask [[buffer(22)]],
    device const int* gm_ibuf [[buffer(23)]], device const float* gm_fbuf [[buffer(24)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {{
    const uint N_q = (uint)dims.x, N_k = (uint)dims.y, H_q = (uint)dims.z, H_kv = (uint)dims.w;
    const uint window_size = (uint)mask_cfg.x;
    const ulong mask_sb = mask_cfg.y, mask_sh = mask_cfg.z, mask_sq = mask_cfg.w;
    const uint rel_max_dist = (uint)aux_cfg.x, prefix_kv = (uint)aux_cfg.y, pos_max_past = (uint)aux_cfg.z;
    const float scale = f_cfg.x, softclamp = f_cfg.y, curv_scalar = f_cfg.z;

    const uint k_start = tg.x * DKV_BO;
    if (k_start >= N_k) return;

    const uint head_kv = tg.y, batch_idx = tg.z, group_size = H_q / H_kv;
    const ulong kv_off = (ulong)(batch_idx * H_kv + head_kv) * N_k;
    device const T* K_ptr = K + kv_off * D_QK;
    device const uchar* mask_ptr = key_mask + (HAS_KEY_MASK ? (ulong)batch_idx * N_k : 0);

    device const float* q_pos0 = batch_pos_ptr(pos_q0, Q_POS_BATCHED, batch_idx, N_q);
    device const float* q_pos1 = batch_pos_ptr(pos_q1, Q_POS_BATCHED, batch_idx, N_q);
    device const float* k_pos0 = batch_pos_ptr(pos_k0, K_POS_BATCHED, batch_idx, N_k);
    device const float* k_pos1 = batch_pos_ptr(pos_k1, K_POS_BATCHED, batch_idx, N_k);

    alignas(16) threadgroup T smem_q[DKV_BI * D_QK_STRIDE];
    alignas(16) threadgroup T smem_do[DKV_BI * D_V_STRIDE];
    threadgroup float smem_lse[DKV_BI], smem_delta[DKV_BI];
    threadgroup float smem_q_sq[(SCORE_MODE != 0u) ? DKV_BI : 1];
    threadgroup float smem_u_q[HAS_MINKOWSKI ? DKV_BI : 1];
    threadgroup T smem_p[DKV_NSG * 8 * DKV_SS];

    simdgroup_matrix<T, 8, 8> k_frag[DK_QK], v_frag[DK_V];
    simdgroup_matrix<float, 8, 8> dv_acc[DK_V], dk_acc[DK_QK];
    if (HAS_ROTARY)
        load_sg_frags_rotary<DKV_BO, DKV_BI, DKV_TG>(K_ptr, k_pos0, k_pos1, smem_q, k_frag, k_start, N_k, sg, tid);
    else
        load_sg_frags<DKV_BO, DKV_BI, DKV_TG, false>(K_ptr, smem_q, k_frag, k_start, N_k, sg, tid);
    load_sg_frags<DKV_BO, DKV_BI, DKV_TG, true>(V  + kv_off * D_V,  smem_do, v_frag, k_start, N_k, sg, tid);
    zero_acc<DK_V>(dv_acc);
    zero_acc<DK_QK>(dk_acc);

    const uint2 coord = sg_lane_coord(lane);
    const uint k_row = k_start + sg * 8u + coord.x;
    const bool k_valid = (k_row < N_k) && (!HAS_KEY_MASK || mask_ptr[k_row] != 0);
    const float b_sq = (SCORE_MODE != 0u && k_row < N_k) ? K_sq[kv_off + k_row] : 0.0f;
    float col_coef_total = 0.0f;

    const int causal_offset = (int)N_k - (int)N_q;
    const int2 q_bounds = q_loop_bounds(k_start, DKV_BO, DKV_BI, N_q, N_k, causal_offset, window_size);
    const float score_scale = (HAS_SOFTCLAMP || HAS_REL_PROJ) ? scale : (scale * LOG2E_F);
    const float inv_softclamp = HAS_SOFTCLAMP ? (1.0f / softclamp) : 0.0f;
    threadgroup T* p_sg = smem_p + sg * 8u * DKV_SS;
    threadgroup T* p_row = p_sg + coord.x * DKV_SS + coord.y;

    for (uint g = 0; g < group_size; ++g) {{
        const uint head_q = map_kv_to_q(head_kv, g, H_kv, group_size);
        const ulong q_off = (ulong)(batch_idx * H_q + head_q) * N_q;
        device const T* Q_ptr = Q + q_off * D_QK;
        device const T* dO_ptr = dO + q_off * D_V;
        const float curv = get_curv(curv_ptr, head_q, curv_scalar);
        const float u_k = HAS_MINKOWSKI ? sqrt(fma(curv, b_sq, 1.0f)) : 1.0f;
        const bool head_cog = is_head_cog(head_q, cog_mask);
        float col_coef_g = 0.0f;

        for (int q_start = q_bounds.x; q_start < q_bounds.y; q_start += DKV_BI) {{
            if (tid < DKV_BI) {{
                uint gq = (uint)q_start + tid;
                smem_lse[tid]   = (gq < N_q) ? L[q_off + gq]     : INFINITY;
                smem_delta[tid] = (gq < N_q) ? D_vec[q_off + gq] : 0.0f;
            }}
            if (HAS_ROTARY)
                load_tile_rotary<DKV_BI, DKV_TG>(Q_ptr, q_pos0, q_pos1, smem_q, (uint)q_start, N_q, tid);
            else
                load_tile<DKV_BI, DKV_TG, false>(Q_ptr, smem_q, (uint)q_start, N_q, tid);
            load_tile<DKV_BI, DKV_TG, true>(dO_ptr, smem_do, (uint)q_start, N_q, tid);
            load_stat_tile(Q_sq + q_off, smem_q_sq, smem_u_q, q_start, N_q, DKV_BI, curv, tid);
            SYNC();

            simdgroup_matrix<float, 8, 8> s_frag[DKV_BT], dp_frag[DKV_BT];
            mma_nt<DKV_BT, false, false>(k_frag, smem_q, s_frag);
            mma_nt<DKV_BT, true, false>(v_frag, smem_do, dp_frag);

            const bool interior = tile_interior(q_start, DKV_BI, (int)k_start, DKV_BO, N_q, N_k, causal_offset, window_size);
            float prob_sec2[DKV_BT * 2];

            #pragma unroll
            for (uint t = 0; t < DKV_BT; ++t) {{
                #pragma unroll
                for (uint e = 0; e < 2u; ++e) {{
                    uint c = t * 8u + coord.y + e;
                    int gq = q_start + (int)c;
                    if (!kq_full_valid(interior, k_valid, gq, k_row, N_q, causal_offset, window_size, key_mask, batch_idx, head_q, mask_sb, mask_sh, mask_sq)) {{
                        p_row[t * 8u + e] = T(0.0f);
                        prob_sec2[t * 2u + e] = 0.0f;
                        continue;
                    }}
                    float raw = eval_raw_score(
                        s_frag[t].thread_elements()[e],
                        (SCORE_MODE != 0u) ? smem_q_sq[c] : 0.0f,
                        HAS_MINKOWSKI ? smem_u_q[c] : 1.0f,
                        b_sq, u_k, curv
                    );
                    float sec2;
                    float bias = eval_rel_proj(rel_w, rel_bank, q_off + (uint)gq, gq, (int)k_row, causal_offset, rel_max_dist, prefix_kv, pos_max_past);
                    float prob = prob_and_sec2(raw, smem_lse[c], score_scale, softclamp, inv_softclamp, sec2, bias, head_cog);
                    float mv = eval_grad_mask<2u, GM_V_MODE>(gm_ibuf, gm_fbuf, batch_idx, head_q, (uint)gq, k_row, causal_offset);
                    p_row[t * 8u + e] = T(prob * mv);
                    prob_sec2[t * 2u + e] = prob * sec2;
                }}
            }}

            mma_nn_acc<DKV_BT, DKV_SS, true>(p_sg, smem_do, dv_acc);

            #pragma unroll
            for (uint t = 0; t < DKV_BT; ++t) {{
                #pragma unroll
                for (uint e = 0; e < 2u; ++e) {{
                    uint c = t * 8u + coord.y + e;
                    float ps2 = prob_sec2[t * 2u + e];
                    if (ps2 == 0.0f) {{
                        p_row[t * 8u + e] = T(0.0f);
                        continue;
                    }}
                    int gq = q_start + (int)c;
                    float mk = eval_grad_mask<1u, GM_K_MODE>(gm_ibuf, gm_fbuf, batch_idx, head_q, (uint)gq, k_row, causal_offset);
                    float ds = cog_ds(ps2, dp_frag[t].thread_elements()[e], smem_delta[c], head_cog) * mk;
                    float q_sq_c = (SCORE_MODE != 0u) ? smem_q_sq[c] : 0.0f;
                    float u_q_c = HAS_MINKOWSKI ? smem_u_q[c] : 1.0f;
                    float3 aw = eval_score_bwd_weights(s_frag[t].thread_elements()[e], b_sq, u_k, q_sq_c, u_q_c, curv, false);
                    p_row[t * 8u + e] = T(ds * aw.x);
                    if (SCORE_MODE == 1u) col_coef_g += ds;
                    else if (SCORE_MODE == 2u) col_coef_g = fma(ds, u_q_c, col_coef_g);
                    else if (SCORE_MODE >= 3u) col_coef_g = fma(ds, aw.y, col_coef_g);
                }}
            }}

            mma_nn_acc<DKV_BT, DKV_SS, false>(p_sg, smem_q, dk_acc);
            SYNC();
        }}

        if (SCORE_MODE == 1u || SCORE_MODE == 3u) col_coef_total += col_coef_g;
        else if (HAS_MINKOWSKI) col_coef_total += col_coef_g / u_k;
    }}

    const float post_scale = (SCORE_MODE == 1u) ? (2.0f * scale) : scale;
    const float col_coef = (SCORE_MODE != 0u) ? sg_row_sum(col_coef_total) : 0.0f;

    store_sg_tile<true>(dv_acc, dV + kv_off * D_V, k_start + sg * 8u, N_k, coord, 1.0f);
    if (HAS_ROTARY)
        store_sg_tile_rotary<false>(dk_acc, dk_acc, K_ptr, dK + kv_off * D_QK, k_pos0, k_pos1, k_start + sg * 8u, N_k, coord, post_scale, col_coef);
    else
        store_sg_tile_qk(dk_acc, K_ptr, dK + kv_off * D_QK, k_start + sg * 8u, N_k, coord, post_scale, col_coef);
}}

#else

kernel void flash_bwd_dv(
    device const T* Q [[buffer(0)]], device const T* K [[buffer(1)]], device const T* dO [[buffer(2)]],
    device const float* L [[buffer(3)]], device T* dV [[buffer(4)]], device const uchar* key_mask [[buffer(5)]],
    device const float* pos_q0 [[buffer(6)]], device const float* pos_q1 [[buffer(7)]],
    device const float* pos_k0 [[buffer(8)]], device const float* pos_k1 [[buffer(9)]],
    device const float* rel_w [[buffer(10)]], device const float* rel_bank [[buffer(11)]],
    device const float* Q_sq [[buffer(12)]], device const float* K_sq [[buffer(13)]], device const float* curv_ptr [[buffer(14)]],
    constant ulong4& dims [[buffer(15)]], constant ulong4& mask_cfg [[buffer(16)]],
    constant ulong4& aux_cfg [[buffer(17)]], constant float4& f_cfg [[buffer(18)]],
    device const uchar* cog_mask [[buffer(19)]],
    device const int* q_span_ids [[buffer(20)]], device const int* k_span_ids [[buffer(21)]],
    device const int* q_bias_ids [[buffer(22)]],
    device const int* gm_ibuf [[buffer(23)]], device const float* gm_fbuf [[buffer(24)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {{
    const uint N_q = (uint)dims.x, N_k = (uint)dims.y, H_q = (uint)dims.z, H_kv = (uint)dims.w;
    const uint window_size = (uint)mask_cfg.x;
    const ulong mask_sb = mask_cfg.y, mask_sh = mask_cfg.z, mask_sq = mask_cfg.w;
    const uint rel_max_dist = (uint)aux_cfg.x, prefix_kv = (uint)aux_cfg.y, pos_max_past = (uint)aux_cfg.z;
    const float scale = f_cfg.x, softclamp = f_cfg.y, curv_scalar = f_cfg.z;

    const uint k_start = tg.x * DKV_BO;
    if (k_start >= N_k) return;

    const uint head_kv = tg.y, batch_idx = tg.z, group_size = H_q / H_kv;
    const ulong kv_off = (ulong)(batch_idx * H_kv + head_kv) * N_k;
    device const uchar* mask_ptr = key_mask + (HAS_KEY_MASK ? (ulong)batch_idx * N_k : 0);

    device const float* q_pos0 = batch_pos_ptr(pos_q0, Q_POS_BATCHED, batch_idx, N_q);
    device const float* k_pos0 = batch_pos_ptr(pos_k0, K_POS_BATCHED, batch_idx, N_k, USE_QK_POS_CUTOFF != 0);
    device const float* k_pos1 = batch_pos_ptr(pos_k1, K_POS_BATCHED, batch_idx, N_k, USE_QK_POS_CUTOFF != 0);
#if USE_QK_POS_CUTOFF
    const ulong k_tail_off = k_tail_offset(N_k);
    device const float* tail_pos0 = k_pos0 + k_tail_off;
    device const float* tail_pos1 = k_pos1 + k_tail_off;
#endif

    alignas(16) threadgroup T smem_a[DKV_BI * (DKV_ALIAS ? D_MAX_STRIDE : D_QK_STRIDE)];
    alignas(16) threadgroup T smem_b[DKV_ALIAS ? 1 : DKV_BI * D_V_STRIDE];
    alignas(16) threadgroup T smem_ps[((HAS_POPE || HAS_DUAL_POPE) && DKV_DUAL_POPE) ? (DKV_BI * D_QK_STRIDE) : 1];
    threadgroup T* smem_do = DKV_ALIAS ? smem_a : smem_b;
    threadgroup float smem_lse[DKV_BI];
    threadgroup float smem_q_sq[(SCORE_MODE != 0u) ? DKV_BI : 1];
    threadgroup float smem_u_q[HAS_MINKOWSKI ? DKV_BI : 1];
    threadgroup int smem_k_span[(HAS_DUAL_ROTARY || HAS_DUAL_POPE) ? DKV_BO : 1];
    threadgroup int smem_q_span[(HAS_DUAL_ROTARY || HAS_DUAL_POPE) ? DKV_BI : 1];
    threadgroup T smem_p[DKV_NSG * 8 * DKV_SS];

    simdgroup_matrix<T, 8, 8> k_frag[DK_QK];
#if USE_POPE
    simdgroup_matrix<T, 8, 8> k_frag_s[DK_QK];
    load_sg_frags_pope<DKV_BO, DKV_BI, DKV_TG, false, DKV_DUAL_POPE>(K + kv_off * D_QK, k_pos0, nullptr, smem_a, smem_ps, k_frag, k_frag_s, k_start, N_k, sg, tid);
#elif USE_DUAL_POPE
    const ulong q_lane_stride = (ulong)N_q * D_QK;
    const ulong k_lane_stride = (ulong)N_k * D_QK;
    device const float* q_pos0_e = q_pos0 + q_lane_stride;
    device const float* k_pos0_e = k_pos0 + k_lane_stride;
    device const int* q_sp_ptr = batch_span_ptr(q_span_ids, Q_SPAN_BATCHED, batch_idx, N_q);
    device const int* k_sp_ptr = batch_span_ptr(k_span_ids, K_SPAN_BATCHED, batch_idx, N_k);
    device const int* q_bid_ptr = batch_span_ptr(q_bias_ids, Q_BIAS_BATCHED, batch_idx, N_q);
    load_span_tile(k_sp_ptr, smem_k_span, k_start, N_k, DKV_BO, tid);
    simdgroup_matrix<T, 8, 8> k_frag_s[DK_QK], k_frag_e[DK_QK], k_frag_es[DK_QK];
    load_sg_frags_pope_ex<DKV_BO, DKV_BI, DKV_TG, 0u, DKV_DUAL_POPE>(K + kv_off * D_QK, k_pos0, nullptr, nullptr, 0u, 1u, smem_a, smem_ps, k_frag, k_frag_s, k_start, N_k, sg, tid);
    load_sg_frags_pope_ex<DKV_BO, DKV_BI, DKV_TG, 0u, DKV_DUAL_POPE>(K + kv_off * D_QK, k_pos0_e, nullptr, nullptr, 0u, 1u, smem_a, smem_ps, k_frag_e, k_frag_es, k_start, N_k, sg, tid);
    const int2 k_mm = span_minmax(smem_k_span, DKV_BO);
#elif USE_DUAL_ROTARY
    const ulong q_lane_stride = (ulong)N_q * (D_QK_PAD / 2u);
    const ulong k_lane_stride = (ulong)N_k * (D_QK_PAD / 2u);
    device const float* q_pos0_e = q_pos0 + q_lane_stride;
    device const float* k_pos0_e = k_pos0 + k_lane_stride;
    device const float* k_pos1_e = k_pos1 + k_lane_stride;
    device const int* q_sp_ptr = batch_span_ptr(q_span_ids, Q_SPAN_BATCHED, batch_idx, N_q);
    device const int* k_sp_ptr = batch_span_ptr(k_span_ids, K_SPAN_BATCHED, batch_idx, N_k);
    load_span_tile(k_sp_ptr, smem_k_span, k_start, N_k, DKV_BO, tid);
    simdgroup_matrix<T, 8, 8> k_frag_e[DK_QK];
    load_sg_frags_rotary<DKV_BO, DKV_BI, DKV_TG>(K + kv_off * D_QK, k_pos0, k_pos1, smem_a, k_frag, k_start, N_k, sg, tid);
    load_sg_frags_rotary<DKV_BO, DKV_BI, DKV_TG>(K + kv_off * D_QK, k_pos0_e, k_pos1_e, smem_a, k_frag_e, k_start, N_k, sg, tid);
    const int2 k_mm = span_minmax(smem_k_span, DKV_BO);
#else
    if (HAS_ROTARY)
        load_sg_frags_rotary<DKV_BO, DKV_BI, DKV_TG>(K + kv_off * D_QK, k_pos0, k_pos1, smem_a, k_frag, k_start, N_k, sg, tid);
    else
        load_sg_frags<DKV_BO, DKV_BI, DKV_TG, false>(K + kv_off * D_QK, smem_a, k_frag, k_start, N_k, sg, tid);
#endif
#if USE_QK_POS_CUTOFF
    simdgroup_matrix<T, 8, 8> k_frag_tail[DK_QK];
    load_sg_frags_tail_k<DKV_BO, DKV_BI, DKV_TG>(K + kv_off * D_QK, smem_a, k_frag_tail, k_start, N_k, sg, tid);
#endif
    simdgroup_matrix<float, 8, 8> dv_acc[DK_V];
    zero_acc<DK_V>(dv_acc);

    const uint2 coord = sg_lane_coord(lane);
    const uint k_row = k_start + sg * 8u + coord.x;
#if USE_DUAL_ROTARY || USE_DUAL_POPE
    const int k_span_val = smem_k_span[sg * 8u + coord.x];
#endif
    const bool k_valid = (k_row < N_k) && (!HAS_KEY_MASK || mask_ptr[k_row] != 0);
    const float b_sq = (SCORE_MODE != 0u && k_row < N_k) ? K_sq[kv_off + k_row] : 0.0f;
    const int causal_offset = (int)N_k - (int)N_q;
    const int2 q_bounds = q_loop_bounds(k_start, DKV_BO, DKV_BI, N_q, N_k, causal_offset, window_size);
    const float score_scale = (HAS_SOFTCLAMP || HAS_REL_PROJ) ? scale : (scale * LOG2E_F);
    const float inv_softclamp = HAS_SOFTCLAMP ? (1.0f / softclamp) : 0.0f;
    threadgroup T* p_sg = smem_p + sg * 8u * DKV_SS;
    threadgroup T* p_row = p_sg + coord.x * DKV_SS + coord.y;

    for (uint g = 0; g < group_size; ++g) {{
        const uint head_q = map_kv_to_q(head_kv, g, H_kv, group_size);
        const ulong q_off = (ulong)(batch_idx * H_q + head_q) * N_q;
        device const T* Q_ptr = Q + q_off * D_QK;
        device const T* dO_ptr = dO + q_off * D_V;
        device const float* q_pos1 = q_pos1_ptr(pos_q1, batch_idx, head_q, N_q);
#if USE_DUAL_POPE
        device const float* q_inter_bias = HAS_POPE_INTER_BIAS ? (pos_k1 + (ulong)head_q * D_QK) : nullptr;
#endif
#if USE_QK_POS_CUTOFF
        device const float* tail_bias = tail_bias_ptr(pos_q1, pos_k1, head_q);
#endif
        const float curv = get_curv(curv_ptr, head_q, curv_scalar);
        const float u_k = HAS_MINKOWSKI ? sqrt(fma(curv, b_sq, 1.0f)) : 1.0f;
        const bool head_cog = is_head_cog(head_q, cog_mask);

        for (int q_start = q_bounds.x; q_start < q_bounds.y; q_start += DKV_BI) {{
            if (tid < DKV_BI) {{
                uint gq = (uint)q_start + tid;
                smem_lse[tid] = (gq < N_q) ? L[q_off + gq] : INFINITY;
            }}
#if USE_QK_POS_CUTOFF
            const int cutoff_max_dist = (q_start + (int)DKV_BI - 1) + causal_offset - (int)k_start;
            const int cutoff_min_dist = q_start + causal_offset - ((int)k_start + (int)DKV_BO - 1);
            const bool cutoff_pure_tail = (cutoff_min_dist > (int)pos_max_past);
            const bool cutoff_mixed = !cutoff_pure_tail && (cutoff_max_dist > (int)pos_max_past);
            simdgroup_matrix<float, 8, 8> s_frag_tail[DKV_BT];
#else
            constexpr bool cutoff_pure_tail = false;
            constexpr bool cutoff_mixed = false;
#endif
            simdgroup_matrix<float, 8, 8> s_frag[DKV_BT];
#if USE_DUAL_ROTARY || USE_DUAL_POPE
            bool is_mixed = false;
            simdgroup_matrix<float, 8, 8> s_frag_e[DKV_BT];
#endif
#if USE_QK_POS_CUTOFF
            if (cutoff_pure_tail) {{
                load_tile_tail_q<DKV_BI, DKV_TG>(Q_ptr, tail_pos0, tail_pos1, tail_bias, smem_a, (uint)q_start, N_q, tid);
                if (!DKV_ALIAS) load_tile<DKV_BI, DKV_TG, true>(dO_ptr, smem_do, (uint)q_start, N_q, tid);
                load_stat_tile(Q_sq + q_off, smem_q_sq, smem_u_q, q_start, N_q, DKV_BI, curv, tid);
                SYNC();
                mma_nt<DKV_BT, false, false>(k_frag_tail, smem_a, s_frag);
            }} else
#endif
            {{
#if USE_DUAL_POPE
                load_span_tile(q_sp_ptr, smem_q_span, (uint)q_start, N_q, DKV_BI, tid);
                if (!DKV_ALIAS) load_tile<DKV_BI, DKV_TG, true>(dO_ptr, smem_do, (uint)q_start, N_q, tid);
                load_stat_tile(Q_sq + q_off, smem_q_sq, smem_u_q, q_start, N_q, DKV_BI, curv, tid);
                SYNC();

                const int2 q_mm = span_minmax(smem_q_span, DKV_BI);
                const bool pure_intra = (k_mm.x >= 0) && (k_mm.x == k_mm.y) && (q_mm.x == k_mm.x) && (q_mm.y == k_mm.x);
                const bool pure_inter = (k_mm.y < 0) || (q_mm.y < 0) || (k_mm.y < q_mm.x) || (q_mm.y < k_mm.x);
                is_mixed = !pure_intra && !pure_inter;

                if (pure_intra) {{
                    load_tile_pope_ex<DKV_BI, DKV_TG, DKV_DUAL_POPE ? 2u : 0u, POPE_INTRA_BIAS_MODE>(Q_ptr, q_pos0, q_pos1, q_bid_ptr, head_q, H_q, smem_a, DKV_DUAL_POPE ? smem_ps : smem_a, (uint)q_start, N_q, tid);
                    SYNC();
                    mma_nt<DKV_BT, false, false>(k_frag, smem_a, s_frag);
                    mma_qk_pope_sin_ex<DKV_BT, DKV_BI, DKV_TG, POPE_INTRA_BIAS_MODE, DKV_DUAL_POPE>(k_frag_s, Q_ptr, q_pos0, q_pos1, q_bid_ptr, head_q, H_q, smem_a, smem_ps, s_frag, (uint)q_start, N_q, tid);
                }} else if (pure_inter) {{
                    load_tile_pope_ex<DKV_BI, DKV_TG, DKV_DUAL_POPE ? 2u : 0u, HAS_POPE_INTER_BIAS ? 1u : 0u>(Q_ptr, q_pos0_e, q_inter_bias, nullptr, 0u, 1u, smem_a, DKV_DUAL_POPE ? smem_ps : smem_a, (uint)q_start, N_q, tid);
                    SYNC();
                    mma_nt<DKV_BT, false, false>(k_frag_e, smem_a, s_frag);
                    mma_qk_pope_sin_ex<DKV_BT, DKV_BI, DKV_TG, HAS_POPE_INTER_BIAS ? 1u : 0u, DKV_DUAL_POPE>(k_frag_es, Q_ptr, q_pos0_e, q_inter_bias, nullptr, 0u, 1u, smem_a, smem_ps, s_frag, (uint)q_start, N_q, tid);
                }} else {{
                    load_tile_pope_ex<DKV_BI, DKV_TG, DKV_DUAL_POPE ? 2u : 0u, POPE_INTRA_BIAS_MODE>(Q_ptr, q_pos0, q_pos1, q_bid_ptr, head_q, H_q, smem_a, DKV_DUAL_POPE ? smem_ps : smem_a, (uint)q_start, N_q, tid);
                    SYNC();
                    mma_nt<DKV_BT, false, false>(k_frag, smem_a, s_frag);
                    mma_qk_pope_sin_ex<DKV_BT, DKV_BI, DKV_TG, POPE_INTRA_BIAS_MODE, DKV_DUAL_POPE>(k_frag_s, Q_ptr, q_pos0, q_pos1, q_bid_ptr, head_q, H_q, smem_a, smem_ps, s_frag, (uint)q_start, N_q, tid);
                    SYNC();
                    load_tile_pope_ex<DKV_BI, DKV_TG, DKV_DUAL_POPE ? 2u : 0u, HAS_POPE_INTER_BIAS ? 1u : 0u>(Q_ptr, q_pos0_e, q_inter_bias, nullptr, 0u, 1u, smem_a, DKV_DUAL_POPE ? smem_ps : smem_a, (uint)q_start, N_q, tid);
                    SYNC();
                    mma_nt<DKV_BT, false, false>(k_frag_e, smem_a, s_frag_e);
                    mma_qk_pope_sin_ex<DKV_BT, DKV_BI, DKV_TG, HAS_POPE_INTER_BIAS ? 1u : 0u, DKV_DUAL_POPE>(k_frag_es, Q_ptr, q_pos0_e, q_inter_bias, nullptr, 0u, 1u, smem_a, smem_ps, s_frag_e, (uint)q_start, N_q, tid);
                }}
#elif USE_DUAL_ROTARY
                device const float* q_pos1_e = q_pos1 + q_lane_stride;
                load_span_tile(q_sp_ptr, smem_q_span, (uint)q_start, N_q, DKV_BI, tid);
                if (!DKV_ALIAS) load_tile<DKV_BI, DKV_TG, true>(dO_ptr, smem_do, (uint)q_start, N_q, tid);
                load_stat_tile(Q_sq + q_off, smem_q_sq, smem_u_q, q_start, N_q, DKV_BI, curv, tid);
                SYNC();

                const int2 q_mm = span_minmax(smem_q_span, DKV_BI);
                const bool pure_intra = (k_mm.x >= 0) && (k_mm.x == k_mm.y) && (q_mm.x == k_mm.x) && (q_mm.y == k_mm.x);
                const bool pure_inter = (k_mm.y < 0) || (q_mm.y < 0) || (k_mm.y < q_mm.x) || (q_mm.y < k_mm.x);
                is_mixed = !pure_intra && !pure_inter;

                if (pure_intra) {{
                    load_tile_rotary<DKV_BI, DKV_TG>(Q_ptr, q_pos0, q_pos1, smem_a, (uint)q_start, N_q, tid);
                    SYNC();
                    mma_nt<DKV_BT, false, false>(k_frag, smem_a, s_frag);
                }} else if (pure_inter) {{
                    load_tile_rotary<DKV_BI, DKV_TG>(Q_ptr, q_pos0_e, q_pos1_e, smem_a, (uint)q_start, N_q, tid);
                    SYNC();
                    mma_nt<DKV_BT, false, false>(k_frag_e, smem_a, s_frag);
                }} else {{
                    load_tile_rotary<DKV_BI, DKV_TG>(Q_ptr, q_pos0, q_pos1, smem_a, (uint)q_start, N_q, tid);
                    SYNC();
                    mma_nt<DKV_BT, false, false>(k_frag, smem_a, s_frag);
                    SYNC();
                    load_tile_rotary<DKV_BI, DKV_TG>(Q_ptr, q_pos0_e, q_pos1_e, smem_a, (uint)q_start, N_q, tid);
                    SYNC();
                    mma_nt<DKV_BT, false, false>(k_frag_e, smem_a, s_frag_e);
                }}
#else
                load_qk_tile<DKV_BI, DKV_TG, HAS_POPE_BIAS, DKV_DUAL_POPE>(Q_ptr, q_pos0, q_pos1, smem_a, smem_ps, (uint)q_start, N_q, tid);
                if (!DKV_ALIAS) load_tile<DKV_BI, DKV_TG, true>(dO_ptr, smem_do, (uint)q_start, N_q, tid);
                load_stat_tile(Q_sq + q_off, smem_q_sq, smem_u_q, q_start, N_q, DKV_BI, curv, tid);
                SYNC();

                mma_nt<DKV_BT, false, false>(k_frag, smem_a, s_frag);
#if USE_POPE
                mma_qk_pope_sin<DKV_BT, DKV_BI, DKV_TG, HAS_POPE_BIAS, DKV_DUAL_POPE>(k_frag_s, Q_ptr, q_pos0, q_pos1, smem_a, smem_ps, s_frag, (uint)q_start, N_q, tid);
#endif
#endif
#if USE_QK_POS_CUTOFF
                if (cutoff_mixed) {{
                    SYNC();
                    load_tile_tail_q<DKV_BI, DKV_TG>(Q_ptr, tail_pos0, tail_pos1, tail_bias, smem_a, (uint)q_start, N_q, tid);
                    SYNC();
                    mma_nt<DKV_BT, false, false>(k_frag_tail, smem_a, s_frag_tail);
                }}
#endif
            }}

            if (DKV_ALIAS) {{
                SYNC();
                load_tile<DKV_BI, DKV_TG, true>(dO_ptr, smem_do, (uint)q_start, N_q, tid);
            }}

            const bool interior = tile_interior(q_start, DKV_BI, (int)k_start, DKV_BO, N_q, N_k, causal_offset, window_size);

            #pragma unroll
            for (uint t = 0; t < DKV_BT; ++t) {{
                #pragma unroll
                for (uint e = 0; e < 2u; ++e) {{
                    uint c = t * 8u + coord.y + e;
                    int gq = q_start + (int)c;
                    if (!kq_full_valid(interior, k_valid, gq, k_row, N_q, causal_offset, window_size, key_mask, batch_idx, head_q, mask_sb, mask_sh, mask_sq)) {{
                        p_row[t * 8u + e] = T(0.0f);
                        continue;
                    }}
#if USE_DUAL_ROTARY || USE_DUAL_POPE
                    float dot = is_mixed
                        ? (((k_span_val >= 0) && (k_span_val == smem_q_span[c])) ? s_frag[t].thread_elements()[e] : s_frag_e[t].thread_elements()[e])
                        : s_frag[t].thread_elements()[e];
#else
                    float dot = s_frag[t].thread_elements()[e];
#endif
#if USE_QK_POS_CUTOFF
                    if (cutoff_mixed && (gq + causal_offset - (int)k_row) > (int)pos_max_past)
                        dot = s_frag_tail[t].thread_elements()[e];
#endif
                    float raw = eval_raw_score(
                        dot,
                        (SCORE_MODE != 0u) ? smem_q_sq[c] : 0.0f,
                        HAS_MINKOWSKI ? smem_u_q[c] : 1.0f,
                        b_sq, u_k, curv
                    );
                    float sec2;
                    float bias = eval_rel_proj(rel_w, rel_bank, q_off + (uint)gq, gq, (int)k_row, causal_offset, rel_max_dist, prefix_kv, pos_max_past);
                    float prob = prob_and_sec2(raw, smem_lse[c], score_scale, softclamp, inv_softclamp, sec2, bias, head_cog);
                    float mv = eval_grad_mask<2u, GM_V_MODE>(gm_ibuf, gm_fbuf, batch_idx, head_q, (uint)gq, k_row, causal_offset);
                    p_row[t * 8u + e] = T(prob * mv);
                }}
            }}

            if (DKV_ALIAS) SYNC();
            mma_nn_acc<DKV_BT, DKV_SS, true>(p_sg, smem_do, dv_acc);
            SYNC();
        }}
    }}

    store_sg_tile<true>(dv_acc, dV + kv_off * D_V, k_start + sg * 8u, N_k, coord, 1.0f);
}}

kernel void flash_bwd_dk(
    device const T* Q [[buffer(0)]], device const T* K [[buffer(1)]], device const T* V [[buffer(2)]],
    device const T* dO [[buffer(3)]], device const float* L [[buffer(4)]], device const float* D_vec [[buffer(5)]],
    device T* dK [[buffer(6)]], device const uchar* key_mask [[buffer(7)]],
    device const float* pos_q0 [[buffer(8)]], device const float* pos_q1 [[buffer(9)]],
    device const float* pos_k0 [[buffer(10)]], device const float* pos_k1 [[buffer(11)]],
    device const float* rel_w [[buffer(12)]], device const float* rel_bank [[buffer(13)]],
    device const float* Q_sq [[buffer(14)]], device const float* K_sq [[buffer(15)]], device const float* curv_ptr [[buffer(16)]],
    constant ulong4& dims [[buffer(17)]], constant ulong4& mask_cfg [[buffer(18)]],
    constant ulong4& aux_cfg [[buffer(19)]], constant float4& f_cfg [[buffer(20)]],
    device const uchar* cog_mask [[buffer(21)]],
    device const int* q_span_ids [[buffer(22)]], device const int* k_span_ids [[buffer(23)]],
    device const int* q_bias_ids [[buffer(24)]],
    device const int* gm_ibuf [[buffer(25)]], device const float* gm_fbuf [[buffer(26)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {{
    const uint N_q = (uint)dims.x, N_k = (uint)dims.y, H_q = (uint)dims.z, H_kv = (uint)dims.w;
    const uint window_size = (uint)mask_cfg.x;
    const ulong mask_sb = mask_cfg.y, mask_sh = mask_cfg.z, mask_sq = mask_cfg.w;
    const uint rel_max_dist = (uint)aux_cfg.x, prefix_kv = (uint)aux_cfg.y, pos_max_past = (uint)aux_cfg.z;
    const float scale = f_cfg.x, softclamp = f_cfg.y, curv_scalar = f_cfg.z;

    const uint k_start = tg.x * DKV_BO;
    if (k_start >= N_k) return;

    const uint head_kv = tg.y, batch_idx = tg.z, group_size = H_q / H_kv;
    const ulong kv_off = (ulong)(batch_idx * H_kv + head_kv) * N_k;
    device const T* K_ptr = K + kv_off * D_QK;
    device T* dK_ptr = dK + kv_off * D_QK;
    device const uchar* mask_ptr = key_mask + (HAS_KEY_MASK ? (ulong)batch_idx * N_k : 0);

    device const float* q_pos0 = batch_pos_ptr(pos_q0, Q_POS_BATCHED, batch_idx, N_q);
    device const float* k_pos0 = batch_pos_ptr(pos_k0, K_POS_BATCHED, batch_idx, N_k, USE_QK_POS_CUTOFF != 0);
    device const float* k_pos1 = batch_pos_ptr(pos_k1, K_POS_BATCHED, batch_idx, N_k, USE_QK_POS_CUTOFF != 0);
#if USE_QK_POS_CUTOFF
    const ulong k_tail_off = k_tail_offset(N_k);
    device const float* tail_pos0 = k_pos0 + k_tail_off;
    device const float* tail_pos1 = k_pos1 + k_tail_off;
#endif

    alignas(16) threadgroup T smem_a[DKV_BI * (DKV_ALIAS ? D_MAX_STRIDE : D_QK_STRIDE)];
    alignas(16) threadgroup T smem_b[DKV_ALIAS ? 1 : DKV_BI * D_V_STRIDE];
    alignas(16) threadgroup T smem_ps[((HAS_POPE || HAS_DUAL_POPE) && DKV_DUAL_POPE) ? (DKV_BI * D_QK_STRIDE) : 1];
    threadgroup T* smem_do = DKV_ALIAS ? smem_a : smem_b;
    threadgroup float smem_lse[DKV_BI], smem_delta[DKV_BI];
    threadgroup float smem_q_sq[(SCORE_MODE != 0u) ? DKV_BI : 1];
    threadgroup float smem_u_q[HAS_MINKOWSKI ? DKV_BI : 1];
    threadgroup int smem_k_span[(HAS_DUAL_ROTARY || HAS_DUAL_POPE) ? DKV_BO : 1];
    threadgroup int smem_q_span[(HAS_DUAL_ROTARY || HAS_DUAL_POPE) ? DKV_BI : 1];
    threadgroup T smem_p[DKV_NSG * 8 * DKV_SS];

    simdgroup_matrix<T, 8, 8> k_frag[DK_QK], v_frag[DK_V];
    simdgroup_matrix<float, 8, 8> dk_acc[DK_QK];
#if USE_POPE
    simdgroup_matrix<T, 8, 8> k_frag_s[DK_QK];
    simdgroup_matrix<float, 8, 8> dk_s_acc[DK_QK];
    load_sg_frags_pope<DKV_BO, DKV_BI, DKV_TG, false, DKV_DUAL_POPE>(K_ptr, k_pos0, nullptr, smem_a, smem_ps, k_frag, k_frag_s, k_start, N_k, sg, tid);
    zero_acc<DK_QK>(dk_s_acc);
#elif USE_DUAL_POPE
    const ulong q_lane_stride = (ulong)N_q * D_QK;
    const ulong k_lane_stride = (ulong)N_k * D_QK;
    device const float* q_pos0_e = q_pos0 + q_lane_stride;
    device const float* k_pos0_e = k_pos0 + k_lane_stride;
    device const int* q_sp_ptr = batch_span_ptr(q_span_ids, Q_SPAN_BATCHED, batch_idx, N_q);
    device const int* k_sp_ptr = batch_span_ptr(k_span_ids, K_SPAN_BATCHED, batch_idx, N_k);
    device const int* q_bid_ptr = batch_span_ptr(q_bias_ids, Q_BIAS_BATCHED, batch_idx, N_q);
    load_span_tile(k_sp_ptr, smem_k_span, k_start, N_k, DKV_BO, tid);
    simdgroup_matrix<T, 8, 8> k_frag_s[DK_QK], k_frag_e[DK_QK], k_frag_es[DK_QK];
    simdgroup_matrix<float, 8, 8> dk_s_acc[DK_QK], dk_e_acc[DK_QK], dk_es_acc[DK_QK];
    load_sg_frags_pope_ex<DKV_BO, DKV_BI, DKV_TG, 0u, DKV_DUAL_POPE>(K_ptr, k_pos0, nullptr, nullptr, 0u, 1u, smem_a, smem_ps, k_frag, k_frag_s, k_start, N_k, sg, tid);
    load_sg_frags_pope_ex<DKV_BO, DKV_BI, DKV_TG, 0u, DKV_DUAL_POPE>(K_ptr, k_pos0_e, nullptr, nullptr, 0u, 1u, smem_a, smem_ps, k_frag_e, k_frag_es, k_start, N_k, sg, tid);
    zero_acc<DK_QK>(dk_s_acc);
    zero_acc<DK_QK>(dk_e_acc);
    zero_acc<DK_QK>(dk_es_acc);
    const int2 k_mm = span_minmax(smem_k_span, DKV_BO);
#elif USE_DUAL_ROTARY
    const ulong q_lane_stride = (ulong)N_q * (D_QK_PAD / 2u);
    const ulong k_lane_stride = (ulong)N_k * (D_QK_PAD / 2u);
    device const float* q_pos0_e = q_pos0 + q_lane_stride;
    device const float* k_pos0_e = k_pos0 + k_lane_stride;
    device const float* k_pos1_e = k_pos1 + k_lane_stride;
    device const int* q_sp_ptr = batch_span_ptr(q_span_ids, Q_SPAN_BATCHED, batch_idx, N_q);
    device const int* k_sp_ptr = batch_span_ptr(k_span_ids, K_SPAN_BATCHED, batch_idx, N_k);
    load_span_tile(k_sp_ptr, smem_k_span, k_start, N_k, DKV_BO, tid);
    simdgroup_matrix<T, 8, 8> k_frag_e[DK_QK];
    simdgroup_matrix<float, 8, 8> dk_e_acc[DK_QK];
    load_sg_frags_rotary<DKV_BO, DKV_BI, DKV_TG>(K_ptr, k_pos0, k_pos1, smem_a, k_frag, k_start, N_k, sg, tid);
    load_sg_frags_rotary<DKV_BO, DKV_BI, DKV_TG>(K_ptr, k_pos0_e, k_pos1_e, smem_a, k_frag_e, k_start, N_k, sg, tid);
    zero_acc<DK_QK>(dk_e_acc);
    const int2 k_mm = span_minmax(smem_k_span, DKV_BO);
#else
    if (HAS_ROTARY)
        load_sg_frags_rotary<DKV_BO, DKV_BI, DKV_TG>(K_ptr, k_pos0, k_pos1, smem_a, k_frag, k_start, N_k, sg, tid);
    else
        load_sg_frags<DKV_BO, DKV_BI, DKV_TG, false>(K_ptr, smem_a, k_frag, k_start, N_k, sg, tid);
#endif
#if USE_QK_POS_CUTOFF
    simdgroup_matrix<T, 8, 8> k_frag_tail[DK_QK];
    simdgroup_matrix<float, 8, 8> dk_tail_acc[DK_QK];
    load_sg_frags_tail_k<DKV_BO, DKV_BI, DKV_TG>(K_ptr, smem_a, k_frag_tail, k_start, N_k, sg, tid);
    zero_acc<DK_QK>(dk_tail_acc);
#endif
    load_sg_frags<DKV_BO, DKV_BI, DKV_TG, true>(V  + kv_off * D_V,  smem_do, v_frag, k_start, N_k, sg, tid);
    zero_acc<DK_QK>(dk_acc);

    const uint2 coord = sg_lane_coord(lane);
    const uint k_row = k_start + sg * 8u + coord.x;
#if USE_DUAL_ROTARY || USE_DUAL_POPE
    const int k_span_val = smem_k_span[sg * 8u + coord.x];
#endif
    const bool k_valid = (k_row < N_k) && (!HAS_KEY_MASK || mask_ptr[k_row] != 0);
    const float b_sq = (SCORE_MODE != 0u && k_row < N_k) ? K_sq[kv_off + k_row] : 0.0f;
    float col_coef_total = 0.0f;

    const int causal_offset = (int)N_k - (int)N_q;
    const int2 q_bounds = q_loop_bounds(k_start, DKV_BO, DKV_BI, N_q, N_k, causal_offset, window_size);
    const float score_scale = (HAS_SOFTCLAMP || HAS_REL_PROJ) ? scale : (scale * LOG2E_F);
    const float inv_softclamp = HAS_SOFTCLAMP ? (1.0f / softclamp) : 0.0f;
    threadgroup T* p_sg = smem_p + sg * 8u * DKV_SS;
    threadgroup T* p_row = p_sg + coord.x * DKV_SS + coord.y;

    for (uint g = 0; g < group_size; ++g) {{
        const uint head_q = map_kv_to_q(head_kv, g, H_kv, group_size);
        const ulong q_off = (ulong)(batch_idx * H_q + head_q) * N_q;
        device const T* Q_ptr = Q + q_off * D_QK;
        device const T* dO_ptr = dO + q_off * D_V;
        device const float* q_pos1 = q_pos1_ptr(pos_q1, batch_idx, head_q, N_q);
#if USE_DUAL_POPE
        device const float* q_inter_bias = HAS_POPE_INTER_BIAS ? (pos_k1 + (ulong)head_q * D_QK) : nullptr;
#endif
#if USE_QK_POS_CUTOFF
        device const float* tail_bias = tail_bias_ptr(pos_q1, pos_k1, head_q);
#endif
        const float curv = get_curv(curv_ptr, head_q, curv_scalar);
        const float u_k = HAS_MINKOWSKI ? sqrt(fma(curv, b_sq, 1.0f)) : 1.0f;
        const bool head_cog = is_head_cog(head_q, cog_mask);
        float col_coef_g = 0.0f;

        for (int q_start = q_bounds.x; q_start < q_bounds.y; q_start += DKV_BI) {{
            if (tid < DKV_BI) {{
                uint gq = (uint)q_start + tid;
                smem_lse[tid]   = (gq < N_q) ? L[q_off + gq]     : INFINITY;
                smem_delta[tid] = (gq < N_q) ? D_vec[q_off + gq] : 0.0f;
            }}
#if USE_QK_POS_CUTOFF
            const int cutoff_max_dist = (q_start + (int)DKV_BI - 1) + causal_offset - (int)k_start;
            const int cutoff_min_dist = q_start + causal_offset - ((int)k_start + (int)DKV_BO - 1);
            const bool cutoff_pure_tail = (cutoff_min_dist > (int)pos_max_past);
            const bool cutoff_mixed = !cutoff_pure_tail && (cutoff_max_dist > (int)pos_max_past);
            simdgroup_matrix<float, 8, 8> s_frag_tail[DKV_BT];
#else
            constexpr bool cutoff_pure_tail = false;
            constexpr bool cutoff_mixed = false;
#endif
            load_tile<DKV_BI, DKV_TG, true>(dO_ptr, smem_do, (uint)q_start, N_q, tid);
#if USE_DUAL_POPE
            if (!cutoff_pure_tail)
                load_span_tile(q_sp_ptr, smem_q_span, (uint)q_start, N_q, DKV_BI, tid);
#elif USE_DUAL_ROTARY
            device const float* q_pos1_e = q_pos1 + q_lane_stride;
            if (!cutoff_pure_tail)
                load_span_tile(q_sp_ptr, smem_q_span, (uint)q_start, N_q, DKV_BI, tid);
#else
            if (!DKV_ALIAS) {{
#if USE_QK_POS_CUTOFF
                if (cutoff_pure_tail)
                    load_tile_tail_q<DKV_BI, DKV_TG>(Q_ptr, tail_pos0, tail_pos1, tail_bias, smem_a, (uint)q_start, N_q, tid);
                else
#endif
                    load_qk_tile<DKV_BI, DKV_TG, HAS_POPE_BIAS, DKV_DUAL_POPE>(Q_ptr, q_pos0, q_pos1, smem_a, smem_ps, (uint)q_start, N_q, tid);
            }}
#endif
            load_stat_tile(Q_sq + q_off, smem_q_sq, smem_u_q, q_start, N_q, DKV_BI, curv, tid);
            SYNC();

            simdgroup_matrix<float, 8, 8> dp_frag[DKV_BT], s_frag[DKV_BT];
            mma_nt<DKV_BT, true, false>(v_frag, smem_do, dp_frag);

#if USE_DUAL_ROTARY || USE_DUAL_POPE
            bool pure_intra = false, pure_inter = false, is_mixed = false;
            simdgroup_matrix<float, 8, 8> s_frag_e[DKV_BT];
#endif
#if USE_QK_POS_CUTOFF
            if (cutoff_pure_tail) {{
#if USE_DUAL_ROTARY || USE_DUAL_POPE
                if (DKV_ALIAS) SYNC();
                load_tile_tail_q<DKV_BI, DKV_TG>(Q_ptr, tail_pos0, tail_pos1, tail_bias, smem_a, (uint)q_start, N_q, tid);
                SYNC();
#else
                if (DKV_ALIAS) {{
                    SYNC();
                    load_tile_tail_q<DKV_BI, DKV_TG>(Q_ptr, tail_pos0, tail_pos1, tail_bias, smem_a, (uint)q_start, N_q, tid);
                    SYNC();
                }}
#endif
                mma_nt<DKV_BT, false, false>(k_frag_tail, smem_a, s_frag);
            }} else
#endif
            {{
#if USE_DUAL_POPE
                if (DKV_ALIAS) SYNC();
                const int2 q_mm = span_minmax(smem_q_span, DKV_BI);
                pure_intra = (k_mm.x >= 0) && (k_mm.x == k_mm.y) && (q_mm.x == k_mm.x) && (q_mm.y == k_mm.x);
                pure_inter = (k_mm.y < 0) || (q_mm.y < 0) || (k_mm.y < q_mm.x) || (q_mm.y < k_mm.x);
                is_mixed = !pure_intra && !pure_inter;

                if (pure_intra) {{
                    load_tile_pope_ex<DKV_BI, DKV_TG, DKV_DUAL_POPE ? 2u : 0u, POPE_INTRA_BIAS_MODE>(Q_ptr, q_pos0, q_pos1, q_bid_ptr, head_q, H_q, smem_a, DKV_DUAL_POPE ? smem_ps : smem_a, (uint)q_start, N_q, tid);
                    SYNC();
                    mma_nt<DKV_BT, false, false>(k_frag, smem_a, s_frag);
                    mma_qk_pope_sin_ex<DKV_BT, DKV_BI, DKV_TG, POPE_INTRA_BIAS_MODE, DKV_DUAL_POPE>(k_frag_s, Q_ptr, q_pos0, q_pos1, q_bid_ptr, head_q, H_q, smem_a, smem_ps, s_frag, (uint)q_start, N_q, tid);
                }} else if (pure_inter) {{
                    load_tile_pope_ex<DKV_BI, DKV_TG, DKV_DUAL_POPE ? 2u : 0u, HAS_POPE_INTER_BIAS ? 1u : 0u>(Q_ptr, q_pos0_e, q_inter_bias, nullptr, 0u, 1u, smem_a, DKV_DUAL_POPE ? smem_ps : smem_a, (uint)q_start, N_q, tid);
                    SYNC();
                    mma_nt<DKV_BT, false, false>(k_frag_e, smem_a, s_frag);
                    mma_qk_pope_sin_ex<DKV_BT, DKV_BI, DKV_TG, HAS_POPE_INTER_BIAS ? 1u : 0u, DKV_DUAL_POPE>(k_frag_es, Q_ptr, q_pos0_e, q_inter_bias, nullptr, 0u, 1u, smem_a, smem_ps, s_frag, (uint)q_start, N_q, tid);
                }} else {{
                    load_tile_pope_ex<DKV_BI, DKV_TG, DKV_DUAL_POPE ? 2u : 0u, POPE_INTRA_BIAS_MODE>(Q_ptr, q_pos0, q_pos1, q_bid_ptr, head_q, H_q, smem_a, DKV_DUAL_POPE ? smem_ps : smem_a, (uint)q_start, N_q, tid);
                    SYNC();
                    mma_nt<DKV_BT, false, false>(k_frag, smem_a, s_frag);
                    mma_qk_pope_sin_ex<DKV_BT, DKV_BI, DKV_TG, POPE_INTRA_BIAS_MODE, DKV_DUAL_POPE>(k_frag_s, Q_ptr, q_pos0, q_pos1, q_bid_ptr, head_q, H_q, smem_a, smem_ps, s_frag, (uint)q_start, N_q, tid);
                    SYNC();
                    load_tile_pope_ex<DKV_BI, DKV_TG, DKV_DUAL_POPE ? 2u : 0u, HAS_POPE_INTER_BIAS ? 1u : 0u>(Q_ptr, q_pos0_e, q_inter_bias, nullptr, 0u, 1u, smem_a, DKV_DUAL_POPE ? smem_ps : smem_a, (uint)q_start, N_q, tid);
                    SYNC();
                    mma_nt<DKV_BT, false, false>(k_frag_e, smem_a, s_frag_e);
                    mma_qk_pope_sin_ex<DKV_BT, DKV_BI, DKV_TG, HAS_POPE_INTER_BIAS ? 1u : 0u, DKV_DUAL_POPE>(k_frag_es, Q_ptr, q_pos0_e, q_inter_bias, nullptr, 0u, 1u, smem_a, smem_ps, s_frag_e, (uint)q_start, N_q, tid);
                }}
#elif USE_DUAL_ROTARY
                if (DKV_ALIAS) SYNC();
                const int2 q_mm = span_minmax(smem_q_span, DKV_BI);
                pure_intra = (k_mm.x >= 0) && (k_mm.x == k_mm.y) && (q_mm.x == k_mm.x) && (q_mm.y == k_mm.x);
                pure_inter = (k_mm.y < 0) || (q_mm.y < 0) || (k_mm.y < q_mm.x) || (q_mm.y < k_mm.x);
                is_mixed = !pure_intra && !pure_inter;

                if (pure_intra) {{
                    load_tile_rotary<DKV_BI, DKV_TG>(Q_ptr, q_pos0, q_pos1, smem_a, (uint)q_start, N_q, tid);
                    SYNC();
                    mma_nt<DKV_BT, false, false>(k_frag, smem_a, s_frag);
                }} else if (pure_inter) {{
                    load_tile_rotary<DKV_BI, DKV_TG>(Q_ptr, q_pos0_e, q_pos1_e, smem_a, (uint)q_start, N_q, tid);
                    SYNC();
                    mma_nt<DKV_BT, false, false>(k_frag_e, smem_a, s_frag);
                }} else {{
                    load_tile_rotary<DKV_BI, DKV_TG>(Q_ptr, q_pos0, q_pos1, smem_a, (uint)q_start, N_q, tid);
                    SYNC();
                    mma_nt<DKV_BT, false, false>(k_frag, smem_a, s_frag);
                    SYNC();
                    load_tile_rotary<DKV_BI, DKV_TG>(Q_ptr, q_pos0_e, q_pos1_e, smem_a, (uint)q_start, N_q, tid);
                    SYNC();
                    mma_nt<DKV_BT, false, false>(k_frag_e, smem_a, s_frag_e);
                }}
#else
                if (DKV_ALIAS) {{
                    SYNC();
                    load_qk_tile<DKV_BI, DKV_TG, HAS_POPE_BIAS, DKV_DUAL_POPE>(Q_ptr, q_pos0, q_pos1, smem_a, smem_ps, (uint)q_start, N_q, tid);
                    SYNC();
                }}

                mma_nt<DKV_BT, false, false>(k_frag, smem_a, s_frag);
#if USE_POPE
                mma_qk_pope_sin<DKV_BT, DKV_BI, DKV_TG, HAS_POPE_BIAS, DKV_DUAL_POPE>(k_frag_s, Q_ptr, q_pos0, q_pos1, smem_a, smem_ps, s_frag, (uint)q_start, N_q, tid);
#endif
#endif
#if USE_QK_POS_CUTOFF
                if (cutoff_mixed) {{
                    SYNC();
                    load_tile_tail_q<DKV_BI, DKV_TG>(Q_ptr, tail_pos0, tail_pos1, tail_bias, smem_a, (uint)q_start, N_q, tid);
                    SYNC();
                    mma_nt<DKV_BT, false, false>(k_frag_tail, smem_a, s_frag_tail);
                }}
#endif
            }}

            const bool interior = tile_interior(q_start, DKV_BI, (int)k_start, DKV_BO, N_q, N_k, causal_offset, window_size);
#if USE_DUAL_ROTARY || USE_DUAL_POPE || USE_QK_POS_CUTOFF
            float ds_aw_vals[DKV_BT * 2];
#endif

            #pragma unroll
            for (uint t = 0; t < DKV_BT; ++t) {{
                #pragma unroll
                for (uint e = 0; e < 2u; ++e) {{
                    uint c = t * 8u + coord.y + e;
                    int gq = q_start + (int)c;
                    if (!kq_full_valid(interior, k_valid, gq, k_row, N_q, causal_offset, window_size, key_mask, batch_idx, head_q, mask_sb, mask_sh, mask_sq)) {{
                        p_row[t * 8u + e] = T(0.0f);
#if USE_DUAL_ROTARY || USE_DUAL_POPE || USE_QK_POS_CUTOFF
                        ds_aw_vals[t * 2u + e] = 0.0f;
#endif
                        continue;
                    }}
#if USE_DUAL_ROTARY || USE_DUAL_POPE
                    bool same_sp = (!cutoff_pure_tail) && (k_span_val >= 0) && (k_span_val == smem_q_span[c]);
                    float dot = is_mixed ? (same_sp ? s_frag[t].thread_elements()[e] : s_frag_e[t].thread_elements()[e]) : s_frag[t].thread_elements()[e];
#else
                    float dot = s_frag[t].thread_elements()[e];
#endif
#if USE_QK_POS_CUTOFF
                    bool in_pos = (gq + causal_offset - (int)k_row) <= (int)pos_max_past;
                    if (cutoff_mixed && !in_pos) dot = s_frag_tail[t].thread_elements()[e];
#endif
                    float q_sq_c = (SCORE_MODE != 0u) ? smem_q_sq[c] : 0.0f;
                    float u_q_c = HAS_MINKOWSKI ? smem_u_q[c] : 1.0f;
                    float raw = eval_raw_score(dot, q_sq_c, u_q_c, b_sq, u_k, curv);
                    float sec2;
                    float bias = eval_rel_proj(rel_w, rel_bank, q_off + (uint)gq, gq, (int)k_row, causal_offset, rel_max_dist, prefix_kv, pos_max_past);
                    float prob = prob_and_sec2(raw, smem_lse[c], score_scale, softclamp, inv_softclamp, sec2, bias, head_cog);
                    float mk = eval_grad_mask<1u, GM_K_MODE>(gm_ibuf, gm_fbuf, batch_idx, head_q, (uint)gq, k_row, causal_offset);
                    float ds = cog_ds(prob * sec2, dp_frag[t].thread_elements()[e], smem_delta[c], head_cog) * mk;
                    float3 aw = eval_score_bwd_weights(dot, b_sq, u_k, q_sq_c, u_q_c, curv, false);
                    float ds_aw = ds * aw.x;
#if USE_DUAL_ROTARY || USE_DUAL_POPE || USE_QK_POS_CUTOFF
                    ds_aw_vals[t * 2u + e] = ds_aw;
#endif
#if USE_QK_POS_CUTOFF
                    if (cutoff_mixed) {{
                        p_row[t * 8u + e] = in_pos ? T(0.0f) : T(ds_aw);
                    }} else
#endif
#if USE_DUAL_ROTARY || USE_DUAL_POPE
                    p_row[t * 8u + e] = is_mixed ? (same_sp ? T(0.0f) : T(ds_aw)) : T(ds_aw);
#else
                    p_row[t * 8u + e] = T(ds_aw);
#endif
                    if (SCORE_MODE == 1u) col_coef_g += ds;
                    else if (SCORE_MODE == 2u) col_coef_g = fma(ds, smem_u_q[c], col_coef_g);
                    else if (SCORE_MODE >= 3u) col_coef_g = fma(ds, aw.y, col_coef_g);
                }}
            }}

#if USE_QK_POS_CUTOFF
            if (cutoff_pure_tail) {{
                mma_nn_acc<DKV_BT, DKV_SS, false>(p_sg, smem_a, dk_tail_acc);
            }} else {{
                if (cutoff_mixed) {{
                    mma_nn_acc<DKV_BT, DKV_SS, false>(p_sg, smem_a, dk_tail_acc);
                    SYNC();
#if USE_POPE
                    load_tile_pope<DKV_BI, DKV_TG, DKV_DUAL_POPE ? 0u : 1u, HAS_POPE_BIAS>(Q_ptr, q_pos0, q_pos1, smem_a, smem_a, (uint)q_start, N_q, tid);
#elif USE_DUAL_POPE
                    if (pure_intra)
                        load_tile_pope_ex<DKV_BI, DKV_TG, DKV_DUAL_POPE ? 0u : 1u, POPE_INTRA_BIAS_MODE>(Q_ptr, q_pos0, q_pos1, q_bid_ptr, head_q, H_q, smem_a, smem_a, (uint)q_start, N_q, tid);
                    else
                        load_tile_pope_ex<DKV_BI, DKV_TG, DKV_DUAL_POPE ? 0u : 1u, HAS_POPE_INTER_BIAS ? 1u : 0u>(Q_ptr, q_pos0_e, q_inter_bias, nullptr, 0u, 1u, smem_a, smem_a, (uint)q_start, N_q, tid);
#elif USE_DUAL_ROTARY
                    if (pure_intra)
                        load_tile_rotary<DKV_BI, DKV_TG>(Q_ptr, q_pos0, q_pos1, smem_a, (uint)q_start, N_q, tid);
                    else
                        load_tile_rotary<DKV_BI, DKV_TG>(Q_ptr, q_pos0_e, q_pos1_e, smem_a, (uint)q_start, N_q, tid);
#else
                    load_tile_rotary<DKV_BI, DKV_TG>(Q_ptr, q_pos0, q_pos1, smem_a, (uint)q_start, N_q, tid);
#endif
                    #pragma unroll
                    for (uint t = 0; t < DKV_BT; ++t) {{
                        #pragma unroll
                        for (uint e = 0; e < 2u; ++e) {{
                            uint c = t * 8u + coord.y + e;
                            int gq = q_start + (int)c;
                            bool in_pos = (gq + causal_offset - (int)k_row) <= (int)pos_max_past;
#if USE_DUAL_ROTARY || USE_DUAL_POPE
                            bool same_sp = (k_span_val >= 0) && (k_span_val == smem_q_span[c]);
                            bool keep = in_pos && (!is_mixed || !same_sp);
#else
                            bool keep = in_pos;
#endif
                            p_row[t * 8u + e] = keep ? T(ds_aw_vals[t * 2u + e]) : T(0.0f);
                        }}
                    }}
                    SYNC();
                }}
#endif
#if USE_POPE
            accum_dqk_pope<DKV_BT, DKV_BI, DKV_TG, DKV_SS, HAS_POPE_BIAS, DKV_DUAL_POPE>(
                p_sg, Q_ptr, q_pos0, q_pos1, smem_a, smem_ps, dk_acc, dk_s_acc, (uint)q_start, N_q, tid
            );
#elif USE_DUAL_POPE
            if (pure_intra) {{
                accum_dqk_pope_ex<DKV_BT, DKV_BI, DKV_TG, DKV_SS, POPE_INTRA_BIAS_MODE, DKV_DUAL_POPE>(
                    p_sg, Q_ptr, q_pos0, q_pos1, q_bid_ptr, head_q, H_q, smem_a, smem_ps, dk_acc, dk_s_acc, (uint)q_start, N_q, tid
                );
            }} else if (pure_inter) {{
                accum_dqk_pope_ex<DKV_BT, DKV_BI, DKV_TG, DKV_SS, HAS_POPE_INTER_BIAS ? 1u : 0u, DKV_DUAL_POPE>(
                    p_sg, Q_ptr, q_pos0_e, q_inter_bias, nullptr, 0u, 1u, smem_a, smem_ps, dk_e_acc, dk_es_acc, (uint)q_start, N_q, tid
                );
            }} else {{
                accum_dqk_pope_ex<DKV_BT, DKV_BI, DKV_TG, DKV_SS, HAS_POPE_INTER_BIAS ? 1u : 0u, DKV_DUAL_POPE>(
                    p_sg, Q_ptr, q_pos0_e, q_inter_bias, nullptr, 0u, 1u, smem_a, smem_ps, dk_e_acc, dk_es_acc, (uint)q_start, N_q, tid
                );
                SYNC();
                load_tile_pope_ex<DKV_BI, DKV_TG, DKV_DUAL_POPE ? 2u : 1u, POPE_INTRA_BIAS_MODE>(
                    Q_ptr, q_pos0, q_pos1, q_bid_ptr, head_q, H_q, smem_a, DKV_DUAL_POPE ? smem_ps : smem_a, (uint)q_start, N_q, tid
                );
                #pragma unroll
                for (uint t = 0; t < DKV_BT; ++t) {{
                    #pragma unroll
                    for (uint e = 0; e < 2u; ++e) {{
                        uint c = t * 8u + coord.y + e;
                        bool same_sp = (k_span_val >= 0) && (k_span_val == smem_q_span[c]);
                        bool ok = same_sp && (!cutoff_mixed || ((q_start + (int)c) + causal_offset - (int)k_row) <= (int)pos_max_past);
                        p_row[t * 8u + e] = ok ? T(ds_aw_vals[t * 2u + e]) : T(0.0f);
                    }}
                }}
                SYNC();
                accum_dqk_pope_ex<DKV_BT, DKV_BI, DKV_TG, DKV_SS, POPE_INTRA_BIAS_MODE, DKV_DUAL_POPE>(
                    p_sg, Q_ptr, q_pos0, q_pos1, q_bid_ptr, head_q, H_q, smem_a, smem_ps, dk_acc, dk_s_acc, (uint)q_start, N_q, tid
                );
            }}
#elif USE_DUAL_ROTARY
            if (pure_intra) {{
                mma_nn_acc<DKV_BT, DKV_SS, false>(p_sg, smem_a, dk_acc);
            }} else if (pure_inter) {{
                mma_nn_acc<DKV_BT, DKV_SS, false>(p_sg, smem_a, dk_e_acc);
            }} else {{
                // smem_a currently holds Q_inter; p_row holds inter-only ds_aw
                mma_nn_acc<DKV_BT, DKV_SS, false>(p_sg, smem_a, dk_e_acc);
                SYNC();
                load_tile_rotary<DKV_BI, DKV_TG>(Q_ptr, q_pos0, q_pos1, smem_a, (uint)q_start, N_q, tid);
                #pragma unroll
                for (uint t = 0; t < DKV_BT; ++t) {{
                    #pragma unroll
                    for (uint e = 0; e < 2u; ++e) {{
                        uint c = t * 8u + coord.y + e;
                        bool same_sp = (k_span_val >= 0) && (k_span_val == smem_q_span[c]);
                        bool ok = same_sp && (!cutoff_mixed || ((q_start + (int)c) + causal_offset - (int)k_row) <= (int)pos_max_past);
                        p_row[t * 8u + e] = ok ? T(ds_aw_vals[t * 2u + e]) : T(0.0f);
                    }}
                }}
                SYNC();
                mma_nn_acc<DKV_BT, DKV_SS, false>(p_sg, smem_a, dk_acc);
            }}
#else
            mma_nn_acc<DKV_BT, DKV_SS, false>(p_sg, smem_a, dk_acc);
#endif
#if USE_QK_POS_CUTOFF
            }}
#endif
            SYNC();
        }}

        if (SCORE_MODE == 1u || SCORE_MODE == 3u) col_coef_total += col_coef_g;
        else if (HAS_MINKOWSKI) col_coef_total += col_coef_g / u_k;
    }}

    const float post_scale = (SCORE_MODE == 1u) ? (2.0f * scale) : scale;
    const float col_coef = (SCORE_MODE != 0u) ? sg_row_sum(col_coef_total) : 0.0f;

#if USE_POPE
#if USE_QK_POS_CUTOFF
    store_sg_tile_pope<false, true>(dk_acc, dk_s_acc, dk_tail_acc, K_ptr, k_pos0, nullptr, dK_ptr, nullptr, k_start + sg * 8u, N_k, coord, post_scale, true, false, col_coef);
#else
    store_sg_tile_pope<false, false>(dk_acc, dk_s_acc, dk_acc, K_ptr, k_pos0, nullptr, dK_ptr, nullptr, k_start + sg * 8u, N_k, coord, post_scale, true, false, col_coef);
#endif
#elif USE_DUAL_POPE
#if USE_QK_POS_CUTOFF
    store_sg_tile_dual_pope_k<true>(
        dk_acc, dk_s_acc, dk_e_acc, dk_es_acc, dk_tail_acc, K_ptr,
        k_pos0, k_pos0_e, dK_ptr, k_start + sg * 8u, N_k, coord, post_scale, col_coef
    );
#else
    store_sg_tile_dual_pope_k<false>(
        dk_acc, dk_s_acc, dk_e_acc, dk_es_acc, dk_acc, K_ptr,
        k_pos0, k_pos0_e, dK_ptr, k_start + sg * 8u, N_k, coord, post_scale, col_coef
    );
#endif
#elif USE_DUAL_ROTARY
#if USE_QK_POS_CUTOFF
    store_sg_tile_dual_rotary<true>(
        dk_acc, dk_e_acc, dk_tail_acc, K_ptr, dK_ptr,
        k_pos0, k_pos1, k_pos0_e, k_pos1_e,
        k_start + sg * 8u, N_k, coord, post_scale, col_coef
    );
#else
    store_sg_tile_dual_rotary<false>(
        dk_acc, dk_e_acc, dk_acc, K_ptr, dK_ptr,
        k_pos0, k_pos1, k_pos0_e, k_pos1_e,
        k_start + sg * 8u, N_k, coord, post_scale, col_coef
    );
#endif
#else
    if (HAS_ROTARY)
#if USE_QK_POS_CUTOFF
        store_sg_tile_rotary<true>(dk_acc, dk_tail_acc, K_ptr, dK_ptr, k_pos0, k_pos1, k_start + sg * 8u, N_k, coord, post_scale, col_coef);
#else
        store_sg_tile_rotary<false>(dk_acc, dk_acc, K_ptr, dK_ptr, k_pos0, k_pos1, k_start + sg * 8u, N_k, coord, post_scale, col_coef);
#endif
    else
        store_sg_tile_qk(dk_acc, K_ptr, dK_ptr, k_start + sg * 8u, N_k, coord, post_scale, col_coef);
#endif
}}

#endif
"""

@lru_cache(maxsize = 128)
def compile_flash_kernels(spec: FlashSpec) -> FlashKernels:
    _, elem_bytes = DTYPE_TO_MSL[spec.dtype]
    dim_qk_pad = round_up_multiple(spec.dim_qk, 8)
    dim_v_pad = round_up_multiple(spec.dim_v, 8)
    has_qk_pos_cutoff = spec.has_pos_cutoff and (spec.has_rotary or spec.has_dual_rotary or spec.has_pope or spec.has_dual_pope)
    fwd, dq, split_dkv, dkv = select_flash_tiles(
        dim_qk_pad, dim_v_pad, elem_bytes,
        has_pope = spec.has_pope, has_dual_rotary = spec.has_dual_rotary,
        has_dual_pope = spec.has_dual_pope, has_qk_pos_cutoff = has_qk_pos_cutoff,
        score_mode = spec.score_mode
    )

    return FlashKernels(
        lib = torch.mps.compile_shader(build_flash_metal_source(spec, dim_qk_pad, dim_v_pad, fwd, dq, split_dkv, dkv)),
        split_dkv = split_dkv,
        fwd_threads = fwd.num_simds * 32,
        fwd_block_q = fwd.num_simds * 8,
        bwd_threads = dq.num_simds * 32,
        bwd_block_q = dq.num_simds * 8,
        bwd_block_kv = dkv.num_simds * 8
    )

def compute_qk_norm_sq(
    lib, q: Tensor, k: Tensor, pos: PreparedPosEmb, dummy_f32: Tensor
) -> tuple[Tensor, Tensor]:
    batch, heads, q_len, _ = shape(q, 'b h n d')
    _, kv_heads, k_len, _ = shape(k, 'b hkv n d')
    q_sq = torch.empty((batch, heads, q_len), dtype = torch.float32, device = q.device)
    k_sq = torch.empty((batch, kv_heads, k_len), dtype = torch.float32, device = k.device)

    pos_mode = 2 if (pos.has_pope or pos.has_dual_pope) else (1 if (pos.has_rotary and not pos.has_qk_pos_cutoff) else 0)
    pos_bufs = pos_emb_buffers(pos.tensors, dummy_f32)

    lib.flash_row_norm_sq(
        q, pos_bufs[0], pos_bufs[1], q_sq,
        (q_len, heads, pos_mode, int(pos.q_pos_batched)),
        threads = (q_len * 32, heads, batch), group_size = (32, 1, 1)
    )
    lib.flash_row_norm_sq(
        k, pos_bufs[2], pos_bufs[3], k_sq,
        (k_len, kv_heads, pos_mode, int(pos.k_pos_batched)),
        threads = (k_len * 32, kv_heads, batch), group_size = (32, 1, 1)
    )
    return q_sq, k_sq

def make_flash_spec(
    dtype: torch.dtype, dim_qk: int, dim_v: int,
    causal: bool, window_size: int, mask_u8: Tensor | None, is_full_mask: bool,
    softclamp_value: float, has_sink: bool, sink_per_query: bool, gqa_mod_layout: bool,
    pos: PreparedPosEmb, score: PreparedScoreMode, cog: PreparedCogSigned
) -> FlashSpec:
    return FlashSpec(
        dtype = dtype, dim_qk = dim_qk, dim_v = dim_v,
        causal = causal, has_window = window_size > 0,
        has_key_mask = exists(mask_u8) and not is_full_mask,
        has_full_mask = exists(mask_u8) and is_full_mask,
        has_softclamp = softclamp_value > 0.,
        has_sink = has_sink, sink_per_query = sink_per_query,
        gqa_mod_layout = gqa_mod_layout,
        has_rotary = pos.has_rotary,
        has_dual_rotary = pos.has_dual_rotary,
        has_pope = pos.has_pope,
        has_dual_pope = pos.has_dual_pope,
        has_pope_bias = pos.has_pope_bias,
        has_pope_inter_bias = pos.has_pope_inter_bias,
        pope_intra_bias_mode = pos.pope_intra_bias_mode,
        num_intra_biases = pos.num_intra_biases,
        has_rel_proj = pos.has_rel_proj,
        q_pos_batched = pos.q_pos_batched,
        k_pos_batched = pos.k_pos_batched,
        q_span_batched = pos.q_span_batched,
        k_span_batched = pos.k_span_batched,
        q_bias_batched = pos.q_bias_batched,
        rel_r = pos.rel_r,
        has_pos_cutoff = pos.has_pos_cutoff,
        score_mode = score.score_mode,
        curv_is_tensor = score.curv_is_tensor,
        curv_per_head = score.curv_per_head,
        cog_mode = cog.cog_mode
    )

def make_talking_heads_spec(
    dtype: torch.dtype, dim_qk: int, dim_v: int, heads: int,
    causal: bool, window_size: int, mask_u8: Tensor | None, is_full_mask: bool,
    softclamp_value: float, has_sink: bool, sink_per_query: bool, gqa_mod_layout: bool,
    has_pre: bool, has_post: bool, has_pre_scale_post: bool,
    score: PreparedScoreMode, cog: PreparedCogSigned
) -> TalkingHeadsSpec:
    return TalkingHeadsSpec(
        dtype = dtype, dim_qk = dim_qk, dim_v = dim_v,
        causal = causal, has_window = window_size > 0,
        has_key_mask = exists(mask_u8) and not is_full_mask,
        has_full_mask = exists(mask_u8) and is_full_mask,
        has_softclamp = softclamp_value > 0.,
        has_sink = has_sink, sink_per_query = sink_per_query, gqa_mod_layout = gqa_mod_layout,
        heads = heads, has_pre = has_pre, has_post = has_post, has_pre_scale_post = has_pre_scale_post,
        score_mode = score.score_mode, curv_is_tensor = score.curv_is_tensor, curv_per_head = score.curv_per_head,
        cog_mode = cog.cog_mode
    )

def launch_flash_forward(
    q: Tensor, k: Tensor, v: Tensor,
    mask_u8: Tensor | None, is_full_mask: bool, mask_strides: tuple[int, int, int],
    sink_logits: Tensor | None,
    causal: bool, scale: float, softclamp_value: float, window_size: int, gqa_mod_layout: bool,
    pos: PreparedPosEmb, score: PreparedScoreMode, cog: PreparedCogSigned
):
    with raw_kernel_context():
        q, k, v = (ensure_aligned(unwrap_primal(t)) for t in (q, k, v))
        mask_u8 = unwrap_optional_primal(mask_u8)
        sink_logits = unwrap_optional_primal(sink_logits)
        batch, heads, q_len, dim_qk = shape(q, 'b h n d')
        _, kv_heads, k_len, dim_v = shape(v, 'b hkv n d')

        sink_f32, sink_per_query = normalize_sink(sink_logits, batch, heads, q_len, q.device)

        spec = make_flash_spec(
            q.dtype, dim_qk, dim_v, causal, window_size, mask_u8, is_full_mask,
            softclamp_value, exists(sink_f32), sink_per_query, gqa_mod_layout, pos, score, cog
        )
        kernels = compile_flash_kernels(spec)

        out = torch.empty((batch, heads, q_len, dim_v), dtype = q.dtype, device = q.device)
        lse = torch.empty((batch, heads, q_len), dtype = torch.float32, device = q.device)
        dummy_u8, dummy_f32 = dummy_buffers(q.device)
        dummy_i32 = dummy_i32_buffer(q.device)
        q_span_buf = default(pos.span_tensors[0], dummy_i32)
        k_span_buf = default(pos.span_tensors[1], dummy_i32)
        q_bias_buf = default(pos.bias_id_tensor, dummy_i32)

        q_sq, k_sq = compute_qk_norm_sq(kernels.lib, q, k, pos, dummy_f32) if score.score_mode != SCORE_MODE_DOT else (None, None)

        kernels.lib.flash_fwd(
            q, k, v, out, lse,
            default(mask_u8, dummy_u8), default(sink_f32, dummy_f32), *pos_emb_buffers(pos.tensors, dummy_f32),
            default(q_sq, dummy_f32), default(k_sq, dummy_f32), default(score.curv_f32, dummy_f32),
            (q_len, k_len, heads, kv_heads),
            (int(window_size), *mask_strides),
            (int(pos.rel_max_dist), int(pos.prefix_kv), max(0, int(pos.pos_max_past)), 0),
            (float(scale), float(softclamp_value), float(score.curv_scalar), 0.0),
            default(cog.mask_u8, dummy_u8),
            q_span_buf, k_span_buf, q_bias_buf,
            threads = (ceil_div(q_len, kernels.fwd_block_q) * kernels.fwd_threads, heads, batch),
            group_size = (kernels.fwd_threads, 1, 1)
        )

        return q, k, v, out, lse, sink_f32, q_sq, k_sq, spec

def _sync_flash_pos_score(
    polar_bias: Tensor | None,
    polar_inter_bias: Tensor | None,
    rel_w: Tensor | None,
    rel_bank: Tensor | None,
    curv_in: Tensor | None,
    pos: PreparedPosEmb,
    score: PreparedScoreMode,
    heads: int, dim_qk: int
) -> tuple[tuple[Tensor | None, ...], Tensor | None]:
    with raw_kernel_context():
        pos_tensors = [unwrap_optional_primal(t) for t in pos.tensors]
        if pos.has_dual_pope:
            if pos.pope_intra_bias_mode > 0 and exists(polar_bias):
                b_f32, _ = normalize_pope_bias(polar_bias, heads, dim_qk, polar_bias.device, multi = (pos.pope_intra_bias_mode == 2))
                pos_tensors[1] = ensure_aligned(b_f32)
            if pos.has_pope_inter_bias and exists(polar_inter_bias):
                b_f32, _ = normalize_pope_bias(polar_inter_bias, heads, dim_qk, polar_inter_bias.device, multi = False)
                pos_tensors[3] = ensure_aligned(b_f32)
        elif pos.has_pope_bias and exists(polar_bias):
            pb = unwrap_primal(polar_bias)
            bias_2d = rearrange(pb, 'h 1 d -> h d') if pb.ndim == 3 else pb
            pos_tensors[1] = ensure_aligned(bias_2d.float())
        if pos.has_rel_proj and exists(rel_w) and exists(rel_bank):
            pos_tensors[4] = ensure_aligned(unwrap_primal(rel_w).float())
            pos_tensors[5] = ensure_aligned(unwrap_primal(rel_bank).float())

        curv_f32 = unwrap_optional_primal(score.curv_f32)
        if is_minkowski_score_mode(score.score_mode) and score.curv_is_tensor and exists(curv_in):
            curv_f32 = ensure_aligned(unwrap_primal(curv_in).float().reshape(-1))

        return tuple(pos_tensors), curv_f32

def _run_mps_flash_bwd(
    q: Tensor, k: Tensor, v: Tensor, out: Tensor, lse: Tensor, grad_out: Tensor,
    mask_u8: Tensor | None, sink_f32: Tensor | None, q_sq: Tensor | None, k_sq: Tensor | None,
    curv_f32: Tensor | None, cog_u8: Tensor | None, pos_tensors: tuple[Tensor | None, ...],
    spec: FlashSpec, scale: float, softclamp_value: float, window_size: int, mask_strides: tuple[int, int, int],
    sink_dtype: torch.dtype | None, pos: PreparedPosEmb, score: PreparedScoreMode, cog_mask_bool: Tensor | None,
    need_q: bool, need_k: bool, need_v: bool, need_sink_in: bool,
    need_pope_in: bool, need_pope_inter_in: bool, need_rw_in: bool, need_rb_in: bool, need_curv_in: bool,
    grad_masks: tuple[GradMask | None, GradMask | None, GradMask | None, GradMask | None] = (None, None, None, None)
):
    with raw_kernel_context():
        q, k, v, out, lse, grad_out = (unwrap_primal(t) for t in (q, k, v, out, lse, grad_out))
        mask_u8, sink_f32, q_sq, k_sq, curv_f32, cog_u8 = (unwrap_optional_primal(t) for t in (mask_u8, sink_f32, q_sq, k_sq, curv_f32, cog_u8))
        pos_tensors = tuple(unwrap_optional_primal(t) for t in pos_tensors)
        q, k, v, out = (ensure_aligned(t) for t in (q, k, v, out))
        grad_out = ensure_aligned(grad_out.to(q.dtype))
        batch, heads, q_len, dim_qk = shape(q, 'b h n d')
        _, kv_heads, k_len, _ = shape(v, 'b hkv n d')

        dummy_u8, dummy_f32 = dummy_buffers(q.device)
        dummy_i32 = dummy_i32_buffer(q.device)
        gm_q, gm_k, gm_v, gm_bias = grad_masks
        packed_gm = pack_grad_masks(gm_q, gm_k, gm_v, gm_bias, batch, heads, q_len, k_len, q.device, dummy_i32 = dummy_i32, dummy_f32 = dummy_f32)
        bwd_spec = replace(
            spec,
            gm_q_mode = packed_gm.modes[0],
            gm_k_mode = packed_gm.modes[1],
            gm_v_mode = packed_gm.modes[2],
            gm_bias_mode = packed_gm.modes[3]
        )
        kernels = compile_flash_kernels(bwd_spec)
        gm_ibuf, gm_fbuf = packed_gm.ibuf, packed_gm.fbuf
        mask_buf = default(mask_u8, dummy_u8)
        cog_buf = default(cog_u8, dummy_u8)
        pos_bufs = pos_emb_buffers(tuple(pos_tensors), dummy_f32)
        stat_bufs = (default(q_sq, dummy_f32), default(k_sq, dummy_f32), default(curv_f32, dummy_f32))
        q_span_buf = default(pos.span_tensors[0], dummy_i32)
        k_span_buf = default(pos.span_tensors[1], dummy_i32)
        q_bias_buf = default(pos.bias_id_tensor, dummy_i32)

        delta_vec = torch.empty((batch, heads, q_len), dtype = torch.float32, device = q.device)
        kernels.lib.flash_bwd_delta(
            out, grad_out, delta_vec, q_len, heads,
            threads = (q_len * 32, heads, batch), group_size = (32, 1, 1)
        )

        need_pope_bias = (spec.pope_intra_bias_mode > 0 if spec.has_dual_pope else spec.has_pope_bias) and need_pope_in
        need_pope_inter_bias = spec.has_dual_pope and spec.has_pope_inter_bias and need_pope_inter_in
        need_rel_w = spec.has_rel_proj and need_rw_in
        need_rel_bank = spec.has_rel_proj and need_rb_in
        need_curv = is_minkowski_score_mode(spec.score_mode) and spec.curv_is_tensor and need_curv_in

        grad_q = grad_k = grad_v = grad_sink = grad_pope_bias = grad_pope_inter_bias = grad_rel_w = grad_rel_bank = grad_curv = None
        dims_cfg = (q_len, k_len, heads, kv_heads)
        mask_cfg = (int(window_size), *mask_strides)
        f_cfg = (float(scale), float(softclamp_value), float(score.curv_scalar), 0.0)

        split_pope_bias = (need_pope_bias or need_pope_inter_bias) and (gm_q != gm_bias)
        main_pope = need_pope_bias and not split_pope_bias
        main_pope_inter = need_pope_inter_bias and not split_pope_bias

        def alloc_pope_buf():
            if spec.has_dual_pope:
                slots = spec.num_intra_biases + int(spec.has_pope_inter_bias)
                return torch.zeros((slots, heads, dim_qk), dtype = torch.float32, device = q.device)
            return torch.zeros((heads, dim_qk), dtype = torch.float32, device = q.device)

        def restore_pope_grads(buf: Tensor, do_intra: bool, do_inter: bool):
            nonlocal grad_pope_bias, grad_pope_inter_bias
            if do_intra:
                raw_pb = buf[:spec.num_intra_biases] if spec.has_dual_pope else buf
                grad_pope_bias = restore_grad(raw_pb, pos.pope_bias_meta)
            if do_inter:
                grad_pope_inter_bias = restore_grad(buf[spec.num_intra_biases], pos.pope_inter_bias_meta)

        if need_q or main_pope or main_pope_inter or need_rel_w or need_rel_bank or need_curv:
            grad_flags = (
                (int(need_q) << 0)
                | (int(main_pope) << 1)
                | (int(need_rel_w) << 2)
                | (int(need_rel_bank) << 3)
                | (int(need_curv) << 4)
                | (int(main_pope_inter) << 5)
            )
            num_q_blocks = ceil_div(q_len, kernels.bwd_block_q)
            dq_buf = torch.empty_like(q) if need_q else q.new_empty(1)
            d_pope_bias_buf = alloc_pope_buf() if (main_pope or main_pope_inter) else dummy_f32
            d_rel_w_buf = torch.zeros((batch, heads, q_len, spec.rel_r), dtype = torch.float32, device = q.device) if need_rel_w else dummy_f32
            d_rel_bank_buf = torch.zeros((spec.rel_r, pos.rel_max_dist), dtype = torch.float32, device = q.device) if need_rel_bank else dummy_f32
            d_curv_partials = torch.zeros((batch * num_q_blocks, heads), dtype = torch.float32, device = q.device) if need_curv else dummy_f32

            kernels.lib.flash_bwd_dq(
                q, k, v, grad_out, lse, delta_vec, dq_buf, mask_buf, *pos_bufs,
                d_pope_bias_buf, d_rel_w_buf, d_rel_bank_buf, *stat_bufs, d_curv_partials,
                dims_cfg, mask_cfg, (int(pos.rel_max_dist), int(pos.prefix_kv), grad_flags, max(0, int(pos.pos_max_past))), f_cfg, cog_buf,
                q_span_buf, k_span_buf, q_bias_buf, gm_ibuf, gm_fbuf,
                threads = (num_q_blocks * kernels.bwd_threads, heads, batch),
                group_size = (kernels.bwd_threads, 1, 1)
            )
            grad_q = dq_buf if need_q else None
            restore_pope_grads(d_pope_bias_buf, main_pope, main_pope_inter)
            grad_rel_w = restore_grad(d_rel_w_buf, pos.rel_w_meta) if need_rel_w else None
            grad_rel_bank = restore_grad(d_rel_bank_buf, pos.rel_bank_meta) if need_rel_bank else None
            grad_curv = restore_curv_grad(d_curv_partials, score.curv_per_head, score.curv_meta) if need_curv else None

        if split_pope_bias:
            pope_packed = pack_grad_masks(gm_bias, None, None, None, batch, heads, q_len, k_len, q.device, dummy_i32 = dummy_i32, dummy_f32 = dummy_f32)
            pope_kernels = compile_flash_kernels(replace(spec, gm_q_mode = pope_packed.modes[0], gm_k_mode = GM_NONE, gm_v_mode = GM_NONE, gm_bias_mode = GM_NONE))
            num_q_blocks = ceil_div(q_len, pope_kernels.bwd_block_q)
            pope_flags = (int(need_pope_bias) << 1) | (int(need_pope_inter_bias) << 5)
            d_pope_bias_buf = alloc_pope_buf()
            pope_kernels.lib.flash_bwd_dq(
                q, k, v, grad_out, lse, delta_vec, q.new_empty(1), mask_buf, *pos_bufs,
                d_pope_bias_buf, dummy_f32, dummy_f32, *stat_bufs, dummy_f32,
                dims_cfg, mask_cfg, (int(pos.rel_max_dist), int(pos.prefix_kv), pope_flags, max(0, int(pos.pos_max_past))), f_cfg, cog_buf,
                q_span_buf, k_span_buf, q_bias_buf, pope_packed.ibuf, pope_packed.fbuf,
                threads = (num_q_blocks * pope_kernels.bwd_threads, heads, batch),
                group_size = (pope_kernels.bwd_threads, 1, 1)
            )
            restore_pope_grads(d_pope_bias_buf, need_pope_bias, need_pope_inter_bias)

        kv_launch = dict(
            threads = (ceil_div(k_len, kernels.bwd_block_kv) * kernels.bwd_threads, kv_heads, batch),
            group_size = (kernels.bwd_threads, 1, 1)
        )
        aux_kv = (int(pos.rel_max_dist), int(pos.prefix_kv), max(0, int(pos.pos_max_past)), 0)

        if not kernels.split_dkv and (need_k or need_v):
            dk_buf, dv_buf = torch.empty_like(k), torch.empty_like(v)
            kernels.lib.flash_bwd_dkv(
                q, k, v, grad_out, lse, delta_vec, dk_buf, dv_buf, mask_buf, *pos_bufs, *stat_bufs,
                dims_cfg, mask_cfg, aux_kv, f_cfg, cog_buf, gm_ibuf, gm_fbuf, **kv_launch
            )
            grad_k = dk_buf if need_k else None
            grad_v = dv_buf if need_v else None

        if kernels.split_dkv and need_v:
            grad_v = torch.empty_like(v)
            kernels.lib.flash_bwd_dv(
                q, k, grad_out, lse, grad_v, mask_buf, *pos_bufs, *stat_bufs,
                dims_cfg, mask_cfg, aux_kv, f_cfg, cog_buf, q_span_buf, k_span_buf, q_bias_buf, gm_ibuf, gm_fbuf, **kv_launch
            )

        if kernels.split_dkv and need_k:
            grad_k = torch.empty_like(k)
            kernels.lib.flash_bwd_dk(
                q, k, v, grad_out, lse, delta_vec, grad_k, mask_buf, *pos_bufs, *stat_bufs,
                dims_cfg, mask_cfg, aux_kv, f_cfg, cog_buf, q_span_buf, k_span_buf, q_bias_buf, gm_ibuf, gm_fbuf, **kv_launch
            )

        if exists(sink_f32) and need_sink_in:
            grad_sink = compute_sink_grad(sink_f32, lse, delta_vec, spec.sink_per_query, sink_dtype, spec.cog_mode, cog_mask_bool)

        return grad_q, grad_k, grad_v, grad_sink, grad_pope_bias, grad_pope_inter_bias, grad_rel_w, grad_rel_bank, grad_curv

class MPSFlashAttentionJVP(torch.autograd.Function):
    @staticmethod
    def forward(
        q, k, v, sink_logits, rel_w, rel_bank,
        t_q, t_k, t_v, t_sink, t_rel_w, t_rel_bank,
        out, lse, mask_u8, sink_f32, q_sq, k_sq, cog_u8,
        pos_tensors, spec, params
    ):
        from x_transformers.attend.mps_flash_ad import launch_mps_flash_jvp

        scale, softclamp_value, window_size, mask_strides, sink_dtype, pos, score, cog_mask_bool = params
        t_out, mu_vec = launch_mps_flash_jvp(
            q, k, v, out, lse,
            t_q, t_k, t_v, t_sink, t_rel_w, t_rel_bank,
            mask_u8, sink_f32, q_sq, k_sq, cog_u8, cog_mask_bool, pos_tensors,
            spec, scale, softclamp_value, window_size, mask_strides, pos
        )
        return t_out, mu_vec.detach()

    @staticmethod
    def setup_context(ctx, inputs, output):
        (
            q, k, v, sink_logits, rel_w, rel_bank,
            t_q, t_k, t_v, t_sink, t_rel_w, t_rel_bank,
            out, lse, mask_u8, sink_f32, q_sq, k_sq, cog_u8,
            pos_tensors, spec, params
        ) = inputs
        t_out, mu_vec = output
        ctx.mark_non_differentiable(mu_vec)
        ctx.save_for_backward(
            q, k, v, sink_logits, rel_w, rel_bank,
            t_q, t_k, t_v, t_sink, t_rel_w, t_rel_bank,
            out, lse, t_out, mu_vec, mask_u8, sink_f32, q_sq, k_sq, cog_u8, *pos_tensors
        )
        ctx.spec = spec
        ctx.params = params

    @staticmethod
    def backward(ctx, grad_t_out, _):
        from x_transformers.attend.mps_flash_ad import launch_mps_flash_hvp

        (
            q, k, v, sink_logits, rel_w, rel_bank,
            t_q, t_k, t_v, t_sink, t_rel_w, t_rel_bank,
            out, lse, t_out, mu_vec, mask_u8, sink_f32, q_sq, k_sq, cog_u8, *pos_tensors
        ) = ctx.saved_tensors
        spec = ctx.spec
        scale, softclamp_value, window_size, mask_strides, sink_dtype, pos, score, cog_mask_bool = ctx.params

        need_q, need_k, need_v, need_sink, need_rw, need_rb = ctx.needs_input_grad[:6]
        need_tq, need_tk, need_tv, need_tsink, need_trw, need_trb = ctx.needs_input_grad[6:12]

        h_q, h_k, h_v, h_sink, h_rw, h_rb = launch_mps_flash_hvp(
            q, k, v, out, lse, grad_t_out,
            t_q, t_k, t_v, t_sink, t_rel_w, t_rel_bank,
            t_out, mu_vec,
            mask_u8, sink_f32, sink_dtype, q_sq, k_sq, cog_u8, cog_mask_bool, tuple(pos_tensors),
            spec, scale, softclamp_value, window_size, mask_strides, pos,
            need_q, need_k, need_v, need_sink, need_rw, need_rb
        )

        v_q = v_k = v_v = v_sink = v_rw = v_rb = None
        if any((need_tq and exists(t_q), need_tk and exists(t_k), need_tv and exists(t_v), need_tsink and exists(t_sink), need_trw and exists(t_rel_w), need_trb and exists(t_rel_bank))):
            v_q, v_k, v_v, v_sink, _, _, v_rw, v_rb, _ = _run_mps_flash_bwd(
                q, k, v, out, lse, grad_t_out,
                mask_u8, sink_f32, q_sq, k_sq, None, cog_u8, tuple(pos_tensors),
                spec, scale, softclamp_value, window_size, mask_strides, sink_dtype, pos, score, cog_mask_bool,
                need_tq and exists(t_q), need_tk and exists(t_k), need_tv and exists(t_v),
                need_tsink and exists(t_sink), False, False, need_trw and exists(t_rel_w), need_trb and exists(t_rel_bank), False
            )

        return (
            h_q, h_k, h_v, h_sink, h_rw, h_rb,
            v_q, v_k, v_v, v_sink, v_rw, v_rb,
            None, None, None, None, None, None, None, None, None, None
        )

class MPSFlashAttentionBwd(torch.autograd.Function):
    @staticmethod
    def forward(
        q, k, v, sink_logits, rel_w, rel_bank, grad_out,
        out, lse, mask_u8, sink_f32, q_sq, k_sq, cog_u8,
        pos_tensors, spec, params, need_flags
    ):
        scale, softclamp_value, window_size, mask_strides, sink_dtype, pos, score, cog_mask_bool = params
        need_q, need_k, need_v, need_sink, need_rw, need_rb = need_flags
        gq, gk, gv, gsink, _, _, grw, grb, _ = _run_mps_flash_bwd(
            q, k, v, out, lse, grad_out,
            mask_u8, sink_f32, q_sq, k_sq, None, cog_u8, pos_tensors,
            spec, scale, softclamp_value, window_size, mask_strides, sink_dtype, pos, score, cog_mask_bool,
            need_q, need_k, need_v, need_sink, False, False, need_rw, need_rb, False
        )
        return gq, gk, gv, gsink, grw, grb

    @staticmethod
    def setup_context(ctx, inputs, output):
        (
            q, k, v, sink_logits, rel_w, rel_bank, grad_out,
            out, lse, mask_u8, sink_f32, q_sq, k_sq, cog_u8,
            pos_tensors, spec, params, need_flags
        ) = inputs
        saved = (q, k, v, sink_logits, rel_w, rel_bank, grad_out, out, lse, mask_u8, sink_f32, q_sq, k_sq, cog_u8, *pos_tensors)
        ctx.save_for_backward(*saved)
        ctx.save_for_forward(*saved)
        ctx.spec = spec
        ctx.params = params
        ctx.need_flags = need_flags

    @staticmethod
    def backward(ctx, ddq, ddk, ddv, ddsink, ddrw, ddrb):
        from x_transformers.attend.mps_flash_ad import launch_mps_flash_hvp, launch_mps_flash_jvp

        q, k, v, sink_logits, rel_w, rel_bank, grad_out, out, lse, mask_u8, sink_f32, q_sq, k_sq, cog_u8, *pos_tensors = ctx.saved_tensors
        spec = ctx.spec
        scale, softclamp_value, window_size, mask_strides, sink_dtype, pos, score, cog_mask_bool = ctx.params
        need_q, need_k, need_v, need_sink, need_rw, need_rb, need_go = ctx.needs_input_grad[:7]

        t_out, mu_vec = launch_mps_flash_jvp(
            q, k, v, out, lse,
            ddq, ddk, ddv, ddsink, ddrw, ddrb,
            mask_u8, sink_f32, q_sq, k_sq, cog_u8, cog_mask_bool, tuple(pos_tensors),
            spec, scale, softclamp_value, window_size, mask_strides, pos
        )

        h_q, h_k, h_v, h_sink, h_rw, h_rb = launch_mps_flash_hvp(
            q, k, v, out, lse, grad_out,
            ddq, ddk, ddv, ddsink, ddrw, ddrb,
            t_out, mu_vec,
            mask_u8, sink_f32, sink_dtype, q_sq, k_sq, cog_u8, cog_mask_bool, tuple(pos_tensors),
            spec, scale, softclamp_value, window_size, mask_strides, pos,
            need_q, need_k, need_v, need_sink, need_rw, need_rb
        )
        grad_go = t_out.to(grad_out.dtype) if need_go else None
        return (
            h_q, h_k, h_v, h_sink, h_rw, h_rb, grad_go,
            None, None, None, None, None, None, None, None, None, None, None
        )

    @staticmethod
    def jvp(ctx, tq, tk, tv, tsink, trw, trb, tgo, *_):
        from x_transformers.attend.mps_flash_ad import launch_mps_flash_hvp, launch_mps_flash_jvp

        q, k, v, sink_logits, rel_w, rel_bank, grad_out, out, lse, mask_u8, sink_f32, q_sq, k_sq, cog_u8, *pos_tensors = ctx.saved_for_forward
        spec = ctx.spec
        scale, softclamp_value, window_size, mask_strides, sink_dtype, pos, score, cog_mask_bool = ctx.params
        need_q, need_k, need_v, need_sink, need_rw, need_rb = ctx.need_flags

        h_q = h_k = h_v = h_sink = h_rw = h_rb = None
        if any(exists(t) for t in (tq, tk, tv, tsink, trw, trb)):
            t_out, mu_vec = launch_mps_flash_jvp(
                q, k, v, out, lse,
                tq, tk, tv, tsink, trw, trb,
                mask_u8, sink_f32, q_sq, k_sq, cog_u8, cog_mask_bool, tuple(pos_tensors),
                spec, scale, softclamp_value, window_size, mask_strides, pos
            )
            h_q, h_k, h_v, h_sink, h_rw, h_rb = launch_mps_flash_hvp(
                q, k, v, out, lse, grad_out,
                tq, tk, tv, tsink, trw, trb,
                t_out, mu_vec,
                mask_u8, sink_f32, sink_dtype, q_sq, k_sq, cog_u8, cog_mask_bool, tuple(pos_tensors),
                spec, scale, softclamp_value, window_size, mask_strides, pos,
                need_q, need_k, need_v, need_sink, need_rw, need_rb
            )

        if exists(tgo):
            v_q, v_k, v_v, v_sink, _, _, v_rw, v_rb, _ = _run_mps_flash_bwd(
                q, k, v, out, lse, tgo,
                mask_u8, sink_f32, q_sq, k_sq, None, cog_u8, tuple(pos_tensors),
                spec, scale, softclamp_value, window_size, mask_strides, sink_dtype, pos, score, cog_mask_bool,
                need_q, need_k, need_v, need_sink, False, False, need_rw, need_rb, False
            )
            h_q, h_k, h_v, h_sink, h_rw, h_rb = (
                add_optional(h, v) for h, v in zip((h_q, h_k, h_v, h_sink, h_rw, h_rb), (v_q, v_k, v_v, v_sink, v_rw, v_rb))
            )

        return h_q, h_k, h_v, h_sink, h_rw, h_rb

class MPSFlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        q, k, v, sink_logits, polar_bias, polar_inter_bias, rel_w, rel_bank, curv_in,
        mask_u8, is_full_mask, mask_strides,
        causal, scale, softclamp_value, window_size, gqa_mod_layout,
        pos: PreparedPosEmb, score: PreparedScoreMode, cog: PreparedCogSigned,
        grad_masks: tuple[GradMask | None, GradMask | None, GradMask | None, GradMask | None]
    ):
        heads, dim_qk = q.shape[1], q.shape[-1]
        synced_pos_tensors, synced_curv_f32 = _sync_flash_pos_score(polar_bias, polar_inter_bias, rel_w, rel_bank, curv_in, pos, score, heads, dim_qk)
        _, _, _, out, lse, sink_f32, q_sq, k_sq, _ = launch_flash_forward(
            q, k, v, mask_u8, is_full_mask, mask_strides, sink_logits,
            causal, scale, softclamp_value, window_size, gqa_mod_layout,
            replace(pos, tensors = synced_pos_tensors), replace(score, curv_f32 = synced_curv_f32), cog
        )
        return out, lse.detach(), detach_optional(sink_f32), detach_optional(q_sq), detach_optional(k_sq)

    @staticmethod
    def setup_context(ctx, inputs, output):
        (
            q, k, v, sink_logits, polar_bias, polar_inter_bias, rel_w, rel_bank, curv_in,
            mask_u8, is_full_mask, mask_strides,
            causal, scale, softclamp_value, window_size, gqa_mod_layout,
            pos, score, cog, grad_masks
        ) = inputs
        out, lse, sink_f32, q_sq, k_sq = output
        ctx.mark_non_differentiable(*filter(exists, (lse, sink_f32, q_sq, k_sq)))

        _, _, _, dim_qk = shape(q, 'b h n d')
        dim_v = v.shape[-1]
        sink_per_query = exists(sink_logits) and sink_logits.ndim == 3
        spec = make_flash_spec(
            q.dtype, dim_qk, dim_v, causal, window_size, mask_u8, is_full_mask,
            softclamp_value, exists(sink_logits), sink_per_query, gqa_mod_layout, pos, score, cog
        )
        saved = (
            q, k, v, sink_logits, polar_bias, polar_inter_bias, rel_w, rel_bank, curv_in,
            out, lse, mask_u8, sink_f32, q_sq, k_sq, score.curv_f32, cog.mask_u8, *pos.tensors
        )
        ctx.save_for_backward(*saved)
        ctx.save_for_forward(*saved)
        ctx.spec = spec
        ctx.grad_masks = grad_masks
        ctx.params = (
            float(scale), float(softclamp_value), int(window_size), mask_strides,
            sink_logits.dtype if exists(sink_logits) else None, pos, score, cog.mask_bool
        )
        ctx.extra = (is_full_mask, causal, gqa_mod_layout)

    @staticmethod
    def jvp(ctx, tq, tk, tv, tsink, tpope, tpope_inter, trw, trb, tcurv, *_):
        from x_transformers.attend.mps_flash_ad import (
            can_use_mps_flash_ad_kernel,
            launch_mps_flash_jvp,
            mps_flash_tiled_forward
        )

        (
            q, k, v, sink_logits, polar_bias, polar_inter_bias, rel_w, rel_bank, curv_in,
            out, lse, mask_u8, sink_f32, q_sq, k_sq, curv_f32, cog_u8, *pos_tensors
        ) = ctx.saved_for_forward
        spec = ctx.spec
        grad_masks = ctx.grad_masks
        scale, softclamp_value, window_size, mask_strides, sink_dtype, pos, score, cog_mask_bool = ctx.params
        is_full_mask, causal, gqa_mod_layout = ctx.extra
        heads, dim_qk = q.shape[1], q.shape[-1]

        if can_use_mps_flash_ad_kernel(spec) and not has_any_grad_mask(*grad_masks):
            pos_t, _ = _sync_flash_pos_score(polar_bias, polar_inter_bias, rel_w, rel_bank, curv_in, pos, score, heads, dim_qk)
            if not needs_higher_order(q, k, v, sink_logits, rel_w, rel_bank, tq, tk, tv, tsink, trw, trb):
                t_out, _ = launch_mps_flash_jvp(
                    q, k, v, out, lse,
                    tq, tk, tv, tsink, trw, trb,
                    mask_u8, sink_f32, q_sq, k_sq, cog_u8, cog_mask_bool, pos_t,
                    spec, scale, softclamp_value, window_size, mask_strides, pos
                )
                return t_out, None, None, None, None

            t_out, _ = MPSFlashAttentionJVP.apply(
                q, k, v, sink_logits, rel_w, rel_bank,
                tq, tk, tv, tsink, trw, trb,
                out, lse, mask_u8, sink_f32, q_sq, k_sq, cog_u8,
                pos_t, spec, ctx.params
            )
            return t_out, None, None, None, None

        def tiled_fn(q_i, k_i, v_i, s_i, pb_i, pbi_i, rw_i, rb_i, c_i):
            return mps_flash_tiled_forward(
                q_i, k_i, v_i, s_i, pb_i, pbi_i, rw_i, rb_i, c_i,
                mask_u8, is_full_mask, causal, scale, softclamp_value, window_size, gqa_mod_layout,
                pos, tuple(pos_tensors), score, spec.cog_mode, cog_mask_bool, grad_masks = grad_masks
            )

        t_out = eval_jvp_via_vjp(
            tiled_fn,
            (q, k, v, sink_logits, polar_bias, polar_inter_bias, rel_w, rel_bank, curv_in),
            (tq, tk, tv, tsink, tpope, tpope_inter, trw, trb, tcurv),
            out
        )
        return t_out, None, None, None, None

    @staticmethod
    def backward(ctx, grad_out, *_):
        from x_transformers.attend.mps_flash_ad import (
            can_use_mps_flash_ad_kernel,
            mps_flash_tiled_forward
        )

        (
            q, k, v, sink_logits, polar_bias, polar_inter_bias, rel_w, rel_bank, curv_in,
            out, lse, mask_u8, sink_f32, q_sq, k_sq, curv_f32, cog_u8, *pos_tensors
        ) = ctx.saved_tensors
        spec = ctx.spec
        grad_masks = ctx.grad_masks
        scale, softclamp_value, window_size, mask_strides, sink_dtype, pos, score, cog_mask_bool = ctx.params
        is_full_mask, causal, gqa_mod_layout = ctx.extra
        heads, dim_qk = q.shape[1], q.shape[-1]
        need_q, need_k, need_v, need_sink_in, need_pope_in, need_pope_inter_in, need_rw_in, need_rb_in, need_curv_in = ctx.needs_input_grad[:9]

        if not needs_higher_order(q, k, v, sink_logits, polar_bias, polar_inter_bias, rel_w, rel_bank, curv_in, grad_out):
            pos_t, synced_curv = _sync_flash_pos_score(polar_bias, polar_inter_bias, rel_w, rel_bank, curv_in, pos, score, heads, dim_qk)
            grads = _run_mps_flash_bwd(
                q, k, v, out, lse, grad_out,
                mask_u8, sink_f32, q_sq, k_sq, synced_curv, cog_u8, pos_t,
                spec, scale, softclamp_value, window_size, mask_strides, sink_dtype, pos, score, cog_mask_bool,
                need_q, need_k, need_v, need_sink_in, need_pope_in, need_pope_inter_in, need_rw_in, need_rb_in, need_curv_in,
                grad_masks = grad_masks
            )
            return (*grads, None, None, None, None, None, None, None, None, None, None, None, None)

        if can_use_mps_flash_ad_kernel(spec) and not has_any_grad_mask(*grad_masks):
            pos_t, _ = _sync_flash_pos_score(polar_bias, polar_inter_bias, rel_w, rel_bank, curv_in, pos, score, heads, dim_qk)
            need_flags = (need_q, need_k, need_v, need_sink_in, need_rw_in, need_rb_in)
            gq, gk, gv, gsink, grw, grb = MPSFlashAttentionBwd.apply(
                q, k, v, sink_logits, rel_w, rel_bank, grad_out,
                out, lse, mask_u8, sink_f32, q_sq, k_sq, cog_u8,
                pos_t, spec, ctx.params, need_flags
            )
            return (
                gq, gk, gv, gsink, None, None, grw, grb, None,
                None, None, None, None, None, None, None, None, None, None, None, None
            )

        def tiled_fn(q_i, k_i, v_i, s_i, pb_i, pbi_i, rw_i, rb_i, c_i):
            return mps_flash_tiled_forward(
                q_i, k_i, v_i, s_i, pb_i, pbi_i, rw_i, rb_i, c_i,
                mask_u8, is_full_mask, causal, scale, softclamp_value, window_size, gqa_mod_layout,
                pos, tuple(pos_tensors), score, spec.cog_mode, cog_mask_bool, grad_masks = grad_masks
            )

        grads = eval_vjp(
            tiled_fn,
            (q, k, v, sink_logits, polar_bias, polar_inter_bias, rel_w, rel_bank, curv_in),
            grad_out.to(q.dtype),
            (need_q, need_k, need_v, need_sink_in, need_pope_in, need_pope_inter_in, need_rw_in, need_rb_in, need_curv_in)
        )
        return (*grads, None, None, None, None, None, None, None, None, None, None, None, None)

# fused talking heads flash attention (metal / mps, zero O(N^2) hbm)
# supports pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads, GQA, PoPE, sinks, softclamp

def select_talking_heads_tile(heads: int, dim_qk_pad: int, dim_v_pad: int, elem_bytes: int) -> tuple[int, int] | None:
    bank_pad = 8 if elem_bytes == 2 else 4
    max_stride = max(dim_qk_pad, dim_v_pad) + bank_pad

    def sram_bytes(num_simds: int, block_inner: int) -> int:
        block_outer = num_simds * 8
        return (
            2 * heads * block_outer * block_inner * 4
            + (block_outer + block_inner) * max_stride * elem_bytes
            + block_outer * (block_inner + 4) * elem_bytes
            + 2 * heads * max(block_outer, block_inner) * 4
            + max(block_outer, block_inner)
        )

    for limit in (MAX_SRAM_BYTES, 30720):
        for num_simds, block_inner in ((4, 16), (4, 8), (2, 16), (2, 8), (1, 8)):
            if sram_bytes(num_simds, block_inner) <= limit:
                return num_simds, block_inner

    return None

def build_talking_heads_metal_source(
    spec: TalkingHeadsSpec,
    dim_qk_pad: int,
    dim_v_pad: int,
    num_simds: int,
    block_inner: int
) -> str:
    block_outer = num_simds * 8
    extra_defs = '\n'.join((
        f'constant constexpr uint H_Q = {spec.heads};',
        f'constant constexpr uint TH_NSG = {num_simds}, TH_TG = {num_simds * 32}, TH_BO = {block_outer};',
        f'constant constexpr uint TH_BK = {block_inner}, TH_BT = {block_inner // 8}, TH_PS = {block_inner + 4};',
        f'constant constexpr uint TH_ELEMS = {block_outer * block_inner};',
        f'constant constexpr bool HAS_PRE = {msl_bool(spec.has_pre)};',
        f'constant constexpr bool HAS_POST = {msl_bool(spec.has_post)};',
        f'constant constexpr bool HAS_PRE_SCALE_POST = {msl_bool(spec.has_pre_scale_post)};'
    ))

    return f"""{build_flash_common_msl(spec, dim_qk_pad, dim_v_pad, extra_defs)}

// talking heads shared primitives

inline float talking_row_max(float v) {{
    v = max(v, simd_shuffle_xor(v, 1));
    v = max(v, simd_shuffle_xor(v, 2));
    v = max(v, simd_shuffle_xor(v, 4));
    if (TH_BK == 16u) v = max(v, simd_shuffle_xor(v, 8));
    return v;
}}

inline float talking_row_sum(float v) {{
    v += simd_shuffle_xor(v, 1);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 4);
    if (TH_BK == 16u) v += simd_shuffle_xor(v, 8);
    return v;
}}

inline float talking_dot_row(uint row, thread const float vec[H_Q], device const float* mat) {{
    float sum = 0.0f;
    for (uint col = 0; col < H_Q; ++col)
        sum = fma(mat[row * H_Q + col], vec[col], sum);
    return sum;
}}

template <uint LEN>
inline void load_head_stat(
    device const float* src, threadgroup float* dst,
    uint batch_idx, uint start, uint seq_len, float pad_val, uint tid
) {{
    for (uint idx = tid; idx < H_Q * LEN; idx += TH_TG) {{
        uint h = idx / LEN;
        uint pos = idx - h * LEN;
        uint gp = start + pos;
        dst[idx] = (gp < seq_len) ? src[(ulong)(batch_idx * H_Q + h) * seq_len + gp] : pad_val;
    }}
}}

// single-element talking-heads backward chain rule across all H_Q heads:
//   raw score s -> pre-mix -> softclamp -> softmax -> post-mix -> pre-scale-post gate -> a_hat

struct TalkingBwd {{
    float prob[H_Q], sec2[H_Q], a_hat[H_Q], dA_tilde[H_Q], dg[H_Q], dA[H_Q], ds_ps[H_Q];
}};

inline TalkingBwd talking_elem_bwd(
    threadgroup const float* smem_s, threadgroup const float* smem_dp, uint elem, float scale,
    threadgroup const float* smem_lse, uint stat_pos, uint stat_stride,
    device const float* W_pre, device const float* W_post, device const float* W_ps,
    float softclamp, float inv_softclamp,
    device const uchar* key_mask, device const uchar* cog_mask, uint batch_idx, uint q_pos, uint k_pos, ulong mask_sb, ulong mask_sh, ulong mask_sq
) {{
    const float th_score_scale = HAS_SOFTCLAMP ? 1.0f : LOG2E_F;
    TalkingBwd out;
    float s_raw[H_Q];

    for (uint h = 0; h < H_Q; ++h) {{
        s_raw[h] = smem_s[h * TH_ELEMS + elem] * scale;
        out.dA[h] = 0.0f;
        out.ds_ps[h] = 0.0f;
    }}

    for (uint h = 0; h < H_Q; ++h) {{
        if (!full_mask_ok(key_mask, batch_idx, h, q_pos, k_pos, mask_sb, mask_sh, mask_sq)) {{
            out.prob[h] = 0.0f;
            out.sec2[h] = 0.0f;
            continue;
        }}
        float s_mix = HAS_PRE ? talking_dot_row(h, s_raw, W_pre) : s_raw[h];
        out.prob[h] = prob_and_sec2(s_mix, smem_lse[h * stat_stride + stat_pos], th_score_scale, softclamp, inv_softclamp, out.sec2[h], 0.0f, is_head_cog(h, cog_mask));
    }}

    for (uint h = 0; h < H_Q; ++h) {{
        float a_tilde = HAS_POST ? talking_dot_row(h, out.prob, W_post) : out.prob[h];
        float gate = HAS_PRE_SCALE_POST ? talking_dot_row(h, s_raw, W_ps) : 1.0f;
        float dA_hat_h = smem_dp[h * TH_ELEMS + elem];
        float dA_tilde_h = dA_hat_h * gate;
        float dg_h = HAS_PRE_SCALE_POST ? (dA_hat_h * a_tilde) : 0.0f;

        out.a_hat[h] = a_tilde * gate;
        out.dA_tilde[h] = dA_tilde_h;
        out.dg[h] = dg_h;

        if (HAS_POST) {{
            for (uint u = 0; u < H_Q; ++u) out.dA[u] = fma(W_post[h * H_Q + u], dA_tilde_h, out.dA[u]);
        }} else {{
            out.dA[h] = dA_tilde_h;
        }}

        if (HAS_PRE_SCALE_POST) {{
            for (uint v = 0; v < H_Q; ++v) out.ds_ps[v] = fma(W_ps[h * H_Q + v], dg_h, out.ds_ps[v]);
        }}
    }}

    return out;
}}

inline void talking_store_ds(
    thread const TalkingBwd& bwd, threadgroup const float* smem_delta, uint stat_pos, uint stat_stride,
    device const float* W_pre, device const uchar* cog_mask, float scale, threadgroup float* smem_s, uint elem
) {{
    float ds[H_Q];
    for (uint h = 0; h < H_Q; ++h) ds[h] = bwd.ds_ps[h];

    for (uint u = 0; u < H_Q; ++u) {{
        float d_st = cog_ds(bwd.prob[u] * bwd.sec2[u], bwd.dA[u], smem_delta[u * stat_stride + stat_pos], is_head_cog(u, cog_mask));
        if (HAS_PRE) {{
            for (uint v = 0; v < H_Q; ++v) ds[v] = fma(W_pre[u * H_Q + v], d_st, ds[v]);
        }} else {{
            ds[u] += d_st;
        }}
    }}

    for (uint h = 0; h < H_Q; ++h) smem_s[h * TH_ELEMS + elem] = ds[h] * scale;
}}

template <bool IS_V>
inline void talking_mma_nt(threadgroup T* a_smem, threadgroup T* b_smem, threadgroup float* out_head, uint sg) {{
    constexpr uint STRIDE = Dim<IS_V>::STRIDE, TILES = Dim<IS_V>::TILES;

    #pragma unroll
    for (uint t = 0; t < TH_BT; ++t) {{
        simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint dk = 0; dk < TILES; ++dk) {{
            simdgroup_matrix<T, 8, 8> a_frag, b_frag;
            simdgroup_load(a_frag, a_smem + (sg * 8u) * STRIDE + dk * 8u, STRIDE);
            simdgroup_load(b_frag, b_smem + (t * 8u) * STRIDE + dk * 8u, STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a_frag, b_frag, acc);
        }}
        simdgroup_store(acc, out_head + (sg * 8u) * TH_BK + t * 8u, TH_BK);
    }}
}}

template <bool IS_V>
inline void talking_accum_head_mma(
    threadgroup const float* weight_head, threadgroup T* p_tile, threadgroup T* b_smem,
    device float* dst_f32, uint row_base, uint max_rows, uint tid, uint sg, uint2 coord,
    device const T* outer_src = nullptr, device const float* outer_sq = nullptr, device const float* inner_sq = nullptr,
    uint inner_start = 0u, uint inner_max = 0u, float curv = 0.0f
) {{
    constexpr uint EXACT = Dim<IS_V>::EXACT, TILES = Dim<IS_V>::TILES, STRIDE = Dim<IS_V>::STRIDE;

    for (uint e = tid; e < TH_ELEMS; e += TH_TG) {{
        uint r = e / TH_BK;
        uint c = e - r * TH_BK;
        float w = weight_head[e];
        if (!IS_V && SCORE_MODE >= 3u) {{
            uint gr = row_base + r;
            uint gi = inner_start + c;
            if (gr < max_rows && gi < inner_max && w != 0.0f) {{
                device const T* o_row = outer_src + (ulong)gr * EXACT;
                threadgroup const T* i_row = b_smem + c * STRIDE;
                float dot = 0.0f;
                for (uint d = 0; d < EXACT; ++d) dot = fma(float(o_row[d]), float(i_row[d]), dot);
                float o_sq = outer_sq[gr], i_sq = inner_sq[gi];
                float u_o = HAS_MINKOWSKI ? sqrt(fma(curv, o_sq, 1.0f)) : 1.0f;
                float u_i = HAS_MINKOWSKI ? sqrt(fma(curv, i_sq, 1.0f)) : 1.0f;
                w *= eval_score_bwd_weights(dot, o_sq, u_o, i_sq, u_i, curv, false).x;
            }} else {{
                w = 0.0f;
            }}
        }}
        p_tile[r * TH_PS + c] = T(w);
    }}
    SYNC();

    simdgroup_matrix<float, 8, 8> acc[TILES];
    zero_acc<TILES>(acc);
    mma_nn_acc<TH_BT, TH_PS, IS_V>(p_tile + (sg * 8u) * TH_PS, b_smem, acc);

    const uint global_row = row_base + sg * 8u + coord.x;
    if (global_row < max_rows) {{
        device float* row_dst = dst_f32 + (ulong)global_row * EXACT;
        if (!IS_V && SCORE_MODE != 0u) {{
            uint r = sg * 8u + coord.x;
            float outer_a = outer_sq[global_row];
            float u_outer = HAS_MINKOWSKI ? sqrt(fma(curv, outer_a, 1.0f)) : 1.0f;
            device const T* row_src = outer_src + (ulong)global_row * EXACT;
            float s_acc = 0.0f;
            for (uint c = 0; c < TH_BK; ++c) {{
                uint gi = inner_start + c;
                if (gi >= inner_max) break;
                float w = weight_head[r * TH_BK + c];
                if (SCORE_MODE == 1u) {{
                    s_acc += w;
                }} else if (SCORE_MODE == 2u) {{
                    s_acc = fma(w, sqrt(fma(curv, inner_sq[gi], 1.0f)), s_acc);
                }} else if (w != 0.0f) {{
                    threadgroup const T* i_row = b_smem + c * STRIDE;
                    float dot = 0.0f;
                    for (uint d = 0; d < EXACT; ++d) dot = fma(float(row_src[d]), float(i_row[d]), dot);
                    float i_sq = inner_sq[gi];
                    float u_i = HAS_MINKOWSKI ? sqrt(fma(curv, i_sq, 1.0f)) : 1.0f;
                    s_acc = fma(w, eval_score_bwd_weights(dot, outer_a, u_outer, i_sq, u_i, curv, false).y, s_acc);
                }}
            }}
            float row_coef = HAS_MINKOWSKI ? (s_acc / u_outer) : s_acc;
            float mult = (SCORE_MODE == 1u) ? 2.0f : 1.0f;
            #pragma unroll
            for (uint dk = 0; dk < TILES; ++dk) {{
                uint col = dk * 8u + coord.y;
                if (col < EXACT)      row_dst[col]      += mult * fma(-row_coef, float(row_src[col]), acc[dk].thread_elements()[0]);
                if (col + 1u < EXACT) row_dst[col + 1u] += mult * fma(-row_coef, float(row_src[col + 1u]), acc[dk].thread_elements()[1]);
            }}
        }} else {{
            #pragma unroll
            for (uint dk = 0; dk < TILES; ++dk) {{
                uint col = dk * 8u + coord.y;
                if (col < EXACT) row_dst[col] += acc[dk].thread_elements()[0];
                if (col + 1u < EXACT) row_dst[col + 1u] += acc[dk].thread_elements()[1];
            }}
        }}
    }}
    SYNC();
}}

template <bool OUTER_IS_Q>
inline void talking_apply_score_mode(
    threadgroup float* smem_s,
    device const float* Q_sq, device const float* K_sq,
    device const float* curv_ptr, float curv_scalar,
    uint batch_idx, uint outer_start, uint inner_start, uint outer_len, uint inner_len, uint H_kv, uint tid
) {{
    if (SCORE_MODE == 0u) return;
    const uint group_size = H_Q / H_kv;
    const uint N_q = OUTER_IS_Q ? outer_len : inner_len;
    const uint N_k = OUTER_IS_Q ? inner_len : outer_len;

    for (uint e = tid; e < TH_ELEMS; e += TH_TG) {{
        uint r = e / TH_BK, c = e - r * TH_BK;
        uint gq = OUTER_IS_Q ? (outer_start + r) : (inner_start + c);
        uint gk = OUTER_IS_Q ? (inner_start + c) : (outer_start + r);
        if (gq >= N_q || gk >= N_k) continue;

        for (uint h = 0; h < H_Q; ++h) {{
            uint h_kv = map_q_to_kv(h, H_kv, group_size);
            float a_sq = Q_sq[(ulong)(batch_idx * H_Q + h) * N_q + gq];
            float b_sq = K_sq[(ulong)(batch_idx * H_kv + h_kv) * N_k + gk];
            float curv = get_curv(curv_ptr, h, curv_scalar);
            float u_a = HAS_MINKOWSKI ? sqrt(fma(curv, a_sq, 1.0f)) : 1.0f;
            float u_b = HAS_MINKOWSKI ? sqrt(fma(curv, b_sq, 1.0f)) : 1.0f;
            smem_s[h * TH_ELEMS + e] = eval_raw_score(smem_s[h * TH_ELEMS + e], a_sq, u_a, b_sq, u_b, curv);
        }}
    }}
    SYNC();
}}

template <bool IS_V, bool OUTER_IS_Q>
inline void talking_load_scores(
    device const T* outer_base, device const T* inner_base,
    threadgroup T* smem_a, threadgroup T* smem_b, threadgroup float* smem_out,
    uint batch_idx, uint outer_start, uint inner_start, uint outer_len, uint inner_len, uint H_kv, uint tid, uint sg
) {{
    constexpr uint EXACT = Dim<IS_V>::EXACT;
    const uint group_size = H_Q / H_kv;

    for (uint head_kv = 0; head_kv < H_kv; ++head_kv) {{
        const ulong kv_off = (ulong)(batch_idx * H_kv + head_kv) * (OUTER_IS_Q ? inner_len : outer_len);
        if (OUTER_IS_Q) load_tile<TH_BK, TH_TG, IS_V>(inner_base + kv_off * EXACT, smem_b, inner_start, inner_len, tid);
        else            load_tile<TH_BO, TH_TG, IS_V>(outer_base + kv_off * EXACT, smem_a, outer_start, outer_len, tid);
        SYNC();

        for (uint g = 0; g < group_size; ++g) {{
            uint head_q = map_kv_to_q(head_kv, g, H_kv, group_size);
            ulong q_off = (ulong)(batch_idx * H_Q + head_q) * (OUTER_IS_Q ? outer_len : inner_len);
            if (OUTER_IS_Q) load_tile<TH_BO, TH_TG, IS_V>(outer_base + q_off * EXACT, smem_a, outer_start, outer_len, tid);
            else            load_tile<TH_BK, TH_TG, IS_V>(inner_base + q_off * EXACT, smem_b, inner_start, inner_len, tid);
            SYNC();
            talking_mma_nt<IS_V>(smem_a, smem_b, smem_out + head_q * TH_ELEMS, sg);
            SYNC();
        }}
    }}
}}

template <bool IS_V>
inline void talking_accum_q_heads(
    device const T* kv_src, threadgroup const float* smem_weights,
    threadgroup T* smem_p_tile, threadgroup T* smem_b, device float* dst_f32,
    uint batch_idx, uint q_start, uint k_start, uint N_q, uint N_k, uint H_kv, uint tid, uint sg, uint2 coord,
    device const T* Q_src = nullptr, device const float* Q_sq = nullptr, device const float* K_sq = nullptr,
    device const float* curv_ptr = nullptr, float curv_scalar = 0.0f
) {{
    constexpr uint EXACT = Dim<IS_V>::EXACT;
    const uint group_size = H_Q / H_kv;

    for (uint head_kv = 0; head_kv < H_kv; ++head_kv) {{
        const ulong kv_off = (ulong)(batch_idx * H_kv + head_kv) * N_k;
        load_tile<TH_BK, TH_TG, IS_V>(kv_src + kv_off * EXACT, smem_b, k_start, N_k, tid);
        SYNC();

        for (uint g = 0; g < group_size; ++g) {{
            uint head_q = map_kv_to_q(head_kv, g, H_kv, group_size);
            ulong q_off = (ulong)(batch_idx * H_Q + head_q) * N_q;
            float curv = (!IS_V && HAS_MINKOWSKI) ? get_curv(curv_ptr, head_q, curv_scalar) : 0.0f;
            talking_accum_head_mma<IS_V>(
                smem_weights + head_q * TH_ELEMS, smem_p_tile, smem_b, dst_f32 + q_off * EXACT, q_start, N_q, tid, sg, coord,
                (!IS_V && SCORE_MODE != 0u) ? (Q_src + q_off * D_QK) : nullptr,
                (!IS_V && SCORE_MODE != 0u) ? (Q_sq + q_off) : nullptr,
                (!IS_V && SCORE_MODE != 0u) ? (K_sq + kv_off) : nullptr,
                k_start, N_k, curv
            );
        }}
    }}
}}

inline void accum_dw_mat(threadgroup const float* left_mat, threadgroup const float* right_mat, device float* dst, float mult, uint tid) {{
    for (uint uv = tid; uv < H_Q * H_Q; uv += TH_TG) {{
        uint u = uv / H_Q, v = uv - u * H_Q;
        float sum = 0.0f;
        for (uint e = 0; e < TH_ELEMS; ++e)
            sum = fma(left_mat[u * TH_ELEMS + e], right_mat[v * TH_ELEMS + e], sum);
        dst[uv] += sum * mult;
    }}
}}

// forward pass 1: exact log2 LSE across all heads

kernel void talking_fwd_lse(
    device const T* Q [[buffer(0)]], device const T* K [[buffer(1)]], device float* L [[buffer(2)]],
    device const float* W_pre [[buffer(3)]], device const uchar* key_mask [[buffer(4)]], device const float* sink [[buffer(5)]],
    device const float* Q_sq [[buffer(6)]], device const float* K_sq [[buffer(7)]], device const float* curv_ptr [[buffer(8)]],
    constant ulong4& dims [[buffer(9)]], constant ulong4& mask_cfg [[buffer(10)]], constant float4& f_cfg [[buffer(11)]],
    device const uchar* cog_mask [[buffer(12)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {{
    const uint N_q = (uint)dims.x, N_k = (uint)dims.y, H_kv = (uint)dims.z;
    const uint window_size = (uint)mask_cfg.x;
    const ulong mask_sb = mask_cfg.y, mask_sh = mask_cfg.z, mask_sq = mask_cfg.w;
    const float scale = f_cfg.x, softclamp = f_cfg.y, curv_scalar = f_cfg.z;

    const uint q_start = lpt_q_block(tg.x, N_q, TH_BO) * TH_BO;
    if (q_start >= N_q) return;

    const uint batch_idx = tg.z;
    device const uchar* mask_ptr = key_mask + (HAS_KEY_MASK ? (ulong)batch_idx * N_k : 0);

    alignas(16) threadgroup T smem_a[TH_BO * D_QK_STRIDE];
    alignas(16) threadgroup T smem_b[TH_BK * D_QK_STRIDE];
    threadgroup float smem_s[H_Q * TH_ELEMS], run_max[H_Q * TH_BO], run_sum[H_Q * TH_BO];
    threadgroup uchar smem_mask[HAS_KEY_MASK ? TH_BK : 1];

    for (uint idx = tid; idx < H_Q * TH_BO; idx += TH_TG) {{
        uint h = idx / TH_BO, r = idx - h * TH_BO, q_row = q_start + r;
        if (HAS_SINK && q_row < N_q) {{
            float sink_val = SINK_PER_QUERY ? sink[(ulong)(batch_idx * H_Q + h) * N_q + q_row] : sink[h];
            float sink_eff = cog_mag(sink_val, is_head_cog(h, cog_mask));
            if (sink_eff > -INFINITY) {{
                run_max[idx] = sink_eff * LOG2E_F;
                run_sum[idx] = 1.0f;
            }} else {{
                run_max[idx] = -INFINITY;
                run_sum[idx] = 0.0f;
            }}
        }} else {{
            run_max[idx] = -INFINITY;
            run_sum[idx] = 0.0f;
        }}
    }}
    SYNC();

    const int causal_offset = (int)N_k - (int)N_q;
    const int2 k_bounds = k_loop_bounds(q_start, TH_BO, TH_BK, N_q, N_k, causal_offset, window_size);
    const float th_score_scale = HAS_SOFTCLAMP ? 1.0f : LOG2E_F;
    const float inv_softclamp = HAS_SOFTCLAMP ? (1.0f / softclamp) : 0.0f;

    for (int k_start = k_bounds.x; k_start < k_bounds.y; k_start += TH_BK) {{
        load_key_mask_tile(mask_ptr, smem_mask, k_start, N_k, TH_BK, tid);
        talking_load_scores<false, true>(Q, K, smem_a, smem_b, smem_s, batch_idx, q_start, (uint)k_start, N_q, N_k, H_kv, tid, sg);
        talking_apply_score_mode<true>(smem_s, Q_sq, K_sq, curv_ptr, curv_scalar, batch_idx, q_start, (uint)k_start, N_q, N_k, H_kv, tid);

        for (uint e = tid; e < TH_ELEMS; e += TH_TG) {{
            uint r = e / TH_BK, c = e - r * TH_BK;
            uint gq = q_start + r;
            int gk = k_start + (int)c;
            bool base_valid = qk_valid((int)gq, gk, c, N_q, N_k, causal_offset, window_size, smem_mask);

            float s_raw[H_Q];
            for (uint h = 0; h < H_Q; ++h) s_raw[h] = smem_s[h * TH_ELEMS + e] * scale;

            for (uint h = 0; h < H_Q; ++h) {{
                bool valid = base_valid && full_mask_ok(key_mask, batch_idx, h, gq, (uint)gk, mask_sb, mask_sh, mask_sq);
                float s_mix = HAS_PRE ? talking_dot_row(h, s_raw, W_pre) : s_raw[h];
                float sc = score_log2(s_mix, th_score_scale, softclamp, inv_softclamp);
                float val = valid ? cog_mag(sc, is_head_cog(h, cog_mask)) : -INFINITY;
                float old_max = run_max[h * TH_BO + r];
                float new_max = max(old_max, talking_row_max(val));
                float tile_sum = talking_row_sum((valid && new_max > -INFINITY) ? fast::exp2(val - new_max) : 0.0f);

                if (c == 0u) {{
                    float alpha = (old_max == -INFINITY || new_max == old_max) ? 1.0f : fast::exp2(old_max - new_max);
                    run_sum[h * TH_BO + r] = run_sum[h * TH_BO + r] * alpha + tile_sum;
                    run_max[h * TH_BO + r] = new_max;
                }}
            }}
        }}
        SYNC();
    }}

    for (uint idx = tid; idx < H_Q * TH_BO; idx += TH_TG) {{
        uint h = idx / TH_BO, r = idx - h * TH_BO, q_row = q_start + r;
        if (q_row < N_q)
            L[(ulong)(batch_idx * H_Q + h) * N_q + q_row] = (run_sum[idx] > 0.0f) ? (run_max[idx] + log2(run_sum[idx])) : INFINITY;
    }}
}}

// forward pass 2: exact output accumulation across all heads

kernel void talking_fwd_out(
    device const T* Q [[buffer(0)]], device const T* K [[buffer(1)]], device const T* V [[buffer(2)]],
    device const float* L [[buffer(3)]], device float* O_f32 [[buffer(4)]],
    device const float* W_pre [[buffer(5)]], device const float* W_post [[buffer(6)]], device const float* W_ps [[buffer(7)]],
    device const uchar* key_mask [[buffer(8)]],
    device const float* Q_sq [[buffer(9)]], device const float* K_sq [[buffer(10)]], device const float* curv_ptr [[buffer(11)]],
    constant ulong4& dims [[buffer(12)]], constant ulong4& mask_cfg [[buffer(13)]], constant float4& f_cfg [[buffer(14)]],
    device const uchar* cog_mask [[buffer(15)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {{
    const uint N_q = (uint)dims.x, N_k = (uint)dims.y, H_kv = (uint)dims.z;
    const uint window_size = (uint)mask_cfg.x;
    const ulong mask_sb = mask_cfg.y, mask_sh = mask_cfg.z, mask_sq = mask_cfg.w;
    const float scale = f_cfg.x, softclamp = f_cfg.y, curv_scalar = f_cfg.z;

    const uint q_start = lpt_q_block(tg.x, N_q, TH_BO) * TH_BO;
    if (q_start >= N_q) return;

    const uint batch_idx = tg.z;
    const uint2 coord = sg_lane_coord(lane);
    device const uchar* mask_ptr = key_mask + (HAS_KEY_MASK ? (ulong)batch_idx * N_k : 0);

    alignas(16) threadgroup T smem_a[TH_BO * D_MAX_STRIDE];
    alignas(16) threadgroup T smem_b[TH_BK * D_MAX_STRIDE];
    threadgroup T smem_p_tile[TH_BO * TH_PS];
    threadgroup float smem_s[H_Q * TH_ELEMS], smem_lse[H_Q * TH_BO];
    threadgroup uchar smem_mask[HAS_KEY_MASK ? TH_BK : 1];

    load_head_stat<TH_BO>(L, smem_lse, batch_idx, q_start, N_q, INFINITY, tid);
    SYNC();

    const int causal_offset = (int)N_k - (int)N_q;
    const int2 k_bounds = k_loop_bounds(q_start, TH_BO, TH_BK, N_q, N_k, causal_offset, window_size);
    const float th_score_scale = HAS_SOFTCLAMP ? 1.0f : LOG2E_F;
    const float inv_softclamp = HAS_SOFTCLAMP ? (1.0f / softclamp) : 0.0f;

    for (int k_start = k_bounds.x; k_start < k_bounds.y; k_start += TH_BK) {{
        load_key_mask_tile(mask_ptr, smem_mask, k_start, N_k, TH_BK, tid);
        talking_load_scores<false, true>(Q, K, smem_a, smem_b, smem_s, batch_idx, q_start, (uint)k_start, N_q, N_k, H_kv, tid, sg);
        talking_apply_score_mode<true>(smem_s, Q_sq, K_sq, curv_ptr, curv_scalar, batch_idx, q_start, (uint)k_start, N_q, N_k, H_kv, tid);

        for (uint e = tid; e < TH_ELEMS; e += TH_TG) {{
            uint r = e / TH_BK, c = e - r * TH_BK;
            uint gq = q_start + r;
            int gk = k_start + (int)c;
            if (!qk_valid((int)gq, gk, c, N_q, N_k, causal_offset, window_size, smem_mask)) {{
                for (uint h = 0; h < H_Q; ++h) smem_s[h * TH_ELEMS + e] = 0.0f;
                continue;
            }}

            float s_raw[H_Q], prob[H_Q];
            for (uint h = 0; h < H_Q; ++h) s_raw[h] = smem_s[h * TH_ELEMS + e] * scale;

            for (uint h = 0; h < H_Q; ++h) {{
                if (!full_mask_ok(key_mask, batch_idx, h, gq, (uint)gk, mask_sb, mask_sh, mask_sq)) {{
                    prob[h] = 0.0f;
                    continue;
                }}
                float s_mix = HAS_PRE ? talking_dot_row(h, s_raw, W_pre) : s_raw[h];
                float sc = score_log2(s_mix, th_score_scale, softclamp, inv_softclamp);
                prob[h] = cog_signed_prob(sc, smem_lse[h * TH_BO + r], is_head_cog(h, cog_mask));
            }}

            for (uint h = 0; h < H_Q; ++h) {{
                float a_tilde = HAS_POST ? talking_dot_row(h, prob, W_post) : prob[h];
                float gate = HAS_PRE_SCALE_POST ? talking_dot_row(h, s_raw, W_ps) : 1.0f;
                smem_s[h * TH_ELEMS + e] = a_tilde * gate;
            }}
        }}
        SYNC();

        talking_accum_q_heads<true>(V, smem_s, smem_p_tile, smem_b, O_f32, batch_idx, q_start, (uint)k_start, N_q, N_k, H_kv, tid, sg, coord);
    }}
}}

// backward delta + dW_post + dW_ps (used when post or pre_scale_post is active)

kernel void talking_bwd_delta_dw(
    device const T* Q [[buffer(0)]], device const T* K [[buffer(1)]], device const T* V [[buffer(2)]], device const T* dO [[buffer(3)]],
    device const float* L [[buffer(4)]], device float* D_vec [[buffer(5)]],
    device const float* W_pre [[buffer(6)]], device const float* W_post [[buffer(7)]], device const float* W_ps [[buffer(8)]],
    device float* dW_post_partials [[buffer(9)]], device float* dW_ps_partials [[buffer(10)]], device const uchar* key_mask [[buffer(11)]],
    device const float* Q_sq [[buffer(12)]], device const float* K_sq [[buffer(13)]], device const float* curv_ptr [[buffer(14)]],
    constant ulong4& dims [[buffer(15)]], constant ulong4& mask_cfg [[buffer(16)]], constant float4& f_cfg [[buffer(17)]],
    device const uchar* cog_mask [[buffer(18)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {{
    const uint N_q = (uint)dims.x, N_k = (uint)dims.y, H_kv = (uint)dims.z;
    const uint window_size = (uint)mask_cfg.x;
    const ulong mask_sb = mask_cfg.y, mask_sh = mask_cfg.z, mask_sq = mask_cfg.w;
    const float scale = f_cfg.x, softclamp = f_cfg.y, curv_scalar = f_cfg.z;

    const uint num_q_blocks = (N_q + TH_BO - 1u) / TH_BO;
    const uint q_block = lpt_q_block(tg.x, N_q, TH_BO);
    const uint q_start = q_block * TH_BO;
    if (q_start >= N_q) return;

    const uint batch_idx = tg.z;
    const ulong tg_idx = (ulong)batch_idx * num_q_blocks + q_block;
    device float* dw_post_dst = dW_post_partials + tg_idx * (H_Q * H_Q);
    device float* dw_ps_dst = dW_ps_partials + tg_idx * (H_Q * H_Q);
    device const uchar* mask_ptr = key_mask + (HAS_KEY_MASK ? (ulong)batch_idx * N_k : 0);

    alignas(16) threadgroup T smem_a[TH_BO * D_MAX_STRIDE];
    alignas(16) threadgroup T smem_b[TH_BK * D_MAX_STRIDE];
    threadgroup float smem_s[H_Q * TH_ELEMS], smem_dp[H_Q * TH_ELEMS], smem_lse[H_Q * TH_BO], smem_delta[H_Q * TH_BO];
    threadgroup uchar smem_mask[HAS_KEY_MASK ? TH_BK : 1];

    load_head_stat<TH_BO>(L, smem_lse, batch_idx, q_start, N_q, INFINITY, tid);
    for (uint idx = tid; idx < H_Q * TH_BO; idx += TH_TG) smem_delta[idx] = 0.0f;
    SYNC();

    const int causal_offset = (int)N_k - (int)N_q;
    const int2 k_bounds = k_loop_bounds(q_start, TH_BO, TH_BK, N_q, N_k, causal_offset, window_size);
    const float inv_softclamp = HAS_SOFTCLAMP ? (1.0f / softclamp) : 0.0f;

    for (int k_start = k_bounds.x; k_start < k_bounds.y; k_start += TH_BK) {{
        load_key_mask_tile(mask_ptr, smem_mask, k_start, N_k, TH_BK, tid);
        talking_load_scores<false, true>(Q, K, smem_a, smem_b, smem_s, batch_idx, q_start, (uint)k_start, N_q, N_k, H_kv, tid, sg);
        talking_apply_score_mode<true>(smem_s, Q_sq, K_sq, curv_ptr, curv_scalar, batch_idx, q_start, (uint)k_start, N_q, N_k, H_kv, tid);
        talking_load_scores<true, true>(dO, V, smem_a, smem_b, smem_dp, batch_idx, q_start, (uint)k_start, N_q, N_k, H_kv, tid, sg);

        for (uint e = tid; e < TH_ELEMS; e += TH_TG) {{
            uint r = e / TH_BK, c = e - r * TH_BK;
            uint gq = q_start + r;
            int gk = k_start + (int)c;
            bool valid = qk_valid((int)gq, gk, c, N_q, N_k, causal_offset, window_size, smem_mask);

            float prob[H_Q], dA[H_Q];
            if (valid) {{
                TalkingBwd bwd = talking_elem_bwd(smem_s, smem_dp, e, scale, smem_lse, r, TH_BO, W_pre, W_post, W_ps, softclamp, inv_softclamp, key_mask, cog_mask, batch_idx, gq, (uint)gk, mask_sb, mask_sh, mask_sq);
                for (uint h = 0; h < H_Q; ++h) {{
                    prob[h] = bwd.prob[h];
                    dA[h] = bwd.dA[h];
                    if (HAS_PRE_SCALE_POST) {{
                        smem_dp[h * TH_ELEMS + e] = bwd.dg[h];
                    }} else {{
                        smem_s[h * TH_ELEMS + e] = bwd.prob[h];
                        smem_dp[h * TH_ELEMS + e] = bwd.dA_tilde[h];
                    }}
                }}
            }} else {{
                for (uint h = 0; h < H_Q; ++h) {{
                    prob[h] = dA[h] = smem_dp[h * TH_ELEMS + e] = smem_s[h * TH_ELEMS + e] = 0.0f;
                }}
            }}

            for (uint u = 0; u < H_Q; ++u) {{
                float contrib = talking_row_sum(prob[u] * dA[u]);
                if (c == 0u) smem_delta[u * TH_BO + r] += contrib;
            }}
        }}
        SYNC();

        if (HAS_PRE_SCALE_POST) {{
            accum_dw_mat(smem_dp, smem_s, dw_ps_dst, scale, tid);
            SYNC();
        }}

        if (HAS_POST && HAS_PRE_SCALE_POST) {{
            talking_load_scores<true, true>(dO, V, smem_a, smem_b, smem_dp, batch_idx, q_start, (uint)k_start, N_q, N_k, H_kv, tid, sg);
            for (uint e = tid; e < TH_ELEMS; e += TH_TG) {{
                uint r = e / TH_BK, c = e - r * TH_BK;
                uint gq = q_start + r;
                int gk = k_start + (int)c;
                if (!qk_valid((int)gq, gk, c, N_q, N_k, causal_offset, window_size, smem_mask)) {{
                    for (uint h = 0; h < H_Q; ++h) smem_s[h * TH_ELEMS + e] = smem_dp[h * TH_ELEMS + e] = 0.0f;
                    continue;
                }}
                TalkingBwd bwd = talking_elem_bwd(smem_s, smem_dp, e, scale, smem_lse, r, TH_BO, W_pre, W_post, W_ps, softclamp, inv_softclamp, key_mask, cog_mask, batch_idx, gq, (uint)gk, mask_sb, mask_sh, mask_sq);
                for (uint h = 0; h < H_Q; ++h) {{
                    smem_s[h * TH_ELEMS + e] = bwd.prob[h];
                    smem_dp[h * TH_ELEMS + e] = bwd.dA_tilde[h];
                }}
            }}
            SYNC();
        }}

        if (HAS_POST) {{
            accum_dw_mat(smem_dp, smem_s, dw_post_dst, 1.0f, tid);
            SYNC();
        }}
    }}

    for (uint idx = tid; idx < H_Q * TH_BO; idx += TH_TG) {{
        uint h = idx / TH_BO, r = idx - h * TH_BO, q_row = q_start + r;
        if (q_row < N_q) D_vec[(ulong)(batch_idx * H_Q + h) * N_q + q_row] = smem_delta[idx];
    }}
}}

// backward dQ + dW_pre + d_curv

kernel void talking_bwd_dq(
    device const T* Q [[buffer(0)]], device const T* K [[buffer(1)]], device const T* V [[buffer(2)]], device const T* dO [[buffer(3)]],
    device const float* L [[buffer(4)]], device const float* D_vec [[buffer(5)]], device float* dQ_f32 [[buffer(6)]],
    device const float* W_pre [[buffer(7)]], device const float* W_post [[buffer(8)]], device const float* W_ps [[buffer(9)]],
    device float* dW_pre_partials [[buffer(10)]], device const uchar* key_mask [[buffer(11)]],
    device const float* Q_sq [[buffer(12)]], device const float* K_sq [[buffer(13)]],
    device const float* curv_ptr [[buffer(14)]], device float* d_curv_partials [[buffer(15)]],
    constant ulong4& dims [[buffer(16)]], constant ulong4& mask_cfg [[buffer(17)]], constant float4& f_cfg [[buffer(18)]],
    device const uchar* cog_mask [[buffer(19)]],
    device const int* gm_ibuf [[buffer(20)]], device const float* gm_fbuf [[buffer(21)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {{
    const uint N_q = (uint)dims.x, N_k = (uint)dims.y, H_kv = (uint)dims.z, grad_flags = (uint)dims.w;
    const uint window_size = (uint)mask_cfg.x;
    const ulong mask_sb = mask_cfg.y, mask_sh = mask_cfg.z, mask_sq = mask_cfg.w;
    const float scale = f_cfg.x, softclamp = f_cfg.y, curv_scalar = f_cfg.z;
    const bool do_dq = (grad_flags & 1u) != 0u;
    const bool do_dcurv = HAS_MINKOWSKI && ((grad_flags & 2u) != 0u);

    const uint num_q_blocks = (N_q + TH_BO - 1u) / TH_BO;
    const uint q_block = lpt_q_block(tg.x, N_q, TH_BO);
    const uint q_start = q_block * TH_BO;
    if (q_start >= N_q) return;

    const uint batch_idx = tg.z;
    const uint2 coord = sg_lane_coord(lane);
    const ulong tg_idx = (ulong)batch_idx * num_q_blocks + q_block;
    device float* dw_pre_dst = dW_pre_partials + tg_idx * (H_Q * H_Q);
    device const uchar* mask_ptr = key_mask + (HAS_KEY_MASK ? (ulong)batch_idx * N_k : 0);

    alignas(16) threadgroup T smem_a[TH_BO * D_MAX_STRIDE];
    alignas(16) threadgroup T smem_b[TH_BK * D_MAX_STRIDE];
    threadgroup T smem_p_tile[TH_BO * TH_PS];
    threadgroup float smem_s[H_Q * TH_ELEMS], smem_dp[H_Q * TH_ELEMS], smem_lse[H_Q * TH_BO], smem_delta[H_Q * TH_BO];
    threadgroup float smem_dc[HAS_MINKOWSKI ? TH_NSG : 1];
    threadgroup uchar smem_mask[HAS_KEY_MASK ? TH_BK : 1];

    float dcurv_acc[H_Q];
    if (HAS_MINKOWSKI && do_dcurv) {{
        for (uint h = 0; h < H_Q; ++h) dcurv_acc[h] = 0.0f;
    }}

    load_head_stat<TH_BO>(L, smem_lse, batch_idx, q_start, N_q, INFINITY, tid);
    load_head_stat<TH_BO>(D_vec, smem_delta, batch_idx, q_start, N_q, 0.0f, tid);
    SYNC();

    const int causal_offset = (int)N_k - (int)N_q;
    const int2 k_bounds = k_loop_bounds(q_start, TH_BO, TH_BK, N_q, N_k, causal_offset, window_size);
    const float inv_softclamp = HAS_SOFTCLAMP ? (1.0f / softclamp) : 0.0f;

    for (int k_start = k_bounds.x; k_start < k_bounds.y; k_start += TH_BK) {{
        load_key_mask_tile(mask_ptr, smem_mask, k_start, N_k, TH_BK, tid);
        talking_load_scores<false, true>(Q, K, smem_a, smem_b, smem_s, batch_idx, q_start, (uint)k_start, N_q, N_k, H_kv, tid, sg);
        talking_apply_score_mode<true>(smem_s, Q_sq, K_sq, curv_ptr, curv_scalar, batch_idx, q_start, (uint)k_start, N_q, N_k, H_kv, tid);
        talking_load_scores<true, true>(dO, V, smem_a, smem_b, smem_dp, batch_idx, q_start, (uint)k_start, N_q, N_k, H_kv, tid, sg);

        for (uint e = tid; e < TH_ELEMS; e += TH_TG) {{
            uint r = e / TH_BK, c = e - r * TH_BK;
            uint gq = q_start + r;
            int gk = k_start + (int)c;
            if (!qk_valid((int)gq, gk, c, N_q, N_k, causal_offset, window_size, smem_mask)) {{
                for (uint h = 0; h < H_Q; ++h) {{
                    smem_dp[h * TH_ELEMS + e] = smem_s[h * TH_ELEMS + e] = 0.0f;
                }}
                continue;
            }}

            TalkingBwd bwd = talking_elem_bwd(smem_s, smem_dp, e, scale, smem_lse, r, TH_BO, W_pre, W_post, W_ps, softclamp, inv_softclamp, key_mask, cog_mask, batch_idx, gq, (uint)gk, mask_sb, mask_sh, mask_sq);
            if (HAS_PRE) {{
                for (uint u = 0; u < H_Q; ++u)
                    smem_dp[u * TH_ELEMS + e] = cog_ds(bwd.prob[u] * bwd.sec2[u], bwd.dA[u], smem_delta[u * TH_BO + r], is_head_cog(u, cog_mask));
            }} else {{
                talking_store_ds(bwd, smem_delta, r, TH_BO, W_pre, cog_mask, scale, smem_s, e);
            }}
        }}
        SYNC();

        if (HAS_PRE) {{
            accum_dw_mat(smem_dp, smem_s, dw_pre_dst, scale, tid);
            SYNC();
        }}

        if (!do_dq && !do_dcurv) continue;

        if (HAS_PRE && !HAS_PRE_SCALE_POST) {{
            for (uint e = tid; e < TH_ELEMS; e += TH_TG) {{
                float d_st[H_Q];
                for (uint u = 0; u < H_Q; ++u) d_st[u] = smem_dp[u * TH_ELEMS + e];
                for (uint v = 0; v < H_Q; ++v) {{
                    float sum = 0.0f;
                    for (uint u = 0; u < H_Q; ++u) sum = fma(W_pre[u * H_Q + v], d_st[u], sum);
                    smem_s[v * TH_ELEMS + e] = sum * scale;
                }}
            }}
            SYNC();
        }}

        if (HAS_PRE && HAS_PRE_SCALE_POST) {{
            talking_load_scores<true, true>(dO, V, smem_a, smem_b, smem_dp, batch_idx, q_start, (uint)k_start, N_q, N_k, H_kv, tid, sg);
            for (uint e = tid; e < TH_ELEMS; e += TH_TG) {{
                uint r = e / TH_BK, c = e - r * TH_BK;
                uint gq = q_start + r;
                int gk = k_start + (int)c;
                if (!qk_valid((int)gq, gk, c, N_q, N_k, causal_offset, window_size, smem_mask)) {{
                    for (uint h = 0; h < H_Q; ++h) smem_s[h * TH_ELEMS + e] = 0.0f;
                    continue;
                }}
                TalkingBwd bwd = talking_elem_bwd(smem_s, smem_dp, e, scale, smem_lse, r, TH_BO, W_pre, W_post, W_ps, softclamp, inv_softclamp, key_mask, cog_mask, batch_idx, gq, (uint)gk, mask_sb, mask_sh, mask_sq);
                talking_store_ds(bwd, smem_delta, r, TH_BO, W_pre, cog_mask, scale, smem_s, e);
            }}
            SYNC();
        }}

        if (HAS_MINKOWSKI && do_dcurv) {{
            const uint group_size = H_Q / H_kv;
            for (uint e = tid; e < TH_ELEMS; e += TH_TG) {{
                uint r = e / TH_BK, c = e - r * TH_BK;
                uint gq = q_start + r;
                int gk = k_start + (int)c;
                if (!qk_valid((int)gq, gk, c, N_q, N_k, causal_offset, window_size, smem_mask)) continue;
                for (uint h = 0; h < H_Q; ++h) {{
                    float w = smem_s[h * TH_ELEMS + e] * eval_grad_mask<3u, GM_BIAS_MODE>(gm_ibuf, gm_fbuf, batch_idx, h, gq, (uint)gk, causal_offset);
                    if (w == 0.0f) continue;
                    uint h_kv = map_q_to_kv(h, H_kv, group_size);
                    ulong q_idx = (ulong)(batch_idx * H_Q + h) * N_q + gq;
                    ulong k_idx = (ulong)(batch_idx * H_kv + h_kv) * N_k + (uint)gk;
                    float a_sq = Q_sq[q_idx];
                    float b_sq = K_sq[k_idx];
                    float curv = get_curv(curv_ptr, h, curv_scalar);
                    float u_a = sqrt(fma(curv, a_sq, 1.0f));
                    float u_b = sqrt(fma(curv, b_sq, 1.0f));
                    float dc_f;
                    if (SCORE_MODE == 2u) {{
                        dc_f = minkowski_dc_factor(a_sq, u_a, b_sq, u_b);
                    }} else {{
                        device const T* q_r = Q + q_idx * D_QK;
                        device const T* k_r = K + k_idx * D_QK;
                        float dot = 0.0f;
                        for (uint d = 0; d < D_QK; ++d) dot = fma(float(q_r[d]), float(k_r[d]), dot);
                        dc_f = eval_score_bwd_weights(dot, a_sq, u_a, b_sq, u_b, curv, true).z;
                    }}
                    dcurv_acc[h] = fma(w, dc_f, dcurv_acc[h]);
                }}
            }}
        }}

        if (do_dq) {{
            if (GM_Q_MODE != 0u) {{
                for (uint e = tid; e < TH_ELEMS; e += TH_TG) {{
                    uint r = e / TH_BK, c = e - r * TH_BK;
                    uint gq = q_start + r;
                    int gk = k_start + (int)c;
                    if (!qk_valid((int)gq, gk, c, N_q, N_k, causal_offset, window_size, smem_mask)) continue;
                    for (uint h = 0; h < H_Q; ++h)
                        smem_s[h * TH_ELEMS + e] *= eval_grad_mask<0u, GM_Q_MODE>(gm_ibuf, gm_fbuf, batch_idx, h, gq, (uint)gk, causal_offset);
                }}
                SYNC();
            }}
            talking_accum_q_heads<false>(
                K, smem_s, smem_p_tile, smem_b, dQ_f32, batch_idx, q_start, (uint)k_start, N_q, N_k, H_kv, tid, sg, coord,
                Q, Q_sq, K_sq, curv_ptr, curv_scalar
            );
        }}
    }}

    if (HAS_MINKOWSKI && do_dcurv) {{
        for (uint h = 0; h < H_Q; ++h) {{
            float v = simd_sum(dcurv_acc[h]);
            if (lane == 0u) smem_dc[sg] = v;
            SYNC();
            if (tid == 0u) {{
                float tot = 0.0f;
                for (uint s = 0; s < TH_NSG; ++s) tot += smem_dc[s];
                d_curv_partials[tg_idx * H_Q + h] = tot;
            }}
            SYNC();
        }}
    }}
}}

// backward dK + dV (parallel over KV blocks -> zero atomics)

kernel void talking_bwd_dkv(
    device const T* Q [[buffer(0)]], device const T* K [[buffer(1)]], device const T* V [[buffer(2)]], device const T* dO [[buffer(3)]],
    device const float* L [[buffer(4)]], device const float* D_vec [[buffer(5)]],
    device float* dK_f32 [[buffer(6)]], device float* dV_f32 [[buffer(7)]],
    device const float* W_pre [[buffer(8)]], device const float* W_post [[buffer(9)]], device const float* W_ps [[buffer(10)]],
    device const uchar* key_mask [[buffer(11)]],
    device const float* Q_sq [[buffer(12)]], device const float* K_sq [[buffer(13)]], device const float* curv_ptr [[buffer(14)]],
    constant ulong4& dims [[buffer(15)]], constant ulong4& mask_cfg [[buffer(16)]], constant float4& f_cfg [[buffer(17)]],
    device const uchar* cog_mask [[buffer(18)]],
    device const int* gm_ibuf [[buffer(19)]], device const float* gm_fbuf [[buffer(20)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {{
    const uint N_q = (uint)dims.x, N_k = (uint)dims.y, H_kv = (uint)dims.z, grad_flags = (uint)dims.w;
    const uint window_size = (uint)mask_cfg.x;
    const ulong mask_sb = mask_cfg.y, mask_sh = mask_cfg.z, mask_sq = mask_cfg.w;
    const float scale = f_cfg.x, softclamp = f_cfg.y, curv_scalar = f_cfg.z;
    const bool do_dk = (grad_flags & 1u) != 0u;
    const bool do_dv = (grad_flags & 2u) != 0u;

    const uint k_start = tg.x * TH_BO;
    if (k_start >= N_k) return;

    const uint batch_idx = tg.z, group_size = H_Q / H_kv;
    const uint2 coord = sg_lane_coord(lane);
    device const uchar* mask_ptr = key_mask + (HAS_KEY_MASK ? (ulong)batch_idx * N_k : 0);

    alignas(16) threadgroup T smem_a[TH_BO * D_MAX_STRIDE];
    alignas(16) threadgroup T smem_b[TH_BK * D_MAX_STRIDE];
    threadgroup T smem_p_tile[TH_BO * TH_PS];
    threadgroup float smem_s[H_Q * TH_ELEMS], smem_dp[H_Q * TH_ELEMS], smem_lse[H_Q * TH_BK], smem_delta[H_Q * TH_BK];
    threadgroup uchar smem_mask[HAS_KEY_MASK ? TH_BO : 1];

    load_key_mask_tile(mask_ptr, smem_mask, (int)k_start, N_k, TH_BO, tid);
    SYNC();

    const int causal_offset = (int)N_k - (int)N_q;
    const int2 q_bounds = q_loop_bounds(k_start, TH_BO, TH_BK, N_q, N_k, causal_offset, window_size);
    const float inv_softclamp = HAS_SOFTCLAMP ? (1.0f / softclamp) : 0.0f;

    for (int q_start = q_bounds.x; q_start < q_bounds.y; q_start += TH_BK) {{
        load_head_stat<TH_BK>(L, smem_lse, batch_idx, (uint)q_start, N_q, INFINITY, tid);
        load_head_stat<TH_BK>(D_vec, smem_delta, batch_idx, (uint)q_start, N_q, 0.0f, tid);
        SYNC();

        talking_load_scores<false, false>(K, Q, smem_a, smem_b, smem_s, batch_idx, k_start, (uint)q_start, N_k, N_q, H_kv, tid, sg);
        talking_apply_score_mode<false>(smem_s, Q_sq, K_sq, curv_ptr, curv_scalar, batch_idx, k_start, (uint)q_start, N_k, N_q, H_kv, tid);
        talking_load_scores<true, false>(V, dO, smem_a, smem_b, smem_dp, batch_idx, k_start, (uint)q_start, N_k, N_q, H_kv, tid, sg);

        for (uint e = tid; e < TH_ELEMS; e += TH_TG) {{
            uint r = e / TH_BK, c = e - r * TH_BK;
            uint k_row = k_start + r, q_col = (uint)q_start + c;
            bool valid = (k_row < N_k) && (!HAS_KEY_MASK || smem_mask[r] != 0) && (q_col < N_q)
                && qk_in_bounds((int)q_col, (int)k_row, causal_offset, window_size);

            if (!valid) {{
                for (uint h = 0; h < H_Q; ++h) smem_dp[h * TH_ELEMS + e] = smem_s[h * TH_ELEMS + e] = 0.0f;
                continue;
            }}

            TalkingBwd bwd = talking_elem_bwd(smem_s, smem_dp, e, scale, smem_lse, c, TH_BK, W_pre, W_post, W_ps, softclamp, inv_softclamp, key_mask, cog_mask, batch_idx, q_col, k_row, mask_sb, mask_sh, mask_sq);
            for (uint h = 0; h < H_Q; ++h)
                smem_dp[h * TH_ELEMS + e] = bwd.a_hat[h] * eval_grad_mask<2u, GM_V_MODE>(gm_ibuf, gm_fbuf, batch_idx, h, q_col, k_row, causal_offset);
            talking_store_ds(bwd, smem_delta, c, TH_BK, W_pre, cog_mask, scale, smem_s, e);
            if (GM_K_MODE != 0u) {{
                for (uint h = 0; h < H_Q; ++h)
                    smem_s[h * TH_ELEMS + e] *= eval_grad_mask<1u, GM_K_MODE>(gm_ibuf, gm_fbuf, batch_idx, h, q_col, k_row, causal_offset);
            }}
        }}
        SYNC();

        for (uint head_kv = 0; head_kv < H_kv; ++head_kv) {{
            const ulong kv_off = (ulong)(batch_idx * H_kv + head_kv) * N_k;
            for (uint g = 0; g < group_size; ++g) {{
                uint head_q = map_kv_to_q(head_kv, g, H_kv, group_size);
                ulong q_off = (ulong)(batch_idx * H_Q + head_q) * N_q;

                if (do_dv) {{
                    load_tile<TH_BK, TH_TG, true>(dO + q_off * D_V, smem_b, (uint)q_start, N_q, tid);
                    SYNC();
                    talking_accum_head_mma<true>(smem_dp + head_q * TH_ELEMS, smem_p_tile, smem_b, dV_f32 + kv_off * D_V, k_start, N_k, tid, sg, coord);
                }}

                if (do_dk) {{
                    load_tile<TH_BK, TH_TG, false>(Q + q_off * D_QK, smem_b, (uint)q_start, N_q, tid);
                    SYNC();
                    float curv = HAS_MINKOWSKI ? get_curv(curv_ptr, head_q, curv_scalar) : 0.0f;
                    talking_accum_head_mma<false>(
                        smem_s + head_q * TH_ELEMS, smem_p_tile, smem_b, dK_f32 + kv_off * D_QK, k_start, N_k, tid, sg, coord,
                        (SCORE_MODE != 0u) ? (K + kv_off * D_QK) : nullptr,
                        (SCORE_MODE != 0u) ? (K_sq + kv_off) : nullptr,
                        (SCORE_MODE != 0u) ? (Q_sq + q_off) : nullptr,
                        (uint)q_start, N_q, curv
                    );
                }}
            }}
        }}
    }}
}}
"""

@lru_cache(maxsize = 128)
def compile_talking_heads_kernels(spec: TalkingHeadsSpec) -> TalkingHeadsKernels:
    _, elem_bytes = DTYPE_TO_MSL[spec.dtype]
    dim_qk_pad = round_up_multiple(spec.dim_qk, 8)
    dim_v_pad = round_up_multiple(spec.dim_v, 8)
    tile = select_talking_heads_tile(spec.heads, dim_qk_pad, dim_v_pad, elem_bytes)
    assert exists(tile), f'talking heads SRAM exceeded for heads={spec.heads}, dim_qk={spec.dim_qk}, dim_v={spec.dim_v}, dtype={spec.dtype}'

    num_simds, block_inner = tile
    return TalkingHeadsKernels(
        lib = torch.mps.compile_shader(build_talking_heads_metal_source(spec, dim_qk_pad, dim_v_pad, num_simds, block_inner)),
        threads = num_simds * 32,
        block_outer = num_simds * 8,
        block_inner = block_inner
    )

def launch_talking_heads_forward(
    q: Tensor, k: Tensor, v: Tensor,
    mask_u8: Tensor | None, is_full_mask: bool, mask_strides: tuple[int, int, int],
    sink_logits: Tensor | None,
    pre_talking_heads: Tensor | None, post_talking_heads: Tensor | None, pre_scale_post_talking_heads: Tensor | None,
    causal: bool, scale: float, softclamp_value: float, window_size: int, gqa_mod_layout: bool,
    score: PreparedScoreMode, cog: PreparedCogSigned
):
    with raw_kernel_context():
        q, k, v = (ensure_aligned(unwrap_primal(t)) for t in (q, k, v))
        mask_u8, sink_logits = unwrap_optional_primal(mask_u8), unwrap_optional_primal(sink_logits)
        pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads = (
            unwrap_optional_primal(w) for w in (pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads)
        )
        batch, heads, q_len, dim_qk = shape(q, 'b h n d')
        _, kv_heads, k_len, dim_v = shape(v, 'b hkv n d')
        assert 1 <= heads <= 32, f'mps_flash_attention with talking heads supports heads <= 32, got {heads}'

        sink_f32, sink_per_query = normalize_sink(sink_logits, batch, heads, q_len, q.device)
        pre_w, post_w, ps_w = (normalize_talking_heads(w, heads, q.device) for w in (pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads))

        spec = make_talking_heads_spec(
            q.dtype, dim_qk, dim_v, heads, causal, window_size, mask_u8, is_full_mask,
            softclamp_value, exists(sink_f32), sink_per_query, gqa_mod_layout,
            exists(pre_w), exists(post_w), exists(ps_w), score, cog
        )
        kernels = compile_talking_heads_kernels(spec)

        lse = torch.empty((batch, heads, q_len), dtype = torch.float32, device = q.device)
        out_f32 = torch.zeros((batch, heads, q_len, dim_v), dtype = torch.float32, device = q.device)
        dummy_u8, dummy_f32 = dummy_buffers(q.device)
        cog_buf = default(cog.mask_u8, dummy_u8)
        q_sq, k_sq = compute_qk_norm_sq(kernels.lib, q, k, PreparedPosEmb(), dummy_f32) if score.score_mode != SCORE_MODE_DOT else (None, None)
        stat_bufs = (default(q_sq, dummy_f32), default(k_sq, dummy_f32), default(score.curv_f32, dummy_f32))

        q_launch = dict(threads = (ceil_div(q_len, kernels.block_outer) * kernels.threads, 1, batch), group_size = (kernels.threads, 1, 1))
        dims_cfg = (q_len, k_len, kv_heads, 0)
        mask_cfg = (int(window_size), *mask_strides)
        f_cfg = (float(scale), float(softclamp_value), float(score.curv_scalar), 0.0)

        kernels.lib.talking_fwd_lse(
            q, k, lse, default(pre_w, dummy_f32), default(mask_u8, dummy_u8), default(sink_f32, dummy_f32),
            *stat_bufs, dims_cfg, mask_cfg, f_cfg, cog_buf, **q_launch
        )
        kernels.lib.talking_fwd_out(
            q, k, v, lse, out_f32,
            default(pre_w, dummy_f32), default(post_w, dummy_f32), default(ps_w, dummy_f32), default(mask_u8, dummy_u8),
            *stat_bufs, dims_cfg, mask_cfg, f_cfg, cog_buf, **q_launch
        )

        return q, k, v, cast_tensor(out_f32, dtype = q.dtype), lse, mask_u8, sink_f32, pre_w, post_w, ps_w, q_sq, k_sq, spec

class MPSTalkingHeadsFlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        q, k, v, mask_u8, is_full_mask, mask_strides, sink_logits,
        pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads, curv_in,
        causal, scale, softclamp_value, window_size, gqa_mod_layout, score: PreparedScoreMode, cog: PreparedCogSigned,
        grad_masks: tuple[GradMask | None, GradMask | None, GradMask | None, GradMask | None]
    ):
        with raw_kernel_context():
            synced_curv = ensure_aligned(unwrap_primal(curv_in).float().reshape(-1)) if (is_minkowski_score_mode(score.score_mode) and score.curv_is_tensor and exists(curv_in)) else score.curv_f32
        _, _, _, out, lse, _, sink_f32, pre_w, post_w, ps_w, q_sq, k_sq, _ = launch_talking_heads_forward(
            q, k, v, mask_u8, is_full_mask, mask_strides, sink_logits,
            pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads,
            causal, scale, softclamp_value, window_size, gqa_mod_layout, replace(score, curv_f32 = synced_curv), cog
        )
        return (
            out, lse.detach(), detach_optional(sink_f32), detach_optional(pre_w),
            detach_optional(post_w), detach_optional(ps_w), detach_optional(q_sq), detach_optional(k_sq)
        )

    @staticmethod
    def setup_context(ctx, inputs, output):
        (
            q, k, v, mask_u8, is_full_mask, mask_strides, sink_logits,
            pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads, curv_in,
            causal, scale, softclamp_value, window_size, gqa_mod_layout, score, cog, grad_masks
        ) = inputs
        out, lse, sink_f32, pre_w, post_w, ps_w, q_sq, k_sq = output
        ctx.mark_non_differentiable(*filter(exists, (lse, sink_f32, pre_w, post_w, ps_w, q_sq, k_sq)))

        _, heads, _, dim_qk = shape(q, 'b h n d')
        dim_v = v.shape[-1]
        sink_per_query = exists(sink_logits) and sink_logits.ndim == 3
        spec = make_talking_heads_spec(
            q.dtype, dim_qk, dim_v, heads, causal, window_size, mask_u8, is_full_mask,
            softclamp_value, exists(sink_logits), sink_per_query, gqa_mod_layout,
            exists(pre_talking_heads), exists(post_talking_heads), exists(pre_scale_post_talking_heads), score, cog
        )
        saved = (
            q, k, v, sink_logits, pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads, curv_in,
            out, lse, mask_u8, sink_f32, pre_w, post_w, ps_w, q_sq, k_sq, score.curv_f32, cog.mask_u8
        )
        ctx.save_for_backward(*saved)
        ctx.save_for_forward(*saved)
        ctx.spec = spec
        ctx.grad_masks = grad_masks
        ctx.params = (
            float(scale), float(softclamp_value), int(window_size), mask_strides,
            sink_logits.dtype if exists(sink_logits) else None,
            *(tensor_meta(t) for t in (pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads)),
            score, cog.mask_bool
        )
        ctx.extra = (is_full_mask, causal, gqa_mod_layout)

    @staticmethod
    def jvp(ctx, tq, tk, tv, _m, _fm, _ms, tsink, tpre, tpost, tps, tcurv, *_):
        from x_transformers.attend.mps_flash_ad import mps_talking_heads_tiled_forward

        (
            q, k, v, sink_logits, pre_in, post_in, ps_in, curv_in,
            out, lse, mask_u8, sink_f32, pre_w, post_w, ps_w, q_sq, k_sq, curv_f32, cog_u8
        ) = ctx.saved_for_forward
        spec = ctx.spec
        grad_masks = ctx.grad_masks
        scale, softclamp_value, window_size, mask_strides, sink_dtype, pre_meta, post_meta, ps_meta, score, cog_mask_bool = ctx.params
        is_full_mask, causal, gqa_mod_layout = ctx.extra

        def tiled_fn(q_i, k_i, v_i, s_i, pre_i, post_i, ps_i, c_i):
            return mps_talking_heads_tiled_forward(
                q_i, k_i, v_i, s_i, pre_i, post_i, ps_i, c_i,
                mask_u8, is_full_mask, causal, scale, softclamp_value, window_size, gqa_mod_layout,
                score, spec.cog_mode, cog_mask_bool, grad_masks = grad_masks
            )

        t_out = eval_jvp_via_vjp(
            tiled_fn,
            (q, k, v, sink_logits, pre_in, post_in, ps_in, curv_in),
            (tq, tk, tv, tsink, tpre, tpost, tps, tcurv),
            out
        )
        return (t_out,) + (None,) * 7

    @staticmethod
    def backward(ctx, grad_out, *_):
        from x_transformers.attend.mps_flash_ad import mps_talking_heads_tiled_forward

        (
            q, k, v, sink_logits, pre_in, post_in, ps_in, curv_in,
            out, lse, mask_u8, sink_f32, pre_w, post_w, ps_w, q_sq, k_sq, curv_f32, cog_u8
        ) = ctx.saved_tensors
        spec = ctx.spec
        grad_masks = ctx.grad_masks
        scale, softclamp_value, window_size, mask_strides, sink_dtype, pre_meta, post_meta, ps_meta, score, cog_mask_bool = ctx.params
        is_full_mask, causal, gqa_mod_layout = ctx.extra

        need_q, need_k, need_v = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        need_sink = exists(sink_logits) and ctx.needs_input_grad[6]
        need_pre = spec.has_pre and ctx.needs_input_grad[7]
        need_post = spec.has_post and ctx.needs_input_grad[8]
        need_ps = spec.has_pre_scale_post and ctx.needs_input_grad[9]
        need_curv = is_minkowski_score_mode(spec.score_mode) and spec.curv_is_tensor and ctx.needs_input_grad[10]

        if needs_higher_order(q, k, v, sink_logits, pre_in, post_in, ps_in, curv_in, grad_out):
            def tiled_fn(q_i, k_i, v_i, s_i, pre_i, post_i, ps_i, c_i):
                return mps_talking_heads_tiled_forward(
                    q_i, k_i, v_i, s_i, pre_i, post_i, ps_i, c_i,
                    mask_u8, is_full_mask, causal, scale, softclamp_value, window_size, gqa_mod_layout,
                    score, spec.cog_mode, cog_mask_bool, grad_masks = grad_masks
                )

            gq, gk, gv, gsink, gpre, gpost, gps, gcurv = eval_vjp(
                tiled_fn,
                (q, k, v, sink_logits, pre_in, post_in, ps_in, curv_in),
                grad_out.to(q.dtype),
                (need_q, need_k, need_v, need_sink, need_pre, need_post, need_ps, need_curv)
            )
            return gq, gk, gv, None, None, None, gsink, gpre, gpost, gps, gcurv, None, None, None, None, None, None, None, None

        with raw_kernel_context():
            q, k, v, out = (ensure_aligned(unwrap_primal(t)) for t in (q, k, v, out))
            grad_out = ensure_aligned(unwrap_primal(grad_out).to(q.dtype))
            batch, heads, q_len, dim_qk = shape(q, 'b h n d')
            _, kv_heads, k_len, dim_v = shape(v, 'b hkv n d')

            synced_curv = ensure_aligned(unwrap_primal(curv_in).float().reshape(-1)) if (is_minkowski_score_mode(spec.score_mode) and spec.curv_is_tensor and exists(curv_in)) else curv_f32
            dummy_u8, dummy_f32 = dummy_buffers(q.device)
            dummy_i32 = dummy_i32_buffer(q.device)
            packed_gm = pack_grad_masks(*grad_masks, batch, heads, q_len, k_len, q.device, dummy_i32 = dummy_i32, dummy_f32 = dummy_f32)
            bwd_spec = replace(
                spec,
                gm_q_mode = packed_gm.modes[0],
                gm_k_mode = packed_gm.modes[1],
                gm_v_mode = packed_gm.modes[2],
                gm_bias_mode = packed_gm.modes[3]
            )
            kernels = compile_talking_heads_kernels(bwd_spec)
            gm_ibuf, gm_fbuf = packed_gm.ibuf, packed_gm.fbuf
            mask_buf = default(mask_u8, dummy_u8)
            cog_buf = default(cog_u8, dummy_u8)
            weights = (default(pre_w, dummy_f32), default(post_w, dummy_f32), default(ps_w, dummy_f32))
            stat_bufs = (default(q_sq, dummy_f32), default(k_sq, dummy_f32), default(synced_curv, dummy_f32))

            num_q_blocks = ceil_div(q_len, kernels.block_outer)
            q_launch = dict(threads = (num_q_blocks * kernels.threads, 1, batch), group_size = (kernels.threads, 1, 1))
            mask_cfg = (int(window_size), *mask_strides)
            f_cfg = (float(scale), float(softclamp_value), float(score.curv_scalar), 0.0)

            grad_q = grad_k = grad_v = grad_sink = grad_pre = grad_post = grad_ps = grad_curv = None

            if spec.has_post or spec.has_pre_scale_post:
                delta_vec = torch.empty((batch, heads, q_len), dtype = torch.float32, device = q.device)
                post_partials = torch.zeros((batch * num_q_blocks, heads, heads), dtype = torch.float32, device = q.device) if spec.has_post else dummy_f32
                ps_partials = torch.zeros((batch * num_q_blocks, heads, heads), dtype = torch.float32, device = q.device) if spec.has_pre_scale_post else dummy_f32

                kernels.lib.talking_bwd_delta_dw(
                    q, k, v, grad_out, lse, delta_vec, *weights, post_partials, ps_partials, mask_buf, *stat_bufs,
                    (q_len, k_len, kv_heads, 0), mask_cfg, f_cfg, cog_buf, **q_launch
                )

                if need_post:
                    grad_post = reduce_talking_heads_grad(post_partials, post_meta)
                if need_ps:
                    grad_ps = reduce_talking_heads_grad(ps_partials, ps_meta)
            else:
                delta_vec = (out.float() * grad_out.float()).sum(dim = -1).contiguous()

            if need_q or need_pre or need_curv:
                dq_f32 = torch.zeros((batch, heads, q_len, dim_qk), dtype = torch.float32, device = q.device) if need_q else dummy_f32
                pre_partials = torch.zeros((batch * num_q_blocks, heads, heads), dtype = torch.float32, device = q.device) if spec.has_pre else dummy_f32
                d_curv_partials = torch.zeros((batch * num_q_blocks, heads), dtype = torch.float32, device = q.device) if need_curv else dummy_f32
                dq_flags = int(need_q) | (int(need_curv) << 1)

                kernels.lib.talking_bwd_dq(
                    q, k, v, grad_out, lse, delta_vec, dq_f32, *weights, pre_partials, mask_buf, *stat_bufs, d_curv_partials,
                    (q_len, k_len, kv_heads, dq_flags), mask_cfg, f_cfg, cog_buf, gm_ibuf, gm_fbuf, **q_launch
                )

                if need_q:
                    grad_q = cast_tensor(dq_f32, dtype = q.dtype)
                if need_pre:
                    grad_pre = reduce_talking_heads_grad(pre_partials, pre_meta)
                if need_curv:
                    grad_curv = restore_curv_grad(d_curv_partials, score.curv_per_head, score.curv_meta)

            if need_k or need_v:
                dk_f32 = torch.zeros((batch, kv_heads, k_len, dim_qk), dtype = torch.float32, device = q.device) if need_k else dummy_f32
                dv_f32 = torch.zeros((batch, kv_heads, k_len, dim_v), dtype = torch.float32, device = q.device) if need_v else dummy_f32
                dkv_flags = int(need_k) | (int(need_v) << 1)

                kernels.lib.talking_bwd_dkv(
                    q, k, v, grad_out, lse, delta_vec, dk_f32, dv_f32, *weights, mask_buf, *stat_bufs,
                    (q_len, k_len, kv_heads, dkv_flags), mask_cfg, f_cfg, cog_buf, gm_ibuf, gm_fbuf,
                    threads = (ceil_div(k_len, kernels.block_outer) * kernels.threads, 1, batch), group_size = (kernels.threads, 1, 1)
                )

                if need_k:
                    grad_k = cast_tensor(dk_f32, dtype = k.dtype)
                if need_v:
                    grad_v = cast_tensor(dv_f32, dtype = v.dtype)

            if exists(sink_f32) and need_sink:
                grad_sink = compute_sink_grad(sink_f32, lse, delta_vec, spec.sink_per_query, sink_dtype, spec.cog_mode, cog_mask_bool)

            return grad_q, grad_k, grad_v, None, None, None, grad_sink, grad_pre, grad_post, grad_ps, grad_curv, None, None, None, None, None, None, None, None

def mps_flash_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    causal: bool = False,
    scale: float | None = None,
    key_mask: Tensor | None = None,
    attn_mask: Tensor | None = None,
    softclamp_value: float | None = None,
    sink_logits: Tensor | None = None,
    window_size: int | None = None,
    gqa_mod_layout: bool = False,
    pre_talking_heads: Tensor | None = None,
    post_talking_heads: Tensor | None = None,
    pre_scale_post_talking_heads: Tensor | None = None,
    l2_distance: bool = False,
    l2_distance_antipodal: bool = False,
    minkowski_curvature: float | Tensor | None = None,
    minkowski_geodesic: bool = False,
    minkowski_antipodal: bool = False,
    cog_signed: CogSignedSpec = False,
    rotary_pos_emb: Tensor | tuple[Tensor, Tensor | float | None] | None = None,
    context_rotary_pos_emb: Tensor | tuple[Tensor, Tensor | float | None] | None = None,
    polar_pos_emb: Tensor | tuple[Tensor, Tensor | None] | None = None,
    rel_proj_pos_bias: tuple[Tensor, Tensor] | None = None,
    dual_rotary_pos_emb: DualRotaryPosEmb | None = None,
    dual_polar_pos_emb: DualPolarPosEmb | None = None,
    rel_pos_emb_max_past: int | None = None,
    pos_emb_prefix_kv: int = 0,
    grad_mask: GradMaskInput = None,
    grad_mask_q: GradMaskInput = None,
    grad_mask_k: GradMaskInput = None,
    grad_mask_v: GradMaskInput = None,
    grad_mask_bias: GradMaskInput = None
) -> Tensor:
    assert_mps_flash_available()
    assert all(t.device.type == 'mps' for t in (q, k, v)), f'mps_flash_attention expects MPS tensors, got {(q.device, k.device, v.device)}'
    assert q.dtype in DTYPE_TO_MSL and k.dtype == q.dtype == v.dtype, f'unsupported or mismatched dtypes {(q.dtype, k.dtype, v.dtype)}'
    assert int(exists(rotary_pos_emb)) + int(exists(polar_pos_emb)) + int(exists(dual_rotary_pos_emb)) + int(exists(dual_polar_pos_emb)) <= 1, (
        'rotary_pos_emb, polar_pos_emb, dual_rotary_pos_emb, and dual_polar_pos_emb are mutually exclusive'
    )

    k, v, batch, heads, _, q_len, k_len, dim_qk, dim_v = validate_flash_qkv(q, k, v, max_dim = 256)

    window = int(default(window_size, 0))
    assert window >= 0, f'window_size must be non-negative, got {window}'

    score = prepare_score_mode(
        l2_distance, minkowski_curvature, heads, q.device,
        l2_distance_antipodal = l2_distance_antipodal,
        minkowski_geodesic = minkowski_geodesic,
        minkowski_antipodal = minkowski_antipodal,
        finalize = ensure_aligned
    )
    has_talking = any(exists(w) for w in (pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads))
    assert_valid_pos_cutoff(
        rel_pos_emb_max_past,
        causal = causal,
        talking_heads = has_talking,
        score_mode = score.score_mode,
        rotary_pos_emb = rotary_pos_emb,
        context_rotary_pos_emb = context_rotary_pos_emb,
        polar_pos_emb = polar_pos_emb,
        dual_rotary_pos_emb = dual_rotary_pos_emb,
        dual_polar_pos_emb = dual_polar_pos_emb
    )
    cog = prepare_cog_signed(cog_signed, heads, q.device, finalize = ensure_aligned)
    curv_in = minkowski_curvature if torch.is_tensor(minkowski_curvature) else None

    if exists(dual_polar_pos_emb):
        polar_bias, polar_inter_bias = unpack_dual_polar_biases(dual_polar_pos_emb)
    else:
        _, polar_bias = unpack_polar_pair(polar_pos_emb)
        polar_inter_bias = None
    rel_w, rel_bank = rel_proj_pos_bias if exists(rel_proj_pos_bias) else (None, None)

    grad_masks = resolve_grad_masks(grad_mask, grad_mask_q, grad_mask_k, grad_mask_v, grad_mask_bias)
    if has_any_grad_mask(*grad_masks):
        assert all_valid_grad_masks(grad_masks, batch, heads, q_len, k_len, q.device), (
            f'invalid grad_mask for shape {(batch, heads, q_len, k_len)} on {q.device}'
        )

    if batch == 0 or q_len == 0 or k_len == 0:
        return zero_output_with_grad(
            (batch, heads, q_len, dim_v), q.dtype, q.device,
            q, k, v, sink_logits, pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads,
            polar_bias, polar_inter_bias, rel_w, rel_bank, curv_in
        )

    attn_scale = float(default(scale, default_score_scale(
        dim_qk,
        l2_distance_antipodal = l2_distance_antipodal,
        minkowski_geodesic = minkowski_geodesic,
        minkowski_antipodal = minkowski_antipodal
    )))
    softclamp = float(default(softclamp_value, 0.))
    mask_u8, is_full_mask, mask_strides, row_alive = normalize_flash_mask(
        key_mask, attn_mask, batch, heads, q_len, k_len, q.device, causal = causal, window_size = window
    )

    if has_talking:
        assert not exists(rel_proj_pos_bias), 'mps_flash_attention does not support rel_proj_pos_bias with talking heads'
        assert not exists(dual_rotary_pos_emb) and not exists(dual_polar_pos_emb), 'mps_flash_attention does not support dual positional embeddings with talking heads'

        q, k, _ = apply_pos_emb_fallback(q, k, None, rotary_pos_emb, context_rotary_pos_emb, polar_pos_emb, None, pos_emb_prefix_kv)
        assert q.shape[-1] <= 256, f'polar talking heads requires 2 * dim_qk <= 256, got {q.shape[-1]}'

        if not needs_autograd(q, k, v, sink_logits, pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads, curv_in):
            out = launch_talking_heads_forward(
                q, k, v, mask_u8, is_full_mask, mask_strides, sink_logits,
                pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads,
                causal, attn_scale, softclamp, window, gqa_mod_layout, score, cog
            )[3]
        else:
            out = MPSTalkingHeadsFlashAttention.apply(
                q, k, v, mask_u8, is_full_mask, mask_strides, sink_logits,
                pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads, curv_in,
                causal, attn_scale, softclamp, window, gqa_mod_layout, score, cog, grad_masks
            )[0]

        if exists(row_alive) and (exists(post_talking_heads) or exists(pre_scale_post_talking_heads)):
            out = out * row_alive

        return out

    assert not (exists(dual_polar_pos_emb) and exists(rel_pos_emb_max_past) and dim_qk > 128), (
        f'mps_flash_attention with dual_polar_pos_emb and rel_pos_emb_max_past requires dim_qk <= 128, got {dim_qk}'
    )
    pos = prepare_pos_emb(
        rotary_pos_emb, context_rotary_pos_emb, polar_pos_emb, rel_proj_pos_bias,
        batch, heads, q_len, k_len, dim_qk, round_up_multiple(dim_qk, 8), pos_emb_prefix_kv, q.device,
        dual_rotary_pos_emb = dual_rotary_pos_emb,
        dual_polar_pos_emb = dual_polar_pos_emb,
        rel_pos_emb_max_past = rel_pos_emb_max_past,
        finalize = ensure_aligned
    )

    if not needs_autograd(q, k, v, sink_logits, polar_bias, polar_inter_bias, rel_w, rel_bank, curv_in):
        return launch_flash_forward(
            q, k, v, mask_u8, is_full_mask, mask_strides, sink_logits,
            causal, attn_scale, softclamp, window, gqa_mod_layout, pos, score, cog
        )[3]

    return MPSFlashAttention.apply(
        q, k, v, sink_logits, polar_bias, polar_inter_bias, rel_w, rel_bank, curv_in,
        mask_u8, is_full_mask, mask_strides,
        causal, attn_scale, softclamp, window, gqa_mod_layout, pos, score, cog, grad_masks
    )[0]

# lucid preconditioner (metal / mps, zero O(N^2) hbm, head_dim <= 128)

def build_lucid_precond_metal_source(spec: LucidSpec, block_t: int, solve_threads: int, bwd_dk_block: int, bwd_dk_threads: int) -> str:
    msl_type, _ = DTYPE_TO_MSL[spec.dtype]
    dk_stride = spec.dim_k_pad + 4
    dv_stride = spec.dim_v_pad + 4
    d_max_stride = max(dk_stride, dv_stride)

    return f"""{MSL_PRELUDE}
typedef {msl_type} T;

constant constexpr uint BT = {block_t}, NTH = {solve_threads};
constant constexpr uint BT_DK = {bwd_dk_block}, NTH_DK = {bwd_dk_threads};
constant constexpr uint DK_PAD = {spec.dim_k_pad}, DK_STRIDE = {dk_stride}, DK_BLK = {spec.dim_k_pad // 8};
constant constexpr uint DV_PAD = {spec.dim_v_pad}, DV_STRIDE = {dv_stride}, DV_BLK = {spec.dim_v_pad // 8};
constant constexpr uint D_MAX_STRIDE = {d_max_stride};
constant constexpr bool HAS_BETA = {msl_bool(spec.has_beta)}, HAS_KEY_MASK = {msl_bool(spec.has_key_mask)};

template <uint ROWS, uint TG, bool MASKED, uint DPAD, uint DSTRIDE, typename SrcT>
inline void load_f32_tile(
    device const SrcT* src, device const uchar* key_mask, threadgroup float* dst,
    int base_row, int chunk_end, int D, uint tid
) {{
    for (uint idx = tid; idx < ROWS * DPAD; idx += TG) {{
        uint r = idx / DPAD, d = idx - r * DPAD;
        int gr = base_row + (int)r;
        bool valid = (gr < chunk_end && (int)d < D) && (!MASKED || !HAS_KEY_MASK || key_mask[gr] != 0);
        dst[r * DSTRIDE + d] = valid ? float(src[long(gr) * D + d]) : 0.0f;
    }}
}}

template <uint ROWS>
inline void load_beta_and_mask(
    device const T* beta_head, device const uchar* mask_ptr,
    threadgroup float* beta_smem, threadgroup uchar* mask_smem,
    int base_row, int chunk_end, uint tid, bool load_beta
) {{
    if (tid < ROWS) {{
        int g = base_row + (int)tid;
        if (load_beta) beta_smem[tid] = (HAS_BETA && g < chunk_end) ? float(beta_head[g]) : 1.0f;
        if (HAS_KEY_MASK) mask_smem[tid] = (g < chunk_end) ? mask_ptr[g] : 0;
    }}
}}

template <uint DBLK, uint DSTRIDE>
inline void load_sg_f32(thread simdgroup_float8x8 dst[DBLK], threadgroup float* src, uint sg) {{
    #pragma unroll
    for (uint db = 0; db < DBLK; ++db) simdgroup_load(dst[db], src + (sg * 8u) * DSTRIDE + db * 8u, DSTRIDE);
}}

template <uint DBLK, uint DSTRIDE>
inline void store_sg_f32(thread const simdgroup_float8x8 src[DBLK], threadgroup float* dst, uint sg) {{
    #pragma unroll
    for (uint db = 0; db < DBLK; ++db) simdgroup_store(src[db], dst + (sg * 8u) * DSTRIDE + db * 8u, DSTRIDE);
}}

template <uint ROWS, uint DBLK, uint DSTRIDE>
inline void mma_f32_nt(threadgroup float* a, threadgroup float* b, threadgroup float* out, uint sg) {{
    for (uint jb = 0; jb < ROWS; jb += 8u) {{
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint db = 0; db < DBLK; ++db) {{
            simdgroup_float8x8 a_frag, b_frag;
            simdgroup_load(a_frag, a + (sg * 8u) * DSTRIDE + db * 8u, DSTRIDE);
            simdgroup_load(b_frag, b + jb * DSTRIDE + db * 8u, DSTRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a_frag, b_frag, acc);
        }}
        simdgroup_store(acc, out + (sg * 8u) * ROWS + jb, ROWS);
    }}
}}

template <uint ROWS, uint DBLK, uint DSTRIDE>
inline void mma_f32_nn_acc(threadgroup float* weights, threadgroup float* b, thread simdgroup_float8x8 acc[DBLK], uint sg) {{
    for (uint jb = 0; jb < ROWS; jb += 8u) {{
        simdgroup_float8x8 w_frag;
        simdgroup_load(w_frag, weights + (sg * 8u) * ROWS + jb, ROWS);
        #pragma unroll
        for (uint db = 0; db < DBLK; ++db) {{
            simdgroup_float8x8 b_frag;
            simdgroup_load(b_frag, b + jb * DSTRIDE + db * 8u, DSTRIDE);
            simdgroup_multiply_accumulate(acc[db], w_frag, b_frag, acc[db]);
        }}
    }}
}}

// rowwise rmsnorm of keys + saved inverse rms for fused backward vjp

kernel void lucid_rmsnorm_k(
    device const T* K [[buffer(0)]], device float* K_rn_out [[buffer(1)]], device float* inv_rms_out [[buffer(2)]],
    constant uint& N [[buffer(3)]], constant uint& D [[buffer(4)]], constant uint& H_kv [[buffer(5)]], constant float& eps [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {{
    if (tg.x >= N) return;

    const ulong row_idx = (ulong)(tg.z * H_kv + tg.y) * N + tg.x;
    device const T* k_row = K + row_idx * D;
    device float* k_norm_row = K_rn_out + row_idx * D;

    float sum_sq = 0.0f;
    for (uint d = lane; d < D; d += 32u) {{
        float val = float(k_row[d]);
        sum_sq += val * val;
    }}

    const float inv_rms_val = rsqrt(simd_sum(sum_sq) / float(D) + eps);
    if (lane == 0u) inv_rms_out[row_idx] = inv_rms_val;
    for (uint d = lane; d < D; d += 32u) k_norm_row[d] = float(k_row[d]) * inv_rms_val;
}}

// unified lower (P @ Y = diag(beta) V) & upper (P^T @ dV_tilde = dY) in-sram fp32 triangular solver

struct LucidSolveSmem {{
    float k_row[BT * DK_STRIDE], scratch[BT * D_MAX_STRIDE], rhs[BT * DV_STRIDE], weights[BT * BT], beta[BT];
    uchar mask_i[HAS_KEY_MASK ? BT : 1], mask_j[HAS_KEY_MASK ? BT : 1];
}};

template <bool UPPER>
inline void lucid_tril_solve_impl(
    device const float* K_rn, device const T* RHS, device const T* Beta, device const uchar* key_mask, device float* Out_f32,
    uint N, uint D_K, uint D_V, uint H_kv, uint chunk_len, float scale_log2, float diag_shift_log2,
    uint3 tg, uint tid, uint sg, threadgroup LucidSolveSmem& smem
) {{
    const int chunk_start = int(tg.x * chunk_len);
    const int chunk_end = min((int)N, chunk_start + (int)chunk_len);
    if (chunk_start >= (int)N) return;

    const ulong head_off = (ulong)(tg.z * H_kv + tg.y) * N;
    device const float* k_head = K_rn + head_off * D_K;
    device const T* rhs_head = RHS + head_off * D_V;
    device const T* beta_head = Beta + head_off;
    device const uchar* mask_ptr = key_mask + (HAS_KEY_MASK ? (ulong)tg.z * N : 0);
    device float* out_head = Out_f32 + head_off * D_V;

    const int num_blocks = (chunk_end - chunk_start + (int)BT - 1) / (int)BT;

    for (int step = 0; step < num_blocks; ++step) {{
        const int block_i = UPPER ? (num_blocks - 1 - step) : step;
        const int row_start = chunk_start + block_i * (int)BT;

        load_f32_tile<BT, NTH, false, DK_PAD, DK_STRIDE>(k_head, mask_ptr, smem.k_row, row_start, chunk_end, (int)D_K, tid);
        load_f32_tile<BT, NTH, true, DV_PAD, DV_STRIDE>(rhs_head, mask_ptr, smem.rhs, row_start, chunk_end, (int)D_V, tid);
        load_beta_and_mask<BT>(beta_head, mask_ptr, smem.beta, smem.mask_i, row_start, chunk_end, tid, !UPPER);
        SYNC();

        if (!UPPER && HAS_BETA) {{
            for (uint idx = tid; idx < BT * DV_PAD; idx += NTH) {{
                uint r = idx / DV_PAD, d = idx - r * DV_PAD;
                smem.rhs[r * DV_STRIDE + d] *= smem.beta[r];
            }}
            SYNC();
        }}

        simdgroup_float8x8 rhs_acc[DV_BLK];
        load_sg_f32<DV_BLK, DV_STRIDE>(rhs_acc, smem.rhs, sg);

        const int j_lo = UPPER ? (block_i + 1) : 0;
        const int j_hi = UPPER ? num_blocks : block_i;

        for (int block_j = j_lo; block_j < j_hi; ++block_j) {{
            const int col_start = chunk_start + block_j * (int)BT;
            load_f32_tile<BT, NTH, false, DK_PAD, DK_STRIDE>(k_head, mask_ptr, smem.scratch, col_start, chunk_end, (int)D_K, tid);
            load_beta_and_mask<BT>(beta_head, mask_ptr, smem.beta, smem.mask_j, col_start, chunk_end, tid, UPPER);
            SYNC();

            mma_f32_nt<BT, DK_BLK, DK_STRIDE>(smem.k_row, smem.scratch, smem.weights, sg);
            SYNC();

            for (uint idx = tid; idx < BT * BT; idx += NTH) {{
                uint r = idx / BT, c = idx - r * BT;
                bool valid = (row_start + (int)r < chunk_end) && (col_start + (int)c < chunk_end)
                    && (!HAS_KEY_MASK || (smem.mask_i[r] != 0 && smem.mask_j[c] != 0));
                smem.weights[idx] = valid ? (-smem.beta[UPPER ? c : r] * fast::exp2(fma(smem.weights[idx], scale_log2, -diag_shift_log2))) : 0.0f;
            }}

            load_f32_tile<BT, NTH, false, DV_PAD, DV_STRIDE>(out_head, mask_ptr, smem.scratch, col_start, chunk_end, (int)D_V, tid);
            SYNC();
            mma_f32_nn_acc<BT, DV_BLK, DV_STRIDE>(smem.weights, smem.scratch, rhs_acc, sg);
            SYNC();
        }}

        store_sg_f32<DV_BLK, DV_STRIDE>(rhs_acc, smem.rhs, sg);
        if (UPPER) load_beta_and_mask<BT>(beta_head, mask_ptr, smem.beta, smem.mask_i, row_start, chunk_end, tid, true);
        mma_f32_nt<BT, DK_BLK, DK_STRIDE>(smem.k_row, smem.k_row, smem.weights, sg);
        SYNC();

        for (uint idx = tid; idx < BT * BT; idx += NTH) {{
            uint r = idx / BT, c = idx - r * BT;
            bool valid = (UPPER ? (c > r) : (r > c)) && (row_start + (int)r < chunk_end) && (row_start + (int)c < chunk_end)
                && (!HAS_KEY_MASK || (smem.mask_i[r] != 0 && smem.mask_i[c] != 0));
            smem.weights[idx] = valid ? (smem.beta[UPPER ? c : r] * fast::exp2(fma(smem.weights[idx], scale_log2, -diag_shift_log2))) : 0.0f;
        }}
        SYNC();

        const int valid_rows = min((int)BT, chunk_end - row_start);

        for (int s = 1; s < valid_rows; ++s) {{
            int r = UPPER ? (valid_rows - 1 - s) : s;
            int c_lo = UPPER ? (r + 1) : 0;
            int c_hi = UPPER ? valid_rows : r;

            for (uint d = tid; d < D_V; d += NTH) {{
                float acc = smem.rhs[r * DV_STRIDE + d];
                for (int c = c_lo; c < c_hi; ++c) acc -= smem.weights[r * BT + c] * smem.rhs[c * DV_STRIDE + d];
                smem.rhs[r * DV_STRIDE + d] = acc;
            }}
            SYNC();
        }}

        for (uint idx = tid; idx < BT * DV_PAD; idx += NTH) {{
            uint r = idx / DV_PAD, d = idx - r * DV_PAD;
            int gr = row_start + (int)r;
            if (gr < chunk_end && d < D_V) out_head[long(gr) * D_V + d] = smem.rhs[r * DV_STRIDE + d];
        }}
        SYNC();
    }}
}}

kernel void lucid_tril_solve_fwd(
    device const float* K_rn [[buffer(0)]], device const T* RHS [[buffer(1)]], device const T* Beta [[buffer(2)]],
    device const uchar* key_mask [[buffer(3)]], device float* Out_f32 [[buffer(4)]],
    constant uint& N [[buffer(5)]], constant uint& D_K [[buffer(6)]], constant uint& D_V [[buffer(7)]], constant uint& H_kv [[buffer(8)]],
    constant uint& chunk_len [[buffer(9)]], constant float& scale_log2 [[buffer(10)]], constant float& diag_shift_log2 [[buffer(11)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {{
    threadgroup LucidSolveSmem smem;
    lucid_tril_solve_impl<false>(K_rn, RHS, Beta, key_mask, Out_f32, N, D_K, D_V, H_kv, chunk_len, scale_log2, diag_shift_log2, tg, tid, sg, smem);
}}

kernel void lucid_tril_solve_bwd_dv(
    device const float* K_rn [[buffer(0)]], device const T* RHS [[buffer(1)]], device const T* Beta [[buffer(2)]],
    device const uchar* key_mask [[buffer(3)]], device float* Out_f32 [[buffer(4)]],
    constant uint& N [[buffer(5)]], constant uint& D_K [[buffer(6)]], constant uint& D_V [[buffer(7)]], constant uint& H_kv [[buffer(8)]],
    constant uint& chunk_len [[buffer(9)]], constant float& scale_log2 [[buffer(10)]], constant float& diag_shift_log2 [[buffer(11)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {{
    threadgroup LucidSolveSmem smem;
    lucid_tril_solve_impl<true>(K_rn, RHS, Beta, key_mask, Out_f32, N, D_K, D_V, H_kv, chunk_len, scale_log2, diag_shift_log2, tg, tid, sg, smem);
}}

// backward dK + dBeta_offdiag with fused rmsnorm vjp (parallel across every row block)

kernel void lucid_tril_solve_bwd_dk(
    device const float* K_rn [[buffer(0)]], device const float* inv_rms [[buffer(1)]],
    device const float* Y_f32 [[buffer(2)]], device const float* dV_tilde_f32 [[buffer(3)]], device const T* Beta [[buffer(4)]],
    device const uchar* key_mask [[buffer(5)]], device T* dK_out [[buffer(6)]], device float* dBeta_out [[buffer(7)]],
    constant uint& N [[buffer(8)]], constant uint& D_K [[buffer(9)]], constant uint& D_V [[buffer(10)]], constant uint& H_kv [[buffer(11)]],
    constant uint& chunk_len [[buffer(12)]], constant float& scale [[buffer(13)]],
    constant float& scale_log2 [[buffer(14)]], constant float& diag_shift_log2 [[buffer(15)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {{
    const uint blocks_per_chunk = (chunk_len + BT_DK - 1u) / BT_DK;
    const uint chunk_id = tg.x / blocks_per_chunk;
    const int chunk_start = int(chunk_id * chunk_len);
    const int chunk_end = min((int)N, chunk_start + (int)chunk_len);
    const int row_start = chunk_start + int((tg.x - chunk_id * blocks_per_chunk) * BT_DK);
    if (row_start >= chunk_end) return;

    const ulong head_off = (ulong)(tg.z * H_kv + tg.y) * N;
    device const float* k_head = K_rn + head_off * D_K;
    device const float* inv_rms_head = inv_rms + head_off;
    device const float* y_head = Y_f32 + head_off * D_V;
    device const float* dv_head = dV_tilde_f32 + head_off * D_V;
    device const T* beta_head = Beta + head_off;
    device const uchar* mask_ptr = key_mask + (HAS_KEY_MASK ? (ulong)tg.z * N : 0);
    device T* dk_head = dK_out + head_off * D_K;
    device float* dbeta_head = dBeta_out + head_off;

    threadgroup float smem_k[BT_DK * DK_STRIDE], smem_row[BT_DK * D_MAX_STRIDE], smem_col[BT_DK * D_MAX_STRIDE];
    threadgroup float smem_exp[BT_DK * BT_DK], smem_w[BT_DK * BT_DK], beta_i[BT_DK], beta_j[BT_DK], smem_dbeta[BT_DK];
    threadgroup uchar mask_i[HAS_KEY_MASK ? BT_DK : 1], mask_j[HAS_KEY_MASK ? BT_DK : 1];

    load_f32_tile<BT_DK, NTH_DK, false, DK_PAD, DK_STRIDE>(k_head, mask_ptr, smem_k, row_start, chunk_end, (int)D_K, tid);
    load_beta_and_mask<BT_DK>(beta_head, mask_ptr, beta_i, mask_i, row_start, chunk_end, tid, true);
    if (tid < BT_DK) smem_dbeta[tid] = 0.0f;
    SYNC();

    simdgroup_float8x8 dk_acc[DK_BLK];
    #pragma unroll
    for (uint db = 0; db < DK_BLK; ++db) dk_acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // phase 0: lower triangle rows (gi > gj); phase 1: upper transpose columns (gj > gi)

    for (int phase = 0; phase < 2; ++phase) {{
        const bool upper = (phase == 1);
        load_f32_tile<BT_DK, NTH_DK, false, DV_PAD, DV_STRIDE>(upper ? y_head : dv_head, mask_ptr, smem_row, row_start, chunk_end, (int)D_V, tid);
        SYNC();

        const int j_lo = upper ? row_start : chunk_start;
        const int j_hi = upper ? chunk_end : (row_start + 1);

        for (int col_start = j_lo; col_start < j_hi; col_start += BT_DK) {{
            load_f32_tile<BT_DK, NTH_DK, false, DV_PAD, DV_STRIDE>(upper ? dv_head : y_head, mask_ptr, smem_col, col_start, chunk_end, (int)D_V, tid);
            load_beta_and_mask<BT_DK>(beta_head, mask_ptr, beta_j, mask_j, col_start, chunk_end, tid, upper);
            SYNC();
            mma_f32_nt<BT_DK, DV_BLK, DV_STRIDE>(smem_row, smem_col, smem_w, sg);
            SYNC();

            load_f32_tile<BT_DK, NTH_DK, false, DK_PAD, DK_STRIDE>(k_head, mask_ptr, smem_col, col_start, chunk_end, (int)D_K, tid);
            SYNC();
            mma_f32_nt<BT_DK, DK_BLK, DK_STRIDE>(smem_k, smem_col, smem_exp, sg);
            SYNC();

            for (uint idx = tid; idx < BT_DK * BT_DK; idx += NTH_DK) {{
                uint r = idx / BT_DK, c = idx - r * BT_DK;
                int gi = row_start + (int)r, gj = col_start + (int)c;
                bool valid = (gi < chunk_end && gj < chunk_end && (upper ? (gj > gi) : (gi > gj)))
                    && (!HAS_KEY_MASK || (mask_i[r] != 0 && mask_j[c] != 0));
                float dp_exp = valid ? (-smem_w[idx] * fast::exp2(fma(smem_exp[idx], scale_log2, -diag_shift_log2))) : 0.0f;
                smem_exp[idx] = dp_exp;
                smem_w[idx] = dp_exp * (upper ? beta_j[c] : beta_i[r]);
            }}
            SYNC();

            if (!upper && HAS_BETA && tid < BT_DK) {{
                float row_sum = 0.0f;
                for (uint c = 0; c < BT_DK; ++c) row_sum += smem_exp[tid * BT_DK + c];
                smem_dbeta[tid] += row_sum;
            }}
            mma_f32_nn_acc<BT_DK, DK_BLK, DK_STRIDE>(smem_w, smem_col, dk_acc, sg);
            SYNC();
        }}
    }}

    store_sg_f32<DK_BLK, DK_STRIDE>(dk_acc, smem_row, sg);
    SYNC();

    const int valid_rows = min((int)BT_DK, chunk_end - row_start);

    for (int r = (int)sg; r < valid_rows; r += (NTH_DK / 32)) {{
        const int gr = row_start + r;
        const float inv_rms_val = inv_rms_head[gr];

        float dot_uk = 0.0f;
        for (uint d = lane; d < D_K; d += 32u)
            dot_uk += (smem_row[r * DK_STRIDE + d] * scale) * smem_k[r * DK_STRIDE + d];
        dot_uk = simd_sum(dot_uk) / float(D_K);

        for (uint d = lane; d < D_K; d += 32u)
            dk_head[long(gr) * D_K + d] = T(inv_rms_val * (smem_row[r * DK_STRIDE + d] * scale - dot_uk * smem_k[r * DK_STRIDE + d]));
    }}

    if (HAS_BETA && (int)tid < valid_rows)
        dbeta_head[row_start + (int)tid] = smem_dbeta[tid];
}}
"""

@lru_cache(maxsize = 64)
def compile_lucid_kernels(spec: LucidSpec) -> LucidKernels:
    assert divisible_by(spec.dim_k_pad, 8) and 8 <= spec.dim_k_pad <= 128
    assert divisible_by(spec.dim_v_pad, 8) and 8 <= spec.dim_v_pad <= 128

    block_t = 32 if max(spec.dim_k_pad, spec.dim_v_pad) <= 64 else 16
    solve_threads = (block_t // 8) * 32
    bwd_dk_block, bwd_dk_threads = 16, 64

    return LucidKernels(
        lib = torch.mps.compile_shader(build_lucid_precond_metal_source(spec, block_t, solve_threads, bwd_dk_block, bwd_dk_threads)),
        solve_threads = solve_threads,
        bwd_dk_block = bwd_dk_block,
        bwd_dk_threads = bwd_dk_threads
    )

def launch_lucid_precond_forward(
    k: Tensor, v: Tensor, beta: Tensor | None, key_mask: Tensor | None,
    scale: float, chunk_size: int | None, eps: float
):
    with raw_kernel_context():
        k, v = unwrap_primal(k).contiguous(), unwrap_primal(v).contiguous()
        beta = unwrap_optional_primal(beta)
        key_mask = unwrap_optional_primal(key_mask)
        batch, kv_heads, seq_len, dim_k = shape(k, 'b hkv n d')
        dim_v = size(v, 'b hkv n [dv]', b = batch, hkv = kv_heads, n = seq_len)
        has_beta = exists(beta)

        if has_beta:
            assert beta.device.type == 'mps'
            shape(beta, 'b hkv n', b = batch, hkv = kv_heads, n = seq_len)

        beta_buf = beta.to(k.dtype).contiguous() if has_beta else k.new_empty(1)
        key_mask_u8 = normalize_flash_mask(key_mask, None, batch, 1, 1, seq_len, k.device)[0]
        dummy_u8 = dummy_buffers(k.device)[0]

        spec = LucidSpec(
            dtype = k.dtype,
            dim_k_pad = round_up_multiple(dim_k, 8),
            dim_v_pad = round_up_multiple(dim_v, 8),
            has_beta = has_beta,
            has_key_mask = exists(key_mask_u8)
        )
        kernels = compile_lucid_kernels(spec)

        chunk_len = seq_len if (not exists(chunk_size) or chunk_size >= seq_len) else int(chunk_size)
        assert chunk_len > 0

        k_norm = torch.empty((batch, kv_heads, seq_len, dim_k), dtype = torch.float32, device = k.device)
        inv_rms = torch.empty((batch, kv_heads, seq_len), dtype = torch.float32, device = k.device)
        precond_f32 = torch.empty((batch, kv_heads, seq_len, dim_v), dtype = torch.float32, device = k.device)

        kernels.lib.lucid_rmsnorm_k(
            k, k_norm, inv_rms, seq_len, dim_k, kv_heads, float(eps),
            threads = (seq_len * 32, kv_heads, batch), group_size = (32, 1, 1)
        )
        kernels.lib.lucid_tril_solve_fwd(
            k_norm, v, beta_buf, default(key_mask_u8, dummy_u8), precond_f32,
            seq_len, dim_k, dim_v, kv_heads, chunk_len, float(scale) * LOG2E, (float(dim_k) * float(scale)) * LOG2E,
            threads = (ceil_div(seq_len, chunk_len) * kernels.solve_threads, kv_heads, batch),
            group_size = (kernels.solve_threads, 1, 1)
        )

        return k_norm, inv_rms, precond_f32, v, beta_buf, key_mask_u8, chunk_len, spec

def _run_mps_lucid_bwd(
    k_norm: Tensor, inv_rms: Tensor, precond_f32: Tensor,
    v_saved: Tensor | None, beta_buf: Tensor, key_mask_u8: Tensor | None,
    grad_precond: Tensor, spec: LucidSpec, scale: float, chunk_len: int,
    v_dtype: torch.dtype, beta_dtype: torch.dtype,
    need_k: bool, need_v: bool, need_beta: bool
):
    with raw_kernel_context():
        k_norm, inv_rms, precond_f32, beta_buf, grad_precond = (
            unwrap_primal(t) for t in (k_norm, inv_rms, precond_f32, beta_buf, grad_precond)
        )
        v_saved, key_mask_u8 = unwrap_optional_primal(v_saved), unwrap_optional_primal(key_mask_u8)
        grad_precond = grad_precond.contiguous().to(v_dtype)
        batch, kv_heads, seq_len, dim_k = shape(k_norm, 'b hkv n dk')
        dim_v = size(precond_f32, 'b hkv n [dv]')

        kernels = compile_lucid_kernels(spec)
        dummy_u8, dummy_f32 = dummy_buffers(precond_f32.device)
        mask_buf = default(key_mask_u8, dummy_u8)
        scale_log2, diag_shift_log2 = scale * LOG2E, (float(dim_k) * scale) * LOG2E

        grad_v_tilde_f32 = torch.empty((batch, kv_heads, seq_len, dim_v), dtype = torch.float32, device = precond_f32.device)
        kernels.lib.lucid_tril_solve_bwd_dv(
            k_norm, grad_precond, beta_buf, mask_buf, grad_v_tilde_f32,
            seq_len, dim_k, dim_v, kv_heads, chunk_len, scale_log2, diag_shift_log2,
            threads = (ceil_div(seq_len, chunk_len) * kernels.solve_threads, kv_heads, batch),
            group_size = (kernels.solve_threads, 1, 1)
        )

        if need_v:
            grad_v_f32 = grad_v_tilde_f32 * rearrange(beta_buf.float(), 'b h n -> b h n 1') if spec.has_beta else grad_v_tilde_f32
            grad_v_out = cast_tensor(grad_v_f32, dtype = v_dtype)
        else:
            grad_v_out = None

        do_beta = spec.has_beta and need_beta
        if not (need_k or do_beta):
            return None, grad_v_out, None, grad_v_tilde_f32

        grad_k_buf = torch.empty((batch, kv_heads, seq_len, dim_k), dtype = v_dtype, device = precond_f32.device)
        grad_beta_buf = (
            torch.empty((batch, kv_heads, seq_len), dtype = torch.float32, device = precond_f32.device)
            if spec.has_beta else dummy_f32
        )
        num_bwd_blocks = ceil_div(seq_len, chunk_len) * ceil_div(chunk_len, kernels.bwd_dk_block)

        kernels.lib.lucid_tril_solve_bwd_dk(
            k_norm, inv_rms, precond_f32, grad_v_tilde_f32, beta_buf, mask_buf, grad_k_buf, grad_beta_buf,
            seq_len, dim_k, dim_v, kv_heads, chunk_len, scale, scale_log2, diag_shift_log2,
            threads = (num_bwd_blocks * kernels.bwd_dk_threads, kv_heads, batch),
            group_size = (kernels.bwd_dk_threads, 1, 1)
        )

        grad_beta_out = None
        if do_beta:
            grad_beta_f32 = grad_beta_buf + (grad_v_tilde_f32 * v_saved.float()).sum(dim = -1)
            grad_beta_out = grad_beta_f32.to(beta_dtype)

        return (grad_k_buf if need_k else None), grad_v_out, grad_beta_out, grad_v_tilde_f32

class MPSLucidPreconditionJVP(torch.autograd.Function):
    @staticmethod
    def forward(k, v, beta, t_k, t_v, t_beta, k_norm, inv_rms, precond_f32, beta_buf, key_mask_u8, spec, params):
        from x_transformers.attend.mps_flash_ad import launch_mps_lucid_jvp

        scale, chunk_len, v_dtype, beta_dtype = params
        t_y, t_k_norm, alpha_k = launch_mps_lucid_jvp(
            k_norm, inv_rms, precond_f32, v.contiguous() if spec.has_beta else None, beta_buf, key_mask_u8,
            t_k, t_v, t_beta, spec, scale, chunk_len
        )
        return cast_tensor(t_y, dtype = v_dtype), t_y.detach(), detach_optional(t_k_norm), detach_optional(alpha_k)

    @staticmethod
    def setup_context(ctx, inputs, output):
        k, v, beta, t_k, t_v, t_beta, k_norm, inv_rms, precond_f32, beta_buf, key_mask_u8, spec, params = inputs
        _, t_y_f32, t_k_norm, alpha_k = output
        ctx.mark_non_differentiable(*filter(exists, (t_y_f32, t_k_norm, alpha_k)))
        ctx.save_for_backward(k, v, beta, t_k, t_v, t_beta, k_norm, inv_rms, precond_f32, beta_buf, key_mask_u8, t_y_f32, t_k_norm, alpha_k)
        ctx.spec = spec
        ctx.params = params

    @staticmethod
    def backward(ctx, grad_t_y, *_):
        from x_transformers.attend.mps_flash_ad import launch_mps_lucid_hvp

        k, v, beta, t_k, t_v, t_beta, k_norm, inv_rms, precond_f32, beta_buf, key_mask_u8, t_y_f32, t_k_norm, alpha_k = ctx.saved_tensors
        spec = ctx.spec
        scale, chunk_len, v_dtype, beta_dtype = ctx.params
        need_k, need_v, need_beta, need_tk, need_tv, need_tb = ctx.needs_input_grad[:6]

        v_k, v_v, v_beta, grad_v_tilde_f32 = _run_mps_lucid_bwd(
            k_norm, inv_rms, precond_f32, v.contiguous() if spec.has_beta else None, beta_buf, key_mask_u8,
            grad_t_y, spec, scale, chunk_len, v_dtype, beta_dtype,
            need_tk and exists(t_k), need_tv and exists(t_v), need_tb and exists(t_beta)
        )
        h_k, h_v, h_beta = launch_mps_lucid_hvp(
            k_norm, inv_rms, precond_f32, grad_v_tilde_f32,
            v.contiguous() if spec.has_beta else None, beta_buf, key_mask_u8,
            t_k, t_v, t_beta, t_y_f32, t_k_norm, alpha_k,
            spec, scale, chunk_len, v_dtype, beta_dtype,
            need_k, need_v, need_beta
        )
        return h_k, h_v, h_beta, v_k, v_v, v_beta, None, None, None, None, None, None, None

class MPSLucidPreconditionBwd(torch.autograd.Function):
    @staticmethod
    def forward(k, v, beta, grad_precond, k_norm, inv_rms, precond_f32, beta_buf, key_mask_u8, spec, params, need_flags):
        scale, chunk_len, v_dtype, beta_dtype = params
        need_k, need_v, need_beta = need_flags
        gk, gv, gb, grad_v_tilde_f32 = _run_mps_lucid_bwd(
            k_norm, inv_rms, precond_f32, v.contiguous() if spec.has_beta else None, beta_buf, key_mask_u8,
            grad_precond, spec, scale, chunk_len, v_dtype, beta_dtype,
            need_k, need_v, need_beta
        )
        return gk, gv, gb, grad_v_tilde_f32.detach()

    @staticmethod
    def setup_context(ctx, inputs, output):
        k, v, beta, grad_precond, k_norm, inv_rms, precond_f32, beta_buf, key_mask_u8, spec, params, need_flags = inputs
        _, _, _, grad_v_tilde_f32 = output
        ctx.mark_non_differentiable(grad_v_tilde_f32)
        saved = (k, v, beta, grad_precond, k_norm, inv_rms, precond_f32, beta_buf, key_mask_u8, grad_v_tilde_f32)
        ctx.save_for_backward(*saved)
        ctx.save_for_forward(*saved)
        ctx.spec = spec
        ctx.params = params
        ctx.need_flags = need_flags

    @staticmethod
    def backward(ctx, ddk, ddv, ddb, _):
        from x_transformers.attend.mps_flash_ad import launch_mps_lucid_hvp, launch_mps_lucid_jvp

        k, v, beta, grad_precond, k_norm, inv_rms, precond_f32, beta_buf, key_mask_u8, grad_v_tilde_f32 = ctx.saved_tensors
        spec = ctx.spec
        scale, chunk_len, v_dtype, beta_dtype = ctx.params
        need_k, need_v, need_beta, need_g = ctx.needs_input_grad[:4]

        t_y, t_k_norm, alpha_k = launch_mps_lucid_jvp(
            k_norm, inv_rms, precond_f32, v.contiguous() if spec.has_beta else None, beta_buf, key_mask_u8,
            ddk, ddv, ddb, spec, scale, chunk_len
        )
        h_k, h_v, h_beta = launch_mps_lucid_hvp(
            k_norm, inv_rms, precond_f32, grad_v_tilde_f32,
            v.contiguous() if spec.has_beta else None, beta_buf, key_mask_u8,
            ddk, ddv, ddb, t_y, t_k_norm, alpha_k,
            spec, scale, chunk_len, v_dtype, beta_dtype,
            need_k, need_v, need_beta
        )
        grad_g = cast_tensor(t_y, dtype = grad_precond.dtype) if need_g else None
        return h_k, h_v, h_beta, grad_g, None, None, None, None, None, None, None, None

    @staticmethod
    def jvp(ctx, tk, tv, tb, tg, *_):
        from x_transformers.attend.mps_flash_ad import launch_mps_lucid_hvp, launch_mps_lucid_jvp

        k, v, beta, grad_precond, k_norm, inv_rms, precond_f32, beta_buf, key_mask_u8, grad_v_tilde_f32 = ctx.saved_for_forward
        spec = ctx.spec
        scale, chunk_len, v_dtype, beta_dtype = ctx.params
        need_k, need_v, need_beta = ctx.need_flags

        h_k = h_v = h_beta = None
        if exists(tk) or exists(tv) or exists(tb):
            t_y, t_k_norm, alpha_k = launch_mps_lucid_jvp(
                k_norm, inv_rms, precond_f32, v.contiguous() if spec.has_beta else None, beta_buf, key_mask_u8,
                tk, tv, tb, spec, scale, chunk_len
            )
            h_k, h_v, h_beta = launch_mps_lucid_hvp(
                k_norm, inv_rms, precond_f32, grad_v_tilde_f32,
                v.contiguous() if spec.has_beta else None, beta_buf, key_mask_u8,
                tk, tv, tb, t_y, t_k_norm, alpha_k,
                spec, scale, chunk_len, v_dtype, beta_dtype,
                need_k, need_v, need_beta
            )

        if exists(tg):
            v_grads = _run_mps_lucid_bwd(
                k_norm, inv_rms, precond_f32, v.contiguous() if spec.has_beta else None, beta_buf, key_mask_u8,
                tg, spec, scale, chunk_len, v_dtype, beta_dtype,
                need_k, need_v, need_beta
            )[:3]
            h_k, h_v, h_beta = (add_optional(h, v) for h, v in zip((h_k, h_v, h_beta), v_grads))

        return h_k, h_v, h_beta, None

class MPSLucidPrecondition(torch.autograd.Function):
    @staticmethod
    def forward(k, v, beta, key_mask, scale, chunk_size, eps):
        k_norm, inv_rms, precond_f32, _, beta_buf, key_mask_u8, chunk_len, _ = launch_lucid_precond_forward(
            k, v, beta, key_mask, scale, chunk_size, eps
        )
        return (
            cast_tensor(precond_f32, dtype = v.dtype),
            k_norm.detach(), inv_rms.detach(), precond_f32.detach(), beta_buf.detach(), detach_optional(key_mask_u8)
        )

    @staticmethod
    def setup_context(ctx, inputs, output):
        k, v, beta, key_mask, scale, chunk_size, eps = inputs
        _, k_norm, inv_rms, precond_f32, beta_buf, key_mask_u8 = output
        ctx.mark_non_differentiable(*filter(exists, (k_norm, inv_rms, precond_f32, beta_buf, key_mask_u8)))

        _, _, seq_len, dim_k = shape(k, 'b hkv n d')
        dim_v = v.shape[-1]
        chunk_len = seq_len if (not exists(chunk_size) or chunk_size >= seq_len) else int(chunk_size)
        spec = LucidSpec(
            dtype = k.dtype,
            dim_k_pad = round_up_multiple(dim_k, 8),
            dim_v_pad = round_up_multiple(dim_v, 8),
            has_beta = exists(beta),
            has_key_mask = exists(key_mask_u8)
        )
        saved = (k, v, beta, k_norm, inv_rms, precond_f32, beta_buf, key_mask_u8)
        ctx.save_for_backward(*saved)
        ctx.save_for_forward(*saved)
        ctx.spec = spec
        ctx.params = (float(scale), chunk_len, v.dtype, beta.dtype if exists(beta) else k.dtype)

    @staticmethod
    def jvp(ctx, t_k, t_v, t_beta, *_):
        from x_transformers.attend.mps_flash_ad import launch_mps_lucid_jvp

        k, v, beta, k_norm, inv_rms, precond_f32, beta_buf, key_mask_u8 = ctx.saved_for_forward
        spec = ctx.spec
        scale, chunk_len, v_dtype, beta_dtype = ctx.params

        if not needs_higher_order(k, v, beta, t_k, t_v, t_beta):
            t_y, _, _ = launch_mps_lucid_jvp(
                k_norm, inv_rms, precond_f32, v.contiguous() if spec.has_beta else None, beta_buf, key_mask_u8,
                t_k, t_v, t_beta, spec, scale, chunk_len
            )
            return cast_tensor(t_y, dtype = v_dtype), None, None, None, None, None

        t_out = MPSLucidPreconditionJVP.apply(
            k, v, beta, t_k, t_v, t_beta, k_norm, inv_rms, precond_f32, beta_buf, key_mask_u8, spec, ctx.params
        )[0]
        return t_out, None, None, None, None, None

    @staticmethod
    def backward(ctx, grad_precond, *_):
        k, v, beta, k_norm, inv_rms, precond_f32, beta_buf, key_mask_u8 = ctx.saved_tensors
        spec = ctx.spec
        scale, chunk_len, v_dtype, beta_dtype = ctx.params
        need_k, need_v, need_beta = ctx.needs_input_grad[:3]

        if not needs_higher_order(k, v, beta, grad_precond):
            gk, gv, gb, _ = _run_mps_lucid_bwd(
                k_norm, inv_rms, precond_f32, v.contiguous() if spec.has_beta else None, beta_buf, key_mask_u8,
                grad_precond, spec, scale, chunk_len, v_dtype, beta_dtype,
                need_k, need_v, need_beta
            )
            return gk, gv, gb, None, None, None, None

        gk, gv, gb, _ = MPSLucidPreconditionBwd.apply(
            k, v, beta, grad_precond, k_norm, inv_rms, precond_f32, beta_buf, key_mask_u8,
            spec, ctx.params, (need_k, need_v, need_beta)
        )
        return gk, gv, gb, None, None, None, None

def mps_lucid_precondition(
    k: Tensor,
    v: Tensor,
    beta: Tensor | None = None,
    scale: float | None = None,
    chunk_size: int | None = None,
    key_mask: Tensor | None = None,
    eps: float = 1e-6
) -> Tensor:
    assert_mps_flash_available()
    assert can_use_mps_lucid(k, v), 'mps_lucid_precondition expects matching 4D MPS tensors with dim_k, dim_v <= 128'

    batch, _, seq_len, head_dim = shape(k, 'b h n d')

    if batch == 0 or seq_len == 0:
        return zero_output_with_grad(tuple(v.shape), v.dtype, v.device, k, v, beta)

    scale = float(default(scale, head_dim ** -0.5))

    if not needs_autograd(k, v, beta):
        return cast_tensor(launch_lucid_precond_forward(k, v, beta, key_mask, scale, chunk_size, eps)[2], dtype = v.dtype)

    return MPSLucidPrecondition.apply(k, v, beta, key_mask, scale, chunk_size, float(eps))[0]

def mps_lucid_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    beta: Tensor | None = None,
    scale: float | None = None,
    chunk_size: int | None = None,
    key_mask: Tensor | None = None,
    attn_mask: Tensor | None = None,
    softclamp_value: float | None = None,
    sink_logits: Tensor | None = None,
    window_size: int | None = None,
    gqa_mod_layout: bool = False,
    pre_talking_heads: Tensor | None = None,
    post_talking_heads: Tensor | None = None,
    pre_scale_post_talking_heads: Tensor | None = None,
    eps: float = 1e-6,
    precond_scale: float | None = None,
    rel_proj_pos_bias: tuple[Tensor, Tensor] | None = None,
    pos_emb_prefix_kv: int = 0
) -> Tensor:
    precond_values = mps_lucid_precondition(
        k, v,
        beta = beta,
        scale = default(precond_scale, size(k, 'b h n [d]') ** -0.5),
        chunk_size = chunk_size,
        key_mask = key_mask,
        eps = eps
    )

    return mps_flash_attention(
        q, k, precond_values,
        causal = True,
        scale = default(scale, size(q, 'b h n [d]') ** -0.5),
        key_mask = key_mask,
        attn_mask = attn_mask,
        softclamp_value = softclamp_value,
        sink_logits = sink_logits,
        window_size = window_size,
        gqa_mod_layout = gqa_mod_layout,
        pre_talking_heads = pre_talking_heads,
        post_talking_heads = post_talking_heads,
        pre_scale_post_talking_heads = pre_scale_post_talking_heads,
        rel_proj_pos_bias = rel_proj_pos_bias,
        pos_emb_prefix_kv = pos_emb_prefix_kv
    )

# single-pass fused lucid flash decoding (1 kv-cache read instead of 2)

def build_lucid_decode_metal_source(spec: LucidDecodeSpec) -> str:
    msl_type, _ = DTYPE_TO_MSL[spec.dtype]
    d_per_lane = ceil_div(spec.dim_pad, 32)

    return f"""{MSL_PRELUDE}
typedef {msl_type} T;

constant constexpr uint D_PAD = {spec.dim_pad}, D_PER_LANE = {d_per_lane}, GQA_MAX = {spec.gqa_bucket};
constant constexpr bool GQA_MOD_LAYOUT = {msl_bool(spec.gqa_mod_layout)};
#define FOR_D for (uint i = 0, d = lane; i < D_PER_LANE; ++i, d += 32u)

inline uint map_kv_to_q(uint head_kv, uint g, uint H_kv, uint gqa) {{
    return GQA_MOD_LAYOUT ? (g * H_kv + head_kv) : (head_kv * gqa + g);
}}

inline void reduce4_to_global(
    thread const float val[D_PER_LANE], threadgroup float* smem_reduce, device float* dst,
    float w0, float w1, float w2, float w3, uint sg, uint lane, uint D
) {{
    FOR_D if (d < D_PAD) smem_reduce[sg * D_PAD + d] = val[i];
    SYNC();

    if (sg == 0u) {{
        FOR_D if (d < D)
            dst[d] = w0 * smem_reduce[d] + w1 * smem_reduce[D_PAD + d] + w2 * smem_reduce[2 * D_PAD + d] + w3 * smem_reduce[3 * D_PAD + d];
    }}
}}

kernel void lucid_flash_decode_split(
    device const T* Q_new [[buffer(0)]], device const T* K_new [[buffer(1)]],
    device const T* K_past [[buffer(2)]], device const T* Y_past [[buffer(3)]],
    device float* precond_partials [[buffer(4)]], device float* out_partials [[buffer(5)]],
    device float* max_partials [[buffer(6)]], device float* sum_partials [[buffer(7)]],
    constant uint& L_past [[buffer(8)]], constant uint& chunk_start [[buffer(9)]],
    constant uint& D [[buffer(10)]], constant uint& H [[buffer(11)]], constant uint& H_kv [[buffer(12)]],
    constant uint& num_splits [[buffer(13)]], constant float& attn_scale_log2 [[buffer(14)]],
    constant float& precond_scale_log2 [[buffer(15)]], constant float& inv_pscale_log2 [[buffer(16)]], constant float& eps [[buffer(17)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {{
    const uint split_id = tg.x, head_kv = tg.y, batch_idx = tg.z;
    const uint kv_head_idx = batch_idx * H_kv + head_kv, gqa = H / H_kv;
    const uint split_len = (L_past + num_splits - 1u) / num_splits;
    const uint t_start = split_id * split_len, t_end = min(L_past, t_start + split_len);

    device const T* k_new_ptr = K_new + long(kv_head_idx) * D;
    device const T* k_past_base = K_past + long(kv_head_idx) * L_past * D;
    device const T* y_past_base = Y_past + long(kv_head_idx) * L_past * D;

    float k_new_norm[D_PER_LANE], k_new_sq = 0.0f;
    FOR_D {{
        float val = (d < D) ? float(k_new_ptr[d]) : 0.0f;
        k_new_norm[i] = val;
        k_new_sq += val * val;
    }}
    const float k_new_inv_rms = rsqrt(simd_sum(k_new_sq) / float(D) + eps);
    for (uint i = 0; i < D_PER_LANE; ++i) k_new_norm[i] *= k_new_inv_rms;

    threadgroup float q_smem[GQA_MAX * D_PAD], smem_reduce[4 * D_PAD], smem_max[4], smem_sum[4];
    for (uint g = 0; g < gqa; ++g) {{
        device const T* q_ptr = Q_new + long(batch_idx * H + map_kv_to_q(head_kv, g, H_kv, gqa)) * D;
        for (uint d = tid; d < D_PAD; d += 128u) q_smem[g * D_PAD + d] = (d < D) ? float(q_ptr[d]) : 0.0f;
    }}
    SYNC();

    float precond_acc[D_PER_LANE], row_max[GQA_MAX], row_sum[GQA_MAX], row_out[GQA_MAX][D_PER_LANE];
    for (uint i = 0; i < D_PER_LANE; ++i) precond_acc[i] = 0.0f;
    for (uint g = 0; g < gqa; ++g) {{
        row_max[g] = -INFINITY;
        row_sum[g] = 0.0f;
        for (uint i = 0; i < D_PER_LANE; ++i) row_out[g][i] = 0.0f;
    }}

    // single streaming pass over past (K, Y) computing both LUCID cross-term and online softmax

    for (uint t = t_start + sg; t < t_end; t += 4u) {{
        device const T* k_past_row = k_past_base + long(t) * D;
        device const T* y_past_row = y_past_base + long(t) * D;
        const bool in_chunk = (t >= chunk_start);

        float k_val[D_PER_LANE], y_val[D_PER_LANE], k_sq = 0.0f, dot_kk = 0.0f;
        FOR_D {{
            float kv = (d < D) ? float(k_past_row[d]) : 0.0f;
            float yv = (d < D) ? float(y_past_row[d]) : 0.0f;
            k_val[i] = kv;
            y_val[i] = yv;
            if (in_chunk) {{
                k_sq += kv * kv;
                dot_kk += k_new_norm[i] * kv;
            }}
        }}

        if (in_chunk) {{
            float p_kk = fast::exp2(fma(simd_sum(dot_kk) * rsqrt(simd_sum(k_sq) / float(D) + eps), precond_scale_log2, -inv_pscale_log2));
            for (uint i = 0; i < D_PER_LANE; ++i) precond_acc[i] += p_kk * y_val[i];
        }}

        for (uint g = 0; g < gqa; ++g) {{
            float dot_qk = 0.0f;
            FOR_D if (d < D) dot_qk += q_smem[g * D_PAD + d] * k_val[i];

            float score = simd_sum(dot_qk) * attn_scale_log2;
            float new_max = max(row_max[g], score);
            float alpha = (row_max[g] == -INFINITY) ? 0.0f : fast::exp2(row_max[g] - new_max);
            float weight = fast::exp2(score - new_max);

            row_sum[g] = alpha * row_sum[g] + weight;
            row_max[g] = new_max;
            for (uint i = 0; i < D_PER_LANE; ++i) row_out[g][i] = alpha * row_out[g][i] + weight * y_val[i];
        }}
    }}

    reduce4_to_global(precond_acc, smem_reduce, precond_partials + (long(kv_head_idx) * num_splits + split_id) * D, 1.0f, 1.0f, 1.0f, 1.0f, sg, lane, D);

    for (uint g = 0; g < gqa; ++g) {{
        SYNC();
        if (lane == 0u) {{
            smem_max[sg] = row_max[g];
            smem_sum[sg] = row_sum[g];
        }}
        SYNC();

        float merged_max = max(max(smem_max[0], smem_max[1]), max(smem_max[2], smem_max[3]));
        float w[4], merged_sum = 0.0f;
        for (uint k = 0; k < 4u; ++k) {{
            w[k] = (smem_max[k] == -INFINITY) ? 0.0f : fast::exp2(smem_max[k] - merged_max);
            merged_sum += w[k] * smem_sum[k];
        }}

        uint q_head_idx = batch_idx * H + map_kv_to_q(head_kv, g, H_kv, gqa);
        if (sg == 0u && lane == 0u) {{
            max_partials[long(q_head_idx) * num_splits + split_id] = merged_max;
            sum_partials[long(q_head_idx) * num_splits + split_id] = merged_sum;
        }}
        reduce4_to_global(row_out[g], smem_reduce, out_partials + (long(q_head_idx) * num_splits + split_id) * D, w[0], w[1], w[2], w[3], sg, lane, D);
    }}
}}

kernel void lucid_flash_decode_reduce(
    device const T* Q_new [[buffer(0)]], device const T* K_new [[buffer(1)]],
    device const T* V_new [[buffer(2)]], device const T* Beta_new [[buffer(3)]],
    device const float* precond_partials [[buffer(4)]], device const float* out_partials [[buffer(5)]],
    device const float* max_partials [[buffer(6)]], device const float* sum_partials [[buffer(7)]],
    device T* O_out [[buffer(8)]], device T* Y_new_out [[buffer(9)]],
    constant uint& D [[buffer(10)]], constant uint& H [[buffer(11)]], constant uint& H_kv [[buffer(12)]],
    constant uint& num_splits [[buffer(13)]], constant uint& has_beta [[buffer(14)]], constant float& attn_scale_log2 [[buffer(15)]],
    uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {{
    const uint head_kv = tg.y, batch_idx = tg.z;
    const uint kv_head_idx = batch_idx * H_kv + head_kv, gqa = H / H_kv;
    device const T* k_new_ptr = K_new + long(kv_head_idx) * D;
    device const T* v_new_ptr = V_new + long(kv_head_idx) * D;
    device T* y_new_dst = Y_new_out + long(kv_head_idx) * D;
    const float beta_val = has_beta ? float(Beta_new[kv_head_idx]) : 1.0f;

    float y_new[D_PER_LANE], k_new[D_PER_LANE];
    FOR_D {{
        if (d < D) {{
            float precond_sum = 0.0f;
            for (uint sp = 0; sp < num_splits; ++sp)
                precond_sum += precond_partials[(long(kv_head_idx) * num_splits + sp) * D + d];
            y_new[i] = beta_val * (float(v_new_ptr[d]) - precond_sum);
            k_new[i] = float(k_new_ptr[d]);
            y_new_dst[d] = T(y_new[i]);
        }} else {{
            y_new[i] = k_new[i] = 0.0f;
        }}
    }}

    for (uint g = 0; g < gqa; ++g) {{
        const uint q_head_idx = batch_idx * H + map_kv_to_q(head_kv, g, H_kv, gqa);
        device const T* q_ptr = Q_new + long(q_head_idx) * D;
        device T* o_dst = O_out + long(q_head_idx) * D;

        float dot_qn = 0.0f;
        FOR_D if (d < D) dot_qn += float(q_ptr[d]) * k_new[i];

        const float score_new = simd_sum(dot_qn) * attn_scale_log2;
        float merged_max = score_new;
        for (uint sp = 0; sp < num_splits; ++sp)
            merged_max = max(merged_max, max_partials[long(q_head_idx) * num_splits + sp]);

        const float weight_new = fast::exp2(score_new - merged_max);
        float merged_sum = weight_new, o_acc[D_PER_LANE];
        for (uint i = 0; i < D_PER_LANE; ++i) o_acc[i] = weight_new * y_new[i];

        for (uint sp = 0; sp < num_splits; ++sp) {{
            float m_sp = max_partials[long(q_head_idx) * num_splits + sp];
            float weight_sp = (m_sp == -INFINITY) ? 0.0f : fast::exp2(m_sp - merged_max);
            merged_sum += weight_sp * sum_partials[long(q_head_idx) * num_splits + sp];
            device const float* o_sp = out_partials + (long(q_head_idx) * num_splits + sp) * D;
            FOR_D if (d < D) o_acc[i] += weight_sp * o_sp[d];
        }}

        const float inv_sum = (merged_sum > 0.0f) ? (1.0f / merged_sum) : 0.0f;
        FOR_D if (d < D) o_dst[d] = T(o_acc[i] * inv_sum);
    }}
}}
"""

@lru_cache(maxsize = 64)
def compile_lucid_decode_lib(spec: LucidDecodeSpec):
    assert spec.dim_pad <= 128 and 1 <= spec.gqa_bucket <= 16
    return torch.mps.compile_shader(build_lucid_decode_metal_source(spec))

@torch.no_grad()
def mps_lucid_decode(
    q_new: Tensor,
    k_new: Tensor,
    v_new: Tensor,
    k_past: Tensor,
    y_past: Tensor,
    beta_new: Tensor | None = None,
    scale: float | None = None,
    precond_scale: float | None = None,
    chunk_size: int | None = None,
    gqa_mod_layout: bool = False,
    eps: float = 1e-6,
    num_splits: int | None = None,
    cache_pos: int | None = None
) -> tuple[Tensor, Tensor]:
    assert_mps_flash_available()
    assert all(t.device.type == 'mps' and t.dtype == q_new.dtype for t in (q_new, k_new, v_new, k_past, y_past))
    assert q_new.dtype in DTYPE_TO_MSL

    plan, empty_out = prepare_lucid_decode(
        q_new, k_new, v_new, k_past, y_past, beta_new,
        scale = scale, precond_scale = precond_scale, chunk_size = chunk_size,
        cache_pos = cache_pos, gqa_mod_layout = gqa_mod_layout, num_splits = num_splits,
        max_dim = 128, max_gqa = 16, require_same_dim = True
    )
    if exists(empty_out):
        return empty_out

    beta_buf = beta_new.to(plan.q_new.dtype).contiguous() if plan.has_beta else plan.q_new.new_empty(1)
    gqa_ratio = plan.heads // plan.kv_heads
    lib = compile_lucid_decode_lib(LucidDecodeSpec(
        dtype = plan.q_new.dtype,
        dim_pad = round_up_multiple(plan.dim_k, 8),
        gqa_bucket = next(g for g in (1, 4, 8, 16) if gqa_ratio <= g),
        gqa_mod_layout = gqa_mod_layout
    ))

    lib.lucid_flash_decode_split(
        plan.q_new, plan.k_new, plan.k_past, plan.y_past,
        plan.precond_partials, plan.out_partials, plan.max_partials, plan.sum_partials,
        plan.past_len, plan.chunk_start, plan.dim_k, plan.heads, plan.kv_heads, plan.splits,
        plan.attn_scale_log2, plan.precond_scale * LOG2E, (float(plan.dim_k) * plan.precond_scale) * LOG2E, float(eps),
        threads = (plan.splits * 128, plan.kv_heads, plan.batch), group_size = (128, 1, 1)
    )
    lib.lucid_flash_decode_reduce(
        plan.q_new, plan.k_new, plan.v_new, beta_buf,
        plan.precond_partials, plan.out_partials, plan.max_partials, plan.sum_partials,
        plan.out, plan.y_new_out,
        plan.dim_k, plan.heads, plan.kv_heads, plan.splits, int(plan.has_beta), plan.attn_scale_log2,
        threads = (32, plan.kv_heads, plan.batch), group_size = (32, 1, 1)
    )

    return plan.out, plan.y_new_out

# fused pairwise distances (euclidean & minkowski)

MPS_DISTANCE_SOURCE = """
#include <metal_stdlib>
using namespace metal;

#define DIST_MODE_EUCLIDEAN_SQ        0u
#define DIST_MODE_EUCLIDEAN           1u
#define DIST_MODE_MINKOWSKI_SIM       2u
#define DIST_MODE_MINKOWSKI_SQ        3u
#define DIST_MODE_MINKOWSKI_GEOD      4u
#define DIST_MODE_ANTIPODAL_EUCLIDEAN 5u
#define DIST_MODE_ANTIPODAL_MINKOWSKI 6u

inline float asinh_over_x_f(float z) {
    if (z < 1e-4f) return 1.0f - (z * z) * (1.0f / 6.0f);
    return asinh(z) / z;
}

// cancellation-free form of (x_0 * y_0 - 1/c)
inline float minkowski_hyp_f(float x_sq, float y_sq, float u_x, float u_y, float c) {
    return (x_sq + y_sq + c * x_sq * y_sq) / (1.0f + u_x * u_y);
}

// d(hyp)/dc = -((||x||^2 - ||y||^2)^2) / (2 u_x u_y (u_x + u_y)^2)
inline float minkowski_dh_dc_f(float x_sq, float y_sq, float u_x, float u_y) {
    float diff = x_sq - y_sq;
    float sum_u = u_x + u_y;
    return -(diff * diff) / (2.0f * u_x * u_y * sum_u * sum_u);
}

// d(d_H)/dc at fixed d_L, using 4-term Taylor series for z < 0.1 to avoid 0/0 cancellation
inline float minkowski_geod_dd_dc_f(float lorentz_dist, float z, float c, float inv_sqrt_1pz2) {
    if (z < 0.1f) {
        float z2 = z * z;
        float poly = 1.0f - z2 * (0.9f - z2 * (0.80357143f - z2 * 0.72916667f));
        return -(lorentz_dist * lorentz_dist * lorentz_dist) * (1.0f / 24.0f) * poly;
    }
    return (lorentz_dist / (2.0f * c)) * (inv_sqrt_1pz2 - asinh(z) / z);
}

kernel void distance_fwd(
    device const float* dot_buf  [[buffer(0)]],
    device const float* x_sq_buf [[buffer(1)]],
    device const float* y_sq_buf [[buffer(2)]],
    device const float* u_x_buf  [[buffer(3)]],
    device const float* u_y_buf  [[buffer(4)]],
    device const float* curv_buf [[buffer(5)]],
    device float*       out_buf  [[buffer(6)]],
    constant ulong4&    dims     [[buffer(7)]],
    constant float4&    params   [[buffer(8)]],
    uint2 gid                    [[thread_position_in_grid]]
) {
    ulong M = dims.x, N = dims.y;
    uint mode = (uint)dims.z;
    ulong idx = gid.x, b = gid.y, MN = M * N;
    if (idx >= MN) return;

    ulong i = idx / N;
    ulong j = idx - i * N;
    ulong base_mn = b * MN + idx;

    float dot = dot_buf[base_mn];
    float x_sq = x_sq_buf[b * M + i];
    float y_sq = y_sq_buf[b * N + j];
    float eps = params.x;

    float out = 0.0f;
    if (mode == DIST_MODE_EUCLIDEAN_SQ) {
        out = max(x_sq + y_sq - 2.0f * dot, 0.0f);
    } else if (mode == DIST_MODE_EUCLIDEAN) {
        out = sqrt(max(x_sq + y_sq - 2.0f * dot, 0.0f) + eps);
    } else if (mode == DIST_MODE_ANTIPODAL_EUCLIDEAN) {
        float sum_sq = x_sq + y_sq;
        float two_dot = 2.0f * dot;
        float d_plus  = sqrt(max(sum_sq + two_dot, 0.0f) + eps);
        float d_minus = sqrt(max(sum_sq - two_dot, 0.0f) + eps);
        out = d_plus - d_minus;
    } else {
        float c = curv_buf[b];
        float u_x = u_x_buf[b * M + i];
        float u_y = u_y_buf[b * N + j];
        float hyp = minkowski_hyp_f(x_sq, y_sq, u_x, u_y, c);

        if (mode == DIST_MODE_MINKOWSKI_SIM) {
            out = dot - hyp;
        } else if (mode == DIST_MODE_ANTIPODAL_MINKOWSKI) {
            float two_hyp = 2.0f * hyp;
            float two_dot = 2.0f * dot;
            float dp = sqrt(max(two_hyp + two_dot, 0.0f) + eps);
            float dm = sqrt(max(two_hyp - two_dot, 0.0f) + eps);
            float half_sc = 0.5f * sqrt(c);
            out = dp * asinh_over_x_f(half_sc * dp) - dm * asinh_over_x_f(half_sc * dm);
        } else {
            float dist_sq = max(2.0f * (hyp - dot), 0.0f);
            if (mode == DIST_MODE_MINKOWSKI_SQ) {
                out = dist_sq;
            } else {
                float lorentz_dist = sqrt(dist_sq + eps);
                float z = 0.5f * sqrt(c) * lorentz_dist;
                out = lorentz_dist * asinh_over_x_f(z);
            }
        }
    }

    out_buf[base_mn] = out;
}

kernel void distance_bwd(
    device const float* grad_out_buf [[buffer(0)]],
    device const float* dot_buf      [[buffer(1)]],
    device const float* x_sq_buf     [[buffer(2)]],
    device const float* y_sq_buf     [[buffer(3)]],
    device const float* u_x_buf      [[buffer(4)]],
    device const float* u_y_buf      [[buffer(5)]],
    device const float* curv_buf     [[buffer(6)]],
    device float*       grad_dot_buf [[buffer(7)]],
    device float*       grad_sq_buf  [[buffer(8)]],
    device float*       dc_partials  [[buffer(9)]],
    constant ulong4&    dims         [[buffer(10)]],
    constant float4&    params       [[buffer(11)]],
    uint2 gid                        [[thread_position_in_grid]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint  sg                         [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]]
) {
    ulong M = dims.x, N = dims.y;
    uint mode = (uint)dims.z, need_grad_c = (uint)dims.w;
    ulong idx = gid.x, b = gid.y, MN = M * N;

    float grad_c_elem = 0.0f;

    if (idx < MN) {
        ulong i = idx / N;
        ulong j = idx - i * N;
        ulong base_mn = b * MN + idx;

        float grad_out = grad_out_buf[base_mn];
        float dot = dot_buf[base_mn];
        float x_sq = x_sq_buf[b * M + i];
        float y_sq = y_sq_buf[b * N + j];
        float eps = params.x;

        if (mode == DIST_MODE_ANTIPODAL_EUCLIDEAN) {
            float sum_sq = x_sq + y_sq;
            float two_dot = 2.0f * dot;
            float sp = sum_sq + two_dot;
            float sm = sum_sq - two_dot;
            float gp = (sp > 0.0f) ? rsqrt(sp + eps) : 0.0f;
            float gm = (sm > 0.0f) ? rsqrt(sm + eps) : 0.0f;
            grad_dot_buf[base_mn] = grad_out * (gp + gm);
            grad_sq_buf[base_mn]  = 0.5f * grad_out * (gp - gm);
        } else {

        // grad_neg_dot = -dL/d(x . y)
        float grad_neg_dot = 0.0f;

        if (mode == DIST_MODE_EUCLIDEAN_SQ) {
            grad_neg_dot = (x_sq + y_sq - 2.0f * dot > 0.0f) ? (2.0f * grad_out) : 0.0f;
        } else if (mode == DIST_MODE_EUCLIDEAN) {
            float dist_sq = x_sq + y_sq - 2.0f * dot;
            grad_neg_dot = (dist_sq > 0.0f) ? (grad_out / sqrt(dist_sq + eps)) : 0.0f;
        } else {
            float c = curv_buf[b];
            float u_x = u_x_buf[b * M + i];
            float u_y = u_y_buf[b * N + j];
            float hyp = minkowski_hyp_f(x_sq, y_sq, u_x, u_y, c);

            if (mode == DIST_MODE_ANTIPODAL_MINKOWSKI) {
                float two_hyp = 2.0f * hyp;
                float two_dot = 2.0f * dot;
                float sp = two_hyp + two_dot;
                float sm = two_hyp - two_dot;
                float dp = sqrt(max(sp, 0.0f) + eps);
                float dm = sqrt(max(sm, 0.0f) + eps);
                float half_sc = 0.5f * sqrt(c);
                float zp = half_sc * dp;
                float zm = half_sc * dm;
                float inv_rp = rsqrt(1.0f + zp * zp);
                float inv_rm = rsqrt(1.0f + zm * zm);
                float gp = (sp > 0.0f) ? (inv_rp / dp) : 0.0f;
                float gm = (sm > 0.0f) ? (inv_rm / dm) : 0.0f;
                float g_hyp = grad_out * (gp - gm);
                grad_neg_dot = -grad_out * (gp + gm);
                grad_sq_buf[base_mn] = g_hyp;

                if (need_grad_c) {
                    grad_c_elem = g_hyp * minkowski_dh_dc_f(x_sq, y_sq, u_x, u_y)
                        + grad_out * (minkowski_geod_dd_dc_f(dp, zp, c, inv_rp) - minkowski_geod_dd_dc_f(dm, zm, c, inv_rm));
                }
            } else {
                float dist_sq = 2.0f * (hyp - dot);

                if (mode == DIST_MODE_MINKOWSKI_SIM) {
                    grad_neg_dot = -grad_out;
                } else if (mode == DIST_MODE_MINKOWSKI_SQ) {
                    grad_neg_dot = (dist_sq > 0.0f) ? (2.0f * grad_out) : 0.0f;
                } else {
                    float lorentz_dist = sqrt(max(dist_sq, 0.0f) + eps);
                    float z = 0.5f * sqrt(c) * lorentz_dist;
                    float inv_sqrt_1pz2 = rsqrt(1.0f + z * z);
                    grad_neg_dot = (dist_sq > 0.0f) ? (grad_out * inv_sqrt_1pz2 / lorentz_dist) : 0.0f;

                    if (need_grad_c) {
                        grad_c_elem = grad_out * minkowski_geod_dd_dc_f(lorentz_dist, z, c, inv_sqrt_1pz2);
                    }
                }

                if (need_grad_c && grad_neg_dot != 0.0f) {
                    grad_c_elem += grad_neg_dot * minkowski_dh_dc_f(x_sq, y_sq, u_x, u_y);
                }
            }
        }

        grad_dot_buf[base_mn] = -grad_neg_dot;
        }
    }

    if (need_grad_c) {
        threadgroup float sg_sums[8];
        float sg_val = simd_sum(grad_c_elem);
        if (lane == 0u) sg_sums[sg] = sg_val;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float total = simd_sum(lane < 8u ? sg_sums[lane] : 0.0f);
            if (lane == 0u) {
                ulong num_groups = (MN + 255ul) / 256ul;
                dc_partials[b * num_groups + tgid.x] = total;
            }
        }
    }
}
"""

@lru_cache(maxsize = 1)
def compile_distance_lib():
    return torch.mps.compile_shader(MPS_DISTANCE_SOURCE)

def mps_distance_fwd(
    dot: Tensor,
    x_sq: Tensor,
    y_sq: Tensor,
    u_x: Tensor,
    u_y: Tensor,
    curv: Tensor,
    mode: int,
    eps: float
) -> Tensor:
    with raw_kernel_context():
        dot, x_sq, y_sq, u_x, u_y, curv = (unwrap_primal(t).contiguous() for t in (dot, x_sq, y_sq, u_x, u_y, curv))
        batch, m, n = shape(dot, 'b m n')
        out = torch.empty_like(dot)
        if batch == 0 or m == 0 or n == 0:
            return out
        num_groups = ceil_div(m * n, 256)

        compile_distance_lib().distance_fwd(
            dot, x_sq, y_sq, u_x, u_y, curv, out,
            (m, n, mode, 0),
            (float(eps), 0.0, 0.0, 0.0),
            threads = (num_groups * 256, batch),
            group_size = (256, 1)
        )

        return out

def mps_distance_bwd(
    grad_out: Tensor,
    dot: Tensor,
    x_sq: Tensor,
    y_sq: Tensor,
    u_x: Tensor,
    u_y: Tensor,
    curv: Tensor,
    mode: int,
    eps: float,
    need_grad_c: bool
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    with raw_kernel_context():
        grad_out, dot, x_sq, y_sq, u_x, u_y, curv = (
            unwrap_primal(t).contiguous() for t in (grad_out, dot, x_sq, y_sq, u_x, u_y, curv)
        )
        batch, m, n = shape(dot, 'b m n')
        grad_dot = torch.empty_like(dot)
        is_antipodal = mode in (DIST_MODE_ANTIPODAL_EUCLIDEAN, DIST_MODE_ANTIPODAL_MINKOWSKI)
        grad_sq = torch.empty_like(dot) if is_antipodal else dot.new_empty(1)
        if batch == 0 or m == 0 or n == 0:
            grad_c = torch.zeros((batch,), device = dot.device, dtype = torch.float32) if need_grad_c else None
            return grad_dot, (grad_sq if is_antipodal else None), grad_c
        num_groups = ceil_div(m * n, 256)
        dc_partials = torch.empty((batch, num_groups), device = dot.device, dtype = torch.float32) if need_grad_c else dot.new_empty(1)

        compile_distance_lib().distance_bwd(
            grad_out, dot, x_sq, y_sq, u_x, u_y, curv, grad_dot, grad_sq, dc_partials,
            (m, n, mode, int(need_grad_c)),
            (float(eps), 0.0, 0.0, 0.0),
            threads = (num_groups * 256, batch),
            group_size = (256, 1)
        )

        grad_c = dc_partials.sum(dim = -1) if need_grad_c else None
        return grad_dot, (grad_sq if is_antipodal else None), grad_c
