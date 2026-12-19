from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch
from torch import Tensor

from einops import rearrange, repeat
from torch_einops_utils.shape import shape, size, is_shape

# native apple silicon (metal / mps) flash attention, talking heads, and lucid attention
# zero external dependencies: compiles inline msl via torch.mps.compile_shader

# constants

DTYPE_TO_MSL = {
    torch.float16:  ('half', 2),
    torch.bfloat16: ('bfloat', 2),
    torch.float32:  ('float', 4),
}

LOG2E = 1.4426950408889634
MAX_SRAM_BYTES = 16384

MSL_PRELUDE = """
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#define SYNC()    threadgroup_barrier(mem_flags::mem_threadgroup)
#define SG_SYNC() simdgroup_barrier(mem_flags::mem_threadgroup)

constant float LOG2E_F = 1.4426950408889634f;
"""

# compile specs and kernel bundles

@dataclass(frozen = True)
class TileSpec:
    num_simds: int
    block_inner: int
    alias_sram: bool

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

@dataclass(frozen = True)
class TalkingHeadsSpec(FlashSpec):
    heads: int
    has_pre: bool
    has_post: bool
    has_pre_scale_post: bool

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

# helpers

def exists(val):
    return val is not None

def default(val, fallback):
    return val if exists(val) else fallback

def divisible_by(num, den):
    return (num % den) == 0

def ceil_div(num, den):
    return (num + den - 1) // den

def round_up_multiple(value, mult):
    return ((value + mult - 1) // mult) * mult

def msl_bool(flag):
    return 'true' if flag else 'false'

def cast_dtype(tensor: Tensor, dtype: torch.dtype) -> Tensor:
    return tensor if tensor.dtype == dtype else tensor.to(dtype)

def ensure_aligned(tensor: Tensor) -> Tensor:
    tensor = tensor.contiguous()
    return tensor if (tensor.data_ptr() % 16) == 0 else tensor.clone()

def is_mps_flash_available() -> bool:
    return (
        hasattr(torch.backends, 'mps')
        and torch.backends.mps.is_available()
        and hasattr(torch.mps, 'compile_shader')
    )

def assert_mps_flash_available():
    assert is_mps_flash_available(), 'MPS with torch.mps.compile_shader is required for MPS flash attention'

def needs_autograd(*tensors) -> bool:
    return torch.is_grad_enabled() and any(exists(t) and t.requires_grad for t in tensors)

@lru_cache(maxsize = 4)
def dummy_buffers(device_index: int) -> tuple[Tensor, Tensor]:
    device = torch.device('mps', device_index)
    return (
        torch.empty(1, dtype = torch.uint8, device = device),
        torch.empty(1, dtype = torch.float32, device = device)
    )

def compute_sink_grad(
    sink_f32: Tensor,
    lse: Tensor,
    delta_vec: Tensor,
    heads: int,
    sink_per_query: bool,
    sink_dtype: torch.dtype
) -> Tensor:
    sink_view = sink_f32 if sink_per_query else sink_f32.view(1, heads, 1)
    grad_sink = -torch.exp2(sink_view * LOG2E - lse) * delta_vec
    if not sink_per_query:
        grad_sink = grad_sink.sum(dim = (0, 2))
    return grad_sink.to(sink_dtype)

def reduce_talking_heads_grad(partials: Tensor, meta: tuple[torch.Size, torch.dtype]) -> Tensor:
    target_shape, dtype = meta
    return partials.sum(dim = 0).to(dtype).reshape(target_shape)

def to_4d_bool_mask(mask: Tensor, batch: int, heads: int, q_len: int, k_len: int, is_key_mask: bool = False) -> Tensor:
    assert mask.device.type == 'mps', f'mask must be on MPS, got {mask.device}'
    assert mask.dtype == torch.bool, f'mask must be bool, got {mask.dtype}'

    if mask.ndim == 2:
        if is_key_mask:
            assert mask.shape[0] in (1, batch) and mask.shape[1] == k_len, f'invalid key_mask shape {tuple(mask.shape)}'
            return rearrange(mask, 'b j -> b 1 1 j')
        shape(mask, 'i j', i = q_len, j = k_len)
        return rearrange(mask, 'i j -> 1 1 i j')

    if mask.ndim == 3:
        m0 = size(mask, '[m0] i j', i = q_len, j = k_len)
        if m0 == 1:
            return rearrange(mask, '1 i j -> 1 1 i j')
        assert not (m0 == batch and m0 == heads), (
            f'ambiguous 3D mask shape {tuple(mask.shape)} when batch == heads == {batch}; '
            'pass a 4D mask of shape (b, 1, i, j) or (1, h, i, j)'
        )
        if m0 == batch:
            return rearrange(mask, 'b i j -> b 1 i j')
        assert m0 == heads, f'invalid 3D mask shape {tuple(mask.shape)} for batch={batch}, heads={heads}'
        return rearrange(mask, 'h i j -> 1 h i j')

    mb, mh, mq, mk = shape(mask, 'mb mh mq mk', mk = k_len)
    assert mb in (1, batch) and mh in (1, heads) and mq in (1, q_len), f'invalid 4D mask shape {tuple(mask.shape)}'
    return mask

def normalize_flash_mask(
    key_mask: Tensor | None,
    attn_mask: Tensor | None,
    batch: int,
    heads: int,
    q_len: int,
    k_len: int,
    causal: bool = False,
    window_size: int = 0
) -> tuple[Tensor | None, bool, tuple[int, int, int], Tensor | None]:
    if not exists(key_mask) and not exists(attn_mask):
        return None, False, (0, 0, 0), None

    m4 = None
    if exists(key_mask):
        m4 = to_4d_bool_mask(key_mask, batch, heads, q_len, k_len, is_key_mask = True)
    if exists(attn_mask):
        am4 = to_4d_bool_mask(attn_mask, batch, heads, q_len, k_len, is_key_mask = False)
        m4 = (m4 & am4) if exists(m4) else am4

    mb, mh, mq, _ = shape(m4, 'mb mh mq mk')

    if mh == 1 and mq == 1:
        km = rearrange(m4, 'b 1 1 j -> b j')
        if mb == 1 and batch > 1:
            km = repeat(km, '1 j -> b j', b = batch)
        return km.to(torch.uint8).contiguous(), False, (0, 0, 0), None

    sq = k_len if mq > 1 else 0
    sh = mq * k_len if mh > 1 else 0
    sb = mh * mq * k_len if mb > 1 else 0
    row_alive = None
    if mh > 1:
        eff = m4
        if causal or window_size > 0:
            q_pos = torch.arange(q_len, device = m4.device)[:, None]
            k_pos = torch.arange(k_len, device = m4.device)[None, :]
            offset = k_len - q_len
            if causal:
                eff = eff & (k_pos <= q_pos + offset)
            if window_size > 0:
                eff = eff & (k_pos >= q_pos + offset - window_size + 1)
        row_alive = eff.any(dim = -1, keepdim = True)
    return m4.to(torch.uint8).contiguous(), True, (sb, sh, sq), row_alive

def normalize_sink(sink_logits: Tensor | None, batch: int, heads: int, query_len: int) -> tuple[Tensor | None, bool]:
    if not exists(sink_logits):
        return None, False

    assert sink_logits.device.type == 'mps', f'sink_logits must be on MPS, got {sink_logits.device}'

    if is_shape(sink_logits, 'h', h = heads):
        return sink_logits.float().contiguous(), False

    shape(sink_logits, 'b h i', b = batch, h = heads, i = query_len)
    return sink_logits.float().contiguous(), True

def normalize_talking_heads(weight: Tensor | None, heads: int) -> Tensor | None:
    if not exists(weight):
        return None

    assert weight.device.type == 'mps', f'talking heads weight must be on MPS, got {weight.device}'

    if is_shape(weight, 'h1 h2 1 1', h1 = heads, h2 = heads):
        weight = rearrange(weight, 'h1 h2 1 1 -> h1 h2')

    shape(weight, 'h1 h2', h1 = heads, h2 = heads)
    return weight.float().contiguous()

# capability checks

def can_use_mps_flash(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    mask: Tensor | None = None,
    attn_bias: Tensor | None = None,
    dropout: float = 0.,
    training: bool = False,
    talking_heads: bool = False
) -> bool:
    if not is_mps_flash_available() or (training and dropout > 0.) or exists(attn_bias):
        return False

    if any(t.device.type != 'mps' for t in (q, k, v)):
        return False

    if q.dtype not in DTYPE_TO_MSL or k.dtype != q.dtype or v.dtype != q.dtype:
        return False

    if not is_shape(q, 'b h n d'):
        return False

    batch, heads, q_len, dim_qk = shape(q, 'b h n d')

    if is_shape(k, 'b nk d'):
        k, v = tuple(rearrange(t, 'b nk d -> b 1 nk d') for t in (k, v))

    if not is_shape(k, 'b hkv nk d', b = batch, d = dim_qk):
        return False

    _, kv_heads, key_len, _ = shape(k, 'b hkv nk d')

    if not divisible_by(heads, kv_heads) or not is_shape(v, 'b hkv nk dv', b = batch, hkv = kv_heads, nk = key_len):
        return False

    dim_v = size(v, 'b hkv nk [dv]')

    if not (1 <= dim_qk <= 256 and 1 <= dim_v <= 256):
        return False

    if talking_heads:
        _, elem_bytes = DTYPE_TO_MSL[q.dtype]
        tile = select_talking_heads_tile(heads, round_up_multiple(dim_qk, 8), round_up_multiple(dim_v, 8), elem_bytes)
        if not (1 <= heads <= 32) or not exists(tile):
            return False

    if not exists(mask):
        return True

    if mask.device != q.device or mask.dtype != torch.bool:
        return False

    if is_shape(mask, 'b j', b = batch, j = key_len) or is_shape(mask, '1 j', j = key_len):
        return True

    if is_shape(mask, 'mb mh mq mk', mk = key_len):
        mb, mh, mq, _ = shape(mask, 'mb mh mq mk')
        return mb in (1, batch) and mh in (1, heads) and mq in (1, q_len)

    return False

def can_use_mps_lucid(k: Tensor, v: Tensor) -> bool:
    if not is_mps_flash_available() or k.device.type != 'mps' or k.dtype != v.dtype or k.dtype not in DTYPE_TO_MSL:
        return False

    if not is_shape(k, 'b h n d'):
        return False

    batch, heads, seq_len, dim_k = shape(k, 'b h n d')
    if not is_shape(v, 'b h n dv', b = batch, h = heads, n = seq_len):
        return False

    dim_v = size(v, 'b h n [dv]')
    return 1 <= dim_k <= 128 and 1 <= dim_v <= 128

# flash attention 2-4 (metal / mps)
# <= 16 KB threadgroup sram, FA4 conditional rescaling (tau = 8 in log2), LPT causal scheduling, zero atomics

def select_flash_tiles(
    dim_qk_pad: int,
    dim_v_pad: int,
    elem_bytes: int
) -> tuple[TileSpec, TileSpec, bool, TileSpec]:
    dim_max = max(dim_qk_pad, dim_v_pad)
    assert dim_max <= 256, f'mps_flash_attention supports head_dim <= 256, got {dim_max}'

    bank_pad = 8 if elem_bytes == 2 else 4
    pair_row_bytes = (dim_qk_pad + dim_v_pad + 2 * bank_pad) * elem_bytes

    def fits_separate(num_simds, block_inner, extra_bytes, has_diag = False):
        sg_scratch = max(8 * (block_inner + 4) * elem_bytes, 256 if has_diag else 0)
        return block_inner * pair_row_bytes + num_simds * sg_scratch + extra_bytes <= MAX_SRAM_BYTES

    if dim_max <= 64:
        fwd_simds, fwd_inner = (8, 32) if elem_bytes == 2 else (4, 16)
        bwd_simds, bwd_inner, split_dkv = 4, 16, False
    elif dim_max <= 128:
        fwd_simds, fwd_inner = 4, 16
        bwd_simds, bwd_inner, split_dkv = 4, 16, True
    else:
        fwd_simds, fwd_inner = (2, 16) if elem_bytes == 2 else (2, 8)
        bwd_simds, bwd_inner, split_dkv = fwd_simds, fwd_inner, True

    fwd = TileSpec(fwd_simds, fwd_inner, not fits_separate(fwd_simds, fwd_inner, fwd_inner, has_diag = True))
    dq  = TileSpec(bwd_simds, bwd_inner, not fits_separate(bwd_simds, bwd_inner, bwd_inner))
    dkv = TileSpec(bwd_simds, bwd_inner, not fits_separate(bwd_simds, bwd_inner, 2 * bwd_inner * 4))

    assert split_dkv or not dkv.alias_sram
    return fwd, dq, split_dkv, dkv

def tile_defs_msl(prefix: str, tile: TileSpec) -> str:
    return (
        f'constant constexpr uint {prefix}_NSG = {tile.num_simds}, {prefix}_TG = {tile.num_simds * 32}, '
        f'{prefix}_BO = {tile.num_simds * 8}, {prefix}_BI = {tile.block_inner}, '
        f'{prefix}_BT = {tile.block_inner // 8}, {prefix}_SS = {tile.block_inner + 4};\n'
        f'constant constexpr bool {prefix}_ALIAS = {msl_bool(tile.alias_sram)};'
    )

def load_tile_body_msl(dim_exact: int, dim_pad: int, elem_bytes: int) -> str:
    if dim_exact != dim_pad or not divisible_by(dim_pad, 4):
        return (
            'for (uint idx = tid; idx < ROWS * PADDED; idx += TG) {\n'
            '        uint r = idx / PADDED, c = idx - r * PADDED, gr = base_row + r;\n'
            '        dst[r * STRIDE + c] = (gr < max_rows && c < EXACT) ? src[gr * EXACT + c] : T(0.0f);\n'
            '    }'
        )
    if elem_bytes == 2 and divisible_by(dim_pad, 8):
        return (
            'constexpr uint VPR = PADDED / 8u;\n'
            '    const bool full = (base_row + ROWS <= max_rows);\n'
            '    for (uint idx = tid; idx < ROWS * VPR; idx += TG) {\n'
            '        uint r = idx / VPR, c = (idx - r * VPR) * 8u, gr = base_row + r;\n'
            '        *(threadgroup uint4*)(dst + r * STRIDE + c) = (full || gr < max_rows) ? *(device const uint4*)(src + gr * EXACT + c) : uint4(0);\n'
            '    }'
        )
    return (
        'constexpr uint VPR = PADDED / 4u;\n'
        '    const vec<T, 4> zero4 = vec<T, 4>(T(0.0f));\n'
        '    const bool full = (base_row + ROWS <= max_rows);\n'
        '    for (uint idx = tid; idx < ROWS * VPR; idx += TG) {\n'
        '        uint r = idx / VPR, c = (idx - r * VPR) * 4u, gr = base_row + r;\n'
        '        *(threadgroup vec<T, 4>*)(dst + r * STRIDE + c) = (full || gr < max_rows) ? *(device const vec<T, 4>*)(src + gr * EXACT + c) : zero4;\n'
        '    }'
    )

def build_flash_common_msl(spec: FlashSpec, dim_qk_pad: int, dim_v_pad: int, extra_defs: str) -> str:
    msl_type, elem_bytes = DTYPE_TO_MSL[spec.dtype]
    bank_pad = 8 if elem_bytes == 2 else 4
    qk_stride = dim_qk_pad + bank_pad
    v_stride = dim_v_pad + bank_pad
    qk_load_body = load_tile_body_msl(spec.dim_qk, dim_qk_pad, elem_bytes)
    v_load_body = load_tile_body_msl(spec.dim_v, dim_v_pad, elem_bytes)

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

template <uint BO, uint BI, uint TG, bool IS_V>
inline void load_sg_frags(
    device const T* src,
    threadgroup T* smem,
    thread simdgroup_matrix<T, 8, 8> frags[Dim<IS_V>::TILES],
    uint base_row, uint max_rows, uint sg, uint tid
) {{
    constexpr uint STRIDE = Dim<IS_V>::STRIDE, TILES = Dim<IS_V>::TILES;
    const uint sg_row = sg * 8u;

    for (uint off = 0; off < BO; off += BI) {{
        load_tile<BI, TG, IS_V>(src, smem, base_row + off, max_rows, tid);
        SYNC();

        if (sg_row >= off && sg_row < off + BI) {{
            uint local_row = sg_row - off;
            #pragma unroll
            for (uint dk = 0; dk < TILES; ++dk)
                simdgroup_load(frags[dk], smem + local_row * STRIDE + dk * 8u, STRIDE);
        }}
        SYNC();
    }}
}}

inline void load_key_mask_tile(device const uchar* mask_ptr, threadgroup uchar* smem_mask, int start, uint N_k, uint len, uint tid) {{
    if (HAS_KEY_MASK && tid < len) {{
        uint gk = (uint)start + tid;
        smem_mask[tid] = (gk < N_k) ? mask_ptr[gk] : 0;
    }}
}}

// simdgroup matrix multiply helpers

template <uint TILES_OUT, bool IS_V>
inline void mma_nt(
    thread const simdgroup_matrix<T, 8, 8> a[Dim<IS_V>::TILES],
    threadgroup T* b_smem,
    thread simdgroup_matrix<float, 8, 8> out[TILES_OUT]
) {{
    constexpr uint STRIDE = Dim<IS_V>::STRIDE, TILES = Dim<IS_V>::TILES;

    #pragma unroll
    for (uint t = 0; t < TILES_OUT; ++t) {{
        simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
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

template <bool IS_V>
inline void store_sg_tile(
    thread const simdgroup_matrix<float, 8, 8> acc[Dim<IS_V>::TILES],
    device T* dst, uint row_base, uint max_rows, uint2 coord, float post_scale
) {{
    constexpr uint EXACT = Dim<IS_V>::EXACT, TILES = Dim<IS_V>::TILES;
    const uint global_row = row_base + coord.x;
    if (global_row >= max_rows) return;

    device T* row_dst = dst + global_row * EXACT;

    #pragma unroll
    for (uint dk = 0; dk < TILES; ++dk) {{
        uint col = dk * 8u + coord.y;
        float v0 = acc[dk].thread_elements()[0] * post_scale;
        float v1 = acc[dk].thread_elements()[1] * post_scale;
        if (col < EXACT) row_dst[col] = T(v0);
        if (col + 1u < EXACT) row_dst[col + 1u] = T(v1);
    }}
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

inline float score_log2(float raw, float score_scale, float softclamp, float inv_softclamp) {{
    float scaled = raw * score_scale;
    return HAS_SOFTCLAMP ? (softclamp * tanh(scaled * inv_softclamp)) * LOG2E_F : scaled;
}}

inline float prob_and_sec2(float raw, float lse, float score_scale, float softclamp, float inv_softclamp, thread float& sec2) {{
    if (HAS_SOFTCLAMP) {{
        float t = tanh((raw * score_scale) * inv_softclamp);
        sec2 = 1.0f - t * t;
        return fast::exp2(fma(softclamp * t, LOG2E_F, -lse));
    }}
    sec2 = 1.0f;
    return fast::exp2(fma(raw, score_scale, -lse));
}}

inline bool qk_in_bounds(int gq, int gk, int causal_offset, uint win) {{
    return (!HAS_CAUSAL || gk <= gq + causal_offset) && (!HAS_WINDOW || gk >= gq + causal_offset - (int)win + 1);
}}

inline bool qk_valid(int gq, int gk, uint c, uint N_q, uint N_k, int causal_offset, uint win, threadgroup const uchar* smem_mask) {{
    return (gq < (int)N_q) && (gk < (int)N_k) && qk_in_bounds(gq, gk, causal_offset, win) && (!HAS_KEY_MASK || smem_mask[c] != 0);
}}

inline bool full_mask_ok(device const uchar* mask, uint b, uint h, uint gq, uint gk, uint mask_sb, uint mask_sh, uint mask_sq) {{
    return !HAS_FULL_MASK || (mask[(ulong)b * mask_sb + (ulong)h * mask_sh + (ulong)gq * mask_sq + gk] != 0);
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
    constant uint& N_q [[buffer(7)]], constant uint& N_k [[buffer(8)]],
    constant uint& H_q [[buffer(9)]], constant uint& H_kv [[buffer(10)]],
    constant float& scale [[buffer(11)]], constant float& softclamp [[buffer(12)]], constant uint& window_size [[buffer(13)]],
    constant uint& mask_sb [[buffer(14)]], constant uint& mask_sh [[buffer(15)]], constant uint& mask_sq [[buffer(16)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {{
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

    alignas(16) threadgroup T smem_a[FWD_BI * (FWD_ALIAS ? D_MAX_STRIDE : D_QK_STRIDE)];
    alignas(16) threadgroup T smem_b[FWD_ALIAS ? 1 : FWD_BI * D_V_STRIDE];
    threadgroup T* smem_v = FWD_ALIAS ? smem_a : smem_b;
    threadgroup uchar smem_mask[HAS_KEY_MASK ? FWD_BI : 1];
    threadgroup union {{ T probs[8 * FWD_SS]; float diag[64]; }} sg_scratch[FWD_NSG];

    simdgroup_matrix<T, 8, 8> q_frag[DK_QK];
    simdgroup_matrix<float, 8, 8> o_frag[DK_V];
    load_sg_frags<FWD_BO, FWD_BI, FWD_TG, false>(Q_ptr, smem_a, q_frag, q_start, N_q, sg, tid);
    zero_acc<DK_V>(o_frag);

    const uint2 coord = sg_lane_coord(lane);
    const uint q_row = q_start + sg * 8u + coord.x;
    const ulong full_mask_row = HAS_FULL_MASK ? ((ulong)batch_idx * mask_sb + (ulong)head_q * mask_sh + (ulong)min(q_row, N_q - 1u) * mask_sq) : 0;
    float run_max = -INFINITY, run_sum = 0.0f;

    if (HAS_SINK && q_row < N_q) {{
        run_max = (SINK_PER_QUERY ? sink[q_off + q_row] : sink[head_q]) * LOG2E_F;
        run_sum = 1.0f;
    }}

    const int causal_offset = (int)N_k - (int)N_q;
    const int2 k_bounds = k_loop_bounds(q_start, FWD_BO, FWD_BI, N_q, N_k, causal_offset, window_size);
    const float score_scale = HAS_SOFTCLAMP ? scale : (scale * LOG2E_F);
    const float inv_softclamp = HAS_SOFTCLAMP ? (1.0f / softclamp) : 0.0f;
    threadgroup T* p_row = sg_scratch[sg].probs + coord.x * FWD_SS + coord.y;

    for (int k_start = k_bounds.x; k_start < k_bounds.y; k_start += FWD_BI) {{
        load_tile<FWD_BI, FWD_TG, false>(K_ptr, smem_a, (uint)k_start, N_k, tid);
        if (!FWD_ALIAS) load_tile<FWD_BI, FWD_TG, true>(V_ptr, smem_v, (uint)k_start, N_k, tid);
        load_key_mask_tile(mask_ptr, smem_mask, k_start, N_k, FWD_BI, tid);
        SYNC();

        simdgroup_matrix<float, 8, 8> s_frag[FWD_BT];
        mma_nt<FWD_BT, false>(q_frag, smem_a, s_frag);

        if (FWD_ALIAS) {{
            SYNC();
            load_tile<FWD_BI, FWD_TG, true>(V_ptr, smem_v, (uint)k_start, N_k, tid);
        }}

        const bool interior = tile_interior((int)q_start, FWD_BO, k_start, FWD_BI, N_q, N_k, causal_offset, window_size);
        float local_max = -INFINITY;

        if (interior && !HAS_SOFTCLAMP) {{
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
                    if (interior || (qk_valid((int)q_row, gk, c, N_q, N_k, causal_offset, window_size, smem_mask) && (!HAS_FULL_MASK || key_mask[full_mask_row + (uint)gk] != 0)))
                        local_max = max(local_max, score_log2(s_frag[t].thread_elements()[e], score_scale, softclamp, inv_softclamp));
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

        if (interior && !HAS_SOFTCLAMP) {{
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
                    uint c = t * 8u + coord.y + e;
                    int gk = k_start + (int)c;
                    bool valid = interior || (qk_valid((int)q_row, gk, c, N_q, N_k, causal_offset, window_size, smem_mask) && (!HAS_FULL_MASK || key_mask[full_mask_row + (uint)gk] != 0));
                    float prob = valid ? fast::exp2(score_log2(s_frag[t].thread_elements()[e], score_scale, softclamp, inv_softclamp) - run_max) : 0.0f;
                    p_row[t * 8u + e] = T(prob);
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

// backward dQ (parallel across query blocks -> zero atomics)

kernel void flash_bwd_dq(
    device const T* Q [[buffer(0)]], device const T* K [[buffer(1)]], device const T* V [[buffer(2)]],
    device const T* dO [[buffer(3)]], device const float* L [[buffer(4)]], device const float* D_vec [[buffer(5)]],
    device T* dQ [[buffer(6)]], device const uchar* key_mask [[buffer(7)]],
    constant uint& N_q [[buffer(8)]], constant uint& N_k [[buffer(9)]],
    constant uint& H_q [[buffer(10)]], constant uint& H_kv [[buffer(11)]],
    constant float& scale [[buffer(12)]], constant float& softclamp [[buffer(13)]], constant uint& window_size [[buffer(14)]],
    constant uint& mask_sb [[buffer(15)]], constant uint& mask_sh [[buffer(16)]], constant uint& mask_sq [[buffer(17)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {{
    const uint q_start = lpt_q_block(tg.x, N_q, DQ_BO) * DQ_BO;
    if (q_start >= N_q) return;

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

    alignas(16) threadgroup T smem_a[DQ_BI * (DQ_ALIAS ? D_MAX_STRIDE : D_QK_STRIDE)];
    alignas(16) threadgroup T smem_b[DQ_ALIAS ? 1 : DQ_BI * D_V_STRIDE];
    threadgroup T* smem_v = DQ_ALIAS ? smem_a : smem_b;
    threadgroup uchar smem_mask[HAS_KEY_MASK ? DQ_BI : 1];
    threadgroup T smem_p[DQ_NSG * 8 * DQ_SS];

    simdgroup_matrix<T, 8, 8> q_frag[DK_QK], do_frag[DK_V];
    simdgroup_matrix<float, 8, 8> dq_acc[DK_QK];
    load_sg_frags<DQ_BO, DQ_BI, DQ_TG, false>(Q_ptr, smem_a, q_frag, q_start, N_q, sg, tid);
    load_sg_frags<DQ_BO, DQ_BI, DQ_TG, true>(dO_ptr, smem_v, do_frag, q_start, N_q, sg, tid);
    zero_acc<DK_QK>(dq_acc);

    const uint2 coord = sg_lane_coord(lane);
    const uint q_row = q_start + sg * 8u + coord.x;
    const ulong full_mask_row = HAS_FULL_MASK ? ((ulong)batch_idx * mask_sb + (ulong)head_q * mask_sh + (ulong)min(q_row, N_q - 1u) * mask_sq) : 0;
    const float lse_i = (q_row < N_q) ? L[q_off + q_row] : INFINITY;
    const float delta_i = (q_row < N_q) ? D_vec[q_off + q_row] : 0.0f;

    const int causal_offset = (int)N_k - (int)N_q;
    const int2 k_bounds = k_loop_bounds(q_start, DQ_BO, DQ_BI, N_q, N_k, causal_offset, window_size);
    const float score_scale = HAS_SOFTCLAMP ? scale : (scale * LOG2E_F);
    const float inv_softclamp = HAS_SOFTCLAMP ? (1.0f / softclamp) : 0.0f;
    threadgroup T* p_sg = smem_p + sg * 8u * DQ_SS;
    threadgroup T* p_row = p_sg + coord.x * DQ_SS + coord.y;

    for (int k_start = k_bounds.x; k_start < k_bounds.y; k_start += DQ_BI) {{
        load_tile<DQ_BI, DQ_TG, true>(V_ptr, smem_v, (uint)k_start, N_k, tid);
        if (!DQ_ALIAS) load_tile<DQ_BI, DQ_TG, false>(K_ptr, smem_a, (uint)k_start, N_k, tid);
        load_key_mask_tile(mask_ptr, smem_mask, k_start, N_k, DQ_BI, tid);
        SYNC();

        simdgroup_matrix<float, 8, 8> dp_frag[DQ_BT], s_frag[DQ_BT];
        mma_nt<DQ_BT, true>(do_frag, smem_v, dp_frag);

        if (DQ_ALIAS) {{
            SYNC();
            load_tile<DQ_BI, DQ_TG, false>(K_ptr, smem_a, (uint)k_start, N_k, tid);
            SYNC();
        }}

        mma_nt<DQ_BT, false>(q_frag, smem_a, s_frag);
        const bool interior = tile_interior((int)q_start, DQ_BO, k_start, DQ_BI, N_q, N_k, causal_offset, window_size);

        #pragma unroll
        for (uint t = 0; t < DQ_BT; ++t) {{
            #pragma unroll
            for (uint e = 0; e < 2u; ++e) {{
                uint c = t * 8u + coord.y + e;
                int gk = k_start + (int)c;
                float ds = 0.0f;
                if (interior || (qk_valid((int)q_row, gk, c, N_q, N_k, causal_offset, window_size, smem_mask) && (!HAS_FULL_MASK || key_mask[full_mask_row + (uint)gk] != 0))) {{
                    float sec2;
                    float prob = prob_and_sec2(s_frag[t].thread_elements()[e], lse_i, score_scale, softclamp, inv_softclamp, sec2);
                    ds = prob * (dp_frag[t].thread_elements()[e] - delta_i) * sec2;
                }}
                p_row[t * 8u + e] = T(ds);
            }}
        }}

        mma_nn_acc<DQ_BT, DQ_SS, false>(p_sg, smem_a, dq_acc);
        SYNC();
    }}

    store_sg_tile<false>(dq_acc, dQ_ptr, q_start + sg * 8u, N_q, coord, scale);
}}

// backward dK / dV (parallel across KV blocks -> zero atomics; combined for D <= 64, split for D > 64)

#if !SPLIT_DKV

kernel void flash_bwd_dkv(
    device const T* Q [[buffer(0)]], device const T* K [[buffer(1)]], device const T* V [[buffer(2)]],
    device const T* dO [[buffer(3)]], device const float* L [[buffer(4)]], device const float* D_vec [[buffer(5)]],
    device T* dK [[buffer(6)]], device T* dV [[buffer(7)]], device const uchar* key_mask [[buffer(8)]],
    constant uint& N_q [[buffer(9)]], constant uint& N_k [[buffer(10)]],
    constant uint& H_q [[buffer(11)]], constant uint& H_kv [[buffer(12)]],
    constant float& scale [[buffer(13)]], constant float& softclamp [[buffer(14)]], constant uint& window_size [[buffer(15)]],
    constant uint& mask_sb [[buffer(16)]], constant uint& mask_sh [[buffer(17)]], constant uint& mask_sq [[buffer(18)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {{
    const uint k_start = tg.x * DKV_BO;
    if (k_start >= N_k) return;

    const uint head_kv = tg.y, batch_idx = tg.z, group_size = H_q / H_kv;
    const ulong kv_off = (ulong)(batch_idx * H_kv + head_kv) * N_k;
    device const uchar* mask_ptr = key_mask + (HAS_KEY_MASK ? (ulong)batch_idx * N_k : 0);

    alignas(16) threadgroup T smem_q[DKV_BI * D_QK_STRIDE];
    alignas(16) threadgroup T smem_do[DKV_BI * D_V_STRIDE];
    threadgroup float smem_lse[DKV_BI], smem_delta[DKV_BI];
    threadgroup T smem_p[DKV_NSG * 8 * DKV_SS];

    simdgroup_matrix<T, 8, 8> k_frag[DK_QK], v_frag[DK_V];
    simdgroup_matrix<float, 8, 8> dv_acc[DK_V], dk_acc[DK_QK];
    load_sg_frags<DKV_BO, DKV_BI, DKV_TG, false>(K + kv_off * D_QK, smem_q,  k_frag, k_start, N_k, sg, tid);
    load_sg_frags<DKV_BO, DKV_BI, DKV_TG, true>(V  + kv_off * D_V,  smem_do, v_frag, k_start, N_k, sg, tid);
    zero_acc<DK_V>(dv_acc);
    zero_acc<DK_QK>(dk_acc);

    const uint2 coord = sg_lane_coord(lane);
    const uint k_row = k_start + sg * 8u + coord.x;
    const bool k_valid = (k_row < N_k) && (!HAS_KEY_MASK || mask_ptr[k_row] != 0);
    const int causal_offset = (int)N_k - (int)N_q;
    const int2 q_bounds = q_loop_bounds(k_start, DKV_BO, DKV_BI, N_q, N_k, causal_offset, window_size);
    const float score_scale = HAS_SOFTCLAMP ? scale : (scale * LOG2E_F);
    const float inv_softclamp = HAS_SOFTCLAMP ? (1.0f / softclamp) : 0.0f;
    threadgroup T* p_sg = smem_p + sg * 8u * DKV_SS;
    threadgroup T* p_row = p_sg + coord.x * DKV_SS + coord.y;

    for (uint g = 0; g < group_size; ++g) {{
        const uint head_q = map_kv_to_q(head_kv, g, H_kv, group_size);
        const ulong q_off = (ulong)(batch_idx * H_q + head_q) * N_q;
        device const T* Q_ptr = Q + q_off * D_QK;
        device const T* dO_ptr = dO + q_off * D_V;

        for (int q_start = q_bounds.x; q_start < q_bounds.y; q_start += DKV_BI) {{
            if (tid < DKV_BI) {{
                uint gq = (uint)q_start + tid;
                smem_lse[tid]   = (gq < N_q) ? L[q_off + gq]     : INFINITY;
                smem_delta[tid] = (gq < N_q) ? D_vec[q_off + gq] : 0.0f;
            }}
            load_tile<DKV_BI, DKV_TG, false>(Q_ptr,  smem_q,  (uint)q_start, N_q, tid);
            load_tile<DKV_BI, DKV_TG, true>(dO_ptr, smem_do, (uint)q_start, N_q, tid);
            SYNC();

            simdgroup_matrix<float, 8, 8> s_frag[DKV_BT], dp_frag[DKV_BT];
            mma_nt<DKV_BT, false>(k_frag, smem_q, s_frag);
            mma_nt<DKV_BT, true>(v_frag, smem_do, dp_frag);

            const bool interior = tile_interior(q_start, DKV_BI, (int)k_start, DKV_BO, N_q, N_k, causal_offset, window_size);
            float prob_sec2[DKV_BT * 2];

            #pragma unroll
            for (uint t = 0; t < DKV_BT; ++t) {{
                #pragma unroll
                for (uint e = 0; e < 2u; ++e) {{
                    uint c = t * 8u + coord.y + e;
                    int gq = q_start + (int)c;
                    float prob = 0.0f, ps = 0.0f;
                    if (interior || (k_valid && gq < (int)N_q && qk_in_bounds(gq, (int)k_row, causal_offset, window_size) && full_mask_ok(key_mask, batch_idx, head_q, (uint)gq, k_row, mask_sb, mask_sh, mask_sq))) {{
                        float sec2;
                        prob = prob_and_sec2(s_frag[t].thread_elements()[e], smem_lse[c], score_scale, softclamp, inv_softclamp, sec2);
                        ps = prob * sec2;
                    }}
                    p_row[t * 8u + e] = T(prob);
                    prob_sec2[t * 2u + e] = ps;
                }}
            }}

            mma_nn_acc<DKV_BT, DKV_SS, true>(p_sg, smem_do, dv_acc);

            #pragma unroll
            for (uint t = 0; t < DKV_BT; ++t) {{
                #pragma unroll
                for (uint e = 0; e < 2u; ++e) {{
                    uint c = t * 8u + coord.y + e;
                    p_row[t * 8u + e] = T(prob_sec2[t * 2u + e] * (dp_frag[t].thread_elements()[e] - smem_delta[c]));
                }}
            }}

            mma_nn_acc<DKV_BT, DKV_SS, false>(p_sg, smem_q, dk_acc);
            SYNC();
        }}
    }}

    store_sg_tile<true>(dv_acc,  dV + kv_off * D_V,  k_start + sg * 8u, N_k, coord, 1.0f);
    store_sg_tile<false>(dk_acc, dK + kv_off * D_QK, k_start + sg * 8u, N_k, coord, scale);
}}

#else

kernel void flash_bwd_dv(
    device const T* Q [[buffer(0)]], device const T* K [[buffer(1)]], device const T* dO [[buffer(2)]],
    device const float* L [[buffer(3)]], device T* dV [[buffer(4)]], device const uchar* key_mask [[buffer(5)]],
    constant uint& N_q [[buffer(6)]], constant uint& N_k [[buffer(7)]],
    constant uint& H_q [[buffer(8)]], constant uint& H_kv [[buffer(9)]],
    constant float& scale [[buffer(10)]], constant float& softclamp [[buffer(11)]], constant uint& window_size [[buffer(12)]],
    constant uint& mask_sb [[buffer(13)]], constant uint& mask_sh [[buffer(14)]], constant uint& mask_sq [[buffer(15)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {{
    const uint k_start = tg.x * DKV_BO;
    if (k_start >= N_k) return;

    const uint head_kv = tg.y, batch_idx = tg.z, group_size = H_q / H_kv;
    const ulong kv_off = (ulong)(batch_idx * H_kv + head_kv) * N_k;
    device const uchar* mask_ptr = key_mask + (HAS_KEY_MASK ? (ulong)batch_idx * N_k : 0);

    alignas(16) threadgroup T smem_a[DKV_BI * (DKV_ALIAS ? D_MAX_STRIDE : D_QK_STRIDE)];
    alignas(16) threadgroup T smem_b[DKV_ALIAS ? 1 : DKV_BI * D_V_STRIDE];
    threadgroup T* smem_do = DKV_ALIAS ? smem_a : smem_b;
    threadgroup float smem_lse[DKV_BI];
    threadgroup T smem_p[DKV_NSG * 8 * DKV_SS];

    simdgroup_matrix<T, 8, 8> k_frag[DK_QK];
    simdgroup_matrix<float, 8, 8> dv_acc[DK_V];
    load_sg_frags<DKV_BO, DKV_BI, DKV_TG, false>(K + kv_off * D_QK, smem_a, k_frag, k_start, N_k, sg, tid);
    zero_acc<DK_V>(dv_acc);

    const uint2 coord = sg_lane_coord(lane);
    const uint k_row = k_start + sg * 8u + coord.x;
    const bool k_valid = (k_row < N_k) && (!HAS_KEY_MASK || mask_ptr[k_row] != 0);
    const int causal_offset = (int)N_k - (int)N_q;
    const int2 q_bounds = q_loop_bounds(k_start, DKV_BO, DKV_BI, N_q, N_k, causal_offset, window_size);
    const float score_scale = HAS_SOFTCLAMP ? scale : (scale * LOG2E_F);
    const float inv_softclamp = HAS_SOFTCLAMP ? (1.0f / softclamp) : 0.0f;
    threadgroup T* p_sg = smem_p + sg * 8u * DKV_SS;
    threadgroup T* p_row = p_sg + coord.x * DKV_SS + coord.y;

    for (uint g = 0; g < group_size; ++g) {{
        const uint head_q = map_kv_to_q(head_kv, g, H_kv, group_size);
        const ulong q_off = (ulong)(batch_idx * H_q + head_q) * N_q;
        device const T* Q_ptr = Q + q_off * D_QK;
        device const T* dO_ptr = dO + q_off * D_V;

        for (int q_start = q_bounds.x; q_start < q_bounds.y; q_start += DKV_BI) {{
            if (tid < DKV_BI) {{
                uint gq = (uint)q_start + tid;
                smem_lse[tid] = (gq < N_q) ? L[q_off + gq] : INFINITY;
            }}
            load_tile<DKV_BI, DKV_TG, false>(Q_ptr, smem_a, (uint)q_start, N_q, tid);
            if (!DKV_ALIAS) load_tile<DKV_BI, DKV_TG, true>(dO_ptr, smem_do, (uint)q_start, N_q, tid);
            SYNC();

            simdgroup_matrix<float, 8, 8> s_frag[DKV_BT];
            mma_nt<DKV_BT, false>(k_frag, smem_a, s_frag);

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
                    float prob = 0.0f;
                    if (interior || (k_valid && gq < (int)N_q && qk_in_bounds(gq, (int)k_row, causal_offset, window_size) && full_mask_ok(key_mask, batch_idx, head_q, (uint)gq, k_row, mask_sb, mask_sh, mask_sq))) {{
                        float sec2;
                        prob = prob_and_sec2(s_frag[t].thread_elements()[e], smem_lse[c], score_scale, softclamp, inv_softclamp, sec2);
                    }}
                    p_row[t * 8u + e] = T(prob);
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
    constant uint& N_q [[buffer(8)]], constant uint& N_k [[buffer(9)]],
    constant uint& H_q [[buffer(10)]], constant uint& H_kv [[buffer(11)]],
    constant float& scale [[buffer(12)]], constant float& softclamp [[buffer(13)]], constant uint& window_size [[buffer(14)]],
    constant uint& mask_sb [[buffer(15)]], constant uint& mask_sh [[buffer(16)]], constant uint& mask_sq [[buffer(17)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {{
    const uint k_start = tg.x * DKV_BO;
    if (k_start >= N_k) return;

    const uint head_kv = tg.y, batch_idx = tg.z, group_size = H_q / H_kv;
    const ulong kv_off = (ulong)(batch_idx * H_kv + head_kv) * N_k;
    device const uchar* mask_ptr = key_mask + (HAS_KEY_MASK ? (ulong)batch_idx * N_k : 0);

    alignas(16) threadgroup T smem_a[DKV_BI * (DKV_ALIAS ? D_MAX_STRIDE : D_QK_STRIDE)];
    alignas(16) threadgroup T smem_b[DKV_ALIAS ? 1 : DKV_BI * D_V_STRIDE];
    threadgroup T* smem_do = DKV_ALIAS ? smem_a : smem_b;
    threadgroup float smem_lse[DKV_BI], smem_delta[DKV_BI];
    threadgroup T smem_p[DKV_NSG * 8 * DKV_SS];

    simdgroup_matrix<T, 8, 8> k_frag[DK_QK], v_frag[DK_V];
    simdgroup_matrix<float, 8, 8> dk_acc[DK_QK];
    load_sg_frags<DKV_BO, DKV_BI, DKV_TG, false>(K + kv_off * D_QK, smem_a,  k_frag, k_start, N_k, sg, tid);
    load_sg_frags<DKV_BO, DKV_BI, DKV_TG, true>(V  + kv_off * D_V,  smem_do, v_frag, k_start, N_k, sg, tid);
    zero_acc<DK_QK>(dk_acc);

    const uint2 coord = sg_lane_coord(lane);
    const uint k_row = k_start + sg * 8u + coord.x;
    const bool k_valid = (k_row < N_k) && (!HAS_KEY_MASK || mask_ptr[k_row] != 0);
    const int causal_offset = (int)N_k - (int)N_q;
    const int2 q_bounds = q_loop_bounds(k_start, DKV_BO, DKV_BI, N_q, N_k, causal_offset, window_size);
    const float score_scale = HAS_SOFTCLAMP ? scale : (scale * LOG2E_F);
    const float inv_softclamp = HAS_SOFTCLAMP ? (1.0f / softclamp) : 0.0f;
    threadgroup T* p_sg = smem_p + sg * 8u * DKV_SS;
    threadgroup T* p_row = p_sg + coord.x * DKV_SS + coord.y;

    for (uint g = 0; g < group_size; ++g) {{
        const uint head_q = map_kv_to_q(head_kv, g, H_kv, group_size);
        const ulong q_off = (ulong)(batch_idx * H_q + head_q) * N_q;
        device const T* Q_ptr = Q + q_off * D_QK;
        device const T* dO_ptr = dO + q_off * D_V;

        for (int q_start = q_bounds.x; q_start < q_bounds.y; q_start += DKV_BI) {{
            if (tid < DKV_BI) {{
                uint gq = (uint)q_start + tid;
                smem_lse[tid]   = (gq < N_q) ? L[q_off + gq]     : INFINITY;
                smem_delta[tid] = (gq < N_q) ? D_vec[q_off + gq] : 0.0f;
            }}
            load_tile<DKV_BI, DKV_TG, true>(dO_ptr, smem_do, (uint)q_start, N_q, tid);
            if (!DKV_ALIAS) load_tile<DKV_BI, DKV_TG, false>(Q_ptr, smem_a, (uint)q_start, N_q, tid);
            SYNC();

            simdgroup_matrix<float, 8, 8> dp_frag[DKV_BT], s_frag[DKV_BT];
            mma_nt<DKV_BT, true>(v_frag, smem_do, dp_frag);

            if (DKV_ALIAS) {{
                SYNC();
                load_tile<DKV_BI, DKV_TG, false>(Q_ptr, smem_a, (uint)q_start, N_q, tid);
                SYNC();
            }}

            mma_nt<DKV_BT, false>(k_frag, smem_a, s_frag);
            const bool interior = tile_interior(q_start, DKV_BI, (int)k_start, DKV_BO, N_q, N_k, causal_offset, window_size);

            #pragma unroll
            for (uint t = 0; t < DKV_BT; ++t) {{
                #pragma unroll
                for (uint e = 0; e < 2u; ++e) {{
                    uint c = t * 8u + coord.y + e;
                    int gq = q_start + (int)c;
                    float ds = 0.0f;
                    if (interior || (k_valid && gq < (int)N_q && qk_in_bounds(gq, (int)k_row, causal_offset, window_size) && full_mask_ok(key_mask, batch_idx, head_q, (uint)gq, k_row, mask_sb, mask_sh, mask_sq))) {{
                        float sec2;
                        float prob = prob_and_sec2(s_frag[t].thread_elements()[e], smem_lse[c], score_scale, softclamp, inv_softclamp, sec2);
                        ds = prob * sec2 * (dp_frag[t].thread_elements()[e] - smem_delta[c]);
                    }}
                    p_row[t * 8u + e] = T(ds);
                }}
            }}

            mma_nn_acc<DKV_BT, DKV_SS, false>(p_sg, smem_a, dk_acc);
            SYNC();
        }}
    }}

    store_sg_tile<false>(dk_acc, dK + kv_off * D_QK, k_start + sg * 8u, N_k, coord, scale);
}}

#endif
"""

@lru_cache(maxsize = 128)
def compile_flash_kernels(spec: FlashSpec) -> FlashKernels:
    _, elem_bytes = DTYPE_TO_MSL[spec.dtype]
    dim_qk_pad = round_up_multiple(spec.dim_qk, 8)
    dim_v_pad = round_up_multiple(spec.dim_v, 8)
    fwd, dq, split_dkv, dkv = select_flash_tiles(dim_qk_pad, dim_v_pad, elem_bytes)

    return FlashKernels(
        lib = torch.mps.compile_shader(build_flash_metal_source(spec, dim_qk_pad, dim_v_pad, fwd, dq, split_dkv, dkv)),
        split_dkv = split_dkv,
        fwd_threads = fwd.num_simds * 32,
        fwd_block_q = fwd.num_simds * 8,
        bwd_threads = dq.num_simds * 32,
        bwd_block_q = dq.num_simds * 8,
        bwd_block_kv = dkv.num_simds * 8
    )

def launch_flash_forward(
    q: Tensor, k: Tensor, v: Tensor,
    mask_u8: Tensor | None, is_full_mask: bool, mask_strides: tuple[int, int, int],
    sink_logits: Tensor | None,
    causal: bool, scale: float, softclamp_value: float, window_size: int, gqa_mod_layout: bool
):
    q, k, v = (ensure_aligned(t) for t in (q, k, v))
    batch, heads, q_len, dim_qk = shape(q, 'b h n d')
    _, kv_heads, k_len, dim_v = shape(v, 'b hkv n d')

    sink_f32, sink_per_query = normalize_sink(sink_logits, batch, heads, q_len)

    spec = FlashSpec(
        dtype = q.dtype, dim_qk = dim_qk, dim_v = dim_v,
        causal = causal, has_window = window_size > 0,
        has_key_mask = exists(mask_u8) and not is_full_mask,
        has_full_mask = exists(mask_u8) and is_full_mask,
        has_softclamp = softclamp_value > 0.,
        has_sink = exists(sink_f32), sink_per_query = sink_per_query,
        gqa_mod_layout = gqa_mod_layout
    )
    kernels = compile_flash_kernels(spec)

    out = torch.empty((batch, heads, q_len, dim_v), dtype = q.dtype, device = q.device)
    lse = torch.empty((batch, heads, q_len), dtype = torch.float32, device = q.device)
    dummy_u8, dummy_f32 = dummy_buffers(q.device.index or 0)

    kernels.lib.flash_fwd(
        q, k, v, out, lse,
        default(mask_u8, dummy_u8), default(sink_f32, dummy_f32),
        q_len, k_len, heads, kv_heads, float(scale), float(softclamp_value), int(window_size), *mask_strides,
        threads = (ceil_div(q_len, kernels.fwd_block_q) * kernels.fwd_threads, heads, batch),
        group_size = (kernels.fwd_threads, 1, 1)
    )

    return q, k, v, out, lse, mask_u8, sink_f32, spec

class MPSFlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask_u8, is_full_mask, mask_strides, sink_logits, causal, scale, softclamp_value, window_size, gqa_mod_layout):
        q, k, v, out, lse, mask_u8, sink_f32, spec = launch_flash_forward(
            q, k, v, mask_u8, is_full_mask, mask_strides, sink_logits, causal, scale, softclamp_value, window_size, gqa_mod_layout
        )
        ctx.save_for_backward(q, k, v, out, lse, mask_u8, sink_f32)
        ctx.spec = spec
        ctx.params = (float(scale), float(softclamp_value), int(window_size), mask_strides, sink_logits.dtype if exists(sink_logits) else None)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, out, lse, mask_u8, sink_f32 = ctx.saved_tensors
        spec = ctx.spec
        scale, softclamp_value, window_size, mask_strides, sink_dtype = ctx.params

        grad_out = ensure_aligned(grad_out.to(q.dtype))
        batch, heads, q_len, _ = shape(q, 'b h n d')
        _, kv_heads, k_len, _ = shape(v, 'b hkv n d')

        kernels = compile_flash_kernels(spec)
        mask_buf = default(mask_u8, dummy_buffers(q.device.index or 0)[0])

        delta_vec = torch.empty((batch, heads, q_len), dtype = torch.float32, device = q.device)
        kernels.lib.flash_bwd_delta(
            out, grad_out, delta_vec, q_len, heads,
            threads = (q_len * 32, heads, batch), group_size = (32, 1, 1)
        )

        grad_q = grad_k = grad_v = grad_sink = None
        common = (q_len, k_len, heads, kv_heads, scale, softclamp_value, window_size, *mask_strides)

        if ctx.needs_input_grad[0]:
            grad_q = torch.empty_like(q)
            kernels.lib.flash_bwd_dq(
                q, k, v, grad_out, lse, delta_vec, grad_q, mask_buf, *common,
                threads = (ceil_div(q_len, kernels.bwd_block_q) * kernels.bwd_threads, heads, batch),
                group_size = (kernels.bwd_threads, 1, 1)
            )

        need_k, need_v = ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        kv_launch = dict(
            threads = (ceil_div(k_len, kernels.bwd_block_kv) * kernels.bwd_threads, kv_heads, batch),
            group_size = (kernels.bwd_threads, 1, 1)
        )

        if not kernels.split_dkv and (need_k or need_v):
            dk_buf, dv_buf = torch.empty_like(k), torch.empty_like(v)
            kernels.lib.flash_bwd_dkv(q, k, v, grad_out, lse, delta_vec, dk_buf, dv_buf, mask_buf, *common, **kv_launch)
            grad_k = dk_buf if need_k else None
            grad_v = dv_buf if need_v else None

        if kernels.split_dkv and need_v:
            grad_v = torch.empty_like(v)
            kernels.lib.flash_bwd_dv(q, k, grad_out, lse, grad_v, mask_buf, *common, **kv_launch)

        if kernels.split_dkv and need_k:
            grad_k = torch.empty_like(k)
            kernels.lib.flash_bwd_dk(q, k, v, grad_out, lse, delta_vec, grad_k, mask_buf, *common, **kv_launch)

        if exists(sink_f32) and ctx.needs_input_grad[6]:
            grad_sink = compute_sink_grad(sink_f32, lse, delta_vec, heads, spec.sink_per_query, sink_dtype)

        return grad_q, grad_k, grad_v, None, None, None, grad_sink, None, None, None, None, None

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
    device const uchar* key_mask, uint batch_idx, uint q_pos, uint k_pos, uint mask_sb, uint mask_sh, uint mask_sq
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
        out.prob[h] = prob_and_sec2(s_mix, smem_lse[h * stat_stride + stat_pos], th_score_scale, softclamp, inv_softclamp, out.sec2[h]);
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
    device const float* W_pre, float scale, threadgroup float* smem_s, uint elem
) {{
    float ds[H_Q];
    for (uint h = 0; h < H_Q; ++h) ds[h] = bwd.ds_ps[h];

    for (uint u = 0; u < H_Q; ++u) {{
        float d_st = bwd.prob[u] * (bwd.dA[u] - smem_delta[u * stat_stride + stat_pos]) * bwd.sec2[u];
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
    device float* dst_f32, uint row_base, uint max_rows, uint tid, uint sg, uint2 coord
) {{
    constexpr uint EXACT = Dim<IS_V>::EXACT, TILES = Dim<IS_V>::TILES;

    for (uint e = tid; e < TH_ELEMS; e += TH_TG) {{
        uint r = e / TH_BK;
        p_tile[r * TH_PS + (e - r * TH_BK)] = T(weight_head[e]);
    }}
    SYNC();

    simdgroup_matrix<float, 8, 8> acc[TILES];
    zero_acc<TILES>(acc);
    mma_nn_acc<TH_BT, TH_PS, IS_V>(p_tile + (sg * 8u) * TH_PS, b_smem, acc);

    const uint global_row = row_base + sg * 8u + coord.x;
    if (global_row < max_rows) {{
        device float* row_dst = dst_f32 + global_row * EXACT;
        #pragma unroll
        for (uint dk = 0; dk < TILES; ++dk) {{
            uint col = dk * 8u + coord.y;
            if (col < EXACT) row_dst[col] += acc[dk].thread_elements()[0];
            if (col + 1u < EXACT) row_dst[col + 1u] += acc[dk].thread_elements()[1];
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
    uint batch_idx, uint q_start, uint k_start, uint N_q, uint N_k, uint H_kv, uint tid, uint sg, uint2 coord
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
            talking_accum_head_mma<IS_V>(smem_weights + head_q * TH_ELEMS, smem_p_tile, smem_b, dst_f32 + q_off * EXACT, q_start, N_q, tid, sg, coord);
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
    constant uint& N_q [[buffer(6)]], constant uint& N_k [[buffer(7)]], constant uint& H_kv [[buffer(8)]],
    constant float& scale [[buffer(9)]], constant float& softclamp [[buffer(10)]], constant uint& window_size [[buffer(11)]],
    constant uint& mask_sb [[buffer(12)]], constant uint& mask_sh [[buffer(13)]], constant uint& mask_sq [[buffer(14)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {{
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
            run_max[idx] = (SINK_PER_QUERY ? sink[(ulong)(batch_idx * H_Q + h) * N_q + q_row] : sink[h]) * LOG2E_F;
            run_sum[idx] = 1.0f;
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
                float val = valid ? score_log2(s_mix, th_score_scale, softclamp, inv_softclamp) : -INFINITY;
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
    constant uint& N_q [[buffer(9)]], constant uint& N_k [[buffer(10)]], constant uint& H_kv [[buffer(11)]],
    constant float& scale [[buffer(12)]], constant float& softclamp [[buffer(13)]], constant uint& window_size [[buffer(14)]],
    constant uint& mask_sb [[buffer(15)]], constant uint& mask_sh [[buffer(16)]], constant uint& mask_sq [[buffer(17)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {{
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
                prob[h] = fast::exp2(score_log2(s_mix, th_score_scale, softclamp, inv_softclamp) - smem_lse[h * TH_BO + r]);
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
    constant uint& N_q [[buffer(12)]], constant uint& N_k [[buffer(13)]], constant uint& H_kv [[buffer(14)]],
    constant float& scale [[buffer(15)]], constant float& softclamp [[buffer(16)]], constant uint& window_size [[buffer(17)]],
    constant uint& mask_sb [[buffer(18)]], constant uint& mask_sh [[buffer(19)]], constant uint& mask_sq [[buffer(20)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {{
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
        talking_load_scores<true, true>(dO, V, smem_a, smem_b, smem_dp, batch_idx, q_start, (uint)k_start, N_q, N_k, H_kv, tid, sg);

        for (uint e = tid; e < TH_ELEMS; e += TH_TG) {{
            uint r = e / TH_BK, c = e - r * TH_BK;
            uint gq = q_start + r;
            int gk = k_start + (int)c;
            bool valid = qk_valid((int)gq, gk, c, N_q, N_k, causal_offset, window_size, smem_mask);

            float prob[H_Q], dA[H_Q];
            if (valid) {{
                TalkingBwd bwd = talking_elem_bwd(smem_s, smem_dp, e, scale, smem_lse, r, TH_BO, W_pre, W_post, W_ps, softclamp, inv_softclamp, key_mask, batch_idx, gq, (uint)gk, mask_sb, mask_sh, mask_sq);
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
                    prob[h] = dA[h] = smem_dp[h * TH_ELEMS + e] = 0.0f;
                    if (!HAS_PRE_SCALE_POST) smem_s[h * TH_ELEMS + e] = 0.0f;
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
                TalkingBwd bwd = talking_elem_bwd(smem_s, smem_dp, e, scale, smem_lse, r, TH_BO, W_pre, W_post, W_ps, softclamp, inv_softclamp, key_mask, batch_idx, gq, (uint)gk, mask_sb, mask_sh, mask_sq);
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

// backward dQ + dW_pre

kernel void talking_bwd_dq(
    device const T* Q [[buffer(0)]], device const T* K [[buffer(1)]], device const T* V [[buffer(2)]], device const T* dO [[buffer(3)]],
    device const float* L [[buffer(4)]], device const float* D_vec [[buffer(5)]], device float* dQ_f32 [[buffer(6)]],
    device const float* W_pre [[buffer(7)]], device const float* W_post [[buffer(8)]], device const float* W_ps [[buffer(9)]],
    device float* dW_pre_partials [[buffer(10)]], device const uchar* key_mask [[buffer(11)]],
    constant uint& N_q [[buffer(12)]], constant uint& N_k [[buffer(13)]], constant uint& H_kv [[buffer(14)]],
    constant float& scale [[buffer(15)]], constant float& softclamp [[buffer(16)]], constant uint& window_size [[buffer(17)]],
    constant uint& do_dq [[buffer(18)]],
    constant uint& mask_sb [[buffer(19)]], constant uint& mask_sh [[buffer(20)]], constant uint& mask_sq [[buffer(21)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {{
    const uint num_q_blocks = (N_q + TH_BO - 1u) / TH_BO;
    const uint q_block = lpt_q_block(tg.x, N_q, TH_BO);
    const uint q_start = q_block * TH_BO;
    if (q_start >= N_q) return;

    const uint batch_idx = tg.z;
    const uint2 coord = sg_lane_coord(lane);
    device float* dw_pre_dst = dW_pre_partials + ((ulong)batch_idx * num_q_blocks + q_block) * (H_Q * H_Q);
    device const uchar* mask_ptr = key_mask + (HAS_KEY_MASK ? (ulong)batch_idx * N_k : 0);

    alignas(16) threadgroup T smem_a[TH_BO * D_MAX_STRIDE];
    alignas(16) threadgroup T smem_b[TH_BK * D_MAX_STRIDE];
    threadgroup T smem_p_tile[TH_BO * TH_PS];
    threadgroup float smem_s[H_Q * TH_ELEMS], smem_dp[H_Q * TH_ELEMS], smem_lse[H_Q * TH_BO], smem_delta[H_Q * TH_BO];
    threadgroup uchar smem_mask[HAS_KEY_MASK ? TH_BK : 1];

    load_head_stat<TH_BO>(L, smem_lse, batch_idx, q_start, N_q, INFINITY, tid);
    load_head_stat<TH_BO>(D_vec, smem_delta, batch_idx, q_start, N_q, 0.0f, tid);
    SYNC();

    const int causal_offset = (int)N_k - (int)N_q;
    const int2 k_bounds = k_loop_bounds(q_start, TH_BO, TH_BK, N_q, N_k, causal_offset, window_size);
    const float inv_softclamp = HAS_SOFTCLAMP ? (1.0f / softclamp) : 0.0f;

    for (int k_start = k_bounds.x; k_start < k_bounds.y; k_start += TH_BK) {{
        load_key_mask_tile(mask_ptr, smem_mask, k_start, N_k, TH_BK, tid);
        talking_load_scores<false, true>(Q, K, smem_a, smem_b, smem_s, batch_idx, q_start, (uint)k_start, N_q, N_k, H_kv, tid, sg);
        talking_load_scores<true, true>(dO, V, smem_a, smem_b, smem_dp, batch_idx, q_start, (uint)k_start, N_q, N_k, H_kv, tid, sg);

        for (uint e = tid; e < TH_ELEMS; e += TH_TG) {{
            uint r = e / TH_BK, c = e - r * TH_BK;
            uint gq = q_start + r;
            int gk = k_start + (int)c;
            if (!qk_valid((int)gq, gk, c, N_q, N_k, causal_offset, window_size, smem_mask)) {{
                for (uint h = 0; h < H_Q; ++h) {{
                    if (HAS_PRE) smem_dp[h * TH_ELEMS + e] = 0.0f;
                    else         smem_s[h * TH_ELEMS + e] = 0.0f;
                }}
                continue;
            }}

            TalkingBwd bwd = talking_elem_bwd(smem_s, smem_dp, e, scale, smem_lse, r, TH_BO, W_pre, W_post, W_ps, softclamp, inv_softclamp, key_mask, batch_idx, gq, (uint)gk, mask_sb, mask_sh, mask_sq);
            if (HAS_PRE) {{
                for (uint u = 0; u < H_Q; ++u)
                    smem_dp[u * TH_ELEMS + e] = bwd.prob[u] * (bwd.dA[u] - smem_delta[u * TH_BO + r]) * bwd.sec2[u];
            }} else {{
                talking_store_ds(bwd, smem_delta, r, TH_BO, W_pre, scale, smem_s, e);
            }}
        }}
        SYNC();

        if (HAS_PRE) {{
            accum_dw_mat(smem_dp, smem_s, dw_pre_dst, scale, tid);
            SYNC();
        }}

        if (!do_dq) continue;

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
                TalkingBwd bwd = talking_elem_bwd(smem_s, smem_dp, e, scale, smem_lse, r, TH_BO, W_pre, W_post, W_ps, softclamp, inv_softclamp, key_mask, batch_idx, gq, (uint)gk, mask_sb, mask_sh, mask_sq);
                talking_store_ds(bwd, smem_delta, r, TH_BO, W_pre, scale, smem_s, e);
            }}
            SYNC();
        }}

        talking_accum_q_heads<false>(K, smem_s, smem_p_tile, smem_b, dQ_f32, batch_idx, q_start, (uint)k_start, N_q, N_k, H_kv, tid, sg, coord);
    }}
}}

// backward dK + dV (parallel over KV blocks -> zero atomics)

kernel void talking_bwd_dkv(
    device const T* Q [[buffer(0)]], device const T* K [[buffer(1)]], device const T* V [[buffer(2)]], device const T* dO [[buffer(3)]],
    device const float* L [[buffer(4)]], device const float* D_vec [[buffer(5)]],
    device float* dK_f32 [[buffer(6)]], device float* dV_f32 [[buffer(7)]],
    device const float* W_pre [[buffer(8)]], device const float* W_post [[buffer(9)]], device const float* W_ps [[buffer(10)]],
    device const uchar* key_mask [[buffer(11)]],
    constant uint& N_q [[buffer(12)]], constant uint& N_k [[buffer(13)]], constant uint& H_kv [[buffer(14)]],
    constant float& scale [[buffer(15)]], constant float& softclamp [[buffer(16)]], constant uint& window_size [[buffer(17)]],
    constant uint& do_dk [[buffer(18)]], constant uint& do_dv [[buffer(19)]],
    constant uint& mask_sb [[buffer(20)]], constant uint& mask_sh [[buffer(21)]], constant uint& mask_sq [[buffer(22)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {{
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

            TalkingBwd bwd = talking_elem_bwd(smem_s, smem_dp, e, scale, smem_lse, c, TH_BK, W_pre, W_post, W_ps, softclamp, inv_softclamp, key_mask, batch_idx, q_col, k_row, mask_sb, mask_sh, mask_sq);
            for (uint h = 0; h < H_Q; ++h) smem_dp[h * TH_ELEMS + e] = bwd.a_hat[h];
            talking_store_ds(bwd, smem_delta, c, TH_BK, W_pre, scale, smem_s, e);
        }}
        SYNC();

        for (uint head_kv = 0; head_kv < H_kv; ++head_kv) {{
            const ulong kv_off = (ulong)(batch_idx * H_kv + head_kv) * N_k;
            for (uint g = 0; g < group_size; ++g) {{
                ulong q_off = (ulong)(batch_idx * H_Q + map_kv_to_q(head_kv, g, H_kv, group_size)) * N_q;
                uint head_q = map_kv_to_q(head_kv, g, H_kv, group_size);

                if (do_dv) {{
                    load_tile<TH_BK, TH_TG, true>(dO + q_off * D_V, smem_b, (uint)q_start, N_q, tid);
                    SYNC();
                    talking_accum_head_mma<true>(smem_dp + head_q * TH_ELEMS, smem_p_tile, smem_b, dV_f32 + kv_off * D_V, k_start, N_k, tid, sg, coord);
                }}

                if (do_dk) {{
                    load_tile<TH_BK, TH_TG, false>(Q + q_off * D_QK, smem_b, (uint)q_start, N_q, tid);
                    SYNC();
                    talking_accum_head_mma<false>(smem_s + head_q * TH_ELEMS, smem_p_tile, smem_b, dK_f32 + kv_off * D_QK, k_start, N_k, tid, sg, coord);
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
    causal: bool, scale: float, softclamp_value: float, window_size: int, gqa_mod_layout: bool
):
    q, k, v = (ensure_aligned(t) for t in (q, k, v))
    batch, heads, q_len, dim_qk = shape(q, 'b h n d')
    _, kv_heads, k_len, dim_v = shape(v, 'b hkv n d')
    assert 1 <= heads <= 32, f'mps_flash_attention with talking heads supports heads <= 32, got {heads}'

    sink_f32, sink_per_query = normalize_sink(sink_logits, batch, heads, q_len)
    pre_w = normalize_talking_heads(pre_talking_heads, heads)
    post_w = normalize_talking_heads(post_talking_heads, heads)
    ps_w = normalize_talking_heads(pre_scale_post_talking_heads, heads)

    spec = TalkingHeadsSpec(
        dtype = q.dtype, dim_qk = dim_qk, dim_v = dim_v,
        causal = causal, has_window = window_size > 0,
        has_key_mask = exists(mask_u8) and not is_full_mask,
        has_full_mask = exists(mask_u8) and is_full_mask,
        has_softclamp = softclamp_value > 0.,
        has_sink = exists(sink_f32), sink_per_query = sink_per_query, gqa_mod_layout = gqa_mod_layout,
        heads = heads, has_pre = exists(pre_w), has_post = exists(post_w), has_pre_scale_post = exists(ps_w)
    )
    kernels = compile_talking_heads_kernels(spec)

    lse = torch.empty((batch, heads, q_len), dtype = torch.float32, device = q.device)
    out_f32 = torch.zeros((batch, heads, q_len, dim_v), dtype = torch.float32, device = q.device)
    dummy_u8, dummy_f32 = dummy_buffers(q.device.index or 0)
    q_launch = dict(threads = (ceil_div(q_len, kernels.block_outer) * kernels.threads, 1, batch), group_size = (kernels.threads, 1, 1))
    common = (q_len, k_len, kv_heads, float(scale), float(softclamp_value), int(window_size))

    kernels.lib.talking_fwd_lse(
        q, k, lse, default(pre_w, dummy_f32), default(mask_u8, dummy_u8), default(sink_f32, dummy_f32), *common, *mask_strides, **q_launch
    )
    kernels.lib.talking_fwd_out(
        q, k, v, lse, out_f32,
        default(pre_w, dummy_f32), default(post_w, dummy_f32), default(ps_w, dummy_f32), default(mask_u8, dummy_u8), *common, *mask_strides, **q_launch
    )

    return q, k, v, cast_dtype(out_f32, q.dtype), lse, mask_u8, sink_f32, pre_w, post_w, ps_w, spec

class MPSTalkingHeadsFlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, q, k, v, mask_u8, is_full_mask, mask_strides, sink_logits,
        pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads,
        causal, scale, softclamp_value, window_size, gqa_mod_layout
    ):
        q, k, v, out, lse, mask_u8, sink_f32, pre_w, post_w, ps_w, spec = launch_talking_heads_forward(
            q, k, v, mask_u8, is_full_mask, mask_strides, sink_logits,
            pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads,
            causal, scale, softclamp_value, window_size, gqa_mod_layout
        )

        ctx.save_for_backward(q, k, v, out, lse, mask_u8, sink_f32, pre_w, post_w, ps_w)
        ctx.spec = spec
        ctx.params = (
            float(scale), float(softclamp_value), int(window_size), mask_strides,
            sink_logits.dtype if exists(sink_logits) else None,
            *((t.shape, t.dtype) if exists(t) else None for t in (pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads))
        )
        return out

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, out, lse, mask_u8, sink_f32, pre_w, post_w, ps_w = ctx.saved_tensors
        spec = ctx.spec
        scale, softclamp_value, window_size, mask_strides, sink_dtype, pre_meta, post_meta, ps_meta = ctx.params

        grad_out = ensure_aligned(grad_out.to(q.dtype))
        batch, heads, q_len, dim_qk = shape(q, 'b h n d')
        _, kv_heads, k_len, dim_v = shape(v, 'b hkv n d')

        kernels = compile_talking_heads_kernels(spec)
        dummy_u8, dummy_f32 = dummy_buffers(q.device.index or 0)
        mask_buf = default(mask_u8, dummy_u8)
        weights = (default(pre_w, dummy_f32), default(post_w, dummy_f32), default(ps_w, dummy_f32))

        num_q_blocks = ceil_div(q_len, kernels.block_outer)
        q_launch = dict(threads = (num_q_blocks * kernels.threads, 1, batch), group_size = (kernels.threads, 1, 1))
        common = (q_len, k_len, kv_heads, scale, softclamp_value, window_size)

        grad_q = grad_k = grad_v = grad_sink = grad_pre = grad_post = grad_ps = None

        if spec.has_post or spec.has_pre_scale_post:
            delta_vec = torch.empty((batch, heads, q_len), dtype = torch.float32, device = q.device)
            post_partials = torch.zeros((batch * num_q_blocks, heads, heads), dtype = torch.float32, device = q.device) if spec.has_post else dummy_f32
            ps_partials = torch.zeros((batch * num_q_blocks, heads, heads), dtype = torch.float32, device = q.device) if spec.has_pre_scale_post else dummy_f32

            kernels.lib.talking_bwd_delta_dw(q, k, v, grad_out, lse, delta_vec, *weights, post_partials, ps_partials, mask_buf, *common, *mask_strides, **q_launch)

            if spec.has_post and ctx.needs_input_grad[8]:
                grad_post = reduce_talking_heads_grad(post_partials, post_meta)
            if spec.has_pre_scale_post and ctx.needs_input_grad[9]:
                grad_ps = reduce_talking_heads_grad(ps_partials, ps_meta)
        else:
            delta_vec = (out.float() * grad_out.float()).sum(dim = -1).contiguous()

        need_q, need_k, need_v = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        need_pre = spec.has_pre and ctx.needs_input_grad[7]

        if need_q or need_pre:
            dq_f32 = torch.zeros((batch, heads, q_len, dim_qk), dtype = torch.float32, device = q.device) if need_q else dummy_f32
            pre_partials = torch.zeros((batch * num_q_blocks, heads, heads), dtype = torch.float32, device = q.device) if spec.has_pre else dummy_f32

            kernels.lib.talking_bwd_dq(q, k, v, grad_out, lse, delta_vec, dq_f32, *weights, pre_partials, mask_buf, *common, int(need_q), *mask_strides, **q_launch)

            if need_q:
                grad_q = cast_dtype(dq_f32, q.dtype)
            if need_pre:
                grad_pre = reduce_talking_heads_grad(pre_partials, pre_meta)

        if need_k or need_v:
            dk_f32 = torch.zeros((batch, kv_heads, k_len, dim_qk), dtype = torch.float32, device = q.device) if need_k else dummy_f32
            dv_f32 = torch.zeros((batch, kv_heads, k_len, dim_v), dtype = torch.float32, device = q.device) if need_v else dummy_f32

            kernels.lib.talking_bwd_dkv(
                q, k, v, grad_out, lse, delta_vec, dk_f32, dv_f32, *weights, mask_buf, *common, int(need_k), int(need_v), *mask_strides,
                threads = (ceil_div(k_len, kernels.block_outer) * kernels.threads, 1, batch), group_size = (kernels.threads, 1, 1)
            )

            if need_k:
                grad_k = cast_dtype(dk_f32, k.dtype)
            if need_v:
                grad_v = cast_dtype(dv_f32, v.dtype)

        if exists(sink_f32) and ctx.needs_input_grad[6]:
            grad_sink = compute_sink_grad(sink_f32, lse, delta_vec, heads, spec.sink_per_query, sink_dtype)

        return grad_q, grad_k, grad_v, None, None, None, grad_sink, grad_pre, grad_post, grad_ps, None, None, None, None, None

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
    pre_scale_post_talking_heads: Tensor | None = None
) -> Tensor:
    assert_mps_flash_available()
    assert all(t.device.type == 'mps' for t in (q, k, v)), f'mps_flash_attention expects MPS tensors, got {(q.device, k.device, v.device)}'
    assert q.dtype in DTYPE_TO_MSL and k.dtype == q.dtype == v.dtype, f'unsupported or mismatched dtypes {(q.dtype, k.dtype, v.dtype)}'

    if is_shape(k, 'b n d'):
        k, v = tuple(rearrange(t, 'b n d -> b 1 n d') for t in (k, v))

    batch, heads, q_len, dim_qk = shape(q, 'b h n d')
    _, kv_heads, k_len, _ = shape(k, 'b hkv n d', b = batch, d = dim_qk)
    dim_v = size(v, 'b hkv n [d]', b = batch, hkv = kv_heads, n = k_len)

    shape(q, 'b (g hkv) n d', hkv = kv_heads)
    assert 1 <= dim_qk <= 256 and 1 <= dim_v <= 256

    if q_len == 0 or k_len == 0:
        return torch.zeros((batch, heads, q_len, dim_v), dtype = q.dtype, device = q.device)

    attn_scale = float(default(scale, dim_qk ** -0.5))
    softclamp = float(default(softclamp_value, 0.))
    window = int(default(window_size, 0))
    mask_u8, is_full_mask, mask_strides, row_alive = normalize_flash_mask(key_mask, attn_mask, batch, heads, q_len, k_len, causal = causal, window_size = window)

    if any(exists(w) for w in (pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads)):
        talking_args = (
            q, k, v, mask_u8, is_full_mask, mask_strides, sink_logits,
            pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads,
            causal, attn_scale, softclamp, window, gqa_mod_layout
        )

        if not needs_autograd(q, k, v, sink_logits, pre_talking_heads, post_talking_heads, pre_scale_post_talking_heads):
            out = launch_talking_heads_forward(*talking_args)[3]
        else:
            out = MPSTalkingHeadsFlashAttention.apply(*talking_args)

        if exists(row_alive) and (exists(post_talking_heads) or exists(pre_scale_post_talking_heads)):
            out = out * row_alive

        return out

    args = (q, k, v, mask_u8, is_full_mask, mask_strides, sink_logits, causal, attn_scale, softclamp, window, gqa_mod_layout)

    if not needs_autograd(q, k, v, sink_logits):
        return launch_flash_forward(*args)[3]

    return MPSFlashAttention.apply(*args)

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
    k, v = k.contiguous(), v.contiguous()
    batch, kv_heads, seq_len, dim_k = shape(k, 'b hkv n d')
    dim_v = size(v, 'b hkv n [dv]', b = batch, hkv = kv_heads, n = seq_len)
    has_beta = exists(beta)

    if has_beta:
        assert beta.device.type == 'mps'
        shape(beta, 'b hkv n', b = batch, hkv = kv_heads, n = seq_len)

    beta_buf = beta.to(k.dtype).contiguous() if has_beta else k.new_empty(1)
    key_mask_u8 = normalize_flash_mask(key_mask, None, batch, 1, 1, seq_len)[0]
    dummy_u8 = dummy_buffers(k.device.index or 0)[0]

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

class MPSLucidPrecondition(torch.autograd.Function):
    @staticmethod
    def forward(ctx, k, v, beta, key_mask, scale, chunk_size, eps):
        k_norm, inv_rms, precond_f32, v_contig, beta_buf, key_mask_u8, chunk_len, spec = launch_lucid_precond_forward(
            k, v, beta, key_mask, scale, chunk_size, eps
        )
        ctx.save_for_backward(k_norm, inv_rms, precond_f32, v_contig if spec.has_beta else None, beta_buf, key_mask_u8)
        ctx.spec = spec
        ctx.params = (float(scale), chunk_len, v.dtype, beta.dtype if exists(beta) else k.dtype)
        return cast_dtype(precond_f32, v.dtype)

    @staticmethod
    def backward(ctx, grad_precond):
        k_norm, inv_rms, precond_f32, v_saved, beta_buf, key_mask_u8 = ctx.saved_tensors
        spec = ctx.spec
        scale, chunk_len, v_dtype, beta_dtype = ctx.params

        grad_precond = grad_precond.contiguous().to(v_dtype)
        batch, kv_heads, seq_len, dim_k = shape(k_norm, 'b hkv n dk')
        dim_v = size(precond_f32, 'b hkv n [dv]')

        kernels = compile_lucid_kernels(spec)
        mask_buf = default(key_mask_u8, dummy_buffers(precond_f32.device.index or 0)[0])
        scale_log2, diag_shift_log2 = scale * LOG2E, (float(dim_k) * scale) * LOG2E

        grad_v_tilde_f32 = torch.empty((batch, kv_heads, seq_len, dim_v), dtype = torch.float32, device = precond_f32.device)
        kernels.lib.lucid_tril_solve_bwd_dv(
            k_norm, grad_precond, beta_buf, mask_buf, grad_v_tilde_f32,
            seq_len, dim_k, dim_v, kv_heads, chunk_len, scale_log2, diag_shift_log2,
            threads = (ceil_div(seq_len, chunk_len) * kernels.solve_threads, kv_heads, batch),
            group_size = (kernels.solve_threads, 1, 1)
        )

        if ctx.needs_input_grad[1]:
            grad_v_f32 = grad_v_tilde_f32 * rearrange(beta_buf.float(), 'b h n -> b h n 1') if spec.has_beta else grad_v_tilde_f32
            grad_v_out = cast_dtype(grad_v_f32, v_dtype)
        else:
            grad_v_out = None

        need_k = ctx.needs_input_grad[0]
        need_beta = spec.has_beta and ctx.needs_input_grad[2]

        if not (need_k or need_beta):
            return None, grad_v_out, None, None, None, None, None

        grad_k_buf = torch.empty((batch, kv_heads, seq_len, dim_k), dtype = v_dtype, device = precond_f32.device)
        grad_beta_buf = (
            torch.empty((batch, kv_heads, seq_len), dtype = torch.float32, device = precond_f32.device)
            if spec.has_beta else dummy_buffers(precond_f32.device.index or 0)[1]
        )
        num_bwd_blocks = ceil_div(seq_len, chunk_len) * ceil_div(chunk_len, kernels.bwd_dk_block)

        kernels.lib.lucid_tril_solve_bwd_dk(
            k_norm, inv_rms, precond_f32, grad_v_tilde_f32, beta_buf, mask_buf, grad_k_buf, grad_beta_buf,
            seq_len, dim_k, dim_v, kv_heads, chunk_len, scale, scale_log2, diag_shift_log2,
            threads = (num_bwd_blocks * kernels.bwd_dk_threads, kv_heads, batch),
            group_size = (kernels.bwd_dk_threads, 1, 1)
        )

        grad_beta_out = None
        if need_beta:
            grad_beta_f32 = grad_beta_buf + (grad_v_tilde_f32 * v_saved.float()).sum(dim = -1)
            grad_beta_out = grad_beta_f32.to(beta_dtype)

        return (
            grad_k_buf if need_k else None,
            grad_v_out,
            grad_beta_out,
            None, None, None, None
        )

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

    _, _, seq_len, head_dim = shape(k, 'b h n d')

    if seq_len == 0:
        return torch.zeros_like(v)

    scale = float(default(scale, head_dim ** -0.5))

    if not needs_autograd(k, v, beta):
        return cast_dtype(launch_lucid_precond_forward(k, v, beta, key_mask, scale, chunk_size, eps)[2], v.dtype)

    return MPSLucidPrecondition.apply(k, v, beta, key_mask, scale, chunk_size, float(eps))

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
    eps: float = 1e-6
) -> Tensor:
    precond_values = mps_lucid_precondition(
        k, v, beta = beta, scale = size(k, 'b h n [d]') ** -0.5, chunk_size = chunk_size, key_mask = key_mask, eps = eps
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
        pre_scale_post_talking_heads = pre_scale_post_talking_heads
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
    num_splits: int | None = None
) -> tuple[Tensor, Tensor]:
    assert_mps_flash_available()
    assert all(t.device.type == 'mps' and t.dtype == q_new.dtype for t in (q_new, k_new, v_new, k_past, y_past))
    assert q_new.dtype in DTYPE_TO_MSL

    q_new, k_new, v_new, k_past, y_past = (t.contiguous() for t in (q_new, k_new, v_new, k_past, y_past))
    batch, heads, _, head_dim = shape(q_new, 'b h 1 d')
    _, kv_heads, past_len, _ = shape(k_past, 'b hkv l d', b = batch, d = head_dim)

    shape(q_new, 'b (g hkv) 1 d', hkv = kv_heads)
    shape(k_new, 'b hkv 1 d', b = batch, hkv = kv_heads, d = head_dim)
    shape(v_new, 'b hkv 1 d', b = batch, hkv = kv_heads, d = head_dim)
    shape(y_past, 'b hkv l d', b = batch, hkv = kv_heads, l = past_len, d = head_dim)

    gqa_ratio = heads // kv_heads
    assert 1 <= head_dim <= 128 and gqa_ratio <= 16

    has_beta = exists(beta_new)
    if has_beta:
        assert beta_new.device.type == 'mps'
        assert is_shape(beta_new, 'b hkv 1', b = batch, hkv = kv_heads) or is_shape(beta_new, 'b hkv', b = batch, hkv = kv_heads)

    if past_len == 0:
        y0 = (v_new.float() * beta_new.float().reshape(batch, kv_heads, 1, 1)).to(v_new.dtype) if has_beta else v_new.clone()
        pattern = 'b hkv 1 d -> b (r hkv) 1 d' if gqa_mod_layout else 'b hkv 1 d -> b (hkv r) 1 d'
        return repeat(y0, pattern, r = gqa_ratio), y0

    assert not exists(chunk_size) or chunk_size > 0
    chunk_start = (past_len // chunk_size) * chunk_size if exists(chunk_size) else 0

    attn_scale_log2 = float(default(scale, head_dim ** -0.5)) * LOG2E
    pscale = float(default(precond_scale, head_dim ** -0.5))
    beta_buf = beta_new.to(q_new.dtype).contiguous() if has_beta else q_new.new_empty(1)
    default_splits = max(1, min(ceil_div(past_len, 64), ceil_div(32, max(1, batch * kv_heads)), 32))
    num_splits = default(num_splits, default_splits)

    lib = compile_lucid_decode_lib(LucidDecodeSpec(
        dtype = q_new.dtype,
        dim_pad = round_up_multiple(head_dim, 8),
        gqa_bucket = next(g for g in (1, 4, 8, 16) if gqa_ratio <= g),
        gqa_mod_layout = gqa_mod_layout
    ))

    device = q_new.device
    precond_partials = torch.empty((batch * kv_heads, num_splits, head_dim), dtype = torch.float32, device = device)
    out_partials = torch.empty((batch * heads, num_splits, head_dim), dtype = torch.float32, device = device)
    max_partials = torch.empty((batch * heads, num_splits), dtype = torch.float32, device = device)
    sum_partials = torch.empty((batch * heads, num_splits), dtype = torch.float32, device = device)
    out, y_new_out = torch.empty_like(q_new), torch.empty_like(v_new)

    lib.lucid_flash_decode_split(
        q_new, k_new, k_past, y_past,
        precond_partials, out_partials, max_partials, sum_partials,
        past_len, chunk_start, head_dim, heads, kv_heads, num_splits,
        attn_scale_log2, pscale * LOG2E, (float(head_dim) * pscale) * LOG2E, float(eps),
        threads = (num_splits * 128, kv_heads, batch), group_size = (128, 1, 1)
    )
    lib.lucid_flash_decode_reduce(
        q_new, k_new, v_new, beta_buf,
        precond_partials, out_partials, max_partials, sum_partials,
        out, y_new_out,
        head_dim, heads, kv_heads, num_splits, int(has_beta), attn_scale_log2,
        threads = (32, kv_heads, batch), group_size = (32, 1, 1)
    )

    return out, y_new_out
