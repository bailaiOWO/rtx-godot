#[compute]
#version 450
// ============================================================================
// Tiny-NeDO v2/v3 -- Godot 4 RenderingDevice GLSL 450 (nedo_coarse2)
// Adapted from `shaders/slang/tiny_nedo_v2.slang` (Apache-2.0).
// Caches Level-1 coarse hop-2 FP16 weights (2,112 B) in workgroup SRAM.
// ============================================================================
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

const uint W = 32u;
const uint WG_SIZE = 64u;
const uint WC2_BASE_U32 = 5108u; // 10216 f16 / 2
const uint WC_COUNT_U32 = 528u;  // 1056 f16 / 2

layout(push_constant) uniform NedoPC {
    uint num_verts;
    uint num_reduce_parts;
    uint num_clusters;
    uint _pad0;
} pc;

layout(set = 0, binding = 0, std430) readonly buffer WeightsBuf   { uint weights_u32[]; };
layout(set = 0, binding = 1, std430) readonly buffer CoarseRowBuf { uint coarse_row_ptr[]; };
layout(set = 0, binding = 2, std430) readonly buffer CoarseNbrBuf { uint coarse_neighbors[]; };
layout(set = 0, binding = 3, std430) readonly buffer CoarseHBuf   { float coarse_h[]; };
layout(set = 0, binding = 4, std430) writeonly buffer CoarseOutBuf { float coarse_out[]; };

shared uint s_wc_u32[528]; // 2,112 B on-chip SRAM

float wcw(uint idx) {
    vec2 pair = unpackHalf2x16(s_wc_u32[idx >> 1u]);
    return ((idx & 1u) == 0u) ? pair.x : pair.y;
}

void main() {
    uint c = gl_GlobalInvocationID.x;
    uint tid = gl_LocalInvocationID.x;

    for (uint idx = tid; idx < WC_COUNT_U32; idx += WG_SIZE) {
        s_wc_u32[idx] = weights_u32[WC2_BASE_U32 + idx];
    }
    barrier();

    if (c >= pc.num_clusters) return;

    uint st = coarse_row_ptr[c];
    uint en = coarse_row_ptr[c + 1u];
    float inv_d = 1.0 / float(max(en - st, 1u));

    float cm[32];
    for (uint o = 0u; o < W; ++o) cm[o] = 0.0;
    for (uint e = st; e < en; ++e) {
        uint nbb = coarse_neighbors[e] * W;
        for (uint o = 0u; o < W; ++o) {
            cm[o] += coarse_h[nbb + o];
        }
    }
    for (uint o = 0u; o < W; ++o) cm[o] *= inv_d;

    uint ob = c * W;
    for (uint o = 0u; o < W; ++o) {
        float acc = wcw(1024u + o);
        for (uint k = 0u; k < W; ++k) {
            acc += cm[k] * wcw(k * W + o);
        }
        coarse_out[ob + o] = acc;
    }
}
