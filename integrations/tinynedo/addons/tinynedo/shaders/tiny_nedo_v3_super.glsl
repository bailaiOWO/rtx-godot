#[compute]
#version 450
// Tiny-NeDO v3 -- Godot 4 RenderingDevice GLSL 450 Level-2 Super-Cluster V-Cycle
// Dispatched via `push_constant.pass_id` (0=clear, 1=restrict, 2=hop1, 3=hop2, 4=prolong)
// reading offsets 11272..13383 of `tiny_nedo_v3_w32.f16.bin` (26.8 KB FP16).

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

const uint W = 32u;
const float POOL_SCALE = 4096.0;
const uint OFF_WS1_W = 11272u;
const uint OFF_WS2_W = 12328u;

layout(push_constant) uniform PC {
    uint num_clusters;
    uint num_supers;
    uint pass_id;
    uint _pad0;
} pc;

layout(set = 0, binding = 0, std430) readonly buffer Weights { uint weights_u32[]; };
layout(set = 0, binding = 1, std430) readonly buffer SuperId { uint super_id[]; };
layout(set = 0, binding = 2, std430) readonly buffer SuperInv { float super_inv[]; };
layout(set = 0, binding = 3, std430) readonly buffer SuperRow { uint super_row[]; };
layout(set = 0, binding = 4, std430) readonly buffer SuperNbr { uint super_nbr[]; };
layout(set = 0, binding = 5, std430) buffer CoarseH { float coarse_h[]; };
layout(set = 0, binding = 6, std430) buffer SuperAcc { int super_acc[]; };
layout(set = 0, binding = 7, std430) buffer SuperH { float super_h[]; };
layout(set = 0, binding = 8, std430) buffer SuperOut { float super_out[]; };

float read_f16(uint idx) {
    vec2 p = unpackHalf2x16(weights_u32[idx >> 1u]);
    return ((idx & 1u) == 0u) ? p.x : p.y;
}

float silu(float x) { return x / (1.0 + exp(-clamp(x, -20.0, 20.0))); }

void main() {
    uint gid = gl_GlobalInvocationID.x;
    if (pc.pass_id == 0u) {
        if (gid < pc.num_supers * W) super_acc[gid] = 0;
    } else if (pc.pass_id == 1u) {
        if (gid >= pc.num_clusters) return;
        uint cb = gid * W, sb = super_id[gid] * W;
        for (uint o = 0u; o < W; ++o) atomicAdd(super_acc[sb + o], int(round(coarse_h[cb + o] * POOL_SCALE)));
    } else if (pc.pass_id == 2u) {
        if (gid >= pc.num_supers) return;
        uint st = super_row[gid], en = super_row[gid + 1u];
        float inv_d = 1.0 / float(max(en - st, 1u));
        float sm[32];
        for (uint o = 0u; o < W; ++o) sm[o] = 0.0;
        for (uint e = st; e < en; ++e) {
            uint nb = super_nbr[e];
            float sc = super_inv[nb] / POOL_SCALE;
            uint nbb = nb * W;
            for (uint o = 0u; o < W; ++o) sm[o] += float(super_acc[nbb + o]) * sc;
        }
        for (uint o = 0u; o < W; ++o) sm[o] *= inv_d;
        uint ob = gid * W;
        for (uint o = 0u; o < W; ++o) {
            float acc = read_f16(OFF_WS1_W + 1024u + o);
            for (uint k = 0u; k < W; ++k) acc += sm[k] * read_f16(OFF_WS1_W + k * W + o);
            super_h[ob + o] = silu(acc);
        }
    } else if (pc.pass_id == 3u) {
        if (gid >= pc.num_supers) return;
        uint st = super_row[gid], en = super_row[gid + 1u];
        float inv_d = 1.0 / float(max(en - st, 1u));
        float sm[32];
        for (uint o = 0u; o < W; ++o) sm[o] = 0.0;
        for (uint e = st; e < en; ++e) {
            uint nbb = super_nbr[e] * W;
            for (uint o = 0u; o < W; ++o) sm[o] += super_h[nbb + o];
        }
        for (uint o = 0u; o < W; ++o) sm[o] *= inv_d;
        uint ob = gid * W;
        for (uint o = 0u; o < W; ++o) {
            float acc = read_f16(OFF_WS2_W + 1024u + o);
            for (uint k = 0u; k < W; ++k) acc += sm[k] * read_f16(OFF_WS2_W + k * W + o);
            super_out[ob + o] = acc;
        }
    } else if (pc.pass_id == 4u) {
        if (gid >= pc.num_clusters) return;
        uint cb = gid * W, sb = super_id[gid] * W;
        for (uint o = 0u; o < W; ++o) coarse_h[cb + o] += super_out[sb + o];
    }
}
