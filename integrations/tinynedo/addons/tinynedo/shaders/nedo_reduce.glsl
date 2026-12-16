#[compute]
#version 450
// ============================================================================
// Tiny-NeDO v2/v3 -- Godot 4 RenderingDevice GLSL 450 Stage 0 (nedo_reduce)
// Adapted from `shaders/slang/tiny_nedo_v2.slang` (Apache-2.0).
// Universal GLSL 450 (zero optional extensions) for Vulkan, Metal, and D3D12.
// ============================================================================
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

const uint W = 32u;
const uint WG_SIZE = 64u;

layout(push_constant) uniform NedoPC {
    uint num_verts;
    uint num_reduce_parts;
    uint num_clusters;
    uint _pad0;
} pc;

layout(set = 0, binding = 0, std430) readonly buffer GradInBuf   { vec4 grad_in[]; };
layout(set = 0, binding = 1, std430) writeonly buffer RawGradBuf { vec4 raw_grad[]; };
layout(set = 0, binding = 2, std430) writeonly buffer StatsBuf   { vec4 reduce_stats[]; };
layout(set = 0, binding = 3, std430) buffer PoolAccBuf           { int pool_acc[]; };
layout(set = 0, binding = 4, std430) buffer CoarseAccBuf         { int coarse_acc[]; };

shared float s_peak[64];
shared float s_free[64];
shared float s_sq[64];

void main() {
    uint i = gl_GlobalInvocationID.x;
    uint tid = gl_LocalInvocationID.x;
    uint wid = gl_WorkGroupID.x;

    if (wid == 0u && tid < W) {
        pool_acc[tid] = 0;
    }
    uint c_tot = pc.num_clusters * W;
    uint stride = max(pc.num_reduce_parts * WG_SIZE, WG_SIZE);
    for (uint ci = i; ci < c_tot; ci += stride) {
        coarse_acc[ci] = 0;
    }

    vec3 g = vec3(0.0);
    float is_free = 0.0;
    if (i < pc.num_verts) {
        vec4 g4 = grad_in[i];
        if (g4.w < 0.5) {
            g = g4.xyz;
            is_free = 1.0;
        }
        raw_grad[i] = vec4(g, g4.w);
    }

    vec3 ag = abs(g);
    s_peak[tid] = max(ag.x, max(ag.y, ag.z));
    s_free[tid] = is_free;
    barrier();

    for (uint s = 32u; s > 0u; s >>= 1u) {
        if (tid < s) {
            s_peak[tid] = max(s_peak[tid], s_peak[tid + s]);
            s_free[tid] += s_free[tid + s];
        }
        barrier();
    }

    float bp = s_peak[0];
    float inv_p = (bp > 0.0) ? (1.0 / bp) : 1.0;
    vec3 gs = g * inv_p;
    s_sq[tid] = dot(gs, gs);
    barrier();

    for (uint s = 32u; s > 0u; s >>= 1u) {
        if (tid < s) {
            s_sq[tid] += s_sq[tid + s];
        }
        barrier();
    }

    if (tid == 0u) {
        reduce_stats[wid] = vec4(bp, s_sq[0], s_free[0], 0.0);
    }
}
