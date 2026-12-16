#[compute]
#version 450
// ============================================================================
// Tiny-NeDO v2/v3 -- Godot 4 RenderingDevice GLSL 450 (nedo_prolong)
// Adapted from `shaders/slang/tiny_nedo_v2.slang` (Apache-2.0).
// ============================================================================
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

const uint W = 32u;

layout(push_constant) uniform NedoPC {
    uint num_verts;
    uint num_reduce_parts;
    uint num_clusters;
    uint _pad0;
} pc;

layout(set = 0, binding = 0, std430) readonly buffer ClusterIdBuf { uint cluster_id[]; };
layout(set = 0, binding = 1, std430) readonly buffer CoarseOutBuf { float coarse_out[]; };
layout(set = 0, binding = 2, std430) buffer H0Buf                 { float h0_buf[]; };

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= pc.num_verts) return;
    uint vb = i * W;
    uint cb = cluster_id[i] * W;
    for (uint o = 0u; o < W; ++o) {
        h0_buf[vb + o] += coarse_out[cb + o];
    }
}
