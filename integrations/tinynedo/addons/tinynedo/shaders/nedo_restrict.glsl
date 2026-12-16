#[compute]
#version 450
// ============================================================================
// Tiny-NeDO v2/v3 -- Godot 4 RenderingDevice GLSL 450 (nedo_restrict)
// Adapted from `shaders/slang/tiny_nedo_v2.slang` (Apache-2.0).
// ============================================================================
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

const uint W = 32u;
const float POOL_SCALE = 4096.0;

layout(push_constant) uniform NedoPC {
    uint num_verts;
    uint num_reduce_parts;
    uint num_clusters;
    uint _pad0;
} pc;

layout(set = 0, binding = 0, std430) readonly buffer ClusterIdBuf { uint cluster_id[]; };
layout(set = 0, binding = 1, std430) readonly buffer VBuf         { float v_buf[]; };
layout(set = 0, binding = 2, std430) buffer CoarseAccBuf          { int coarse_acc[]; };

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= pc.num_verts) return;
    uint vb = i * W;
    uint cb = cluster_id[i] * W;
    for (uint o = 0u; o < W; ++o) {
        int val = int(round(v_buf[vb + o] * POOL_SCALE));
        atomicAdd(coarse_acc[cb + o], val);
    }
}
