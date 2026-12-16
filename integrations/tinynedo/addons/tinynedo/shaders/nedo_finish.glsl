#[compute]
#version 450
// ============================================================================
// Tiny-NeDO v2/v3 -- Godot 4 RenderingDevice GLSL 450 Stage 4 (nedo_finish)
// Adapted from `shaders/slang/tiny_nedo_v2.slang` (Apache-2.0).
// ============================================================================
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

const uint W = 32u;
const float MIN_LOG_SCALE = -11.5;
const float MAX_LOG_SCALE = 0.5;
const float POOL_SCALE = 4096.0;

const uint OFF_S1_W = 7972u;
const uint OFF_S1_B = 8996u;
const uint OFF_S2_W = 9028u;
const uint OFF_S2_B = 9156u;

layout(push_constant) uniform NedoPC {
    uint num_verts;
    uint num_reduce_parts;
    uint num_clusters;
    uint _pad0;
} pc;

layout(set = 0, binding = 0, std430) readonly buffer WeightsBuf  { uint weights_u32[]; };
layout(set = 0, binding = 1, std430) readonly buffer RawGradBuf  { vec4 raw_grad[]; };
layout(set = 0, binding = 2, std430) buffer LogScaleBuf          { vec4 log_scale[]; };
layout(set = 0, binding = 3, std430) writeonly buffer UpdateBuf  { vec4 update_out[]; };
layout(set = 0, binding = 4, std430) readonly buffer DirBuf      { vec4 dir_buf[]; };
layout(set = 0, binding = 5, std430) readonly buffer PoolAccBuf  { int pool_acc[]; };

shared vec3 s_next_scale;

float read_f16(uint idx) {
    vec2 pair = unpackHalf2x16(weights_u32[idx >> 1u]);
    return ((idx & 1u) == 0u) ? pair.x : pair.y;
}

float safe_tanh(float x) { return tanh(clamp(x, -15.0, 15.0)); }
float silu(float x) { return x / (1.0 + exp(-clamp(x, -20.0, 20.0))); }

void main() {
    uint i = gl_GlobalInvocationID.x;
    uint tid = gl_LocalInvocationID.x;
    uint wid = gl_WorkGroupID.x;

    if (tid == 0u) {
        float inv_n = 1.0 / (POOL_SCALE * float(max(pc.num_verts, 1u)));
        float pooled[32];
        for (uint c = 0u; c < W; ++c) {
            pooled[c] = float(pool_acc[c]) * inv_n;
        }
        float sh[32];
        for (uint o = 0u; o < W; ++o) {
            float acc = read_f16(OFF_S1_B + o);
            for (uint k = 0u; k < W; ++k) {
                acc += pooled[k] * read_f16(OFF_S1_W + k * W + o);
            }
            sh[o] = silu(acc);
        }
        vec3 z = vec3(read_f16(OFF_S2_B), read_f16(OFF_S2_B + 1u), read_f16(OFF_S2_B + 2u));
        for (uint k = 0u; k < W; ++k) {
            uint row = OFF_S2_W + k * 4u;
            z.x += sh[k] * read_f16(row);
            z.y += sh[k] * read_f16(row + 1u);
            z.z += sh[k] * read_f16(row + 2u);
        }
        vec3 ctrl = vec3(
            2.0 * safe_tanh(z.x * 0.5) - 1.0,
            2.0 * safe_tanh(z.y * 0.5) - 1.0,
            2.0 * safe_tanh(z.z * 0.5) - 1.0
        );
        vec3 next_ls = clamp(log_scale[0].xyz + ctrl, vec3(MIN_LOG_SCALE), vec3(MAX_LOG_SCALE));
        if (wid == 0u) {
            log_scale[1] = vec4(next_ls, 0.0);
        }
        s_next_scale = exp(next_ls);
    }
    barrier();

    if (i < pc.num_verts) {
        float fm = (raw_grad[i].w < 0.5) ? 1.0 : 0.0;
        vec4 d = dir_buf[i];
        update_out[i] = vec4(s_next_scale * d.xyz * fm, fm);
    }
}
