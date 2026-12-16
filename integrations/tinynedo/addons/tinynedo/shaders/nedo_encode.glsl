#[compute]
#version 450
// ============================================================================
// Tiny-NeDO v2/v3 -- Godot 4 RenderingDevice GLSL 450 Stage 1 (nedo_encode)
// Adapted from `shaders/slang/tiny_nedo_v2.slang` (Apache-2.0).
// Caches Stage-1 FP16 weights (3,072 B) in workgroup SRAM via unpackHalf2x16().
// ============================================================================
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

const uint W = 32u;
const uint WG_SIZE = 64u;
const float NORM_EPS = 1.0e-5;
const float TINY_F32 = 1.17549435e-38;

const uint S1_COUNT_U32 = 768u; // 1536 f16 / 2
const uint OFF_W1       = 0u;
const uint OFF_B1       = 384u;
const uint OFF_W2       = 416u;
const uint OFF_B2       = 1440u;
const uint OFF_GAMMA1   = 1472u;
const uint OFF_BETA1    = 1504u;

layout(push_constant) uniform NedoPC {
    uint num_verts;
    uint num_reduce_parts;
    uint num_clusters;
    uint _pad0;
} pc;

layout(set = 0, binding = 0, std430) readonly buffer WeightsBuf  { uint weights_u32[]; };
layout(set = 0, binding = 1, std430) readonly buffer RawGradBuf  { vec4 raw_grad[]; };
layout(set = 0, binding = 2, std430) readonly buffer LastGradBuf { vec4 last_grad[]; };
layout(set = 0, binding = 3, std430) readonly buffer LastUpdBuf  { vec4 last_update[]; };
layout(set = 0, binding = 4, std430) readonly buffer LogScaleBuf { vec4 log_scale[]; };
layout(set = 0, binding = 5, std430) readonly buffer StatsBuf    { vec4 reduce_stats[]; };
layout(set = 0, binding = 6, std430) writeonly buffer H0Buf      { float h0_buf[]; };
layout(set = 0, binding = 7, std430) writeonly buffer VBuf       { float v_buf[]; };

shared uint s_s1_u32[768]; // 3,072 B on-chip SRAM
shared float s_rms;

float s1w(uint idx) {
    vec2 pair = unpackHalf2x16(s_s1_u32[idx >> 1u]);
    return ((idx & 1u) == 0u) ? pair.x : pair.y;
}

float safe_tanh(float x) { return tanh(clamp(x, -15.0, 15.0)); }
float soft_clip(float x) { return 10.0 * safe_tanh(x * 0.1); }
float silu(float x) { return x / (1.0 + exp(-clamp(x, -20.0, 20.0))); }

void main() {
    uint i = gl_GlobalInvocationID.x;
    uint tid = gl_LocalInvocationID.x;

    for (uint idx = tid; idx < S1_COUNT_U32; idx += WG_SIZE) {
        s_s1_u32[idx] = weights_u32[idx];
    }

    if (tid == 0u) {
        float gp = 0.0;
        float tf = 0.0;
        for (uint p = 0u; p < pc.num_reduce_parts; ++p) {
            vec4 st = reduce_stats[p];
            gp = max(gp, st.x);
            tf += st.z;
        }
        float inv_gp = (gp > 0.0) ? (1.0 / gp) : 1.0;
        float sq = 0.0;
        for (uint p = 0u; p < pc.num_reduce_parts; ++p) {
            vec4 st = reduce_stats[p];
            float r = st.x * inv_gp;
            sq += st.y * (r * r);
        }
        float msq = sq / max(3.0 * tf, 1.0);
        s_rms = max(gp * sqrt(max(msq, TINY_F32)), TINY_F32);
    }
    barrier();

    if (i >= pc.num_verts) return;

    float inv_rms = 1.0 / s_rms;
    vec4 rg = raw_grad[i];
    bool is_free = rg.w < 0.5;
    vec3 lg = is_free ? last_grad[i].xyz : vec3(0.0);
    vec3 lu = is_free ? last_update[i].xyz : vec3(0.0);
    vec3 inv_scale = 1.0 / max(exp(log_scale[0].xyz), vec3(TINY_F32));

    float f[9];
    f[0] = soft_clip(rg.x * inv_rms);
    f[1] = soft_clip(rg.y * inv_rms);
    f[2] = soft_clip(rg.z * inv_rms);
    f[3] = soft_clip(lg.x * inv_rms);
    f[4] = soft_clip(lg.y * inv_rms);
    f[5] = soft_clip(lg.z * inv_rms);
    f[6] = soft_clip(lu.x * inv_scale.x);
    f[7] = soft_clip(lu.y * inv_scale.y);
    f[8] = soft_clip(lu.z * inv_scale.z);

    float h1[32];
    for (uint o = 0u; o < W; ++o) {
        float acc = s1w(OFF_B1 + o);
        for (uint k = 0u; k < 9u; ++k) {
            acc += f[k] * s1w(OFF_W1 + k * W + o);
        }
        h1[o] = silu(acc);
    }

    float h0[32];
    float mean = 0.0;
    for (uint o = 0u; o < W; ++o) {
        float acc = s1w(OFF_B2 + o);
        for (uint k = 0u; k < W; ++k) {
            acc += h1[k] * s1w(OFF_W2 + k * W + o);
        }
        h0[o] = acc;
        mean += acc;
    }
    mean *= (1.0 / 32.0);
    float vs = 0.0;
    for (uint o = 0u; o < W; ++o) {
        float d = h0[o] - mean;
        vs += d * d;
    }
    float istd = inversesqrt(vs * (1.0 / 32.0) + NORM_EPS);

    uint base = i * W;
    for (uint o = 0u; o < W; ++o) {
        h0_buf[base + o] = h0[o];
        v_buf[base + o] = (h0[o] - mean) * istd * s1w(OFF_GAMMA1 + o) + s1w(OFF_BETA1 + o);
    }
}
