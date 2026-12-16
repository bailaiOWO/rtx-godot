#[compute]
#version 450
// ============================================================================
// Tiny-NeDO v2 -- Godot 4 RenderingDevice GLSL 450 Compute Kernel (Stage-3 SRAM)
// Uses universal `unpackHalf2x16()` on packed 22.5 KB `tiny_nedo_v2_w32.f16.bin`
// so it runs cleanly on Vulkan, Metal (MoltenVK), and D3D12 in Godot 4.3+.
// Note: For all 8 entry points as precompiled SPIR-V, compile `shaders/slang/tiny_nedo_v2.slang`
// via `shaders/slang/build_shaders.sh`.
// ============================================================================
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

const uint W = 32u;
const uint HIDDEN = 64u;
const uint WG_SIZE = 64u;
const float NORM_EPS = 1.0e-5;
const float POOL_SCALE = 4096.0;

const uint S3_BASE_U32 = 768u; // 1536 f16 / 2
const uint S3_COUNT_U32 = 3218u;
const uint OFF_PROJ_W = 0u;
const uint OFF_PROJ_B = 1024u;
const uint OFF_W3 = 1056u;
const uint OFF_B3 = 3104u;
const uint OFF_W4 = 3168u;
const uint OFF_B4 = 5216u;
const uint OFF_D1_W = 5248u;
const uint OFF_D1_B = 6272u;
const uint OFF_D2_W = 6304u;
const uint OFF_D2_B = 6432u;

layout(push_constant) uniform PushConstants {
    uint num_verts;
    uint num_reduce_parts;
    uint num_clusters;
    uint _pad0;
} pc;

layout(set = 0, binding = 0, std430) readonly buffer WeightsBuf { uint weights_u32[]; };
layout(set = 0, binding = 1, std430) readonly buffer CsrRowBuf  { uint csr_row_ptr[]; };
layout(set = 0, binding = 2, std430) readonly buffer CsrNbrBuf  { uint csr_neighbors[]; };
layout(set = 0, binding = 3, std430) readonly buffer H0Buf      { float h0_buf[]; };
layout(set = 0, binding = 4, std430) readonly buffer VBuf       { float v_buf[]; };
layout(set = 0, binding = 5, std430) writeonly buffer DirBuf    { vec4 dir_buf[]; };
layout(set = 0, binding = 6, std430) buffer PoolAccBuf          { int pool_acc[]; };

shared uint s_s3_u32[3218]; // 12,872 B on-chip SRAM
shared float s_pool[512];

float s3w(uint idx) {
    vec2 pair = unpackHalf2x16(s_s3_u32[idx >> 1u]);
    return ((idx & 1u) == 0u) ? pair.x : pair.y;
}

float safe_tanh(float x) { return tanh(clamp(x, -15.0, 15.0)); }
float silu(float x) { return x / (1.0 + exp(-clamp(x, -20.0, 20.0))); }
float approx_erf(float x) {
    float s = x >= 0.0 ? 1.0 : -1.0;
    float ax = abs(x);
    float t = 1.0 / (1.0 + 0.3275911 * ax);
    float poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    return s * (1.0 - poly * exp(-ax * ax));
}
float gelu(float x) { return 0.5 * x * (1.0 + approx_erf(x * 0.7071067811865476)); }

void main() {
    uint i = gl_GlobalInvocationID.x;
    uint tid = gl_LocalInvocationID.x;
    for (uint idx = tid; idx < S3_COUNT_U32; idx += WG_SIZE) {
        s_s3_u32[idx] = weights_u32[S3_BASE_U32 + idx];
    }
    barrier();

    float h_ln[32];
    for (uint c = 0u; c < W; ++c) h_ln[c] = 0.0;

    if (i < pc.num_verts) {
        uint st = csr_row_ptr[i], en = csr_row_ptr[i + 1u];
        float inv_d = 1.0 / float(max(en - st, 1u));
        float m[32];
        for (uint c = 0u; c < W; ++c) m[c] = 0.0;
        for (uint e = st; e < en; ++e) {
            uint nbb = csr_neighbors[e] * W;
            for (uint c = 0u; c < W; ++c) m[c] += v_buf[nbb + c];
        }
        for (uint c = 0u; c < W; ++c) m[c] *= inv_d;

        uint base = i * W;
        float r[32], rm = 0.0;
        for (uint o = 0u; o < W; ++o) {
            float acc = h0_buf[base + o] + s3w(OFF_PROJ_B + o);
            for (uint k = 0u; k < W; ++k) acc += m[k] * s3w(OFF_PROJ_W + k * W + o);
            r[o] = acc; rm += acc;
        }
        rm *= (1.0 / 32.0);
        float rv = 0.0; for (uint o = 0u; o < W; ++o) { float d = r[o] - rm; rv += d * d; }
        float ris = inversesqrt(rv * (1.0 / 32.0) + NORM_EPS);
        float r_ln[32]; for (uint o = 0u; o < W; ++o) r_ln[o] = (r[o] - rm) * ris;

        float mid[64];
        for (uint o = 0u; o < HIDDEN; ++o) {
            float acc = s3w(OFF_B3 + o);
            for (uint k = 0u; k < W; ++k) acc += r_ln[k] * s3w(OFF_W3 + k * HIDDEN + o);
            mid[o] = gelu(acc);
        }
        float ho[32], hm = 0.0;
        for (uint o = 0u; o < W; ++o) {
            float acc = r[o] + s3w(OFF_B4 + o);
            for (uint k = 0u; k < HIDDEN; ++k) acc += mid[k] * s3w(OFF_W4 + k * W + o);
            ho[o] = acc; hm += acc;
        }
        hm *= (1.0 / 32.0);
        float hv = 0.0; for (uint o = 0u; o < W; ++o) { float d = ho[o] - hm; hv += d * d; }
        float his = inversesqrt(hv * (1.0 / 32.0) + NORM_EPS);
        for (uint o = 0u; o < W; ++o) h_ln[o] = (ho[o] - hm) * his;

        float dh[32];
        for (uint o = 0u; o < W; ++o) {
            float acc = s3w(OFF_D1_B + o);
            for (uint k = 0u; k < W; ++k) acc += h_ln[k] * s3w(OFF_D1_W + k * W + o);
            dh[o] = silu(acc);
        }
        vec3 d3 = vec3(s3w(OFF_D2_B), s3w(OFF_D2_B + 1u), s3w(OFF_D2_B + 2u));
        for (uint k = 0u; k < W; ++k) {
            uint row = OFF_D2_W + k * 4u;
            d3 += dh[k] * vec3(s3w(row), s3w(row + 1u), s3w(row + 2u));
        }
        dir_buf[i] = vec4(safe_tanh(d3.x), safe_tanh(d3.y), safe_tanh(d3.z), 1.0);
    }

    for (uint wave = 0u; wave < 4u; ++wave) {
        uint c0 = wave * 8u, pb = tid * 8u;
        for (uint j = 0u; j < 8u; ++j) s_pool[pb + j] = h_ln[c0 + j];
        barrier();
        if (tid < 8u) {
            float sum = 0.0;
            for (uint t = 0u; t < WG_SIZE; ++t) sum += s_pool[t * 8u + tid];
            atomicAdd(pool_acc[c0 + tid], int(round(sum * POOL_SCALE)));
        }
        barrier();
    }
}
