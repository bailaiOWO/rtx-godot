#[compute]
#version 450
// ============================================================================
// Tiny-NeDO v2/v3 -- Godot 4 RenderingDevice Planar-DAT (VT + EE) Truncation
// Lock-free IEEE-754 atomicMin on non-negative t in [0, 1].
// Matches `shaders/planar_dat.wgsl` (`dat_init`, `dat_vt_truncate`,
// `dat_ee_truncate`, Apache-2.0).
// ============================================================================
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform TruncPC {
    uint op; // 0=init, 1=vt_pred, 2=ee_pred, 3=vt_upd, 4=ee_upd
    uint _p0;
    uint _p1;
    uint _p2;
} pc;

layout(set = 0, binding = 0, std140) uniform DatParams {
    uint num_verts;
    uint num_faces;
    float dt;
    float gamma;
    float safe_radius;
    float sphere_r;
    float floor_y;
    uint num_capsules;
    vec4 sphere_pos;
    vec4 box_pos;
    vec4 box_half;
    vec4 box_rot0;
    vec4 box_rot1;
    vec4 box_rot2;
} dat;

layout(set = 0, binding = 1, std430) readonly buffer FacesBuf     { uvec4 faces[]; };
layout(set = 0, binding = 2, std430) readonly buffer EdgesBuf     { uvec2 edges[]; };
layout(set = 0, binding = 3, std430) readonly buffer VtPairsBuf   { uvec2 vt_pairs[]; };
layout(set = 0, binding = 4, std430) readonly buffer EePairsBuf   { uvec2 ee_pairs[]; };
layout(set = 0, binding = 5, std430) readonly buffer PairCntBuf   { uint pair_counts[]; };
layout(set = 0, binding = 6, std430) readonly buffer CandidateBuf { vec4 candidate[]; };
layout(set = 0, binding = 7, std430) readonly buffer PredDispBuf  { vec4 pred_disp[]; };
layout(set = 0, binding = 8, std430) readonly buffer UpdateInBuf  { vec4 update_in[]; };
layout(set = 0, binding = 9, std430) buffer FracU32Buf            { uint frac_u32[]; };

const float SEP_EPS = 1.0e-6;

float plane_truncation_t(vec3 v, vec3 dv, vec3 n, vec3 d, float gamma, float eps) {
    float s0 = dot(n, v - d) - eps;
    float s1 = s0 + dot(n, dv);
    if (s0 < 0.0) return (s1 >= s0) ? 1.0 : 0.0;
    if (s1 >= 0.0) return 1.0;
    return clamp((s0 / max(s0 - s1, 1.0e-20)) * gamma, 0.0, 1.0);
}

void clip_vertex(uint v_idx, vec3 p, vec3 dp, vec3 n, vec3 plane) {
    float t = plane_truncation_t(p, dp, n, plane, dat.gamma, SEP_EPS);
    if (t < 1.0) {
        atomicMin(frac_u32[v_idx], floatBitsToUint(t));
    }
}

vec3 tri_closest_pt(vec3 a, vec3 b, vec3 c, vec3 p) {
    vec3 ab = b - a, ac = c - a, ap = p - a;
    float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) return a;
    vec3 bp = p - b;
    float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) return b;
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) return a + (d1 / (d1 - d3)) * ab;
    vec3 cp = p - c;
    float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) return c;
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) return a + (d2 / (d2 - d6)) * ac;
    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        return b + ((d4 - d3) / ((d4 - d3) + (d5 - d6))) * (c - b);
    }
    float denom = 1.0 / max(va + vb + vc, 1.0e-12);
    return a + (vb * denom) * ab + (vc * denom) * ac;
}

vec2 seg_seg_st(vec3 p1, vec3 q1, vec3 p2, vec3 q2) {
    vec3 d1 = q1 - p1, d2 = q2 - p2, r = p1 - p2;
    float a = dot(d1, d1), e = dot(d2, d2), f = dot(d2, r);
    float s = 0.0, t = 0.0;
    if (a <= 1.0e-12 && e <= 1.0e-12) return vec2(0.0);
    if (a <= 1.0e-12) {
        t = clamp(f / e, 0.0, 1.0);
    } else {
        float c = dot(d1, r);
        if (e <= 1.0e-12) {
            s = clamp(-c / a, 0.0, 1.0);
        } else {
            float b = dot(d1, d2);
            float denom = a * e - b * b;
            if (denom > 1.0e-12) s = clamp((b * f - c * e) / denom, 0.0, 1.0);
            t = (b * s + f) / e;
            if (t < 0.0) { t = 0.0; s = clamp(-c / a, 0.0, 1.0); }
            else if (t > 1.0) { t = 1.0; s = clamp((b - c) / a, 0.0, 1.0); }
        }
    }
    return vec2(s, t);
}

void main() {
    uint gid = gl_GlobalInvocationID.x;
    if (pc.op == 0u) {
        if (gid < dat.num_verts) {
            frac_u32[gid] = floatBitsToUint(1.0);
        }
        return;
    }

    bool use_pred = (pc.op == 1u || pc.op == 2u);
    if (pc.op == 1u || pc.op == 3u) {
        if (gid >= pair_counts[0]) return;
        uvec2 pair = vt_pairs[gid];
        uint v = pair.x;
        uvec4 f = faces[pair.y];
        vec3 pv = candidate[v].xyz;
        vec3 p0 = candidate[f.x].xyz, p1 = candidate[f.y].xyz, p2 = candidate[f.z].xyz;
        vec3 dv = use_pred ? pred_disp[v].xyz   : update_in[v].xyz;
        vec3 d0 = use_pred ? pred_disp[f.x].xyz : update_in[f.x].xyz;
        vec3 d1 = use_pred ? pred_disp[f.y].xyz : update_in[f.y].xyz;
        vec3 d2 = use_pred ? pred_disp[f.z].xyz : update_in[f.z].xyz;

        vec3 closest = tri_closest_pt(p0, p1, p2, pv);
        vec3 axis = pv - closest;
        float len = length(axis);
        if (len <= 1.0e-8) return;
        vec3 n = axis / len;

        float neg_max = max(0.0, max(dot(n, p1 - p0), dot(n, p2 - p0)));
        float pos_min = dot(n, pv - p0);
        float gap = pos_min - neg_max;
        if (gap <= 0.0) return;

        vec3 neg_support = p0;
        if (dot(n, p1 - p0) >= neg_max - 1.0e-7) neg_support = p1;
        if (dot(n, p2 - p0) >= neg_max - 1.0e-7) neg_support = p2;

        float v_app = max(-dot(n, dv), 0.0);
        float t_app = max(0.0, max(dot(n, d0), max(dot(n, d1), dot(n, d2))));
        float total = v_app + t_app;
        float ratio = 0.5;
        if (gap >= 2.0 * SEP_EPS && total > 0.0) {
            ratio = t_app / total;
            float lo = max(0.05, SEP_EPS / gap);
            ratio = clamp(ratio, lo, 1.0 - lo);
        }
        vec3 plane = neg_support + (ratio * gap) * n;

        clip_vertex(v,   pv, dv,  n, plane);
        clip_vertex(f.x, p0, d0, -n, plane);
        clip_vertex(f.y, p1, d1, -n, plane);
        clip_vertex(f.z, p2, d2, -n, plane);
    } else {
        if (gid >= pair_counts[1]) return;
        uvec2 pair = ee_pairs[gid];
        uvec2 ea = edges[pair.x], eb = edges[pair.y];
        vec3 p1 = candidate[ea.x].xyz, q1 = candidate[ea.y].xyz;
        vec3 p2 = candidate[eb.x].xyz, q2 = candidate[eb.y].xyz;
        vec3 dp1 = use_pred ? pred_disp[ea.x].xyz : update_in[ea.x].xyz;
        vec3 dq1 = use_pred ? pred_disp[ea.y].xyz : update_in[ea.y].xyz;
        vec3 dp2 = use_pred ? pred_disp[eb.x].xyz : update_in[eb.x].xyz;
        vec3 dq2 = use_pred ? pred_disp[eb.y].xyz : update_in[eb.y].xyz;

        vec2 st = seg_seg_st(p1, q1, p2, q2);
        vec3 c1 = mix(p1, q1, st.x), c2 = mix(p2, q2, st.y);
        vec3 axis = c1 - c2;
        float len = length(axis);
        if (len <= 1.0e-8) return;
        vec3 n = axis / len;

        float pos_min = min(dot(n, p1 - p2), dot(n, q1 - p2));
        float neg_max = max(0.0, dot(n, q2 - p2));
        float gap = pos_min - neg_max;
        if (gap <= 0.0) return;

        vec3 neg_support = (dot(n, q2 - p2) >= neg_max - 1.0e-7) ? q2 : p2;
        float a_app = max(0.0, max(-dot(n, dp1), -dot(n, dq1)));
        float b_app = max(0.0, max(dot(n, dp2), dot(n, dq2)));
        float total = a_app + b_app;
        float ratio = 0.5;
        if (gap >= 2.0 * SEP_EPS && total > 0.0) {
            ratio = b_app / total;
            float lo = max(0.05, SEP_EPS / gap);
            ratio = clamp(ratio, lo, 1.0 - lo);
        }
        vec3 plane = neg_support + (ratio * gap) * n;

        clip_vertex(ea.x, p1, dp1,  n, plane);
        clip_vertex(ea.y, q1, dq1,  n, plane);
        clip_vertex(eb.x, p2, dp2, -n, plane);
        clip_vertex(eb.y, q2, dq2, -n, plane);
    }
}
