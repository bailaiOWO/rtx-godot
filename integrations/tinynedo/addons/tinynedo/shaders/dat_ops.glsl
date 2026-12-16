#[compute]
#version 450
// ============================================================================
// Tiny-NeDO v2/v3 -- Godot 4 RenderingDevice Planar-DAT Apply & SDF Projection
// Matches `shaders/planar_dat.wgsl` (`dat_apply_pred`, `dat_apply_and_accept`,
// `dat_commit_scale`, Apache-2.0).
// ============================================================================
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

struct Capsule {
    vec4 p0_r;
    vec4 p1_pad;
    vec4 vel;
};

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

layout(set = 0, binding = 1, std140) uniform CapsuleSet {
    uint count;
    uint _p0;
    uint _p1;
    uint _p2;
    Capsule caps[32];
} cap_set;

layout(set = 0, binding = 2, std430) readonly buffer PosCurrBuf   { vec4 pos_curr[]; };
layout(set = 0, binding = 3, std430) buffer VelCurrBuf            { vec4 vel_curr[]; };
layout(set = 0, binding = 4, std430) buffer CandidateBuf          { vec4 candidate[]; };
layout(set = 0, binding = 5, std430) readonly buffer UpdateInBuf  { vec4 update_in[]; };
layout(set = 0, binding = 6, std430) readonly buffer RawGradBuf   { vec4 raw_grad[]; };
layout(set = 0, binding = 7, std430) buffer LastGradBuf           { vec4 last_grad[]; };
layout(set = 0, binding = 8, std430) buffer LastUpdateBuf         { vec4 last_update[]; };
layout(set = 0, binding = 9, std430) buffer LogScaleBuf           { vec4 log_scale[]; };
layout(set = 0, binding = 10, std430) readonly buffer PredDispBuf { vec4 pred_disp[]; };
layout(set = 0, binding = 11, std430) readonly buffer FracU32Buf  { uint frac_u32[]; };

layout(push_constant) uniform ModePC {
    uint op_mode; // 0 = apply_pred, 1 = apply_and_accept, 3 = reset_history, 4 = update_pin_flags
    uint _p0;
    uint _p1;
    uint _p2;
} pc;

vec3 project_sdf(vec3 p_in) {
    vec3 prop = p_in;
    prop.y = max(prop.y, dat.floor_y);
    if (dat.sphere_r > 0.0) {
        vec3 rel = prop - dat.sphere_pos.xyz;
        float d = max(length(rel), 1.0e-6);
        if (d < dat.sphere_r) {
            prop = dat.sphere_pos.xyz + rel * (dat.sphere_r / d);
        }
    }
    if (dat.box_pos.w > 0.5) {
        vec3 rel = prop - dat.box_pos.xyz;
        vec3 lp = vec3(dot(rel, dat.box_rot0.xyz), dot(rel, dat.box_rot1.xyz), dot(rel, dat.box_rot2.xyz));
        vec3 q = abs(lp) - dat.box_half.xyz;
        if (q.x < 0.0 && q.y < 0.0 && q.z < 0.0) {
            vec3 sgn = vec3(
                lp.x >= 0.0 ? 1.0 : -1.0,
                lp.y >= 0.0 ? 1.0 : -1.0,
                lp.z >= 0.0 ? 1.0 : -1.0
            );
            vec3 push_l = vec3(0.0);
            if (q.x >= q.y && q.x >= q.z) push_l.x = -q.x * sgn.x;
            else if (q.y >= q.z)          push_l.y = -q.y * sgn.y;
            else                          push_l.z = -q.z * sgn.z;
            prop += push_l.x * dat.box_rot0.xyz + push_l.y * dat.box_rot1.xyz + push_l.z * dat.box_rot2.xyz;
        }
    }
    uint ncap = min(dat.num_capsules, 32u);
    for (uint ci = 0u; ci < ncap; ++ci) {
        Capsule cap = cap_set.caps[ci];
        float r = cap.p0_r.w;
        if (r > 0.0) {
            vec3 ab = cap.p1_pad.xyz - cap.p0_r.xyz;
            float ab2 = dot(ab, ab);
            float t = (ab2 > 1.0e-10) ? clamp(dot(prop - cap.p0_r.xyz, ab) / ab2, 0.0, 1.0) : 0.0;
            vec3 q = cap.p0_r.xyz + t * ab;
            vec3 rel = prop - q;
            float d = max(length(rel), 1.0e-6);
            if (d < r) {
                prop = q + rel * (r / d);
            }
        }
    }
    return prop;
}

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= dat.num_verts) return;

    if (pc.op_mode == 0u) {
        vec3 cur = pos_curr[i].xyz;
        bool pinned = vel_curr[i].w > 0.5;
        vec3 prop = cur;
        if (pinned) {
            prop = cur + pred_disp[i].xyz;
        } else {
            float t = uintBitsToFloat(frac_u32[i]);
            vec3 disp = pred_disp[i].xyz * t;
            float dlen = length(disp);
            if (dlen > dat.safe_radius && dat.safe_radius > 0.0) {
                disp *= (dat.safe_radius / dlen);
            }
            prop = project_sdf(cur + disp);
        }
        candidate[i] = vec4(prop, vel_curr[i].w);
    } else if (pc.op_mode == 1u) {
        vec3 cur = candidate[i].xyz;
        bool pinned = vel_curr[i].w > 0.5;
        vec3 prop = cur;
        if (!pinned) {
            float t = uintBitsToFloat(frac_u32[i]);
            vec3 disp = update_in[i].xyz * t;
            vec3 offset = cur - pos_curr[i].xyz;
            vec3 next_off = offset + disp;
            float next_len = length(next_off);
            if (next_len > dat.safe_radius && dat.safe_radius > 0.0) {
                disp = next_off * (dat.safe_radius / next_len) - offset;
            }
            prop = project_sdf(cur + disp);
        }
        candidate[i] = vec4(prop, vel_curr[i].w);
        last_grad[i] = raw_grad[i];
        last_update[i] = vec4(prop - cur, 0.0);
        if (i == 0u) {
            log_scale[0] = log_scale[1];
        }
    } else if (pc.op_mode == 3u) {
        last_grad[i] = vec4(0.0);
        last_update[i] = vec4(0.0);
        if (i == 0u) {
            vec4 init_ls = vec4(-9.21034037, -9.21034037, -9.21034037, 0.0); // log(1e-4)
            log_scale[0] = init_ls;
            log_scale[1] = init_ls;
        }
    } else if (pc.op_mode == 4u) {
        // Update per-vertex pin flag (.w) from frac_u32 while preserving live velocity (.xyz)
        vel_curr[i].w = uintBitsToFloat(frac_u32[i]);
    }
}
