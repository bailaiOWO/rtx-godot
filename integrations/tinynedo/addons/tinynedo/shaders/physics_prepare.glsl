#[compute]
#version 450
// ============================================================================
// Tiny-NeDO v2/v3 -- Godot 4 RenderingDevice Physics Step Preparation
// Ballistic predictor + Floor/Sphere/Box/32-Capsule SDF + Kinematic Bone Pins
// Matches `shaders/physics_grad.wgsl` (`prepare_step`, Apache-2.0).
// ============================================================================
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform StepPC {
    uint _guard; // always 0; keeps 16-byte push-constant layout uniform across compute list
    uint _p1;
    uint _p2;
    uint _p3;
} pc;

struct Capsule {
    vec4 p0_r;
    vec4 p1_pad;
    vec4 vel;
};

layout(set = 0, binding = 0, std140) uniform SimParams {
    uint num_verts;
    uint num_faces;
    uint num_hinges;
    uint num_edges;
    float dt;
    float gravity;
    float damping;
    float mu;
    float bulk;
    float stretch_slope;
    float contact_r;
    float contact_k;
    float friction;
    float friction_eps;
    float query_radius;
    float curv_thresh;
    vec4 pull_target;
    uint pull_vertex;
    uint max_vt_pairs;
    float rest_excl_r2;
    uint hash_table_mask;
    vec4 sphere_pos;
    vec4 sphere_vel;
    vec4 box_pos;
    vec4 box_half;
    vec4 box_rot0;
    vec4 box_rot1;
    vec4 box_rot2;
    uvec4 ee_params;
    vec4 wind_vec;
    vec4 aniso_params;
} sim;

layout(set = 0, binding = 1, std140) uniform CapsuleSet {
    uint count;
    uint _p0;
    uint _p1;
    uint _p2;
    Capsule caps[32];
} cap_set;

layout(set = 0, binding = 2, std430) readonly buffer PosCurrBuf    { vec4 pos_curr[]; };
layout(set = 0, binding = 3, std430) readonly buffer VelCurrBuf    { vec4 vel_curr[]; };
layout(set = 0, binding = 4, std430) writeonly buffer InertialBuf  { vec4 inertial[]; };
layout(set = 0, binding = 5, std430) writeonly buffer CandidateBuf { vec4 candidate[]; };
layout(set = 0, binding = 6, std430) writeonly buffer PredDispBuf  { vec4 pred_disp[]; };
layout(set = 0, binding = 7, std430) readonly buffer PinTargetsBuf { vec4 pin_targets[]; };

vec4 eval_capsule_sdf(vec3 p, vec3 a, vec3 b, float r) {
    vec3 ab = b - a;
    float ab2 = dot(ab, ab);
    float t = (ab2 > 1.0e-10) ? clamp(dot(p - a, ab) / ab2, 0.0, 1.0) : 0.0;
    vec3 q = a + t * ab;
    vec3 rel = p - q;
    float d = max(length(rel), 1.0e-6);
    return vec4(rel / d, d - r);
}

vec4 eval_box_sdf(vec3 p) {
    vec3 rel = p - sim.box_pos.xyz;
    vec3 lp = vec3(dot(rel, sim.box_rot0.xyz), dot(rel, sim.box_rot1.xyz), dot(rel, sim.box_rot2.xyz));
    vec3 q = abs(lp) - sim.box_half.xyz;
    vec3 sgn = vec3(lp.x >= 0.0 ? 1.0 : -1.0, lp.y >= 0.0 ? 1.0 : -1.0, lp.z >= 0.0 ? 1.0 : -1.0);
    vec3 out_v = max(q, vec3(0.0));
    float out_d = length(out_v);
    float d;
    vec3 nl;
    if (out_d > 1.0e-7) {
        d = out_d;
        nl = sgn * (out_v / out_d);
    } else {
        if (q.x >= q.y && q.x >= q.z) { d = q.x; nl = vec3(sgn.x, 0.0, 0.0); }
        else if (q.y >= q.z)          { d = q.y; nl = vec3(0.0, sgn.y, 0.0); }
        else                          { d = q.z; nl = vec3(0.0, 0.0, sgn.z); }
    }
    vec3 wn_raw = nl.x * sim.box_rot0.xyz + nl.y * sim.box_rot1.xyz + nl.z * sim.box_rot2.xyz;
    float wn_len = length(wn_raw);
    vec3 nw = (wn_len > 1.0e-7) ? (wn_raw / wn_len) : vec3(0.0, 1.0, 0.0);
    return vec4(nw, d);
}

void main() {
    if (pc._guard != 0u) return;
    uint i = gl_GlobalInvocationID.x;
    if (i >= sim.num_verts) return;

    vec4 p = pos_curr[i];
    vec4 v = vel_curr[i];
    bool pinned = v.w > 0.5;
    float damp = exp(-sim.damping * sim.dt);
    vec3 y = p.xyz + (sim.dt * damp) * v.xyz;

    if (pinned) {
        vec3 pin_tgt = p.xyz;
        if (sim.ee_params.w > 0u) {
            vec4 pt = pin_targets[i];
            if (pt.w > 0.5) {
                pin_tgt = pt.xyz;
            }
        }
        inertial[i] = vec4(pin_tgt, p.w);
        candidate[i] = vec4(p.xyz, v.w);
        pred_disp[i] = vec4(pin_tgt - p.xyz, 1.0);
        return;
    }

    inertial[i] = vec4(y, p.w);
    vec3 pred = y;
    pred.y -= sim.gravity * sim.dt * sim.dt;
    pred.y = max(pred.y, sim.aniso_params.w);
    if (sim.sphere_pos.w > 0.0) {
        vec3 rel = pred - sim.sphere_pos.xyz;
        float dist = max(length(rel), 1.0e-6);
        if (dist < sim.sphere_pos.w) {
            pred = sim.sphere_pos.xyz + rel * (sim.sphere_pos.w / dist);
        }
    }
    if (sim.box_pos.w > 0.5) {
        vec4 bs = eval_box_sdf(pred);
        if (bs.w < 0.0) {
            pred -= bs.w * bs.xyz;
        }
    }
    uint ncap = min(sim.ee_params.z, 32u);
    for (uint ci = 0u; ci < ncap; ++ci) {
        Capsule cap = cap_set.caps[ci];
        if (cap.p0_r.w > 0.0) {
            vec4 cs = eval_capsule_sdf(pred, cap.p0_r.xyz, cap.p1_pad.xyz, cap.p0_r.w);
            if (cs.w < 0.0) {
                pred -= cs.w * cs.xyz;
            }
        }
    }
    candidate[i] = vec4(p.xyz, v.w);
    pred_disp[i] = vec4(pred - p.xyz, 0.0);
}
