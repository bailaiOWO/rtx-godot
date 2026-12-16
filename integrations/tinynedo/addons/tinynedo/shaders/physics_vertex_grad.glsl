#[compute]
#version 450
// ============================================================================
// Tiny-NeDO v2/v3 -- Godot 4 RenderingDevice Per-Vertex SDF & Inertial Gradient
// Matches `shaders/physics_grad.wgsl` (`vertex_grad_sdf`, Apache-2.0).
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

layout(set = 0, binding = 2, std430) readonly buffer PosCurrBuf   { vec4 pos_curr[]; };
layout(set = 0, binding = 3, std430) readonly buffer VelCurrBuf   { vec4 vel_curr[]; };
layout(set = 0, binding = 4, std430) readonly buffer InertialBuf  { vec4 inertial[]; };
layout(set = 0, binding = 5, std430) readonly buffer CandidateBuf { vec4 candidate[]; };
layout(set = 0, binding = 6, std430) buffer GradU32Buf            { uint grad_u32[]; };
layout(set = 0, binding = 7, std430) readonly buffer RestPosBuf   { vec4 rest_pos[]; };

vec3 eval_contact_and_friction(
    float gap, vec3 normal, vec3 rel_disp,
    float radius, float stiffness, float mu_f, float eps
) {
    float pen = max(radius - gap, 0.0);
    if (pen <= 0.0) return vec3(0.0);
    float load = 3.0 * stiffness * pen * pen;
    vec3 g = -load * normal;
    vec3 u_t = rel_disp - dot(rel_disp, normal) * normal;
    float s = length(u_t);
    if (s > 1.0e-8 && mu_f > 0.0) {
        float dpsi = (s < eps) ? ((2.0 * s) / eps - (s * s) / (eps * eps)) : 1.0;
        g += (mu_f * load * dpsi / s) * u_t;
    }
    return g;
}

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

    vec3 x = candidate[i].xyz;
    vec3 x_prev = pos_curr[i].xyz;
    float mass = pos_curr[i].w;
    vec3 y = inertial[i].xyz;
    float pinned_f = vel_curr[i].w;

    float inv_dt2 = 1.0 / (sim.dt * sim.dt);
    vec3 g = (mass * inv_dt2) * (x - y);
    g.y += sim.gravity * mass;

    float eps = max(sim.friction_eps * sim.dt, 1.0e-6);

    // Floor SDF (y = floor_y)
    g += eval_contact_and_friction(
        x.y - sim.aniso_params.w, vec3(0.0, 1.0, 0.0), x - x_prev,
        sim.contact_r, sim.sphere_vel.w, sim.friction, eps
    );

    // Sphere SDF collider
    if (sim.sphere_pos.w > 0.0) {
        vec3 rel = x - sim.sphere_pos.xyz;
        float dist = max(length(rel), 1.0e-6);
        vec3 n = rel / dist;
        vec3 surf_v = (sim.curv_thresh > 0.5)
            ? cross(vec3(0.0, sim.sphere_vel.y, 0.0), rel)
            : sim.sphere_vel.xyz;
        vec3 rel_u = (x - x_prev) - sim.dt * surf_v;
        g += eval_contact_and_friction(
            dist - sim.sphere_pos.w, n, rel_u,
            sim.contact_r, sim.sphere_vel.w, sim.friction, eps
        );
    }

    // Oriented Rigid Box SDF collider
    if (sim.box_pos.w > 0.5) {
        vec4 bs = eval_box_sdf(x);
        vec3 bvel = vec3(sim.box_rot0.w, sim.box_rot1.w, sim.box_rot2.w);
        vec3 rel_u = (x - x_prev) - sim.dt * bvel;
        g += eval_contact_and_friction(
            bs.w, bs.xyz, rel_u,
            sim.contact_r, sim.sphere_vel.w, sim.friction, eps
        );
    }

    // Dynamic Capsule Set (up to 32 capsules / auxiliary spheres)
    uint ncap = min(sim.ee_params.z, 32u);
    for (uint ci = 0u; ci < ncap; ++ci) {
        Capsule cap = cap_set.caps[ci];
        if (cap.p0_r.w > 0.0) {
            vec4 cs = eval_capsule_sdf(x, cap.p0_r.xyz, cap.p1_pad.xyz, cap.p0_r.w);
            if (cs.w < sim.contact_r) {
                vec3 rel_u = (x - x_prev) - sim.dt * cap.vel.xyz;
                g += eval_contact_and_friction(
                    cs.w, cs.xyz, rel_u,
                    sim.contact_r, sim.sphere_vel.w, sim.friction, eps
                );
            }
        }
    }

    // Soft Gaussian multi-vertex finger pinch
    if (sim.pull_target.w > 0.0 && sim.pull_vertex < sim.num_verts) {
        vec4 rp = rest_pos[sim.pull_vertex];
        vec4 rv = rest_pos[i];
        if (abs(rv.w - rp.w) < 0.5) {
            float pinch_r = max(sim.box_half.w, 0.06);
            vec3 r_off = rv.xyz - rp.xyz;
            float d2 = dot(r_off, r_off);
            if (d2 < pinch_r * pinch_r) {
                float sigma = pinch_r * 0.48;
                float w = exp(-d2 / (2.0 * sigma * sigma));
                vec3 target_i = sim.pull_target.xyz + r_off * 0.65;
                g += (sim.pull_target.w * w) * (x - target_i);
            }
        }
    }

    uint base = i * 4u;
    grad_u32[base + 0u] = floatBitsToUint(g.x);
    grad_u32[base + 1u] = floatBitsToUint(g.y);
    grad_u32[base + 2u] = floatBitsToUint(g.z);
    grad_u32[base + 3u] = floatBitsToUint(pinned_f);
}
