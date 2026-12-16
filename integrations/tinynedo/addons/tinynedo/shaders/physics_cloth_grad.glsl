#[compute]
#version 450
// ============================================================================
// Tiny-NeDO v2/v3 -- Godot 4 RenderingDevice Cloth Elastic & Aerodynamic Gradient
// Anisotropic Stable Neo-Hookean + Wind Drag/Lift + Dihedral Hinge Bending.
// Uses lock-free uint CAS atomicAddF32 (zero optional Vulkan extensions).
// Matches `shaders/physics_grad.wgsl` (`cloth_elastic_grad`, Apache-2.0).
// ============================================================================
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform StepPC {
    uint _guard; // always 0; keeps 16-byte push-constant layout uniform across compute list
    uint _p1;
    uint _p2;
    uint _p3;
} pc;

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

layout(set = 0, binding = 1, std430) readonly buffer FacesBuf     { uvec4 faces[]; };
layout(set = 0, binding = 2, std430) readonly buffer FaceDmBuf    { vec4 face_dm_area[]; };
layout(set = 0, binding = 3, std430) readonly buffer FaceAreaBuf  { float face_area[]; };
layout(set = 0, binding = 4, std430) readonly buffer HingesBuf    { uvec4 hinges[]; };
layout(set = 0, binding = 5, std430) readonly buffer HingeWBuf    { float hinge_weight[]; };
layout(set = 0, binding = 6, std430) readonly buffer VelCurrBuf   { vec4 vel_curr[]; };
layout(set = 0, binding = 7, std430) readonly buffer CandidateBuf { vec4 candidate[]; };
layout(set = 0, binding = 8, std430) buffer GradU32Buf            { uint grad_u32[]; };

void atomicAddF32(uint idx, float delta) {
    if (delta == 0.0 || isnan(delta)) return;
    uint old_bits = grad_u32[idx];
    while (true) {
        uint new_bits = floatBitsToUint(uintBitsToFloat(old_bits) + delta);
        if (new_bits == old_bits) break;
        uint orig = atomicCompSwap(grad_u32[idx], old_bits, new_bits);
        if (orig == old_bits) break;
        old_bits = orig;
    }
}

void add_grad_vec3(uint v_idx, vec3 g) {
    uint base = v_idx * 4u;
    atomicAddF32(base + 0u, g.x);
    atomicAddF32(base + 1u, g.y);
    atomicAddF32(base + 2u, g.z);
}

vec3 normal_deriv(vec3 n, float len, vec3 g) {
    return (g - n * dot(n, g)) / len;
}

void main() {
    if (pc._guard != 0u) return;
    uint idx = gl_GlobalInvocationID.x;

    if (idx < sim.num_faces) {
        float area = face_area[idx];
        if (area > 0.0) {
            uvec4 f = faces[idx];
            vec3 x0 = candidate[f.x].xyz;
            vec3 a = candidate[f.y].xyz - x0;
            vec3 b = candidate[f.z].xyz - x0;
            vec4 dm = face_dm_area[idx];

            vec3 f0 = a * dm.x + b * dm.y;
            vec3 f1 = a * dm.z + b * dm.w;
            vec3 cr = cross(f0, f1);
            float det = dot(cr, cr);
            float ratio = sqrt(max(det, 1.0e-20));

            float warp_s = (sim.aniso_params.x > 0.0) ? sim.aniso_params.x : 1.0;
            float weft_s = (sim.aniso_params.y > 0.0) ? sim.aniso_params.y : 1.0;
            float base_s = min(warp_s, weft_s);
            float mu_eff = sim.mu * base_s;
            float bulk_eff = sim.bulk * base_s;
            float deriv = (det < 1.0e-20)
                ? (sim.stretch_slope * base_s)
                : ((bulk_eff * (ratio - 1.0) - mu_eff) / (2.0 * ratio));
            vec3 p0 = area * (mu_eff * f0 + (2.0 * deriv) * cross(f1, cr));
            vec3 p1 = area * (mu_eff * f1 + (2.0 * deriv) * cross(cr, f0));

            float ku = sim.mu * max(warp_s - base_s, 0.0);
            float kv = sim.mu * max(weft_s - base_s, 0.0);
            if (ku > 0.0) {
                float l0 = max(length(f0), 1.0e-6);
                p0 += (area * ku * (1.0 - 1.0 / l0)) * f0;
            }
            if (kv > 0.0) {
                float l1 = max(length(f1), 1.0e-6);
                p1 += (area * kv * (1.0 - 1.0 / l1)) * f1;
            }

            vec3 g1 = p0 * dm.x + p1 * dm.z;
            vec3 g2 = p0 * dm.y + p1 * dm.w;

            vec3 g_aero = vec3(0.0);
            if (sim.wind_vec.w > 0.0) {
                vec3 n_raw = cross(a, b);
                float n_len = length(n_raw);
                if (n_len > 1.0e-7) {
                    vec3 n_hat = n_raw / n_len;
                    float cur_area = 0.5 * n_len;
                    vec3 v_face = (vel_curr[f.x].xyz + vel_curr[f.y].xyz + vel_curr[f.z].xyz) * (1.0 / 3.0);
                    vec3 v_rel = sim.wind_vec.xyz - v_face;
                    float v_mag = length(v_rel);
                    if (v_mag > 25.0) v_rel *= (25.0 / v_mag);
                    float vn = dot(v_rel, n_hat);
                    vec3 v_tan = v_rel - vn * n_hat;
                    vec3 f_drag = (sim.wind_vec.w * cur_area * abs(vn) * vn) * n_hat;
                    vec3 f_lift = (sim.aniso_params.z * cur_area * min(v_mag, 25.0)) * v_tan;
                    g_aero = -(1.0 / 3.0) * (f_drag + f_lift);
                }
            }

            add_grad_vec3(f.x, -g1 - g2 + g_aero);
            add_grad_vec3(f.y, g1 + g_aero);
            add_grad_vec3(f.z, g2 + g_aero);
        }
    }

    if (idx < sim.num_hinges) {
        float hw = hinge_weight[idx];
        if (hw > 0.0) {
            uvec4 h = hinges[idx];
            vec3 x0 = candidate[h.x].xyz, x1 = candidate[h.y].xyz;
            vec3 x2 = candidate[h.z].xyz, x3 = candidate[h.w].xyz;
            vec3 a = x2 - x0, b = x3 - x0, c = x3 - x1, d = x2 - x1;
            vec3 first = cross(a, b), second = cross(c, d), edge = x3 - x2;
            float al = length(first), bl = length(second), el = length(edge);
            if (al >= 1.0e-6 && bl >= 1.0e-6 && el >= 1.0e-6) {
                vec3 n1 = first / al, n2 = second / bl, t = edge / el;
                vec3 cr = cross(n1, n2);
                float ca = dot(n1, n2), sa = dot(t, cr);
                float angle = atan(sa, ca);
                float sc = hw * angle / max(ca * ca + sa * sa, 1.0e-12);
                float dc = -sa * sc, ds = ca * sc;
                vec3 g1 = normal_deriv(n1, al, dc * n2 + ds * cross(n2, t));
                vec3 g2 = normal_deriv(n2, bl, dc * n1 + ds * cross(t, n1));
                vec3 ge = normal_deriv(t, el, ds * cr);
                vec3 ga = cross(b, g1), gb = cross(g1, a);
                vec3 gc = cross(d, g2), gd = cross(g2, c);
                add_grad_vec3(h.x, -ga - gb);
                add_grad_vec3(h.y, -gc - gd);
                add_grad_vec3(h.z, ga + gd - ge);
                add_grad_vec3(h.w, gb + gc + ge);
            }
        }
    }
}
