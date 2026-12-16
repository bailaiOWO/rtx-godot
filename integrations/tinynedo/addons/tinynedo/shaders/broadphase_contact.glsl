#[compute]
#version 450
// ============================================================================
// Tiny-NeDO v2/v3 -- Godot 4 RenderingDevice Spatial-Hash Broadphase & Contact
// Zero-readback VT + EE spatial hash, indirect dispatch builder, and contact
// friction gradients using universal lock-free uint CAS atomicAddF32.
// Matches `shaders/physics_grad.wgsl` & `broadphase_contact.comp` (Apache-2.0).
// ============================================================================
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform BroadPC {
    uint op; // 0=hash_clear, 1=insert_faces, 2=query_vt, 3=hash_clear_ee, 4=insert_edges, 5=query_ee, 6=vt_grad, 7=ee_grad, 8=write_indirect
    uint _p0;
    uint _p1;
    uint _p2;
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
layout(set = 0, binding = 2, std430) readonly buffer EdgesBuf     { uvec2 edges[]; };
layout(set = 0, binding = 3, std430) readonly buffer RestPosBuf   { vec4 rest_pos[]; };
layout(set = 0, binding = 4, std430) readonly buffer PosCurrBuf   { vec4 pos_curr[]; };
layout(set = 0, binding = 5, std430) readonly buffer CandidateBuf { vec4 candidate[]; };
layout(set = 0, binding = 6, std430) buffer GradU32Buf            { uint grad_u32[]; };
layout(set = 0, binding = 7, std430) buffer HashHeadBuf           { uint hash_head[]; };
layout(set = 0, binding = 8, std430) buffer PrimNextBuf           { uint prim_next[]; };
layout(set = 0, binding = 9, std430) buffer VtPairsBuf            { uvec2 vt_pairs[]; };
layout(set = 0, binding = 10, std430) buffer PairCountsBuf        { uint pair_counts[]; };
layout(set = 0, binding = 11, std430) buffer EePairsBuf           { uvec2 ee_pairs[]; };
layout(set = 0, binding = 12, std430) buffer IndirectBuf          { uint indirect_args[]; };
layout(set = 0, binding = 13, std430) buffer PrimAabbBuf          { vec4 prim_aabb[]; };

uint cell_hash(ivec3 c, uint mask) {
    uint h = (uint(c.x) * 73856093u) ^ (uint(c.y) * 19349663u) ^ (uint(c.z) * 83492791u);
    return h & mask;
}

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

vec3 tri_closest_bary(vec3 a, vec3 b, vec3 c, vec3 p) {
    vec3 ab = b - a, ac = c - a, ap = p - a;
    float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) return vec3(1.0, 0.0, 0.0);
    vec3 bp = p - b;
    float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) return vec3(0.0, 1.0, 0.0);
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        float v = d1 / (d1 - d3);
        return vec3(1.0 - v, v, 0.0);
    }
    vec3 cp = p - c;
    float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) return vec3(0.0, 0.0, 1.0);
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        float w = d2 / (d2 - d6);
        return vec3(1.0 - w, 0.0, w);
    }
    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return vec3(0.0, 1.0 - w, w);
    }
    float denom = 1.0 / max(va + vb + vc, 1.0e-12);
    float v = vb * denom, w = vc * denom;
    return vec3(1.0 - v - w, v, w);
}

vec2 seg_seg_closest(vec3 p1, vec3 q1, vec3 p2, vec3 q2) {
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
    uint ht_size = sim.hash_table_mask + 1u;

    if (pc.op == 0u) {
        if (gid == 0u) {
            pair_counts[0] = 0u;
            pair_counts[1] = 0u;
        }
        if (gid < ht_size) {
            hash_head[gid] = 0xffffffffu;
            hash_head[ht_size + gid] = 0xffffffffu;
        }
    } else if (pc.op == 1u) {
        if (gid >= sim.num_faces) return;
        uvec4 f = faces[gid];
        if (f.w != 0u) return;
        vec3 a = candidate[f.x].xyz;
        vec3 b = candidate[f.y].xyz;
        vec3 c = candidate[f.z].xyz;
        prim_aabb[gid * 2u]      = vec4(min(a, min(b, c)), 0.0);
        prim_aabb[gid * 2u + 1u] = vec4(max(a, max(b, c)), 0.0);
        vec3 center = (a + b + c) * (1.0 / 3.0);
        float cell_size = max(sim.query_radius * 2.5, 0.06);
        ivec3 cell = ivec3(floor(center / cell_size));
        uint bucket = cell_hash(cell, sim.hash_table_mask);
        uint prev = atomicExchange(hash_head[bucket], gid);
        prim_next[gid] = prev;
    } else if (pc.op == 2u) {
        if (gid >= sim.num_verts) return;
        vec3 p = candidate[gid].xyz;
        vec4 rv = rest_pos[gid];
        float cell_size = max(sim.query_radius * 2.5, 0.06);
        ivec3 base_c = ivec3(floor(p / cell_size));
        float r2 = sim.query_radius * sim.query_radius;

        for (int dz = -1; dz <= 1; ++dz) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    uint bucket = cell_hash(base_c + ivec3(dx, dy, dz), sim.hash_table_mask);
                    uint f_id = hash_head[bucket];
                    uint hops = 0u;
                    while (f_id != 0xffffffffu && hops < 64u) {
                        hops++;
                        vec3 lo = prim_aabb[f_id * 2u].xyz;
                        vec3 hi = prim_aabb[f_id * 2u + 1u].xyz;
                        vec3 gap = max(max(lo - p, p - hi), vec3(0.0));
                        if (dot(gap, gap) <= r2) {
                            uvec4 f = faces[f_id];
                            if (gid != f.x && gid != f.y && gid != f.z) {
                                vec4 ra = rest_pos[f.x];
                                bool same_nb = false;
                                if (abs(rv.w - ra.w) < 0.5) {
                                    vec3 rc = (ra.xyz + rest_pos[f.y].xyz + rest_pos[f.z].xyz) * (1.0 / 3.0);
                                    vec3 rd = rv.xyz - rc;
                                    same_nb = dot(rd, rd) < sim.rest_excl_r2;
                                }
                                if (!same_nb) {
                                    uint slot = atomicAdd(pair_counts[0], 1u);
                                    if (slot < sim.max_vt_pairs) {
                                        vt_pairs[slot] = uvec2(gid, f_id);
                                    }
                                }
                            }
                        }
                        f_id = prim_next[f_id];
                    }
                }
            }
        }
    } else if (pc.op == 3u) {
        if (gid == 0u) pair_counts[1] = 0u;
        if (gid < ht_size) hash_head[ht_size + gid] = 0xffffffffu;
    } else if (pc.op == 4u) {
        if (sim.ee_params.y == 0u || gid >= sim.num_edges) return;
        uvec2 e = edges[gid];
        vec3 p0 = candidate[e.x].xyz, q0 = candidate[e.y].xyz;
        uint e_idx = sim.num_faces + gid;
        prim_aabb[e_idx * 2u]      = vec4(min(p0, q0), 0.0);
        prim_aabb[e_idx * 2u + 1u] = vec4(max(p0, q0), 0.0);
        vec3 mid = 0.5 * (p0 + q0);
        float cell_size = max(sim.query_radius * 2.5, 0.06);
        ivec3 cell = ivec3(floor(mid / cell_size));
        uint bucket = cell_hash(cell, sim.hash_table_mask);
        uint prev = atomicExchange(hash_head[ht_size + bucket], gid);
        prim_next[e_idx] = prev;
    } else if (pc.op == 5u) {
        if (sim.ee_params.y == 0u || gid >= sim.num_edges) return;
        uvec2 ea = edges[gid];
        uint e_idx0 = sim.num_faces + gid;
        vec3 lo0 = prim_aabb[e_idx0 * 2u].xyz;
        vec3 hi0 = prim_aabb[e_idx0 * 2u + 1u].xyz;
        vec3 mid0 = 0.5 * (lo0 + hi0);
        vec4 ra0 = rest_pos[ea.x];
        vec3 rmid0 = 0.5 * (ra0.xyz + rest_pos[ea.y].xyz);
        float cell_size = max(sim.query_radius * 2.5, 0.06);
        ivec3 base_c = ivec3(floor(mid0 / cell_size));
        float r2 = sim.query_radius * sim.query_radius;
        uint max_ee = sim.ee_params.x;

        for (int dz = -1; dz <= 1; ++dz) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    uint bucket = cell_hash(base_c + ivec3(dx, dy, dz), sim.hash_table_mask);
                    uint e1 = hash_head[ht_size + bucket];
                    uint hops = 0u;
                    while (e1 != 0xffffffffu && hops < 48u) {
                        hops++;
                        uint e_idx1 = sim.num_faces + e1;
                        if (gid < e1) {
                            vec3 lo1 = prim_aabb[e_idx1 * 2u].xyz;
                            vec3 hi1 = prim_aabb[e_idx1 * 2u + 1u].xyz;
                            vec3 gap = max(max(lo0 - hi1, lo1 - hi0), vec3(0.0));
                            if (dot(gap, gap) <= r2) {
                                uvec2 eb = edges[e1];
                                if (ea.x != eb.x && ea.x != eb.y && ea.y != eb.x && ea.y != eb.y) {
                                    vec4 rb0 = rest_pos[eb.x];
                                    bool same_nb = false;
                                    if (abs(ra0.w - rb0.w) < 0.5) {
                                        vec3 rmid1 = 0.5 * (rb0.xyz + rest_pos[eb.y].xyz);
                                        vec3 rd = rmid0 - rmid1;
                                        same_nb = dot(rd, rd) < sim.rest_excl_r2;
                                    }
                                    if (!same_nb) {
                                        uint slot = atomicAdd(pair_counts[1], 1u);
                                        if (slot < max_ee) {
                                            ee_pairs[slot] = uvec2(gid, e1);
                                        }
                                    }
                                }
                            }
                        }
                        e1 = prim_next[e_idx1];
                    }
                }
            }
        }
    } else if (pc.op == 6u) {
        uint vt_n = min(pair_counts[0], sim.max_vt_pairs);
        if (gid >= vt_n) return;
        uvec2 pair = vt_pairs[gid];
        uint v_id = pair.x;
        uvec4 f = faces[pair.y];
        vec3 p = candidate[v_id].xyz;
        vec3 a = candidate[f.x].xyz, b = candidate[f.y].xyz, c = candidate[f.z].xyz;
        vec3 bary = tri_closest_bary(a, b, c, p);
        vec3 closest = bary.x * a + bary.y * b + bary.z * c;
        vec3 sep = p - closest;
        float dist = length(sep);
        if (dist >= sim.contact_r || dist <= 1.0e-8) return;
        vec3 normal = sep / dist;
        vec3 rel_u = (p - pos_curr[v_id].xyz)
                   - bary.x * (a - pos_curr[f.x].xyz)
                   - bary.y * (b - pos_curr[f.y].xyz)
                   - bary.z * (c - pos_curr[f.z].xyz);
        float eps = max(sim.friction_eps * sim.dt, 1.0e-6);
        vec3 force = eval_contact_and_friction(dist, normal, rel_u, sim.contact_r, sim.contact_k, sim.friction, eps);
        add_grad_vec3(v_id, force);
        add_grad_vec3(f.x, -bary.x * force);
        add_grad_vec3(f.y, -bary.y * force);
        add_grad_vec3(f.z, -bary.z * force);
    } else if (pc.op == 7u) {
        uint ee_n = min(pair_counts[1], sim.ee_params.x);
        if (gid >= ee_n) return;
        uvec2 pair = ee_pairs[gid];
        uvec2 ea = edges[pair.x], eb = edges[pair.y];
        vec3 p1 = candidate[ea.x].xyz, q1 = candidate[ea.y].xyz;
        vec3 p2 = candidate[eb.x].xyz, q2 = candidate[eb.y].xyz;
        vec2 st = seg_seg_closest(p1, q1, p2, q2);
        float s = st.x, t = st.y;
        vec3 c1 = mix(p1, q1, s), c2 = mix(p2, q2, t);
        vec3 sep = c1 - c2;
        float dist = length(sep);
        if (dist >= sim.contact_r || dist <= 1.0e-8) return;
        vec3 normal = sep / dist;
        vec3 rel_u = (1.0 - s) * (p1 - pos_curr[ea.x].xyz) + s * (q1 - pos_curr[ea.y].xyz)
                   - (1.0 - t) * (p2 - pos_curr[eb.x].xyz) - t * (q2 - pos_curr[eb.y].xyz);
        float eps = max(sim.friction_eps * sim.dt, 1.0e-6);
        vec3 force = eval_contact_and_friction(dist, normal, rel_u, sim.contact_r, sim.contact_k * 0.5, sim.friction, eps);
        add_grad_vec3(ea.x, (1.0 - s) * force);
        add_grad_vec3(ea.y, s * force);
        add_grad_vec3(eb.x, -(1.0 - t) * force);
        add_grad_vec3(eb.y, -t * force);
    } else if (pc.op == 8u) {
        if (gid == 0u) {
            uint vt_n = min(pair_counts[0], sim.max_vt_pairs);
            uint ee_n = min(pair_counts[1], sim.ee_params.x);
            pair_counts[0] = vt_n;
            pair_counts[1] = ee_n;
            indirect_args[0] = (vt_n + 63u) / 64u;
            indirect_args[1] = 1u;
            indirect_args[2] = 1u;
            indirect_args[3] = 0u;
            indirect_args[4] = (ee_n + 63u) / 64u;
            indirect_args[5] = 1u;
            indirect_args[6] = 1u;
            indirect_args[7] = 0u;
        }
    }
}
