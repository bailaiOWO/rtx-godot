#[compute]
#version 450
// ============================================================================
// Tiny-NeDO v2/v3 -- Godot 4 RenderingDevice Smooth Normals & Zero-Readback Blit
// Computes lock-free atomic smooth vertex normals on-GPU and writes deformed
// positions + smooth normals directly into RGBA32F Texture2DRD storage images
// (`pos_tex`, `norm_tex`) with zero CPU-GPU readback. (Apache-2.0)
// ============================================================================
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform NormalsPC {
    uint num_verts;
    uint num_faces;
    uint op;             // 0 = clear_normals, 1 = accum_normals, 2 = finalize_and_blit
    uint tex_width;
    float normal_sign;   // +1.0 for Godot CW front faces cross(c-a, b-a), -1.0 for CCW
    uint write_textures; // 1 = imageStore to pos_tex/norm_tex, 0 = buffer-only
    uint _p0;
    uint _p1;
} pc;

layout(set = 0, binding = 0, std430) readonly buffer PosCurrBuf  { vec4 pos_curr[]; };
layout(set = 0, binding = 1, std430) readonly buffer FacesBuf    { uvec4 faces[]; };
layout(set = 0, binding = 2, std430) buffer NormAccBuf           { int norm_acc[]; };
layout(set = 0, binding = 3, std430) writeonly buffer NormOutBuf { vec4 norm_out[]; };
layout(set = 0, binding = 4, rgba32f) writeonly uniform image2D pos_tex;
layout(set = 0, binding = 5, rgba32f) writeonly uniform image2D norm_tex;

const float NORM_SCALE = 32768.0;

void main() {
    uint gid = gl_GlobalInvocationID.x;

    if (pc.op == 0u) {
        if (gid >= pc.num_verts) return;
        uint b = gid * 4u;
        norm_acc[b + 0u] = 0;
        norm_acc[b + 1u] = 0;
        norm_acc[b + 2u] = 0;
    } else if (pc.op == 1u) {
        if (gid >= pc.num_faces) return;
        uvec4 f = faces[gid];
        if (f.w != 0u) return;
        vec3 a = pos_curr[f.x].xyz;
        vec3 b = pos_curr[f.y].xyz;
        vec3 c = pos_curr[f.z].xyz;
        // Godot front faces use clockwise winding, so cross(c - a, b - a) points outward.
        vec3 cr = cross(c - a, b - a) * pc.normal_sign;
        float len = length(cr);
        if (len < 1.0e-10) return;
        vec3 fnrm = cr / len;
        int ix = int(round(fnrm.x * NORM_SCALE));
        int iy = int(round(fnrm.y * NORM_SCALE));
        int iz = int(round(fnrm.z * NORM_SCALE));
        uint bx = f.x * 4u;
        atomicAdd(norm_acc[bx + 0u], ix);
        atomicAdd(norm_acc[bx + 1u], iy);
        atomicAdd(norm_acc[bx + 2u], iz);
        uint by = f.y * 4u;
        atomicAdd(norm_acc[by + 0u], ix);
        atomicAdd(norm_acc[by + 1u], iy);
        atomicAdd(norm_acc[by + 2u], iz);
        uint bz = f.z * 4u;
        atomicAdd(norm_acc[bz + 0u], ix);
        atomicAdd(norm_acc[bz + 1u], iy);
        atomicAdd(norm_acc[bz + 2u], iz);
    } else if (pc.op == 2u) {
        if (gid >= pc.num_verts) return;
        uint b = gid * 4u;
        vec3 raw = vec3(
            float(norm_acc[b + 0u]),
            float(norm_acc[b + 1u]),
            float(norm_acc[b + 2u])
        );
        float len = length(raw);
        vec3 n = (len > 1.0e-4) ? (raw / len) : vec3(0.0, 1.0, 0.0);
        norm_out[gid] = vec4(n, 0.0);
        if (pc.write_textures != 0u && pc.tex_width > 0u) {
            ivec2 tc = ivec2(int(gid % pc.tex_width), int(gid / pc.tex_width));
            imageStore(pos_tex, tc, vec4(pos_curr[gid].xyz, 1.0));
            imageStore(norm_tex, tc, vec4(n, 0.0));
        }
    }
}
