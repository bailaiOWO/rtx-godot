// ============================================================================
// Tiny-NeDO v2/v3 -- Godot 4 Zero-Readback GPU Cloth Spatial Shader
// Samples deformed world-space vertex positions & smooth normals directly from
// RGBA32F Texture2DRD textures written by `cloth_normals_blit.glsl` via
// `VERTEX_ID`, enabling zero CPU-GPU readback PBR lighting and real-time shadows.
// (Apache-2.0)
// ============================================================================
shader_type spatial;
render_mode cull_disabled, world_vertex_coords;

uniform sampler2D pos_tex : filter_nearest, repeat_disable;
uniform sampler2D norm_tex : filter_nearest, repeat_disable;
uniform int tex_width = 256;
uniform int cloth_pose_version = 0; // Zero restores the original mesh when the solver detaches.

uniform vec4 albedo_color : source_color = vec4(0.725, 0.110, 0.110, 1.0);
uniform sampler2D albedo_texture : source_color, hint_default_white;
uniform float roughness_value : hint_range(0.0, 1.0) = 0.52;
uniform float metallic_value : hint_range(0.0, 1.0) = 0.06;
uniform vec4 sheen_color : source_color = vec4(0.992, 0.643, 0.686, 1.0);
uniform float sheen_strength : hint_range(0.0, 1.5) = 0.65;
uniform float weave_scale : hint_range(0.0, 200.0) = 48.0;
uniform float weave_contrast : hint_range(0.0, 0.25) = 0.05;

void vertex() {
    if (cloth_pose_version != 0 && tex_width > 0) {
        ivec2 tc = ivec2(VERTEX_ID % tex_width, VERTEX_ID / tex_width);
        vec3 world_pos = texelFetch(pos_tex, tc, 0).xyz;
        vec3 world_nrm = texelFetch(norm_tex, tc, 0).xyz;
        // `world_vertex_coords` expects world-space VERTEX & NORMAL directly,
        // avoiding per-vertex inverse(MODEL_MATRIX) and remaining safe under
        // arbitrary translation, rotation, non-uniform, negative, or zero scale.
        VERTEX = world_pos;
        float nl = length(world_nrm);
        NORMAL = (nl > 1.0e-6) ? (world_nrm / nl) : vec3(0.0, 1.0, 0.0);
    }
}

void fragment() {
    vec3 base_col = albedo_color.rgb * texture(albedo_texture, UV).rgb;
    float weave = sin(UV.x * weave_scale * 6.2831853) * sin(UV.y * weave_scale * 6.2831853);
    base_col *= (1.0 + weave_contrast * weave);

    vec3 n_view = normalize(NORMAL);
    float ndotv = clamp(abs(dot(n_view, normalize(VIEW))), 0.0, 1.0);
    float rim = pow(1.0 - ndotv, 2.4);
    ALBEDO = mix(base_col, sheen_color.rgb, clamp(rim * sheen_strength * 0.45, 0.0, 0.65));
    ROUGHNESS = clamp(roughness_value - 0.08 * weave_contrast * weave, 0.05, 1.0);
    METALLIC = metallic_value;
    SPECULAR = 0.35 + 0.25 * sheen_strength;
}
