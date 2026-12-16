class_name TinyNedoCloth
extends Node3D
## Drop-in Godot 4 Forward+ / Mobile `RenderingDevice` GPU neural cloth node.
## Drives the Tiny-NeDO v3 (`26.8 KB` FP16, 3-level V-cycle) or v2 (`22.5 KB` FP16,
## 2-level V-cycle) optimizer, anisotropic Stable Neo-Hookean membrane + dihedral
## hinges + aerodynamic wind + Floor/Sphere/Box/32-Capsule SDF + VT/EE Planar-DAT
## contact safety 100% on-GPU, and updates mesh vertex positions & smooth normals
## via `Texture2DRD` + `VERTEX_ID` with zero CPU-GPU readback. (Apache-2.0)

enum FabricPreset {
	CUSTOM = 0,
	SILK = 1,
	LINEN = 2,
	DENIM = 3,
	TWILL = 4,
	BIAS = 5,
}

enum PinMode {
	VERTEX_COLOR_RED = 0,
	TOP_EDGE = 1,
	TOP_CORNERS = 2,
	ALL_CORNERS = 3,
	LEFT_EDGE = 4,
	CUSTOM_INDICES = 5,
	NONE = 6,
}

const CLOTH_SHADER_PATH := "res://addons/tinynedo/shaders/cloth_surface.gdshader"
const DEFAULT_SHADER_DIR := "res://addons/tinynedo/shaders"
const WEIGHTS_V3 := "res://addons/tinynedo/weights/tiny_nedo_v3_w32.f16.bin"
const WEIGHTS_V2 := "res://addons/tinynedo/weights/tiny_nedo_v2_w32.f16.bin"
const _MeshBuilder := preload("res://addons/tinynedo/tiny_nedo_mesh_builder.gd")
const _Solver := preload("res://addons/tinynedo/tiny_nedo_solver.gd")

const FABRIC_PRESETS := {
	FabricPreset.SILK: {
		"stretch_mu": 24.0, "area_ka": 24.0, "bending_stiffness": 9.0e-5,
		"warp_scale": 1.0, "weft_scale": 1.0, "damping": 0.28,
		"wind_drag": 0.26, "wind_lift": 0.14,
		"roughness": 0.44, "sheen": 0.78, "weave_contrast": 0.03,
	},
	FabricPreset.LINEN: {
		"stretch_mu": 36.0, "area_ka": 36.0, "bending_stiffness": 2.0e-4,
		"warp_scale": 1.15, "weft_scale": 1.0, "damping": 0.36,
		"wind_drag": 0.24, "wind_lift": 0.11,
		"roughness": 0.76, "sheen": 0.28, "weave_contrast": 0.08,
	},
	FabricPreset.DENIM: {
		"stretch_mu": 62.0, "area_ka": 58.0, "bending_stiffness": 5.2e-4,
		"warp_scale": 2.4, "weft_scale": 1.3, "damping": 0.46,
		"wind_drag": 0.18, "wind_lift": 0.08,
		"roughness": 0.88, "sheen": 0.14, "weave_contrast": 0.11,
	},
	FabricPreset.TWILL: {
		"stretch_mu": 30.0, "area_ka": 30.0, "bending_stiffness": 1.6e-4,
		"warp_scale": 3.2, "weft_scale": 1.0, "damping": 0.35,
		"wind_drag": 0.24, "wind_lift": 0.12,
		"roughness": 0.62, "sheen": 0.42, "weave_contrast": 0.07,
	},
	FabricPreset.BIAS: {
		"stretch_mu": 28.0, "area_ka": 28.0, "bending_stiffness": 1.2e-4,
		"warp_scale": 0.6, "weft_scale": 2.6, "damping": 0.32,
		"wind_drag": 0.25, "wind_lift": 0.12,
		"roughness": 0.56, "sheen": 0.55, "weave_contrast": 0.05,
	},
}

@export_group("Assets")
@export_file("*.bin") var weights_f16_path: String = WEIGHTS_V3
@export var target_mesh_instance: MeshInstance3D
@export var custom_cloth_material: ShaderMaterial
@export var auto_initialize: bool = true

@export_group("Fabric & Stiffness")
@export var fabric_preset: FabricPreset = FabricPreset.SILK:
	set(value):
		fabric_preset = value
		if value != FabricPreset.CUSTOM:
			_apply_preset_values(value)
@export_range(0.1, 5.0, 0.05) var stiffness_scale: float = 1.0
@export_range(0.05, 2.0, 0.01) var density: float = 0.24
@export_range(1.0, 200.0, 0.5) var stretch_mu: float = 24.0
@export_range(1.0, 200.0, 0.5) var area_ka: float = 24.0
@export_range(0.0, 0.01, 0.00001) var bending_stiffness: float = 9.0e-5
@export_range(0.2, 5.0, 0.05) var warp_scale: float = 1.0
@export_range(0.2, 5.0, 0.05) var weft_scale: float = 1.0

@export_group("Simulation")
@export_range(15.0, 240.0, 1.0) var simulation_hz: float = 60.0
@export_range(1, 4, 1) var max_steps_per_frame: int = 2
@export_range(1, 6, 1) var substeps: int = 2
@export_range(1, 24, 1) var iterations: int = 8
@export var gravity: float = 9.81
@export_range(0.0, 5.0, 0.01) var damping: float = 0.28
@export var enable_self_contact: bool = true
@export var enable_ee_contact: bool = true
@export_range(0, 16, 1) var broadphase_every: int = 0
@export_range(0.002, 0.05, 0.001) var contact_radius: float = 0.012
@export var contact_stiffness: float = 18000.0
@export var sdf_stiffness: float = 50000.0
@export_range(0.0, 1.5, 0.01) var friction: float = 0.35
@export_range(0.008, 0.10, 0.002) var query_radius: float = 0.036
@export var paused: bool = false

@export_group("Wind & Aerodynamics")
@export var wind_velocity: Vector3 = Vector3(1.5, 0.0, -3.5)
@export_range(0.0, 2.0, 0.01) var wind_drag: float = 0.26
@export_range(0.0, 2.0, 0.01) var wind_lift: float = 0.14

@export_group("Colliders")
@export var floor_enabled: bool = true
@export var floor_y: float = 0.0
@export var sphere_colliders: Array[Node3D] = []
@export var box_collider: Node3D
@export var capsule_colliders: Array[Node3D] = []
@export var colliders: Array[Node3D] = []

@export_group("Pinned Vertices")
@export var pin_mode: PinMode = PinMode.VERTEX_COLOR_RED
@export var pinned_vertex_indices: PackedInt32Array = PackedInt32Array()
@export_range(0.0005, 0.2, 0.001) var pin_edge_tolerance: float = 0.015
@export var pin_bone_attachment: Node3D:
	set(value):
		var was_valid := is_instance_valid(pin_bone_attachment)
		if was_valid and pin_bone_attachment == value:
			return
		if not was_valid and value == null and _pin_offsets.is_empty():
			pin_bone_attachment = null
			return
		pin_bone_attachment = value
		if _solver != null and _solver.is_initialized():
			_rebuild_pin_offsets()

var _solver: _Solver
var _pos_tex_rd: Texture2DRD
var _norm_tex_rd: Texture2DRD
var _active_material: ShaderMaterial
var _bound_mesh_instance: MeshInstance3D
var _owns_material_override: bool = false
var _saved_material_override: Material
var _saved_custom_aabb: AABB = AABB()
var _has_saved_custom_aabb: bool = false
var _rest_world_aabb: AABB = AABB(Vector3(-1.0, -1.0, -1.0), Vector3(2.0, 2.0, 2.0))

var _topo: Dictionary = {}
var _pinned_flags: PackedFloat32Array = PackedFloat32Array()
var _pin_offsets: Array = [] # Array of { "idx": int, "local": Vector3 }
var _pin_bone_rest_node: Node3D
var _pin_bone_rest_inv_xform: Transform3D = Transform3D.IDENTITY
var _has_pin_bone_rest_xform: bool = false
var _pin_targets_buf: PackedFloat32Array = PackedFloat32Array()
var _prev_collider_pos: Dictionary = {} # instance_id -> Vector3

var _accumulator: float = 0.0
var _elapsed_since_step: float = 0.0
var _pose_version: int = 0
var _last_uploaded_kb: float = -1.0
var _pull_vertex: int = 0
var _pull_target: Vector3 = Vector3.ZERO
var _pull_stiffness: float = 0.0
var _pull_radius: float = 0.085
var _sphere_spin_omega_y: float = 0.0
var _sphere_spin_enabled: bool = false


func _ready() -> void:
	if not auto_initialize:
		return
	if target_mesh_instance == null:
		target_mesh_instance = _find_default_mesh_instance()
	if target_mesh_instance == null or target_mesh_instance.mesh == null:
		push_warning("TinyNedoCloth: Assign `target_mesh_instance` with a valid Mesh to run GPU cloth.")
		return
	initialize_solver()


func initialize_solver() -> bool:
	_cleanup_solver()

	if target_mesh_instance == null or target_mesh_instance.mesh == null:
		push_error("TinyNedoCloth: `target_mesh_instance` or its mesh is null.")
		return false

	var rd := RenderingServer.get_rendering_device()
	if rd == null:
		push_error("TinyNedoCloth requires Forward+ or Mobile renderer (RenderingDevice unavailable).")
		return false

	var weight_bytes := FileAccess.get_file_as_bytes(weights_f16_path)
	if weight_bytes.is_empty():
		push_error("TinyNedoCloth: Cannot read model weights at %s" % weights_f16_path)
		return false

	_topo = _MeshBuilder.build_from_mesh(
		target_mesh_instance.mesh,
		_node_world_xform(target_mesh_instance),
		{
			"density": density,
			"bending_stiffness": bending_stiffness * stiffness_scale,
			"pin_mode": int(pin_mode),
			"pin_edge_tolerance": pin_edge_tolerance,
			"pinned_vertex_indices": pinned_vertex_indices,
		}
	)
	if _topo.is_empty():
		return false

	_pinned_flags = _topo["pinned"]
	_rest_world_aabb = _topo.get("world_aabb", AABB(Vector3(-1.0, -1.0, -1.0), Vector3(2.0, 2.0, 2.0)))
	_last_uploaded_kb = bending_stiffness * stiffness_scale
	_rebuild_pin_offsets()

	_solver = _Solver.new()
	if not _solver.initialize(rd, _topo, weight_bytes, DEFAULT_SHADER_DIR, false, true):
		_solver = null
		_cleanup_solver()
		return false

	_pos_tex_rd = Texture2DRD.new()
	_pos_tex_rd.texture_rd_rid = _solver.get_position_texture_rid()
	_norm_tex_rd = Texture2DRD.new()
	_norm_tex_rd.texture_rd_rid = _solver.get_normal_texture_rid()

	_wire_zero_readback_material()
	_accumulator = 0.0
	_elapsed_since_step = 0.0
	_prev_collider_pos.clear()

	RenderingServer.call_on_render_thread(_Solver.blit_initial_on_render_thread.bind(_solver))
	_publish_pose()
	return true


func _process(delta: float) -> void:
	if paused or _solver == null or not _solver.is_initialized():
		return

	_update_custom_aabb()

	var hz := clampf(simulation_hz, 15.0, 240.0)
	var fixed_dt := 1.0 / hz
	var cap_steps := clampi(max_steps_per_frame, 1, 4)
	_accumulator = minf(_accumulator + delta, fixed_dt * float(cap_steps))
	_elapsed_since_step += delta

	var steps_to_run := mini(int(floor(_accumulator / fixed_dt)), cap_steps)
	if steps_to_run <= 0:
		return

	# Sample animated/rigid colliders once per frame over true elapsed time so
	# multi-step catch-up frames never double or zero finite-difference velocities.
	var col_dt := maxf(_elapsed_since_step, fixed_dt)
	var col_data := _gather_colliders(col_dt)
	_elapsed_since_step = 0.0

	for _s in steps_to_run:
		_step_once(fixed_dt, col_data)
		_accumulator -= fixed_dt
	_publish_pose()


func _publish_pose() -> void:
	# Compute writes textures in place. The path tracer only sees material changes, not texture contents.
	_pose_version += 1
	_active_material.set_shader_parameter("cloth_pose_version", _pose_version)


func _step_once(frame_dt: float, col_data: Dictionary = {}) -> void:
	var n_substeps := clampi(substeps, 1, 6)
	var n_iters := clampi(iterations, 1, 24)
	var sub_dt := frame_dt / float(n_substeps)

	# Re-upload hinge weights only if bending stiffness changed
	var eff_kb := bending_stiffness * stiffness_scale
	if absf(eff_kb - _last_uploaded_kb) > 1.0e-9 and _solver.num_hinges > 0:
		_last_uploaded_kb = eff_kb
		var hinge_geom: PackedFloat32Array = _topo["hinge_geom"]
		var hw := PackedFloat32Array()
		hw.resize(hinge_geom.size())
		for i in hinge_geom.size():
			hw[i] = eff_kb * hinge_geom[i]
		RenderingServer.call_on_render_thread(
			_Solver.update_hinge_weights_on_render_thread.bind(_solver, hw.to_byte_array())
		)

	# Extract rigid/animated colliders (primary sphere, oriented box, up to 32 capsules/extra spheres)
	if col_data.is_empty():
		col_data = _gather_colliders(frame_dt)
	var sphere_pos: Vector3 = col_data["sphere_pos"]
	var sphere_r: float = col_data["sphere_r"]
	var sphere_vel: Vector3 = col_data["sphere_vel"]
	var box_active: bool = col_data["box_active"]
	var box_pos: Vector3 = col_data["box_pos"]
	var box_half: Vector3 = col_data["box_half"]
	var box_rot0: Vector3 = col_data["box_rot0"]
	var box_rot1: Vector3 = col_data["box_rot1"]
	var box_rot2: Vector3 = col_data["box_rot2"]
	var box_vel: Vector3 = col_data["box_vel"]
	var cap_list: Array = col_data["capsules"]

	var cap_bytes := _Solver.pack_capsule_set_bytes(cap_list)

	# Kinematic bone / rig pin targets
	var use_pin_targets := false
	var pin_bytes := PackedByteArray()
	if pin_bone_attachment != null and is_instance_valid(pin_bone_attachment) and not _pin_offsets.is_empty():
		use_pin_targets = true
		if _pin_targets_buf.size() != _solver.num_verts * 4:
			_pin_targets_buf.resize(_solver.num_verts * 4)
		_pin_targets_buf.fill(0.0)
		var xform := _node_world_xform(pin_bone_attachment)
		for entry in _pin_offsets:
			var idx: int = entry["idx"]
			var wp: Vector3 = xform * entry["local"]
			var o := idx * 4
			_pin_targets_buf[o + 0] = wp.x
			_pin_targets_buf[o + 1] = wp.y
			_pin_targets_buf[o + 2] = wp.z
			_pin_targets_buf[o + 3] = 1.0
		pin_bytes = _pin_targets_buf.to_byte_array()

	var eff_floor_y := floor_y if floor_enabled else -1.0e6
	var eff_mu := stretch_mu * stiffness_scale
	var eff_ka := area_ka * stiffness_scale
	var eff_sphere_vel := Vector3(0.0, _sphere_spin_omega_y, 0.0) if _sphere_spin_enabled else sphere_vel

	var sim_bytes := _Solver.pack_sim_params_bytes({
		"num_verts": _solver.num_verts,
		"num_faces": _solver.num_faces,
		"num_hinges": _solver.num_hinges,
		"num_edges": _solver.num_edges,
		"dt": sub_dt,
		"gravity": gravity,
		"damping": damping,
		"mu": eff_mu,
		"ka": eff_ka,
		"contact_r": contact_radius,
		"contact_k": contact_stiffness,
		"friction": friction,
		"friction_eps": 0.01,
		"query_radius": query_radius,
		"curv_thresh": 1.0 if _sphere_spin_enabled else 0.0,
		"pull_target": _pull_target,
		"pull_stiffness": _pull_stiffness,
		"pull_vertex": _pull_vertex,
		"rest_excl_r2": _solver.rest_excl_r2,
		"sphere_pos": sphere_pos,
		"sphere_r": sphere_r,
		"sphere_vel": eff_sphere_vel,
		"sdf_stiffness": sdf_stiffness,
		"box_pos": box_pos,
		"box_active": box_active,
		"box_half": box_half,
		"pinch_radius": _pull_radius,
		"box_rot0": box_rot0,
		"box_rot1": box_rot1,
		"box_rot2": box_rot2,
		"box_vel": box_vel,
		"enable_ee": enable_self_contact and enable_ee_contact and (_solver.num_edges > 0),
		"num_capsules": cap_list.size(),
		"use_pin_targets": use_pin_targets,
		"wind": wind_velocity,
		"wind_drag": wind_drag,
		"warp_scale": warp_scale,
		"weft_scale": weft_scale,
		"wind_lift": wind_lift,
		"floor_y": eff_floor_y,
	})

	var dat_bytes := _Solver.pack_dat_params_bytes({
		"num_verts": _solver.num_verts,
		"num_faces": _solver.num_faces,
		"dt": sub_dt,
		"gamma": 0.85,
		"query_radius": query_radius,
		"sphere_r": sphere_r,
		"floor_y": eff_floor_y,
		"num_capsules": cap_list.size(),
		"sphere_pos": sphere_pos,
		"box_pos": box_pos,
		"box_active": box_active,
		"box_half": box_half,
		"box_rot0": box_rot0,
		"box_rot1": box_rot1,
		"box_rot2": box_rot2,
	})

	RenderingServer.call_on_render_thread(
		_Solver.step_on_render_thread.bind(
			_solver, sim_bytes, dat_bytes, cap_bytes, pin_bytes,
			n_substeps, n_iters, enable_self_contact, enable_ee_contact, broadphase_every
		)
	)


func apply_fabric_preset(preset: FabricPreset) -> void:
	fabric_preset = preset


func reset_cloth() -> void:
	if _solver == null or not _solver.is_initialized():
		return
	_prev_collider_pos.clear()
	_accumulator = 0.0
	_elapsed_since_step = 0.0
	RenderingServer.call_on_render_thread(_Solver.reset_state_on_render_thread.bind(_solver))
	_publish_pose()


func set_pinned_vertices(indices: PackedInt32Array) -> void:
	pinned_vertex_indices = indices
	if _solver == null or not _solver.is_initialized():
		return
	_pinned_flags.resize(_solver.num_verts)
	_pinned_flags.fill(0.0)
	for vi in indices:
		if vi >= 0 and vi < _solver.num_verts:
			_pinned_flags[vi] = 1.0
	_rebuild_pin_offsets()
	RenderingServer.call_on_render_thread(
		_Solver.update_pin_flags_on_render_thread.bind(_solver, _pinned_flags.duplicate())
	)


func set_sphere_spin(enabled: bool, omega_y: float = 0.0) -> void:
	_sphere_spin_enabled = enabled
	_sphere_spin_omega_y = omega_y


func set_pull_pinch(vertex_idx: int, world_target: Vector3, stiffness: float = 180.0, radius: float = 0.085) -> void:
	_pull_vertex = vertex_idx
	_pull_target = world_target
	_pull_stiffness = maxf(stiffness, 0.0)
	_pull_radius = maxf(radius, 0.06)


func clear_pull_pinch() -> void:
	_pull_stiffness = 0.0


func get_solver() -> _Solver:
	return _solver


func get_vertex_count() -> int:
	return _solver.num_verts if _solver != null else 0


func get_face_count() -> int:
	return _solver.num_faces if _solver != null else 0


func get_cluster_count() -> int:
	return _solver.num_clusters if _solver != null else 0


func get_super_count() -> int:
	return _solver.num_supers if _solver != null else 0


func is_v3_active() -> bool:
	return _solver.is_v3 if _solver != null else false


func get_position_texture() -> Texture2DRD:
	return _pos_tex_rd


func get_normal_texture() -> Texture2DRD:
	return _norm_tex_rd


func get_cloth_material() -> ShaderMaterial:
	return _active_material


func _apply_preset_values(preset: FabricPreset) -> void:
	if not FABRIC_PRESETS.has(preset):
		return
	var cfg: Dictionary = FABRIC_PRESETS[preset]
	stretch_mu = float(cfg["stretch_mu"])
	area_ka = float(cfg["area_ka"])
	bending_stiffness = float(cfg["bending_stiffness"])
	warp_scale = float(cfg["warp_scale"])
	weft_scale = float(cfg["weft_scale"])
	damping = float(cfg["damping"])
	wind_drag = float(cfg["wind_drag"])
	wind_lift = float(cfg["wind_lift"])
	if _active_material != null:
		_active_material.set_shader_parameter("roughness_value", float(cfg["roughness"]))
		_active_material.set_shader_parameter("sheen_strength", float(cfg["sheen"]))
		_active_material.set_shader_parameter("weave_contrast", float(cfg["weave_contrast"]))


func _wire_zero_readback_material() -> void:
	var bound_mesh := target_mesh_instance
	_bound_mesh_instance = bound_mesh
	var mat: ShaderMaterial = custom_cloth_material
	var created_default := false
	_owns_material_override = false
	_saved_material_override = bound_mesh.material_override
	_saved_custom_aabb = bound_mesh.custom_aabb
	_has_saved_custom_aabb = true

	if mat != null:
		bound_mesh.material_override = mat
		_owns_material_override = true
	elif bound_mesh.material_override is ShaderMaterial:
		mat = bound_mesh.material_override
	else:
		var shader := ResourceLoader.load(CLOTH_SHADER_PATH) as Shader
		if shader == null:
			shader = Shader.new()
			shader.code = FileAccess.get_file_as_string(CLOTH_SHADER_PATH)
		mat = ShaderMaterial.new()
		mat.shader = shader
		var src_mat := bound_mesh.get_active_material(0)
		if src_mat is StandardMaterial3D:
			var std: StandardMaterial3D = src_mat
			mat.set_shader_parameter("albedo_color", std.albedo_color)
			if std.albedo_texture != null:
				mat.set_shader_parameter("albedo_texture", std.albedo_texture)
			mat.set_shader_parameter("roughness_value", std.roughness)
			mat.set_shader_parameter("metallic_value", std.metallic)
		bound_mesh.material_override = mat
		_owns_material_override = true
		created_default = true

	_active_material = mat
	_active_material.set_shader_parameter("pos_tex", _pos_tex_rd)
	_active_material.set_shader_parameter("norm_tex", _norm_tex_rd)
	_active_material.set_shader_parameter("tex_width", _solver.tex_width)
	if created_default and fabric_preset != FabricPreset.CUSTOM and FABRIC_PRESETS.has(fabric_preset):
		var cfg: Dictionary = FABRIC_PRESETS[fabric_preset]
		_active_material.set_shader_parameter("roughness_value", float(cfg["roughness"]))
		_active_material.set_shader_parameter("sheen_strength", float(cfg["sheen"]))
		_active_material.set_shader_parameter("weave_contrast", float(cfg["weave_contrast"]))

	# Prevent frustum culling even under scaled MeshInstance3D or far-traveling bones
	_update_custom_aabb()


func _update_custom_aabb() -> void:
	if _bound_mesh_instance == null or not is_instance_valid(_bound_mesh_instance):
		return
	var anchor := _rest_world_aabb.get_center()
	if pin_bone_attachment != null and is_instance_valid(pin_bone_attachment):
		anchor = _node_world_xform(pin_bone_attachment).origin
	var world_half := maxf(25.0, _rest_world_aabb.size.length() * 2.0)
	var xform := _node_world_xform(_bound_mesh_instance)
	if absf(xform.basis.determinant()) <= 1.0e-12:
		return
	var inv_xform := xform.affine_inverse()
	var w_min := anchor - Vector3(world_half, world_half, world_half)
	var w_max := anchor + Vector3(world_half, world_half, world_half)
	var l_min := inv_xform * w_min
	var l_max := l_min
	for cx in 2:
		for cy in 2:
			for cz in 2:
				var corner := Vector3(
					w_min.x if cx == 0 else w_max.x,
					w_min.y if cy == 0 else w_max.y,
					w_min.z if cz == 0 else w_max.z
				)
				var lc := inv_xform * corner
				l_min = l_min.min(lc)
				l_max = l_max.max(lc)
	_bound_mesh_instance.custom_aabb = AABB(l_min, l_max - l_min)


func _rebuild_pin_offsets() -> void:
	_pin_offsets.clear()
	if pin_bone_attachment == null or not is_instance_valid(pin_bone_attachment) or _topo.is_empty():
		return
	if not _has_pin_bone_rest_xform or not is_instance_valid(_pin_bone_rest_node) or _pin_bone_rest_node != pin_bone_attachment:
		var bone_xform := _node_world_xform(pin_bone_attachment)
		if absf(bone_xform.basis.determinant()) <= 1.0e-12:
			return
		_pin_bone_rest_inv_xform = bone_xform.affine_inverse()
		_pin_bone_rest_node = pin_bone_attachment
		_has_pin_bone_rest_xform = true
	var positions: PackedFloat32Array = _topo["positions"]
	var num_verts: int = int(_topo["num_verts"])
	for i in num_verts:
		if _pinned_flags[i] > 0.5:
			var wp := Vector3(positions[i * 4 + 0], positions[i * 4 + 1], positions[i * 4 + 2])
			_pin_offsets.append({"idx": i, "local": _pin_bone_rest_inv_xform * wp})


func _find_default_mesh_instance() -> MeshInstance3D:
	if get_parent() is MeshInstance3D:
		return get_parent() as MeshInstance3D
	for child in get_children():
		if child is MeshInstance3D:
			return child as MeshInstance3D
	return null


func _gather_colliders(frame_dt: float) -> Dictionary:
	var sphere_pos := Vector3(0.0, -10.0, 0.0)
	var sphere_r := 0.0
	var sphere_vel := Vector3.ZERO
	var has_primary_sphere := false

	var box_active := false
	var box_pos := Vector3(0.0, -10.0, 0.0)
	var box_half := Vector3(0.1, 0.1, 0.1)
	var box_rot0 := Vector3.RIGHT
	var box_rot1 := Vector3.UP
	var box_rot2 := Vector3.BACK
	var box_vel := Vector3.ZERO

	var capsules: Array = []
	var seen: Dictionary = {}

	# 1. Explicit sphere colliders
	for node in sphere_colliders:
		if not _is_collider_node_active(node):
			continue
		for desc in _describe_collider_node_all(node, frame_dt, seen):
			if desc["type"] == "sphere":
				if not has_primary_sphere:
					has_primary_sphere = true
					sphere_pos = desc["center"]
					sphere_r = float(desc["radius"])
					sphere_vel = desc["vel"]
				elif capsules.size() < _Solver.MAX_CAPSULES:
					capsules.append({
						"a": desc["center"], "b": desc["center"],
						"radius": float(desc["radius"]), "vel": desc["vel"],
					})

	# 2. Explicit box collider
	if _is_collider_node_active(box_collider):
		for bdesc in _describe_collider_node_all(box_collider, frame_dt, seen):
			if bdesc.get("type", "") == "box" and not box_active:
				box_active = true
				box_pos = bdesc["center"]
				box_half = bdesc["half"]
				box_rot0 = bdesc["rot0"]
				box_rot1 = bdesc["rot1"]
				box_rot2 = bdesc["rot2"]
				box_vel = bdesc["vel"]

	# 3. Explicit capsule colliders (also accepts compound CollisionObject3D & spheres)
	for node in capsule_colliders:
		if not _is_collider_node_active(node):
			continue
		for cdesc in _describe_collider_node_all(node, frame_dt, seen):
			if cdesc["type"] == "capsule" and capsules.size() < _Solver.MAX_CAPSULES:
				capsules.append({
					"a": cdesc["a"], "b": cdesc["b"],
					"radius": float(cdesc["radius"]), "vel": cdesc["vel"],
				})
			elif cdesc["type"] == "sphere" and capsules.size() < _Solver.MAX_CAPSULES:
				capsules.append({
					"a": cdesc["center"], "b": cdesc["center"],
					"radius": float(cdesc["radius"]), "vel": cdesc["vel"],
				})

	# 4. Unified auto-detected colliders array
	for node in colliders:
		if not _is_collider_node_active(node):
			continue
		for desc in _describe_collider_node_all(node, frame_dt, seen):
			match desc["type"]:
				"sphere":
					if not has_primary_sphere:
						has_primary_sphere = true
						sphere_pos = desc["center"]
						sphere_r = float(desc["radius"])
						sphere_vel = desc["vel"]
					elif capsules.size() < _Solver.MAX_CAPSULES:
						capsules.append({
							"a": desc["center"], "b": desc["center"],
							"radius": float(desc["radius"]), "vel": desc["vel"],
						})
				"box":
					if not box_active:
						box_active = true
						box_pos = desc["center"]
						box_half = desc["half"]
						box_rot0 = desc["rot0"]
						box_rot1 = desc["rot1"]
						box_rot2 = desc["rot2"]
						box_vel = desc["vel"]
				"capsule":
					if capsules.size() < _Solver.MAX_CAPSULES:
						capsules.append({
							"a": desc["a"], "b": desc["b"],
							"radius": float(desc["radius"]), "vel": desc["vel"],
						})

	for stale_id in _prev_collider_pos.keys():
		if not seen.has(stale_id):
			_prev_collider_pos.erase(stale_id)

	return {
		"sphere_pos": sphere_pos,
		"sphere_r": sphere_r,
		"sphere_vel": sphere_vel,
		"box_active": box_active,
		"box_pos": box_pos,
		"box_half": box_half,
		"box_rot0": box_rot0,
		"box_rot1": box_rot1,
		"box_rot2": box_rot2,
		"box_vel": box_vel,
		"capsules": capsules,
	}


func _is_collider_node_active(node: Node3D) -> bool:
	if node == null or not is_instance_valid(node):
		return false
	if node.is_inside_tree():
		return node.is_visible_in_tree()
	return node.visible


func _describe_collider_node_all(node: Node3D, frame_dt: float, seen: Dictionary) -> Array[Dictionary]:
	var results: Array[Dictionary] = []

	if node is CollisionShape3D:
		var cs := node as CollisionShape3D
		if cs.disabled or cs.shape == null:
			return results
		var iid := cs.get_instance_id()
		if seen.has(iid):
			return results
		seen[iid] = true
		var parent_rb := cs.get_parent() as RigidBody3D
		var desc := _describe_shape(cs, cs.shape, null, parent_rb, frame_dt)
		if not desc.is_empty():
			results.append(desc)
		return results

	if node is CollisionObject3D:
		var rb := node as RigidBody3D
		for child in node.get_children():
			if child is CollisionShape3D:
				var cs := child as CollisionShape3D
				if cs.disabled or cs.shape == null or not _is_collider_node_active(cs):
					continue
				var iid := cs.get_instance_id()
				if seen.has(iid):
					continue
				seen[iid] = true
				var desc := _describe_shape(cs, cs.shape, null, rb, frame_dt)
				if not desc.is_empty():
					results.append(desc)
		return results

	if node is MeshInstance3D:
		var iid := node.get_instance_id()
		if seen.has(iid):
			return results
		seen[iid] = true
		var m := (node as MeshInstance3D).mesh
		if m is PrimitiveMesh:
			var parent_rb := node.get_parent() as RigidBody3D
			var desc := _describe_shape(node, null, m as PrimitiveMesh, parent_rb, frame_dt)
			if not desc.is_empty():
				results.append(desc)

	return results


func _describe_shape(shape_node: Node3D, shape: Shape3D, mesh_prim: PrimitiveMesh, rb: RigidBody3D, frame_dt: float) -> Dictionary:
	var xform := _node_world_xform(shape_node)
	var center := xform.origin
	var iid := shape_node.get_instance_id()
	var vel := Vector3.ZERO
	if rb != null:
		vel = rb.linear_velocity + rb.angular_velocity.cross(center - _node_world_xform(rb).origin)
	elif _prev_collider_pos.has(iid):
		vel = (center - (_prev_collider_pos[iid] as Vector3)) / maxf(frame_dt, 1.0e-4)
	_prev_collider_pos[iid] = center

	var sx := xform.basis.x.length()
	var sy := xform.basis.y.length()
	var sz := xform.basis.z.length()

	if shape is SphereShape3D:
		var r := (shape as SphereShape3D).radius * maxf(sx, maxf(sy, sz))
		if r <= 1.0e-6:
			return {}
		return {"type": "sphere", "center": center, "radius": r, "vel": vel}
	if shape is CapsuleShape3D:
		var cs := shape as CapsuleShape3D
		var r := cs.radius * maxf(sx, sz)
		if r <= 1.0e-6:
			return {}
		var half_len := maxf(cs.height * 0.5 * sy - r, 0.0) if sy > 1.0e-6 else 0.0
		var axis := (xform.basis.y / sy) if sy > 1.0e-6 else Vector3.UP
		return {"type": "capsule", "a": center - axis * half_len, "b": center + axis * half_len, "radius": r, "vel": vel}
	if shape is BoxShape3D:
		var bs := shape as BoxShape3D
		var half := Vector3(bs.size.x * 0.5 * sx, bs.size.y * 0.5 * sy, bs.size.z * 0.5 * sz)
		if sx <= 1.0e-6 or sy <= 1.0e-6 or sz <= 1.0e-6 or half.x <= 1.0e-6 or half.y <= 1.0e-6 or half.z <= 1.0e-6:
			return {}
		return {
			"type": "box",
			"center": center,
			"half": half,
			"rot0": xform.basis.x / sx,
			"rot1": xform.basis.y / sy,
			"rot2": xform.basis.z / sz,
			"vel": vel,
		}

	if mesh_prim is SphereMesh:
		var r := (mesh_prim as SphereMesh).radius * maxf(sx, maxf(sy, sz))
		if r <= 1.0e-6:
			return {}
		return {"type": "sphere", "center": center, "radius": r, "vel": vel}
	if mesh_prim is CapsuleMesh:
		var cm := mesh_prim as CapsuleMesh
		var r := cm.radius * maxf(sx, sz)
		if r <= 1.0e-6:
			return {}
		var half_len := maxf(cm.height * 0.5 * sy - r, 0.0) if sy > 1.0e-6 else 0.0
		var axis := (xform.basis.y / sy) if sy > 1.0e-6 else Vector3.UP
		return {"type": "capsule", "a": center - axis * half_len, "b": center + axis * half_len, "radius": r, "vel": vel}
	if mesh_prim is BoxMesh:
		var bm := mesh_prim as BoxMesh
		var half := Vector3(bm.size.x * 0.5 * sx, bm.size.y * 0.5 * sy, bm.size.z * 0.5 * sz)
		if sx <= 1.0e-6 or sy <= 1.0e-6 or sz <= 1.0e-6 or half.x <= 1.0e-6 or half.y <= 1.0e-6 or half.z <= 1.0e-6:
			return {}
		return {
			"type": "box",
			"center": center,
			"half": half,
			"rot0": xform.basis.x / sx,
			"rot1": xform.basis.y / sy,
			"rot2": xform.basis.z / sz,
			"vel": vel,
		}

	return {}


static func _node_world_xform(node: Node3D) -> Transform3D:
	return node.global_transform if node.is_inside_tree() else node.transform


func _cleanup_solver() -> void:
	if _active_material != null:
		_active_material.set_shader_parameter("cloth_pose_version", 0)
		_active_material.set_shader_parameter("pos_tex", null)
		_active_material.set_shader_parameter("norm_tex", null)
	if is_instance_valid(_bound_mesh_instance):
		if _owns_material_override:
			_bound_mesh_instance.material_override = _saved_material_override
		if _has_saved_custom_aabb:
			_bound_mesh_instance.custom_aabb = _saved_custom_aabb
	_bound_mesh_instance = null
	_saved_material_override = null
	_owns_material_override = false
	_has_saved_custom_aabb = false
	_active_material = null
	_topo.clear()
	_pinned_flags.clear()
	_pin_offsets.clear()
	_pin_targets_buf.clear()
	_prev_collider_pos.clear()
	_pin_bone_rest_node = null
	_pin_bone_rest_inv_xform = Transform3D.IDENTITY
	_has_pin_bone_rest_xform = false

	if _pos_tex_rd != null:
		_pos_tex_rd.texture_rd_rid = RID()
		_pos_tex_rd = null
	if _norm_tex_rd != null:
		_norm_tex_rd.texture_rd_rid = RID()
		_norm_tex_rd = null

	if _solver != null:
		var solver_to_free := _solver
		_solver = null
		# Bind `solver_to_free` as a Variant argument so Godot holds a strong RefCounted
		# reference until the render thread finishes `dispose()` (critical in separate-thread mode).
		RenderingServer.call_on_render_thread(_Solver.dispose_on_render_thread.bind(solver_to_free))


func _exit_tree() -> void:
	_cleanup_solver()
