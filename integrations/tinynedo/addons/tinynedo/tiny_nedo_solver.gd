class_name TinyNedoSolver
extends RefCounted
## Pure Godot 4 RenderingDevice compute solver for Tiny-NeDO v2/v3 neural cloth.
## Runs 100% on-GPU:
##   - Loads binary FP16 weights (`tiny_nedo_v3_w32.f16.bin` 26.8 KB or v2 22.5 KB)
##   - Executes 2- or 3-level multigrid V-cycle with workgroup SRAM caching
##   - Runs Anisotropic Stable Neo-Hookean cloth + dihedral hinges + aero wind
##   - Runs Floor / Sphere / Oriented Box / 32-Capsule SDF + VT & EE Spatial-Hash
##     Broadphase + Lock-Free Planar-DAT contact safety (indirect GPU dispatches)
##   - Computes smooth vertex normals and blits directly to RGBA32F Texture2DRD
##     storage images with zero CPU-GPU readback.
## Matches `engine.js`, `uniforms.js`, `step_sequence.js`, and `shaders/slang/` (Apache-2.0).

const EXPECTED_V2_F16_BYTES := 22544 # 11,272 half
const EXPECTED_V3_F16_BYTES := 26768 # 13,384 half
const HASH_TABLE_SIZE := 16384
const MAX_VT_PAIRS := 65536
const MAX_EE_PAIRS := 65536
const MAX_CAPSULES := 32
const SIM_PARAMS_BYTES := 256
const DAT_PARAMS_BYTES := 128
const CAPSULE_SET_BYTES := 1552 # 16 + 32 * 48
const TEX_WIDTH := 256
const INIT_LOG_SCALE := -9.210340371976182 # log(1e-4)

const SHADER_FILES := {
	"physics_prepare": "physics_prepare.glsl",
	"physics_vertex_grad": "physics_vertex_grad.glsl",
	"physics_cloth_grad": "physics_cloth_grad.glsl",
	"broadphase_contact": "broadphase_contact.glsl",
	"dat_truncate": "dat_truncate.glsl",
	"dat_ops": "dat_ops.glsl",
	"finish_step": "finish_step.glsl",
	"nedo_reduce": "nedo_reduce.glsl",
	"nedo_encode": "nedo_encode.glsl",
	"nedo_restrict": "nedo_restrict.glsl",
	"nedo_coarse1": "nedo_coarse1.glsl",
	"nedo_coarse2": "nedo_coarse2.glsl",
	"nedo_prolong": "nedo_prolong.glsl",
	"nedo_update": "tiny_nedo_v2.glsl",
	"nedo_finish": "nedo_finish.glsl",
	"nedo_super": "tiny_nedo_v3_super.glsl",
	"cloth_normals_blit": "cloth_normals_blit.glsl",
}

var _rd: RenderingDevice
var _owns_rd: bool = false
var _disposed: bool = false
var _initialized: bool = false

var num_verts: int = 0
var num_faces: int = 0
var num_hinges: int = 0
var num_edges: int = 0
var num_clusters: int = 0
var num_supers: int = 0
var reduce_parts: int = 0
var is_v3: bool = false
var rest_excl_r2: float = 0.0064
var normal_sign: float = 1.0
var tex_width: int = TEX_WIDTH
var tex_height: int = 1
var textures_enabled: bool = true

var _shaders: Dictionary = {}       # name -> RID
var _pipelines: Dictionary = {}     # name -> RID
var _buffers: Dictionary = {}       # name -> RID
var _textures: Dictionary = {}      # name -> RID
var _uniform_sets: Dictionary = {}  # name -> RID

var _initial_positions_bytes: PackedByteArray
var _initial_vel_bytes: PackedByteArray
var _nedo_pc_bytes: PackedByteArray


func is_initialized() -> bool:
	return _initialized and not _disposed


func get_position_texture_rid() -> RID:
	return _textures.get("pos_tex", RID())


func get_normal_texture_rid() -> RID:
	return _textures.get("norm_tex", RID())


func get_rendering_device() -> RenderingDevice:
	return _rd


func get_allocated_rid_counts() -> Dictionary:
	return {
		"uniform_sets": _uniform_sets.size(),
		"pipelines": _pipelines.size(),
		"shaders": _shaders.size(),
		"textures": _textures.size(),
		"buffers": _buffers.size(),
	}


func initialize(
	rd: RenderingDevice,
	topo: Dictionary,
	weight_bytes: PackedByteArray,
	shader_dir: String = "res://addons/tinynedo/shaders",
	owns_rd: bool = false,
	enable_textures: bool = true
) -> bool:
	if rd == null:
		push_error("TinyNedoSolver: RenderingDevice is null.")
		return false
	if topo.is_empty():
		push_error("TinyNedoSolver: Empty topology dictionary.")
		return false

	_rd = rd
	_owns_rd = owns_rd
	_disposed = false
	textures_enabled = enable_textures

	var w_len := weight_bytes.size()
	if w_len != EXPECTED_V3_F16_BYTES and w_len != EXPECTED_V2_F16_BYTES:
		push_error("TinyNedoSolver: Expected %d (v3) or %d (v2) FP16 weight bytes, got %d." % [
			EXPECTED_V3_F16_BYTES, EXPECTED_V2_F16_BYTES, w_len
		])
		return false

	num_verts = int(topo["num_verts"])
	num_faces = int(topo["num_faces"])
	num_hinges = int(topo["num_hinges"])
	num_edges = int(topo["num_edges"])
	num_clusters = int(topo["num_clusters"])
	num_supers = int(topo.get("num_supers", 0))
	reduce_parts = maxi(1, ceili(float(num_verts) / 64.0))
	rest_excl_r2 = float(topo.get("rest_excl_r2", 0.0064))
	normal_sign = float(topo.get("normal_sign", 1.0))
	is_v3 = (w_len == EXPECTED_V3_F16_BYTES) and (num_supers > 0)

	tex_width = TEX_WIDTH
	tex_height = maxi(1, ceili(float(num_verts) / float(tex_width))) if enable_textures else 1

	_nedo_pc_bytes = _pack_u32x4(num_verts, reduce_parts, num_clusters, 0)

	# 1. Compile / load all 17 compute shaders & pipelines
	for key in SHADER_FILES.keys():
		var rel_file: String = SHADER_FILES[key]
		var full_path := shader_dir.path_join(rel_file)
		var srid := _load_compute_shader(full_path)
		if not srid.is_valid():
			dispose()
			return false
		_shaders[key] = srid
		var prid := _rd.compute_pipeline_create(srid)
		if not prid.is_valid():
			push_error("TinyNedoSolver: Failed to create compute pipeline for %s." % full_path)
			dispose()
			return false
		_pipelines[key] = prid

	# 2. Create GPU Uniform & Storage Buffers
	var positions: PackedFloat32Array = topo["positions"]
	var rest_pos: PackedFloat32Array = topo["rest_pos"]
	var pinned: PackedFloat32Array = topo["pinned"]
	var faces: PackedInt32Array = topo["faces"]
	var face_dm_inv: PackedFloat32Array = topo["face_dm_inv"]
	var face_area: PackedFloat32Array = topo["face_area"]
	var hinges: PackedInt32Array = topo["hinges"]
	var hinge_weight: PackedFloat32Array = topo["hinge_weight"]
	var edges: PackedInt32Array = topo["edges"]
	var csr_row_ptr: PackedInt32Array = topo["csr_row_ptr"]
	var csr_neighbors: PackedInt32Array = topo["csr_neighbors"]
	var cluster_id: PackedInt32Array = topo["cluster_id"]
	var cluster_inv_size: PackedFloat32Array = topo["cluster_inv_size"]
	var coarse_row_ptr: PackedInt32Array = topo["coarse_row_ptr"]
	var coarse_neighbors: PackedInt32Array = topo["coarse_neighbors"]

	var vel_init := PackedFloat32Array()
	vel_init.resize(num_verts * 4)
	vel_init.fill(0.0)
	for i in num_verts:
		vel_init[i * 4 + 3] = pinned[i]

	_initial_positions_bytes = positions.to_byte_array()
	_initial_vel_bytes = vel_init.to_byte_array()

	var log_scale_init := PackedFloat32Array([
		INIT_LOG_SCALE, INIT_LOG_SCALE, INIT_LOG_SCALE, 0.0,
		INIT_LOG_SCALE, INIT_LOG_SCALE, INIT_LOG_SCALE, 0.0,
	])

	_buffers["sim_params"] = _make_uniform_buffer(SIM_PARAMS_BYTES)
	_buffers["dat_params"] = _make_uniform_buffer(DAT_PARAMS_BYTES)
	_buffers["capsule_set"] = _make_uniform_buffer(CAPSULE_SET_BYTES)

	_buffers["weights"] = _make_storage_buffer(weight_bytes)
	_buffers["pos_curr"] = _make_storage_buffer(_initial_positions_bytes)
	_buffers["vel_curr"] = _make_storage_buffer(_initial_vel_bytes)
	_buffers["inertial"] = _make_storage_buffer(_initial_positions_bytes)
	_buffers["candidate"] = _make_storage_buffer(_initial_positions_bytes)
	_buffers["pred_disp"] = _make_empty_storage_buffer(num_verts * 16)
	_buffers["grad_u32"] = _make_empty_storage_buffer(num_verts * 16)
	_buffers["raw_grad"] = _make_empty_storage_buffer(num_verts * 16)
	_buffers["last_grad"] = _make_empty_storage_buffer(num_verts * 16)
	_buffers["last_update"] = _make_empty_storage_buffer(num_verts * 16)
	_buffers["log_scale"] = _make_storage_buffer(log_scale_init.to_byte_array())
	_buffers["update_out"] = _make_empty_storage_buffer(num_verts * 16)
	_buffers["pin_targets"] = _make_empty_storage_buffer(num_verts * 16)
	_buffers["rest_pos"] = _make_storage_buffer(rest_pos.to_byte_array())

	_buffers["reduce_stats"] = _make_empty_storage_buffer(reduce_parts * 16)
	_buffers["h0_buf"] = _make_empty_storage_buffer(num_verts * 32 * 4)
	_buffers["v_buf"] = _make_empty_storage_buffer(num_verts * 32 * 4)
	_buffers["dir_buf"] = _make_empty_storage_buffer(num_verts * 16)
	_buffers["pool_acc"] = _make_empty_storage_buffer(32 * 4)
	_buffers["coarse_acc"] = _make_empty_storage_buffer(maxi(num_clusters, 1) * 32 * 4)
	_buffers["coarse_h"] = _make_empty_storage_buffer(maxi(num_clusters, 1) * 32 * 4)
	_buffers["coarse_out"] = _make_empty_storage_buffer(maxi(num_clusters, 1) * 32 * 4)

	_buffers["faces"] = _make_storage_buffer(faces.to_byte_array() if num_faces > 0 else PackedInt32Array([0, 0, 0, 0]).to_byte_array())
	_buffers["face_dm_inv"] = _make_storage_buffer(face_dm_inv.to_byte_array() if num_faces > 0 else PackedFloat32Array([0, 0, 0, 0]).to_byte_array())
	_buffers["face_area"] = _make_storage_buffer(face_area.to_byte_array() if num_faces > 0 else PackedFloat32Array([0, 0, 0, 0]).to_byte_array())
	_buffers["hinges"] = _make_storage_buffer(hinges.to_byte_array() if num_hinges > 0 else PackedInt32Array([0, 0, 0, 0]).to_byte_array())
	_buffers["hinge_weight"] = _make_storage_buffer(hinge_weight.to_byte_array() if num_hinges > 0 else PackedFloat32Array([0, 0, 0, 0]).to_byte_array())
	_buffers["edges"] = _make_storage_buffer(edges.to_byte_array() if num_edges > 0 else PackedInt32Array([0, 0, 0, 0]).to_byte_array())

	_buffers["csr_row_ptr"] = _make_storage_buffer(csr_row_ptr.to_byte_array())
	_buffers["csr_neighbors"] = _make_storage_buffer(csr_neighbors.to_byte_array())
	_buffers["cluster_id"] = _make_storage_buffer(cluster_id.to_byte_array())
	_buffers["cluster_inv_size"] = _make_storage_buffer(cluster_inv_size.to_byte_array())
	_buffers["coarse_row_ptr"] = _make_storage_buffer(coarse_row_ptr.to_byte_array())
	_buffers["coarse_neighbors"] = _make_storage_buffer(coarse_neighbors.to_byte_array())

	# v3 Level-2 super-cluster buffers (allocate minimal placeholders if v2 so bindings stay valid)
	var super_id: PackedInt32Array = topo.get("super_id", PackedInt32Array([0]))
	var super_inv_size: PackedFloat32Array = topo.get("super_inv_size", PackedFloat32Array([1.0]))
	var super_row_ptr: PackedInt32Array = topo.get("super_row_ptr", PackedInt32Array([0, 1]))
	var super_neighbors: PackedInt32Array = topo.get("super_neighbors", PackedInt32Array([0]))
	var s_count := maxi(num_supers, 1)
	_buffers["super_id"] = _make_storage_buffer(super_id.to_byte_array())
	_buffers["super_inv_size"] = _make_storage_buffer(super_inv_size.to_byte_array())
	_buffers["super_row_ptr"] = _make_storage_buffer(super_row_ptr.to_byte_array())
	_buffers["super_neighbors"] = _make_storage_buffer(super_neighbors.to_byte_array())
	_buffers["super_acc"] = _make_empty_storage_buffer(s_count * 32 * 4)
	_buffers["super_h"] = _make_empty_storage_buffer(s_count * 32 * 4)
	_buffers["super_out"] = _make_empty_storage_buffer(s_count * 32 * 4)

	# Broadphase & Planar-DAT buffers
	var total_prims := maxi(num_faces + num_edges, 1)
	_buffers["hash_head"] = _make_empty_storage_buffer(HASH_TABLE_SIZE * 2 * 4)
	_buffers["prim_next"] = _make_empty_storage_buffer(total_prims * 4)
	_buffers["prim_aabb"] = _make_empty_storage_buffer(total_prims * 2 * 16)
	_buffers["vt_pairs"] = _make_empty_storage_buffer(MAX_VT_PAIRS * 8)
	_buffers["ee_pairs"] = _make_empty_storage_buffer(MAX_EE_PAIRS * 8)
	_buffers["pair_counts"] = _make_empty_storage_buffer(16)
	var ind_zero := PackedByteArray()
	ind_zero.resize(32)
	ind_zero.fill(0)
	_buffers["indirect_args"] = _rd.storage_buffer_create(
		32, ind_zero, RenderingDevice.STORAGE_BUFFER_USAGE_DISPATCH_INDIRECT
	)
	_buffers["frac_u32"] = _make_empty_storage_buffer(num_verts * 4)

	# Smooth normals buffers
	_buffers["norm_acc"] = _make_empty_storage_buffer(num_verts * 16)
	_buffers["norm_out"] = _make_empty_storage_buffer(num_verts * 16)

	for bkey in _buffers.keys():
		if not _buffers[bkey].is_valid():
			push_error("TinyNedoSolver: Failed to allocate GPU buffer '%s'." % bkey)
			dispose()
			return false

	# 3. Create RGBA32F zero-readback Texture2DRD backing images
	var tex_fmt := RDTextureFormat.new()
	tex_fmt.format = RenderingDevice.DATA_FORMAT_R32G32B32A32_SFLOAT
	tex_fmt.texture_type = RenderingDevice.TEXTURE_TYPE_2D
	tex_fmt.width = tex_width if enable_textures else 1
	tex_fmt.height = tex_height if enable_textures else 1
	tex_fmt.depth = 1
	tex_fmt.array_layers = 1
	tex_fmt.mipmaps = 1
	tex_fmt.usage_bits = (
		RenderingDevice.TEXTURE_USAGE_STORAGE_BIT
		| RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT
		| RenderingDevice.TEXTURE_USAGE_CAN_UPDATE_BIT
		| RenderingDevice.TEXTURE_USAGE_CAN_COPY_FROM_BIT
	)
	var init_pos_tex := PackedFloat32Array()
	var init_nrm_tex := PackedFloat32Array()
	var tex_pixels := tex_fmt.width * tex_fmt.height
	init_pos_tex.resize(tex_pixels * 4)
	init_pos_tex.fill(0.0)
	init_nrm_tex.resize(tex_pixels * 4)
	init_nrm_tex.fill(0.0)
	if enable_textures:
		for i in num_verts:
			var b := i * 4
			init_pos_tex[b + 0] = positions[b + 0]
			init_pos_tex[b + 1] = positions[b + 1]
			init_pos_tex[b + 2] = positions[b + 2]
			init_pos_tex[b + 3] = 1.0
			init_nrm_tex[b + 1] = 1.0
	_textures["pos_tex"] = _rd.texture_create(tex_fmt, RDTextureView.new(), [init_pos_tex.to_byte_array()])
	_textures["norm_tex"] = _rd.texture_create(tex_fmt, RDTextureView.new(), [init_nrm_tex.to_byte_array()])
	if not _textures["pos_tex"].is_valid() or not _textures["norm_tex"].is_valid():
		push_error("TinyNedoSolver: Failed to allocate RGBA32F zero-readback textures.")
		dispose()
		return false

	# 4. Build cached uniform sets for all 17 compute shaders
	if not _build_uniform_sets():
		dispose()
		return false

	_initialized = true
	return true


func _build_uniform_sets() -> bool:
	var ubo := RenderingDevice.UNIFORM_TYPE_UNIFORM_BUFFER
	var ssbo := RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER
	var img := RenderingDevice.UNIFORM_TYPE_IMAGE

	var defs := {
		"physics_prepare": [
			[0, ubo, _buffers["sim_params"]],
			[1, ubo, _buffers["capsule_set"]],
			[2, ssbo, _buffers["pos_curr"]],
			[3, ssbo, _buffers["vel_curr"]],
			[4, ssbo, _buffers["inertial"]],
			[5, ssbo, _buffers["candidate"]],
			[6, ssbo, _buffers["pred_disp"]],
			[7, ssbo, _buffers["pin_targets"]],
		],
		"physics_vertex_grad": [
			[0, ubo, _buffers["sim_params"]],
			[1, ubo, _buffers["capsule_set"]],
			[2, ssbo, _buffers["pos_curr"]],
			[3, ssbo, _buffers["vel_curr"]],
			[4, ssbo, _buffers["inertial"]],
			[5, ssbo, _buffers["candidate"]],
			[6, ssbo, _buffers["grad_u32"]],
			[7, ssbo, _buffers["rest_pos"]],
		],
		"physics_cloth_grad": [
			[0, ubo, _buffers["sim_params"]],
			[1, ssbo, _buffers["faces"]],
			[2, ssbo, _buffers["face_dm_inv"]],
			[3, ssbo, _buffers["face_area"]],
			[4, ssbo, _buffers["hinges"]],
			[5, ssbo, _buffers["hinge_weight"]],
			[6, ssbo, _buffers["vel_curr"]],
			[7, ssbo, _buffers["candidate"]],
			[8, ssbo, _buffers["grad_u32"]],
		],
		"broadphase_contact": [
			[0, ubo, _buffers["sim_params"]],
			[1, ssbo, _buffers["faces"]],
			[2, ssbo, _buffers["edges"]],
			[3, ssbo, _buffers["rest_pos"]],
			[4, ssbo, _buffers["pos_curr"]],
			[5, ssbo, _buffers["candidate"]],
			[6, ssbo, _buffers["grad_u32"]],
			[7, ssbo, _buffers["hash_head"]],
			[8, ssbo, _buffers["prim_next"]],
			[9, ssbo, _buffers["vt_pairs"]],
			[10, ssbo, _buffers["pair_counts"]],
			[11, ssbo, _buffers["ee_pairs"]],
			[12, ssbo, _buffers["indirect_args"]],
			[13, ssbo, _buffers["prim_aabb"]],
		],
		"dat_truncate": [
			[0, ubo, _buffers["dat_params"]],
			[1, ssbo, _buffers["faces"]],
			[2, ssbo, _buffers["edges"]],
			[3, ssbo, _buffers["vt_pairs"]],
			[4, ssbo, _buffers["ee_pairs"]],
			[5, ssbo, _buffers["pair_counts"]],
			[6, ssbo, _buffers["candidate"]],
			[7, ssbo, _buffers["pred_disp"]],
			[8, ssbo, _buffers["update_out"]],
			[9, ssbo, _buffers["frac_u32"]],
		],
		"dat_ops": [
			[0, ubo, _buffers["dat_params"]],
			[1, ubo, _buffers["capsule_set"]],
			[2, ssbo, _buffers["pos_curr"]],
			[3, ssbo, _buffers["vel_curr"]],
			[4, ssbo, _buffers["candidate"]],
			[5, ssbo, _buffers["update_out"]],
			[6, ssbo, _buffers["raw_grad"]],
			[7, ssbo, _buffers["last_grad"]],
			[8, ssbo, _buffers["last_update"]],
			[9, ssbo, _buffers["log_scale"]],
			[10, ssbo, _buffers["pred_disp"]],
			[11, ssbo, _buffers["frac_u32"]],
		],
		"finish_step": [
			[0, ubo, _buffers["dat_params"]],
			[1, ssbo, _buffers["pos_curr"]],
			[2, ssbo, _buffers["vel_curr"]],
			[3, ssbo, _buffers["candidate"]],
		],
		"nedo_reduce": [
			[0, ssbo, _buffers["grad_u32"]],
			[1, ssbo, _buffers["raw_grad"]],
			[2, ssbo, _buffers["reduce_stats"]],
			[3, ssbo, _buffers["pool_acc"]],
			[4, ssbo, _buffers["coarse_acc"]],
		],
		"nedo_encode": [
			[0, ssbo, _buffers["weights"]],
			[1, ssbo, _buffers["raw_grad"]],
			[2, ssbo, _buffers["last_grad"]],
			[3, ssbo, _buffers["last_update"]],
			[4, ssbo, _buffers["log_scale"]],
			[5, ssbo, _buffers["reduce_stats"]],
			[6, ssbo, _buffers["h0_buf"]],
			[7, ssbo, _buffers["v_buf"]],
		],
		"nedo_restrict": [
			[0, ssbo, _buffers["cluster_id"]],
			[1, ssbo, _buffers["v_buf"]],
			[2, ssbo, _buffers["coarse_acc"]],
		],
		"nedo_coarse1": [
			[0, ssbo, _buffers["weights"]],
			[1, ssbo, _buffers["cluster_inv_size"]],
			[2, ssbo, _buffers["coarse_row_ptr"]],
			[3, ssbo, _buffers["coarse_neighbors"]],
			[4, ssbo, _buffers["coarse_acc"]],
			[5, ssbo, _buffers["coarse_h"]],
		],
		"nedo_coarse2": [
			[0, ssbo, _buffers["weights"]],
			[1, ssbo, _buffers["coarse_row_ptr"]],
			[2, ssbo, _buffers["coarse_neighbors"]],
			[3, ssbo, _buffers["coarse_h"]],
			[4, ssbo, _buffers["coarse_out"]],
		],
		"nedo_prolong": [
			[0, ssbo, _buffers["cluster_id"]],
			[1, ssbo, _buffers["coarse_out"]],
			[2, ssbo, _buffers["h0_buf"]],
		],
		"nedo_update": [
			[0, ssbo, _buffers["weights"]],
			[1, ssbo, _buffers["csr_row_ptr"]],
			[2, ssbo, _buffers["csr_neighbors"]],
			[3, ssbo, _buffers["h0_buf"]],
			[4, ssbo, _buffers["v_buf"]],
			[5, ssbo, _buffers["dir_buf"]],
			[6, ssbo, _buffers["pool_acc"]],
		],
		"nedo_finish": [
			[0, ssbo, _buffers["weights"]],
			[1, ssbo, _buffers["raw_grad"]],
			[2, ssbo, _buffers["log_scale"]],
			[3, ssbo, _buffers["update_out"]],
			[4, ssbo, _buffers["dir_buf"]],
			[5, ssbo, _buffers["pool_acc"]],
		],
		"nedo_super": [
			[0, ssbo, _buffers["weights"]],
			[1, ssbo, _buffers["super_id"]],
			[2, ssbo, _buffers["super_inv_size"]],
			[3, ssbo, _buffers["super_row_ptr"]],
			[4, ssbo, _buffers["super_neighbors"]],
			[5, ssbo, _buffers["coarse_h"]],
			[6, ssbo, _buffers["super_acc"]],
			[7, ssbo, _buffers["super_h"]],
			[8, ssbo, _buffers["super_out"]],
		],
		"cloth_normals_blit": [
			[0, ssbo, _buffers["pos_curr"]],
			[1, ssbo, _buffers["faces"]],
			[2, ssbo, _buffers["norm_acc"]],
			[3, ssbo, _buffers["norm_out"]],
			[4, img, _textures["pos_tex"]],
			[5, img, _textures["norm_tex"]],
		],
	}

	for key in defs.keys():
		var uniforms: Array[RDUniform] = []
		for entry in defs[key]:
			var u := RDUniform.new()
			u.binding = int(entry[0])
			u.uniform_type = int(entry[1])
			u.add_id(entry[2])
			uniforms.append(u)
		var uset := _rd.uniform_set_create(uniforms, _shaders[key], 0)
		if not uset.is_valid():
			push_error("TinyNedoSolver: Failed to create uniform set for '%s'." % key)
			return false
		_uniform_sets[key] = uset

	return true


static func dispose_on_render_thread(solver: TinyNedoSolver) -> void:
	if solver != null:
		solver.dispose()


static func blit_initial_on_render_thread(solver: TinyNedoSolver) -> void:
	if solver != null:
		solver.blit_initial_render_thread()


static func reset_state_on_render_thread(solver: TinyNedoSolver) -> void:
	if solver != null:
		solver.reset_state_render_thread()


static func update_hinge_weights_on_render_thread(solver: TinyNedoSolver, hinge_weight_bytes: PackedByteArray) -> void:
	if solver != null:
		solver.update_hinge_weights_render_thread(hinge_weight_bytes)


static func update_pin_flags_on_render_thread(solver: TinyNedoSolver, pinned_flags: PackedFloat32Array) -> void:
	if solver != null:
		solver.update_pin_flags_render_thread(pinned_flags)


static func step_on_render_thread(
	solver: TinyNedoSolver,
	sim_bytes: PackedByteArray,
	dat_bytes: PackedByteArray,
	cap_bytes: PackedByteArray,
	pin_bytes: PackedByteArray,
	substeps: int,
	iterations: int,
	enable_self_contact: bool,
	enable_ee: bool,
	broadphase_every: int = 4
) -> void:
	if solver != null:
		solver.step_render_thread(
			sim_bytes, dat_bytes, cap_bytes, pin_bytes,
			substeps, iterations, enable_self_contact, enable_ee, broadphase_every
		)


func update_hinge_weights_render_thread(hinge_weight_bytes: PackedByteArray) -> void:
	if _disposed or not _initialized or num_hinges <= 0:
		return
	if hinge_weight_bytes.size() != num_hinges * 4:
		push_error("TinyNedoSolver: Hinge weights byte size %d != expected %d." % [hinge_weight_bytes.size(), num_hinges * 4])
		return
	_rd.buffer_update(_buffers["hinge_weight"], 0, hinge_weight_bytes.size(), hinge_weight_bytes)


func update_pin_flags_render_thread(pinned_flags: PackedFloat32Array) -> void:
	if _disposed or not _initialized or pinned_flags.size() != num_verts:
		return
	# Keep rest-pose initial velocities in sync for future reset_state calls
	var vel_init := PackedFloat32Array()
	vel_init.resize(num_verts * 4)
	vel_init.fill(0.0)
	for i in num_verts:
		vel_init[i * 4 + 3] = pinned_flags[i]
	_initial_vel_bytes = vel_init.to_byte_array()

	# Update ONLY vel_curr[i].w on-GPU via dat_ops (op_mode=4) so live vel_curr[i].xyz is preserved!
	var flag_bytes := pinned_flags.to_byte_array()
	_rd.buffer_update(_buffers["frac_u32"], 0, flag_bytes.size(), flag_bytes)
	var num_verts_u32 := PackedByteArray()
	num_verts_u32.resize(4)
	num_verts_u32.encode_u32(0, num_verts)
	_rd.buffer_update(_buffers["dat_params"], 0, 4, num_verts_u32)

	var cl := _rd.compute_list_begin()
	var wg_v := ceili(float(num_verts) / 64.0)
	_dispatch_pc(cl, "dat_ops", _pack_u32x4(4, 0, 0, 0), wg_v)
	_rd.compute_list_add_barrier(cl)
	_rd.compute_list_end()


func reset_state_render_thread() -> void:
	if _disposed or not _initialized:
		return
	_rd.buffer_update(_buffers["pos_curr"], 0, _initial_positions_bytes.size(), _initial_positions_bytes)
	_rd.buffer_update(_buffers["vel_curr"], 0, _initial_vel_bytes.size(), _initial_vel_bytes)
	_rd.buffer_update(_buffers["inertial"], 0, _initial_positions_bytes.size(), _initial_positions_bytes)
	_rd.buffer_update(_buffers["candidate"], 0, _initial_positions_bytes.size(), _initial_positions_bytes)

	var dat_bytes := pack_dat_params_bytes({
		"num_verts": num_verts,
		"num_faces": num_faces,
		"dt": 1.0 / 120.0,
		"gamma": 0.85,
		"safe_radius": 0.0162,
		"sphere_r": 0.0,
		"floor_y": 0.0,
		"num_capsules": 0,
	})
	_rd.buffer_update(_buffers["dat_params"], 0, dat_bytes.size(), dat_bytes)

	var cl := _rd.compute_list_begin()
	var wg_v := ceili(float(num_verts) / 64.0)
	_dispatch_pc(cl, "dat_ops", _pack_u32x4(3, 0, 0, 0), wg_v)
	_rd.compute_list_add_barrier(cl)
	_encode_normals_and_blit(cl)
	_rd.compute_list_end()


func blit_initial_render_thread() -> void:
	if _disposed or not _initialized:
		return
	var cl := _rd.compute_list_begin()
	_encode_normals_and_blit(cl)
	_rd.compute_list_end()


func step_render_thread(
	sim_bytes: PackedByteArray,
	dat_bytes: PackedByteArray,
	cap_bytes: PackedByteArray,
	pin_bytes: PackedByteArray,
	substeps: int,
	iterations: int,
	enable_self_contact: bool,
	enable_ee: bool,
	broadphase_every: int = 4
) -> void:
	if _disposed or not _initialized:
		return

	_rd.buffer_update(_buffers["sim_params"], 0, sim_bytes.size(), sim_bytes)
	_rd.buffer_update(_buffers["dat_params"], 0, dat_bytes.size(), dat_bytes)
	if not cap_bytes.is_empty():
		_rd.buffer_update(_buffers["capsule_set"], 0, cap_bytes.size(), cap_bytes)
	if not pin_bytes.is_empty():
		_rd.buffer_update(_buffers["pin_targets"], 0, pin_bytes.size(), pin_bytes)

	var cl := _rd.compute_list_begin()
	_encode_substeps(cl, substeps, iterations, enable_self_contact, enable_ee, broadphase_every)
	_encode_normals_and_blit(cl)
	_rd.compute_list_end()


func _encode_substeps(
	cl: int,
	substeps: int,
	iterations: int,
	enable_self_contact: bool,
	enable_ee: bool,
	broadphase_every: int
) -> void:
	var wg_v := ceili(float(num_verts) / 64.0)
	var wg_c := ceili(float(maxi(num_clusters, 1)) / 64.0)
	var wg_el := ceili(float(maxi(num_faces, num_hinges)) / 64.0)
	var use_ee := enable_ee and (num_edges > 0)

	var pc_dat_init := _pack_u32x4(0, 0, 0, 0)
	var pc_dat_vt_pred := _pack_u32x4(1, 0, 0, 0)
	var pc_dat_ee_pred := _pack_u32x4(2, 0, 0, 0)
	var pc_dat_vt_upd := _pack_u32x4(3, 0, 0, 0)
	var pc_dat_ee_upd := _pack_u32x4(4, 0, 0, 0)
	var pc_apply_pred := _pack_u32x4(0, 0, 0, 0)
	var pc_apply_accept := _pack_u32x4(1, 0, 0, 0)
	var pc_bp_vt_grad := _pack_u32x4(6, 0, 0, 0)
	var pc_bp_ee_grad := _pack_u32x4(7, 0, 0, 0)
	var ind_buf: RID = _buffers["indirect_args"]

	for _s in maxi(substeps, 1):
		_dispatch(cl, "physics_prepare", wg_v)
		_rd.compute_list_add_barrier(cl)

		if enable_self_contact:
			_encode_broadphase(cl, use_ee)

		_dispatch_pc(cl, "dat_truncate", pc_dat_init, wg_v)
		_rd.compute_list_add_barrier(cl)
		if enable_self_contact and (num_faces > 0 or use_ee):
			if num_faces > 0:
				_dispatch_indirect_pc(cl, "dat_truncate", pc_dat_vt_pred, ind_buf, 0)
			if use_ee:
				_dispatch_indirect_pc(cl, "dat_truncate", pc_dat_ee_pred, ind_buf, 16)
			_rd.compute_list_add_barrier(cl)
		_dispatch_pc(cl, "dat_ops", pc_apply_pred, wg_v)
		_rd.compute_list_add_barrier(cl)

		for it in maxi(iterations, 1):
			if enable_self_contact and broadphase_every > 0 and (it % broadphase_every == 0):
				_encode_broadphase(cl, use_ee)

			_dispatch(cl, "physics_vertex_grad", wg_v)
			_rd.compute_list_add_barrier(cl)

			var has_atomic_grad := (num_faces > 0 or num_hinges > 0)
			if has_atomic_grad:
				_dispatch(cl, "physics_cloth_grad", wg_el)
			if enable_self_contact:
				if num_faces > 0:
					_dispatch_indirect_pc(cl, "broadphase_contact", pc_bp_vt_grad, ind_buf, 0)
					has_atomic_grad = true
				if use_ee:
					_dispatch_indirect_pc(cl, "broadphase_contact", pc_bp_ee_grad, ind_buf, 16)
					has_atomic_grad = true
			if has_atomic_grad:
				_rd.compute_list_add_barrier(cl)

			# Tiny-NeDO 2-level / 3-level multigrid V-cycle
			_encode_nedo_vcycle(cl, wg_v, wg_c)

			# Planar-DAT safety truncation + update accept + commit log_scale
			_dispatch_pc(cl, "dat_truncate", pc_dat_init, wg_v)
			_rd.compute_list_add_barrier(cl)
			if enable_self_contact and (num_faces > 0 or use_ee):
				if num_faces > 0:
					_dispatch_indirect_pc(cl, "dat_truncate", pc_dat_vt_upd, ind_buf, 0)
				if use_ee:
					_dispatch_indirect_pc(cl, "dat_truncate", pc_dat_ee_upd, ind_buf, 16)
				_rd.compute_list_add_barrier(cl)
			_dispatch_pc(cl, "dat_ops", pc_apply_accept, wg_v)
			_rd.compute_list_add_barrier(cl)

		_dispatch(cl, "finish_step", wg_v)
		_rd.compute_list_add_barrier(cl)


func _encode_broadphase(cl: int, use_ee: bool) -> void:
	var wg_h := ceili(float(HASH_TABLE_SIZE) / 64.0)
	var wg_v := ceili(float(num_verts) / 64.0)
	var has_ee := use_ee and num_edges > 0
	var has_prims := (num_faces > 0) or has_ee
	_dispatch_pc(cl, "broadphase_contact", _pack_u32x4(0, 0, 0, 0), wg_h)
	_rd.compute_list_add_barrier(cl)
	if has_prims:
		if num_faces > 0:
			var wg_f := ceili(float(num_faces) / 64.0)
			_dispatch_pc(cl, "broadphase_contact", _pack_u32x4(1, 0, 0, 0), wg_f)
		if has_ee:
			var wg_e := ceili(float(num_edges) / 64.0)
			_dispatch_pc(cl, "broadphase_contact", _pack_u32x4(4, 0, 0, 0), wg_e)
		_rd.compute_list_add_barrier(cl)
		if num_faces > 0:
			_dispatch_pc(cl, "broadphase_contact", _pack_u32x4(2, 0, 0, 0), wg_v)
		if has_ee:
			var wg_e2 := ceili(float(num_edges) / 64.0)
			_dispatch_pc(cl, "broadphase_contact", _pack_u32x4(5, 0, 0, 0), wg_e2)
		_rd.compute_list_add_barrier(cl)
	_dispatch_pc(cl, "broadphase_contact", _pack_u32x4(8, 0, 0, 0), 1)
	_rd.compute_list_add_barrier(cl)


func _encode_nedo_vcycle(cl: int, wg_v: int, wg_c: int) -> void:
	_dispatch_pc(cl, "nedo_reduce", _nedo_pc_bytes, wg_v)
	_rd.compute_list_add_barrier(cl)
	_dispatch_pc(cl, "nedo_encode", _nedo_pc_bytes, wg_v)
	_rd.compute_list_add_barrier(cl)
	_dispatch_pc(cl, "nedo_restrict", _nedo_pc_bytes, wg_v)
	_rd.compute_list_add_barrier(cl)
	_dispatch_pc(cl, "nedo_coarse1", _nedo_pc_bytes, wg_c)
	_rd.compute_list_add_barrier(cl)

	if is_v3 and num_supers > 0:
		var wg_s := ceili(float(num_supers) / 64.0)
		var wg_s32 := ceili(float(num_supers * 32) / 64.0)
		_dispatch_pc(cl, "nedo_super", _pack_u32x4(num_clusters, num_supers, 0, 0), wg_s32)
		_rd.compute_list_add_barrier(cl)
		_dispatch_pc(cl, "nedo_super", _pack_u32x4(num_clusters, num_supers, 1, 0), wg_c)
		_rd.compute_list_add_barrier(cl)
		_dispatch_pc(cl, "nedo_super", _pack_u32x4(num_clusters, num_supers, 2, 0), wg_s)
		_rd.compute_list_add_barrier(cl)
		_dispatch_pc(cl, "nedo_super", _pack_u32x4(num_clusters, num_supers, 3, 0), wg_s)
		_rd.compute_list_add_barrier(cl)
		_dispatch_pc(cl, "nedo_super", _pack_u32x4(num_clusters, num_supers, 4, 0), wg_c)
		_rd.compute_list_add_barrier(cl)

	_dispatch_pc(cl, "nedo_coarse2", _nedo_pc_bytes, wg_c)
	_rd.compute_list_add_barrier(cl)
	_dispatch_pc(cl, "nedo_prolong", _nedo_pc_bytes, wg_v)
	_rd.compute_list_add_barrier(cl)
	_dispatch_pc(cl, "nedo_update", _nedo_pc_bytes, wg_v)
	_rd.compute_list_add_barrier(cl)
	_dispatch_pc(cl, "nedo_finish", _nedo_pc_bytes, wg_v)
	_rd.compute_list_add_barrier(cl)


func _encode_normals_and_blit(cl: int) -> void:
	var wg_v := ceili(float(num_verts) / 64.0)
	var write_tex := 1 if textures_enabled else 0
	_dispatch_pc(cl, "cloth_normals_blit", _pack_normals_pc(0, write_tex), wg_v)
	_rd.compute_list_add_barrier(cl)
	if num_faces > 0:
		var wg_f := ceili(float(num_faces) / 64.0)
		_dispatch_pc(cl, "cloth_normals_blit", _pack_normals_pc(1, write_tex), wg_f)
		_rd.compute_list_add_barrier(cl)
	_dispatch_pc(cl, "cloth_normals_blit", _pack_normals_pc(2, write_tex), wg_v)
	_rd.compute_list_add_barrier(cl)


var _zero_pc_16 := PackedByteArray([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])


func _dispatch(cl: int, key: String, wg_x: int) -> void:
	# All 17 compute shaders share a valid non-zero push-constant layout so Godot
	# never replays stale push constants or emits zero-size vkCmdPushConstants.
	_dispatch_pc(cl, key, _zero_pc_16, wg_x)


func _dispatch_pc(cl: int, key: String, pc_bytes: PackedByteArray, wg_x: int) -> void:
	if wg_x <= 0:
		return
	_rd.compute_list_bind_compute_pipeline(cl, _pipelines[key])
	_rd.compute_list_bind_uniform_set(cl, _uniform_sets[key], 0)
	_rd.compute_list_set_push_constant(cl, pc_bytes, pc_bytes.size())
	_rd.compute_list_dispatch(cl, wg_x, 1, 1)


func _dispatch_indirect_pc(cl: int, key: String, pc_bytes: PackedByteArray, ind_buf: RID, offset: int) -> void:
	_rd.compute_list_bind_compute_pipeline(cl, _pipelines[key])
	_rd.compute_list_bind_uniform_set(cl, _uniform_sets[key], 0)
	_rd.compute_list_set_push_constant(cl, pc_bytes, pc_bytes.size())
	_rd.compute_list_dispatch_indirect(cl, ind_buf, offset)


# ============================================================================
# Diagnostic / Conformance Testing Helpers (ONLY for tests; never called in live rendering)
# ============================================================================

func run_nedo_forward_only_sync(
	grad_in: PackedFloat32Array,
	last_grad: PackedFloat32Array,
	last_update: PackedFloat32Array,
	log_scale_vec3: Vector3
) -> Dictionary:
	var gb := grad_in.to_byte_array()
	var lgb := last_grad.to_byte_array()
	var lub := last_update.to_byte_array()
	var lsb := PackedFloat32Array([
		log_scale_vec3.x, log_scale_vec3.y, log_scale_vec3.z, 0.0,
		log_scale_vec3.x, log_scale_vec3.y, log_scale_vec3.z, 0.0,
	]).to_byte_array()
	_rd.buffer_update(_buffers["grad_u32"], 0, gb.size(), gb)
	_rd.buffer_update(_buffers["last_grad"], 0, lgb.size(), lgb)
	_rd.buffer_update(_buffers["last_update"], 0, lub.size(), lub)
	_rd.buffer_update(_buffers["log_scale"], 0, lsb.size(), lsb)

	var wg_v := ceili(float(num_verts) / 64.0)
	var wg_c := ceili(float(maxi(num_clusters, 1)) / 64.0)
	var cl := _rd.compute_list_begin()
	_encode_nedo_vcycle(cl, wg_v, wg_c)
	_rd.compute_list_end()
	if _owns_rd or _rd != RenderingServer.get_rendering_device():
		_rd.submit()
		_rd.sync()

	return {
		"update": _rd.buffer_get_data(_buffers["update_out"]).to_float32_array(),
		"log_scale": _rd.buffer_get_data(_buffers["log_scale"]).to_float32_array(),
	}


func run_physics_grad_only_sync(
	pos_perturbed: PackedFloat32Array,
	vel_in: PackedFloat32Array,
	sim_bytes: PackedByteArray,
	cap_bytes: PackedByteArray,
	enable_self_contact: bool,
	enable_ee: bool
) -> PackedFloat32Array:
	var pb := pos_perturbed.to_byte_array()
	var vb := vel_in.to_byte_array()
	_rd.buffer_update(_buffers["pos_curr"], 0, pb.size(), pb)
	_rd.buffer_update(_buffers["inertial"], 0, pb.size(), pb)
	_rd.buffer_update(_buffers["candidate"], 0, pb.size(), pb)
	_rd.buffer_update(_buffers["vel_curr"], 0, vb.size(), vb)
	_rd.buffer_update(_buffers["sim_params"], 0, sim_bytes.size(), sim_bytes)
	if not cap_bytes.is_empty():
		_rd.buffer_update(_buffers["capsule_set"], 0, cap_bytes.size(), cap_bytes)

	var wg_v := ceili(float(num_verts) / 64.0)
	var wg_el := ceili(float(maxi(num_faces, num_hinges)) / 64.0)
	var use_ee := enable_ee and (num_edges > 0)
	var ind_buf: RID = _buffers["indirect_args"]

	var cl := _rd.compute_list_begin()
	if enable_self_contact:
		_encode_broadphase(cl, use_ee)
	_dispatch(cl, "physics_vertex_grad", wg_v)
	_rd.compute_list_add_barrier(cl)
	var has_atomic_grad := (num_faces > 0 or num_hinges > 0)
	if has_atomic_grad:
		_dispatch(cl, "physics_cloth_grad", wg_el)
	if enable_self_contact:
		if num_faces > 0:
			_dispatch_indirect_pc(cl, "broadphase_contact", _pack_u32x4(6, 0, 0, 0), ind_buf, 0)
			has_atomic_grad = true
		if use_ee:
			_dispatch_indirect_pc(cl, "broadphase_contact", _pack_u32x4(7, 0, 0, 0), ind_buf, 16)
			has_atomic_grad = true
	if has_atomic_grad:
		_rd.compute_list_add_barrier(cl)
	_rd.compute_list_end()
	if _owns_rd or _rd != RenderingServer.get_rendering_device():
		_rd.submit()
		_rd.sync()

	return _rd.buffer_get_data(_buffers["grad_u32"]).to_float32_array()


func step_local_sync(
	sim_bytes: PackedByteArray,
	dat_bytes: PackedByteArray,
	cap_bytes: PackedByteArray,
	pin_bytes: PackedByteArray,
	substeps: int,
	iterations: int,
	enable_self_contact: bool,
	enable_ee: bool,
	broadphase_every: int = 4
) -> void:
	step_render_thread(sim_bytes, dat_bytes, cap_bytes, pin_bytes, substeps, iterations, enable_self_contact, enable_ee, broadphase_every)
	if _owns_rd or _rd != RenderingServer.get_rendering_device():
		_rd.submit()
		_rd.sync()


func update_pin_flags_local_sync(pinned_flags: PackedFloat32Array) -> void:
	update_pin_flags_render_thread(pinned_flags)
	if _owns_rd or _rd != RenderingServer.get_rendering_device():
		_rd.submit()
		_rd.sync()


func read_positions_sync() -> PackedFloat32Array:
	return _rd.buffer_get_data(_buffers["pos_curr"]).to_float32_array()


func read_velocities_sync() -> PackedFloat32Array:
	return _rd.buffer_get_data(_buffers["vel_curr"]).to_float32_array()


func read_normals_sync() -> PackedFloat32Array:
	return _rd.buffer_get_data(_buffers["norm_out"]).to_float32_array()


# ============================================================================
# Exact Byte-Level Uniform Packers (Matches `uniforms.js` & `engine.js`)
# ============================================================================

static func pack_sim_params_bytes(p: Dictionary) -> PackedByteArray:
	var b := PackedByteArray()
	b.resize(SIM_PARAMS_BYTES)
	b.fill(0)

	var mu: float = float(p.get("mu", 30.0))
	var ka: float = float(p.get("ka", 30.0))
	var bulk: float = float(p.get("bulk", mu + ka))
	var stretch_slope: float = float(p.get("stretch_slope", (bulk * (1.0e-10 - 1.0) - mu) / 2.0e-10))

	b.encode_u32(0, int(p.get("num_verts", 0)))
	b.encode_u32(4, int(p.get("num_faces", 0)))
	b.encode_u32(8, int(p.get("num_hinges", 0)))
	b.encode_u32(12, int(p.get("num_edges", 0)))
	b.encode_float(16, float(p.get("dt", 1.0 / 120.0)))
	b.encode_float(20, float(p.get("gravity", 9.81)))
	b.encode_float(24, float(p.get("damping", 0.35)))
	b.encode_float(28, mu)
	b.encode_float(32, bulk)
	b.encode_float(36, stretch_slope)
	b.encode_float(40, float(p.get("contact_r", 0.012)))
	b.encode_float(44, float(p.get("contact_k", 18000.0)))
	b.encode_float(48, float(p.get("friction", 0.35)))
	b.encode_float(52, float(p.get("friction_eps", 0.01)))
	b.encode_float(56, float(p.get("query_radius", 0.036)))
	b.encode_float(60, float(p.get("curv_thresh", 0.0)))

	var pull_t: Vector3 = p.get("pull_target", Vector3.ZERO)
	b.encode_float(64, pull_t.x)
	b.encode_float(68, pull_t.y)
	b.encode_float(72, pull_t.z)
	b.encode_float(76, float(p.get("pull_stiffness", 0.0)))

	b.encode_u32(80, int(p.get("pull_vertex", 0)))
	b.encode_u32(84, int(p.get("max_vt_pairs", MAX_VT_PAIRS)))
	b.encode_float(88, float(p.get("rest_excl_r2", 0.0064)))
	b.encode_u32(92, int(p.get("hash_table_mask", HASH_TABLE_SIZE - 1)))

	var sp: Vector3 = p.get("sphere_pos", Vector3(0.0, -10.0, 0.0))
	b.encode_float(96, sp.x)
	b.encode_float(100, sp.y)
	b.encode_float(104, sp.z)
	b.encode_float(108, float(p.get("sphere_r", 0.0)))

	var sv: Vector3 = p.get("sphere_vel", Vector3.ZERO)
	b.encode_float(112, sv.x)
	b.encode_float(116, sv.y)
	b.encode_float(120, sv.z)
	b.encode_float(124, float(p.get("sdf_stiffness", 50000.0)))

	var bp: Vector3 = p.get("box_pos", Vector3(0.0, -10.0, 0.0))
	b.encode_float(128, bp.x)
	b.encode_float(132, bp.y)
	b.encode_float(136, bp.z)
	b.encode_float(140, 1.0 if bool(p.get("box_active", false)) else 0.0)

	var bh: Vector3 = p.get("box_half", Vector3(0.1, 0.1, 0.1))
	b.encode_float(144, bh.x)
	b.encode_float(148, bh.y)
	b.encode_float(152, bh.z)
	b.encode_float(156, float(p.get("pinch_radius", 0.085)))

	var r0: Vector3 = p.get("box_rot0", Vector3.RIGHT)
	var r1: Vector3 = p.get("box_rot1", Vector3.UP)
	var r2: Vector3 = p.get("box_rot2", Vector3.BACK)
	var bv: Vector3 = p.get("box_vel", Vector3.ZERO)
	b.encode_float(160, r0.x); b.encode_float(164, r0.y); b.encode_float(168, r0.z); b.encode_float(172, bv.x)
	b.encode_float(176, r1.x); b.encode_float(180, r1.y); b.encode_float(184, r1.z); b.encode_float(188, bv.y)
	b.encode_float(192, r2.x); b.encode_float(196, r2.y); b.encode_float(200, r2.z); b.encode_float(204, bv.z)

	b.encode_u32(208, int(p.get("max_ee_pairs", MAX_EE_PAIRS)))
	b.encode_u32(212, 1 if bool(p.get("enable_ee", true)) else 0)
	b.encode_u32(216, mini(int(p.get("num_capsules", 0)), MAX_CAPSULES))
	b.encode_u32(220, 1 if bool(p.get("use_pin_targets", false)) else 0)

	var wind: Vector3 = p.get("wind", Vector3.ZERO)
	b.encode_float(224, wind.x)
	b.encode_float(228, wind.y)
	b.encode_float(232, wind.z)
	b.encode_float(236, float(p.get("wind_drag", 0.0)))

	b.encode_float(240, float(p.get("warp_scale", 1.0)))
	b.encode_float(244, float(p.get("weft_scale", 1.0)))
	b.encode_float(248, float(p.get("wind_lift", 0.35)))
	b.encode_float(252, float(p.get("floor_y", 0.0)))
	return b


static func pack_dat_params_bytes(p: Dictionary) -> PackedByteArray:
	var b := PackedByteArray()
	b.resize(DAT_PARAMS_BYTES)
	b.fill(0)

	var query_r: float = float(p.get("query_radius", 0.036))
	var safe_r: float = float(p.get("safe_radius", query_r * 0.45))

	b.encode_u32(0, int(p.get("num_verts", 0)))
	b.encode_u32(4, int(p.get("num_faces", 0)))
	b.encode_float(8, float(p.get("dt", 1.0 / 120.0)))
	b.encode_float(12, float(p.get("gamma", 0.85)))
	b.encode_float(16, safe_r)
	b.encode_float(20, float(p.get("sphere_r", 0.0)))
	b.encode_float(24, float(p.get("floor_y", 0.0)))
	b.encode_u32(28, mini(int(p.get("num_capsules", 0)), MAX_CAPSULES))

	var sp: Vector3 = p.get("sphere_pos", Vector3(0.0, -10.0, 0.0))
	b.encode_float(32, sp.x); b.encode_float(36, sp.y); b.encode_float(40, sp.z); b.encode_float(44, 0.0)

	var bp: Vector3 = p.get("box_pos", Vector3(0.0, -10.0, 0.0))
	b.encode_float(48, bp.x); b.encode_float(52, bp.y); b.encode_float(56, bp.z)
	b.encode_float(60, 1.0 if bool(p.get("box_active", false)) else 0.0)

	var bh: Vector3 = p.get("box_half", Vector3(0.1, 0.1, 0.1))
	b.encode_float(64, bh.x); b.encode_float(68, bh.y); b.encode_float(72, bh.z); b.encode_float(76, 0.0)

	var r0: Vector3 = p.get("box_rot0", Vector3.RIGHT)
	var r1: Vector3 = p.get("box_rot1", Vector3.UP)
	var r2: Vector3 = p.get("box_rot2", Vector3.BACK)
	b.encode_float(80, r0.x); b.encode_float(84, r0.y); b.encode_float(88, r0.z); b.encode_float(92, 0.0)
	b.encode_float(96, r1.x); b.encode_float(100, r1.y); b.encode_float(104, r1.z); b.encode_float(108, 0.0)
	b.encode_float(112, r2.x); b.encode_float(116, r2.y); b.encode_float(120, r2.z); b.encode_float(124, 0.0)
	return b


static func pack_capsule_set_bytes(capsules: Array) -> PackedByteArray:
	var b := PackedByteArray()
	b.resize(CAPSULE_SET_BYTES)
	b.fill(0)
	var n := mini(capsules.size(), MAX_CAPSULES)
	b.encode_u32(0, n)
	for i in n:
		var c: Dictionary = capsules[i]
		var a: Vector3 = c["a"]
		var pt_b: Vector3 = c["b"]
		var r: float = float(c["radius"])
		var v: Vector3 = c.get("vel", Vector3.ZERO)
		var off := 16 + i * 48
		b.encode_float(off + 0, a.x); b.encode_float(off + 4, a.y); b.encode_float(off + 8, a.z); b.encode_float(off + 12, r)
		b.encode_float(off + 16, pt_b.x); b.encode_float(off + 20, pt_b.y); b.encode_float(off + 24, pt_b.z); b.encode_float(off + 28, 0.0)
		b.encode_float(off + 32, v.x); b.encode_float(off + 36, v.y); b.encode_float(off + 40, v.z); b.encode_float(off + 44, 0.0)
	return b


# ============================================================================
# Internal Helpers & Clean RID Disposal
# ============================================================================

func _pack_u32x4(a: int, b: int, c: int, d: int) -> PackedByteArray:
	var out := PackedByteArray()
	out.resize(16)
	out.encode_u32(0, a)
	out.encode_u32(4, b)
	out.encode_u32(8, c)
	out.encode_u32(12, d)
	return out


func _pack_normals_pc(op: int, write_textures: int) -> PackedByteArray:
	var out := PackedByteArray()
	out.resize(32)
	out.fill(0)
	out.encode_u32(0, num_verts)
	out.encode_u32(4, num_faces)
	out.encode_u32(8, op)
	out.encode_u32(12, tex_width)
	out.encode_float(16, normal_sign)
	out.encode_u32(20, write_textures)
	return out


func _has_imported_shader_cache(path: String) -> bool:
	for meta_ext: String in [".import", ".remap"]:
		var meta_path: String = path + meta_ext
		if FileAccess.file_exists(meta_path):
			var cfg := ConfigFile.new()
			if cfg.load(meta_path) != OK:
				return false
			var remap_path := str(cfg.get_value("remap", "path", ""))
			return not remap_path.is_empty() and FileAccess.file_exists(remap_path)
	return false


func _load_compute_shader(path: String) -> RID:
	# 1. Precompiled SPIR-V bytecode (.spv)
	if path.ends_with(".spv"):
		if not FileAccess.file_exists(path):
			push_error("TinyNedoSolver: SPIR-V shader not found: %s" % path)
			return RID()
		var spirv := RDShaderSPIRV.new()
		spirv.bytecode_compute = FileAccess.get_file_as_bytes(path)
		return _rd.shader_create_from_spirv(spirv)

	# 2. Imported Godot RDShaderFile (.glsl) when project has been imported (or exported PCK)
	if _has_imported_shader_cache(path) and ResourceLoader.exists(path):
		var res := ResourceLoader.load(path)
		if res is RDShaderFile:
			var sf: RDShaderFile = res
			var spirv := sf.get_spirv()
			if spirv != null and spirv.compile_error_compute == "" and not spirv.bytecode_compute.is_empty():
				return _rd.shader_create_from_spirv(spirv)
			if spirv != null and spirv.compile_error_compute != "":
				push_error("TinyNedoSolver: RDShaderFile error in %s:\n%s" % [path, spirv.compile_error_compute])
				return RID()

	# 3. Direct GLSL -> SPIR-V compilation via RDShaderSource (works before editor import & in CLI tests)
	if not FileAccess.file_exists(path):
		push_error("TinyNedoSolver: Compute shader file not found: %s" % path)
		return RID()
	var text := FileAccess.get_file_as_string(path)
	var lines := text.split("\n")
	var glsl_lines := PackedStringArray()
	for line in lines:
		if line.strip_edges() == "#[compute]":
			continue
		glsl_lines.append(line)
	var src := RDShaderSource.new()
	src.language = RenderingDevice.SHADER_LANGUAGE_GLSL
	src.source_compute = "\n".join(glsl_lines)
	var compiled := _rd.shader_compile_spirv_from_source(src, false)
	if compiled == null or compiled.compile_error_compute != "":
		var err := compiled.compile_error_compute if compiled != null else "null RDShaderSPIRV"
		push_error("TinyNedoSolver: Failed to compile compute shader %s:\n%s" % [path, err])
		return RID()
	return _rd.shader_create_from_spirv(compiled)


func _make_uniform_buffer(size_bytes: int) -> RID:
	var aligned := maxi(16, ceili(float(size_bytes) / 16.0) * 16)
	var zeros := PackedByteArray()
	zeros.resize(aligned)
	zeros.fill(0)
	return _rd.uniform_buffer_create(aligned, zeros)


func _make_storage_buffer(bytes: PackedByteArray) -> RID:
	var aligned := maxi(16, ceili(float(bytes.size()) / 16.0) * 16)
	if bytes.size() < aligned:
		var padded := bytes.duplicate()
		var old_sz := padded.size()
		padded.resize(aligned)
		for k in range(old_sz, aligned):
			padded[k] = 0
		return _rd.storage_buffer_create(aligned, padded)
	return _rd.storage_buffer_create(aligned, bytes)


func _make_empty_storage_buffer(size_bytes: int) -> RID:
	var aligned := maxi(16, ceili(float(size_bytes) / 16.0) * 16)
	var zeros := PackedByteArray()
	zeros.resize(aligned)
	zeros.fill(0)
	return _rd.storage_buffer_create(aligned, zeros)


func dispose() -> void:
	if _disposed or _rd == null:
		return
	_disposed = true
	_initialized = false

	# Free in strict dependency order: uniform sets -> pipelines -> shaders -> textures -> buffers
	for rid in _uniform_sets.values():
		if rid is RID and rid.is_valid() and _rd.uniform_set_is_valid(rid):
			_rd.free_rid(rid)
	_uniform_sets.clear()

	for rid in _pipelines.values():
		if rid is RID and rid.is_valid() and _rd.compute_pipeline_is_valid(rid):
			_rd.free_rid(rid)
	_pipelines.clear()

	for rid in _shaders.values():
		if rid is RID and rid.is_valid():
			_rd.free_rid(rid)
	_shaders.clear()

	for rid in _textures.values():
		if rid is RID and rid.is_valid() and _rd.texture_is_valid(rid):
			_rd.free_rid(rid)
	_textures.clear()

	for rid in _buffers.values():
		if rid is RID and rid.is_valid():
			_rd.free_rid(rid)
	_buffers.clear()

	if _owns_rd:
		_rd.free()
	_rd = null
