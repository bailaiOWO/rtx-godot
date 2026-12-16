extends SceneTree
## Automated verification & cross-backend conformance runner for the Godot 4
## tinyNeDO RenderingDevice integration.
##
## Run from repo root:
##   godot --audio-driver Dummy --path integrations/tinynedo --script res://tests/verify_tinynedo.gd
##
## Pass `-- --conformance` after generating `conformance/out/packs/*.tnpk` via
## `node conformance/pack_scenes.mjs` to emit the 5 cloth scenes into
## `conformance/out/results/godot-f16/*.tnpk` (or pass `--rerun` / `--out <dir>`
## to emit into `conformance/out/rerun/godot-f16/*.tnpk` for `compare.mjs --rerun`).
## Note: `jelly_tet` is a volumetric-tet scene outside the cloth-only addon. (Apache-2.0)

const _MeshBuilder := preload("res://addons/tinynedo/tiny_nedo_mesh_builder.gd")
const _Solver := preload("res://addons/tinynedo/tiny_nedo_solver.gd")
const _Cloth := preload("res://addons/tinynedo/tiny_nedo_cloth.gd")

var _failures: int = 0
var _passed: int = 0


func _check(cond: bool, msg: String) -> void:
	if cond:
		_passed += 1
		print("[PASS] ", msg)
	else:
		_failures += 1
		printerr("[FAIL] ", msg)


func _init() -> void:
	call_deferred("_run_all")


func _run_all() -> void:
	var user_args := OS.get_cmdline_user_args()
	var run_conformance := user_args.has("--conformance")
	var conformance_rerun := user_args.has("--rerun")
	var conformance_out := ""
	var conformance_tag := ""
	for i in user_args.size():
		if user_args[i] == "--tag" and i + 1 < user_args.size():
			conformance_tag = user_args[i + 1]
		elif user_args[i] == "--out" and i + 1 < user_args.size():
			conformance_out = user_args[i + 1]

	var main_rd := RenderingServer.get_rendering_device()
	if main_rd == null:
		printerr("FATAL: Forward+ / Mobile RenderingDevice unavailable (do not pass --headless).")
		quit(2)
		return

	print("Godot RenderingDevice: ", main_rd.get_device_name(), " (", main_rd.get_device_vendor_name(), ")")

	_test_byte_layouts()
	_test_edge_cases_and_physics()
	await _test_cloth_node_and_rendering()

	if run_conformance:
		_run_conformance_scenes(conformance_out, conformance_rerun, conformance_tag)

	print("\n=== SUMMARY: passed=%d failed=%d ===" % [_passed, _failures])
	quit(1 if _failures > 0 else 0)


# ============================================================================
# 1. Exact Byte-Level Buffer Layout Verification vs uniforms.js & manifests
# ============================================================================

func _test_byte_layouts() -> void:
	print("\n--- [1] Byte-Level Uniform & Weight Layout Audit ---")
	var sim := _Solver.pack_sim_params_bytes({
		"num_verts": 1089, "num_faces": 2048, "num_hinges": 3008, "num_edges": 3136,
		"dt": 0.008333333, "gravity": 9.81, "damping": 0.35, "mu": 30.0, "ka": 40.0,
		"contact_r": 0.012, "contact_k": 18000.0, "friction": 0.35, "friction_eps": 0.01,
		"query_radius": 0.036, "curv_thresh": 1.0,
		"pull_target": Vector3(1.0, 2.0, 3.0), "pull_stiffness": 150.0,
		"pull_vertex": 42, "rest_excl_r2": 0.0064,
		"sphere_pos": Vector3(0.1, 0.2, 0.3), "sphere_r": 0.25,
		"sphere_vel": Vector3(0.4, 0.5, 0.6), "sdf_stiffness": 50000.0,
		"box_pos": Vector3(-0.1, 0.5, 0.2), "box_active": true,
		"box_half": Vector3(0.2, 0.15, 0.25), "pinch_radius": 0.085,
		"box_rot0": Vector3(1, 0, 0), "box_rot1": Vector3(0, 1, 0), "box_rot2": Vector3(0, 0, 1),
		"box_vel": Vector3(0.7, 0.8, 0.9),
		"enable_ee": true, "num_capsules": 7, "use_pin_targets": true,
		"wind": Vector3(1.5, 0.25, -3.5), "wind_drag": 0.24,
		"warp_scale": 3.2, "weft_scale": 1.0, "wind_lift": 0.12, "floor_y": -0.05,
	})
	_check(sim.size() == 256, "SimParams exact size == 256 B")
	_check(sim.decode_u32(0) == 1089 and sim.decode_u32(12) == 3136, "SimParams offsets 0..12 match uniforms.js")
	_check(is_equal_approx(sim.decode_float(32), 70.0), "SimParams.bulk @32 == mu+ka (70.0)")
	_check(is_equal_approx(sim.decode_float(64), 1.0) and is_equal_approx(sim.decode_float(76), 150.0), "SimParams.pull_target @64..76")
	_check(sim.decode_u32(80) == 42 and sim.decode_u32(92) == 16383, "SimParams.pull_vertex @80 & hash_table_mask @92")
	_check(is_equal_approx(sim.decode_float(108), 0.25) and is_equal_approx(sim.decode_float(124), 50000.0), "SimParams.sphere_pos.w @108 & sphere_vel.w @124")
	_check(is_equal_approx(sim.decode_float(140), 1.0) and is_equal_approx(sim.decode_float(156), 0.085), "SimParams.box_pos.w @140 & pinch_radius @156")
	_check(is_equal_approx(sim.decode_float(172), 0.7) and is_equal_approx(sim.decode_float(204), 0.9), "SimParams.box_vel @172/188/204")
	_check(sim.decode_u32(208) == 65536 and sim.decode_u32(212) == 1 and sim.decode_u32(216) == 7 and sim.decode_u32(220) == 1, "SimParams.ee_params @208..220")
	_check(is_equal_approx(sim.decode_float(224), 1.5) and is_equal_approx(sim.decode_float(236), 0.24), "SimParams.wind_vec @224..236")
	_check(is_equal_approx(sim.decode_float(240), 3.2) and is_equal_approx(sim.decode_float(252), -0.05), "SimParams.aniso_params @240..252")

	var dat := _Solver.pack_dat_params_bytes({
		"num_verts": 1089, "num_faces": 2048, "dt": 0.008333333, "gamma": 0.85,
		"query_radius": 0.036, "sphere_r": 0.25, "floor_y": 0.02, "num_capsules": 7,
		"sphere_pos": Vector3(0.1, 0.2, 0.3), "box_pos": Vector3(0.4, 0.5, 0.6), "box_active": true,
		"box_half": Vector3(0.2, 0.3, 0.4),
	})
	_check(dat.size() == 128, "DatParams exact size == 128 B")
	_check(is_equal_approx(dat.decode_float(16), 0.036 * 0.45), "DatParams.safe_radius @16 == query_radius * 0.45")
	_check(dat.decode_u32(28) == 7 and is_equal_approx(dat.decode_float(60), 1.0), "DatParams.num_capsules @28 & box_active @60")

	var caps := _Solver.pack_capsule_set_bytes([
		{"a": Vector3(1, 2, 3), "b": Vector3(4, 5, 6), "radius": 0.15, "vel": Vector3(0.1, 0.2, 0.3)},
	])
	_check(caps.size() == 1552, "CapsuleSet exact size == 1552 B (16 + 32*48)")
	_check(caps.decode_u32(0) == 1 and is_equal_approx(caps.decode_float(28), 0.15) and is_equal_approx(caps.decode_float(56), 0.3), "CapsuleSet[0] layout @16..63")

	var v2_bytes := FileAccess.get_file_as_bytes(_Cloth.WEIGHTS_V2)
	var v3_bytes := FileAccess.get_file_as_bytes(_Cloth.WEIGHTS_V3)
	_check(v2_bytes.size() == 22544, "weights/tiny_nedo_v2_w32.f16.bin == 22,544 bytes (11,272 f16)")
	_check(v3_bytes.size() == 26768, "weights/tiny_nedo_v3_w32.f16.bin == 26,768 bytes (13,384 f16)")


# ============================================================================
# 2. Edge Cases, Physics Invariants, Colliders, Wind, Presets & RID Cleanup
# ============================================================================

func _test_edge_cases_and_physics() -> void:
	print("\n--- [2] Edge Cases, Physics Invariants & RID Cleanup ---")
	var v3_bytes := FileAccess.get_file_as_bytes(_Cloth.WEIGHTS_V3)
	var v2_bytes := FileAccess.get_file_as_bytes(_Cloth.WEIGHTS_V2)

	# 2a. Empty / invalid meshes must fail gracefully
	var empty_topo := _MeshBuilder.build_from_mesh(null)
	_check(empty_topo.is_empty(), "Null mesh rejected gracefully")
	var bad_raw := _MeshBuilder.build_from_raw(PackedVector3Array([Vector3.ZERO, Vector3.ONE]), PackedInt32Array([0, 1, 2]))
	_check(bad_raw.is_empty(), "Degenerate (<3 verts) mesh rejected gracefully")

	# 2b. Corrupted weight bytes rejected cleanly with 0 leaked RIDs
	var local_rd := RenderingServer.create_local_rendering_device()
	var small_mesh := _MeshBuilder.create_drape_mesh(4, 4, 0.4, 0.4, 0.5)
	var small_topo := _MeshBuilder.build_from_mesh(small_mesh)
	var bad_solver := _Solver.new()
	var bad_ok := bad_solver.initialize(local_rd, small_topo, PackedByteArray([1, 2, 3, 4]), "res://addons/tinynedo/shaders", false, false)
	_check(not bad_ok and bad_solver.get_allocated_rid_counts()["buffers"] == 0, "Invalid weight byte length rejected with 0 leaked buffers")

	# 2c. Minimal 1-triangle mesh (3 verts, 1 face, 0 hinges) runs cleanly without errors
	var tri_topo := _MeshBuilder.build_from_raw(
		PackedVector3Array([Vector3(0, 1, 0), Vector3(0.2, 1, 0), Vector3(0, 1, 0.2)]),
		PackedInt32Array([0, 1, 2]),
		{"pin_mode": _MeshBuilder.PIN_CUSTOM_INDICES, "pinned_vertex_indices": PackedInt32Array([0])}
	)
	var tri_solver := _Solver.new()
	_check(tri_solver.initialize(local_rd, tri_topo, v2_bytes, "res://addons/tinynedo/shaders", false, false), "Minimal 1-triangle mesh (0 hinges, v2 weights) initializes cleanly")
	_check(not tri_solver.is_v3, "v2 weight file selects 2-level V-cycle (is_v3 == false)")
	var sim_tri := _Solver.pack_sim_params_bytes({
		"num_verts": 3, "num_faces": 1, "num_hinges": 0, "num_edges": 3, "dt": 1.0 / 120.0,
		"rest_excl_r2": tri_solver.rest_excl_r2, "enable_ee": true,
	})
	var dat_tri := _Solver.pack_dat_params_bytes({"num_verts": 3, "num_faces": 1, "dt": 1.0 / 120.0})
	tri_solver.step_local_sync(sim_tri, dat_tri, _Solver.pack_capsule_set_bytes([]), PackedByteArray(), 2, 6, true, true)
	var tri_pos := tri_solver.read_positions_sync()
	var tri_nrm := tri_solver.read_normals_sync()
	var tri_valid := true
	for k in tri_pos.size():
		if is_nan(tri_pos[k]) or is_inf(tri_pos[k]):
			tri_valid = false
	_check(tri_valid and absf(tri_pos[1] - 1.0) < 1.0e-5 and tri_pos[5] < 1.0, "1-triangle mesh: pinned v0 stays fixed, free v1 falls under gravity, zero NaNs")
	var nlen := Vector3(tri_nrm[0], tri_nrm[1], tri_nrm[2]).length()
	_check(absf(nlen - 1.0) < 1.0e-3, "1-triangle mesh smooth normal is unit length (|n|=%.5f)" % nlen)
	tri_solver.dispose()
	_check(tri_solver.get_allocated_rid_counts()["buffers"] == 0 and tri_solver.get_allocated_rid_counts()["shaders"] == 0, "tri_solver dispose frees all RIDs")

	# 2d. All-pinned cloth must stay stationary with zero NaNs
	var all_pin_topo := _MeshBuilder.build_from_mesh(small_mesh, Transform3D.IDENTITY, {
		"pin_mode": _MeshBuilder.PIN_TOP_EDGE, "pin_edge_tolerance": 10.0,
	})
	var pin_solver := _Solver.new()
	_check(pin_solver.initialize(local_rd, all_pin_topo, v3_bytes, "res://addons/tinynedo/shaders", false, false), "All-pinned cloth (v3 weights) initializes cleanly")
	_check(pin_solver.is_v3, "v3 weight file selects 3-level V-cycle (is_v3 == true)")
	var sim_ap := _Solver.pack_sim_params_bytes({
		"num_verts": pin_solver.num_verts, "num_faces": pin_solver.num_faces,
		"num_hinges": pin_solver.num_hinges, "num_edges": pin_solver.num_edges,
		"dt": 1.0 / 120.0, "rest_excl_r2": pin_solver.rest_excl_r2,
	})
	var dat_ap := _Solver.pack_dat_params_bytes({"num_verts": pin_solver.num_verts, "num_faces": pin_solver.num_faces, "dt": 1.0 / 120.0})
	var pos_before := pin_solver.read_positions_sync()
	pin_solver.step_local_sync(sim_ap, dat_ap, _Solver.pack_capsule_set_bytes([]), PackedByteArray(), 2, 8, true, true)
	var pos_after := pin_solver.read_positions_sync()
	var max_drift := 0.0
	for i in pin_solver.num_verts:
		var d := Vector3(pos_after[i*4] - pos_before[i*4], pos_after[i*4+1] - pos_before[i*4+1], pos_after[i*4+2] - pos_before[i*4+2]).length()
		max_drift = maxf(max_drift, d)
	_check(max_drift < 1.0e-6, "All-pinned cloth drift < 1e-6 m (got %.6f m)" % max_drift)
	pin_solver.dispose()

	# 2e. Sphere + Box + Floor collider non-penetration & wind response test
	var drape_mesh := _MeshBuilder.create_drape_mesh(16, 16, 0.8, 0.8, 0.56)
	var drape_topo := _MeshBuilder.build_from_mesh(drape_mesh)
	var col_solver := _Solver.new()
	_check(col_solver.initialize(local_rd, drape_topo, v3_bytes, "res://addons/tinynedo/shaders", false, false), "16x16 drape mesh initializes cleanly")
	var sphere_c := Vector3(0.0, 0.28, 0.0)
	var sphere_r := 0.18
	var sim_col := _Solver.pack_sim_params_bytes({
		"num_verts": col_solver.num_verts, "num_faces": col_solver.num_faces,
		"num_hinges": col_solver.num_hinges, "num_edges": col_solver.num_edges,
		"dt": 1.0 / 120.0, "rest_excl_r2": col_solver.rest_excl_r2,
		"sphere_pos": sphere_c, "sphere_r": sphere_r, "floor_y": 0.0,
		"wind": Vector3(4.5, 0.0, 0.0), "wind_drag": 0.28, "wind_lift": 0.12,
	})
	var dat_col := _Solver.pack_dat_params_bytes({
		"num_verts": col_solver.num_verts, "num_faces": col_solver.num_faces,
		"dt": 1.0 / 120.0, "sphere_pos": sphere_c, "sphere_r": sphere_r, "floor_y": 0.0,
	})
	var empty_caps := _Solver.pack_capsule_set_bytes([])
	for _f in 25:
		col_solver.step_local_sync(sim_col, dat_col, empty_caps, PackedByteArray(), 2, 8, true, true)
	var col_pos := col_solver.read_positions_sync()
	var max_sphere_pen := 0.0
	var max_floor_pen := 0.0
	var sum_x := 0.0
	var min_y := 1.0e9
	for i in col_solver.num_verts:
		var p := Vector3(col_pos[i*4], col_pos[i*4+1], col_pos[i*4+2])
		sum_x += p.x
		min_y = minf(min_y, p.y)
		max_floor_pen = maxf(max_floor_pen, 0.0 - p.y)
		max_sphere_pen = maxf(max_sphere_pen, sphere_r - p.distance_to(sphere_c))
	var mean_x := sum_x / float(col_solver.num_verts)
	_check(max_sphere_pen < 0.002, "Sphere SDF penetration < 2 mm (got %.4f mm)" % (max_sphere_pen * 1000.0))
	_check(max_floor_pen < 0.002, "Floor SDF penetration < 2 mm (got %.4f mm)" % (max_floor_pen * 1000.0))
	_check(mean_x > 0.01 and min_y < 0.50, "Visible gravity drape & +X wind response (mean_x=%.4f m, min_y=%.4f m)" % [mean_x, min_y])

	# Smooth normals check on deformed cloth
	var col_nrm := col_solver.read_normals_sync()
	var nrm_unit_ok := true
	for i in col_solver.num_verts:
		var nl := Vector3(col_nrm[i*4], col_nrm[i*4+1], col_nrm[i*4+2]).length()
		if absf(nl - 1.0) > 1.0e-3:
			nrm_unit_ok = false
			break
	_check(nrm_unit_ok, "All %d deformed smooth normals are unit vectors" % col_solver.num_verts)
	col_solver.dispose()

	# 2f. Fabric stiffness difference (Silk vs Denim hanging flag under wind)
	var cape_mesh := _MeshBuilder.create_cape_mesh(12, 16, 0.7, 1.0)
	var silk_topo := _MeshBuilder.build_from_mesh(cape_mesh, Transform3D.IDENTITY, {"bending_stiffness": 9.0e-5})
	var denim_topo := _MeshBuilder.build_from_mesh(cape_mesh, Transform3D.IDENTITY, {"bending_stiffness": 5.2e-4})
	var s_silk := _Solver.new()
	var s_denim := _Solver.new()
	s_silk.initialize(local_rd, silk_topo, v3_bytes, "res://addons/tinynedo/shaders", false, false)
	s_denim.initialize(local_rd, denim_topo, v3_bytes, "res://addons/tinynedo/shaders", false, false)
	var sim_silk := _Solver.pack_sim_params_bytes({
		"num_verts": s_silk.num_verts, "num_faces": s_silk.num_faces, "num_hinges": s_silk.num_hinges, "num_edges": s_silk.num_edges,
		"dt": 1.0 / 120.0, "mu": 24.0, "ka": 24.0, "damping": 0.28, "wind": Vector3(0.0, 0.0, -5.0), "wind_drag": 0.26, "wind_lift": 0.14,
		"rest_excl_r2": s_silk.rest_excl_r2,
	})
	var sim_denim := _Solver.pack_sim_params_bytes({
		"num_verts": s_denim.num_verts, "num_faces": s_denim.num_faces, "num_hinges": s_denim.num_hinges, "num_edges": s_denim.num_edges,
		"dt": 1.0 / 120.0, "mu": 62.0, "ka": 58.0, "warp_scale": 2.4, "weft_scale": 1.3, "damping": 0.46,
		"wind": Vector3(0.0, 0.0, -5.0), "wind_drag": 0.18, "wind_lift": 0.08, "rest_excl_r2": s_denim.rest_excl_r2,
	})
	var dat_f := _Solver.pack_dat_params_bytes({"num_verts": s_silk.num_verts, "num_faces": s_silk.num_faces, "dt": 1.0 / 120.0})
	for _f in 15:
		s_silk.step_local_sync(sim_silk, dat_f, empty_caps, PackedByteArray(), 2, 8, false, false)
		s_denim.step_local_sync(sim_denim, dat_f, empty_caps, PackedByteArray(), 2, 8, false, false)
	var p_silk := s_silk.read_positions_sync()
	var p_denim := s_denim.read_positions_sync()
	var z_silk := 0.0
	var z_denim := 0.0
	for i in s_silk.num_verts:
		z_silk += p_silk[i * 4 + 2]
		z_denim += p_denim[i * 4 + 2]
	z_silk /= float(s_silk.num_verts)
	z_denim /= float(s_denim.num_verts)
	_check(z_silk < z_denim - 0.005, "Silk billows further in -Z wind than stiffer Denim (silk_z=%.4f vs denim_z=%.4f)" % [z_silk, z_denim])
	s_silk.dispose()
	s_denim.dispose()

	# 2g. Oriented Box SDF + Capsule SDF non-penetration & reset_state + PlaneMesh + non-indexed mesh
	var plane_mesh := PlaneMesh.new()
	plane_mesh.size = Vector2(0.8, 0.8)
	plane_mesh.subdivide_width = 12
	plane_mesh.subdivide_depth = 12
	var box_topo := _MeshBuilder.build_from_mesh(plane_mesh, Transform3D(Basis.IDENTITY, Vector3(0.0, 0.52, 0.0)))
	_check(not box_topo.is_empty() and is_equal_approx(float(box_topo["normal_sign"]), 1.0), "PlaneMesh builds cleanly with outward CW normal_sign=+1.0")
	var box_solver := _Solver.new()
	_check(box_solver.initialize(local_rd, box_topo, v3_bytes, "res://addons/tinynedo/shaders", false, true), "PlaneMesh + RGBA32F textures initialize cleanly")
	var box_center := Vector3(0.0, 0.22, 0.0)
	var box_half := Vector3(0.18, 0.14, 0.18)
	var cap_a := Vector3(-0.22, 0.26, 0.26)
	var cap_b := Vector3(0.22, 0.26, 0.26)
	var cap_r := 0.08
	var cap_bytes := _Solver.pack_capsule_set_bytes([
		{"a": cap_a, "b": cap_b, "radius": cap_r, "vel": Vector3.ZERO},
	])
	var sim_box := _Solver.pack_sim_params_bytes({
		"num_verts": box_solver.num_verts, "num_faces": box_solver.num_faces,
		"num_hinges": box_solver.num_hinges, "num_edges": box_solver.num_edges,
		"dt": 1.0 / 120.0, "rest_excl_r2": box_solver.rest_excl_r2,
		"box_pos": box_center, "box_active": true, "box_half": box_half,
		"num_capsules": 1, "floor_y": 0.0,
	})
	var dat_box := _Solver.pack_dat_params_bytes({
		"num_verts": box_solver.num_verts, "num_faces": box_solver.num_faces,
		"dt": 1.0 / 120.0, "box_pos": box_center, "box_active": true, "box_half": box_half,
		"num_capsules": 1, "floor_y": 0.0,
	})
	for _f in 20:
		box_solver.step_local_sync(sim_box, dat_box, cap_bytes, PackedByteArray(), 2, 8, true, true)
	var bp_after := box_solver.read_positions_sync()
	var max_box_pen := 0.0
	var max_cap_pen := 0.0
	for i in box_solver.num_verts:
		var p := Vector3(bp_after[i*4], bp_after[i*4+1], bp_after[i*4+2])
		var q := (p - box_center).abs() - box_half
		if q.x < 0.0 and q.y < 0.0 and q.z < 0.0:
			max_box_pen = maxf(max_box_pen, -maxf(q.x, maxf(q.y, q.z)))
		var ab := cap_b - cap_a
		var t := clampf((p - cap_a).dot(ab) / ab.length_squared(), 0.0, 1.0)
		var cd := p.distance_to(cap_a + ab * t)
		max_cap_pen = maxf(max_cap_pen, cap_r - cd)
	_check(max_box_pen < 0.002, "Oriented Box SDF penetration < 2 mm (got %.4f mm)" % (max_box_pen * 1000.0))
	_check(max_cap_pen < 0.002, "Capsule SDF penetration < 2 mm (got %.4f mm)" % (max_cap_pen * 1000.0))

	# Verify Texture2DRD backing image matches pos_curr SSBO bit-for-bit (zero-readback blit parity)
	var tex_bytes := local_rd.texture_get_data(box_solver.get_position_texture_rid(), 0)
	var tex_f32 := tex_bytes.to_float32_array()
	var max_blit_err := 0.0
	for i in box_solver.num_verts:
		var dx := absf(tex_f32[i*4 + 0] - bp_after[i*4 + 0])
		var dy := absf(tex_f32[i*4 + 1] - bp_after[i*4 + 1])
		var dz := absf(tex_f32[i*4 + 2] - bp_after[i*4 + 2])
		max_blit_err = maxf(max_blit_err, maxf(dx, maxf(dy, dz)))
	_check(max_blit_err == 0.0, "Zero-readback RGBA32F pos_tex imageStore matches pos_curr SSBO exactly (err=%.6f)" % max_blit_err)

	# Verify reset_state restores rest pose cleanly
	box_solver.reset_state_render_thread()
	local_rd.submit()
	local_rd.sync()
	var bp_reset := box_solver.read_positions_sync()
	var reset_err := 0.0
	var init_pos: PackedFloat32Array = box_topo["positions"]
	for i in box_solver.num_verts:
		reset_err = maxf(reset_err, absf(bp_reset[i*4 + 1] - init_pos[i*4 + 1]))
	_check(reset_err < 1.0e-6, "reset_state restores initial positions exactly (err=%.6f)" % reset_err)
	box_solver.dispose()

	# 2h. Runtime on-GPU update_pin_flags preserves live cloth velocities (zero readback)
	var pin_dyn_topo := _MeshBuilder.build_from_mesh(_MeshBuilder.create_drape_mesh(4, 4, 0.5, 0.5, 1.0))
	var pin_dyn_solver := _Solver.new()
	pin_dyn_solver.initialize(local_rd, pin_dyn_topo, v3_bytes, "res://addons/tinynedo/shaders", false, false)
	var sim_pd := _Solver.pack_sim_params_bytes({
		"num_verts": pin_dyn_solver.num_verts, "num_faces": pin_dyn_solver.num_faces,
		"num_hinges": pin_dyn_solver.num_hinges, "num_edges": pin_dyn_solver.num_edges,
		"dt": 1.0 / 120.0, "rest_excl_r2": pin_dyn_solver.rest_excl_r2,
	})
	var dat_pd := _Solver.pack_dat_params_bytes({
		"num_verts": pin_dyn_solver.num_verts, "num_faces": pin_dyn_solver.num_faces, "dt": 1.0 / 120.0,
	})
	for _k in 5:
		pin_dyn_solver.step_local_sync(sim_pd, dat_pd, empty_caps, PackedByteArray(), 2, 6, false, false)
	var vel_before := pin_dyn_solver.read_velocities_sync()
	var new_pins := PackedFloat32Array()
	new_pins.resize(pin_dyn_solver.num_verts)
	new_pins.fill(0.0)
	new_pins[0] = 1.0
	pin_dyn_solver.update_pin_flags_local_sync(new_pins)
	var vel_after := pin_dyn_solver.read_velocities_sync()
	_check(
		vel_before[5] < -0.2 and absf(vel_after[5] - vel_before[5]) < 1.0e-6 and is_equal_approx(vel_after[3], 1.0) and is_equal_approx(vel_after[7], 0.0),
		"On-GPU update_pin_flags updates pin bit (.w) while preserving live velocity (.xyz: %.4f -> %.4f)" % [vel_before[5], vel_after[5]]
	)
	pin_dyn_solver.dispose()

	# Singular transform safety & cape CW winding check
	var sing_xform := Transform3D(Basis.from_scale(Vector3(1.0, 0.0, 1.0)), Vector3.ZERO)
	var sing_topo := _MeshBuilder.build_from_mesh(_MeshBuilder.create_drape_mesh(2, 2, 0.5, 0.5, 0.5), sing_xform)
	_check(not sing_topo.is_empty(), "Singular zero-scale transform handled without Basis.inverse() error")

	var cape_arr := _MeshBuilder.create_cape_mesh(4, 4).surface_get_arrays(0)
	var cv: PackedVector3Array = cape_arr[Mesh.ARRAY_VERTEX]
	var ci: PackedInt32Array = cape_arr[Mesh.ARRAY_INDEX]
	var cape_cw_n := (cv[ci[2]] - cv[ci[0]]).cross(cv[ci[1]] - cv[ci[0]]).normalized()
	_check(cape_cw_n.z < -0.9, "CapeMesh CW front-face normal faces -Z toward camera (got %s)" % str(cape_cw_n))

	# Degenerate self-edge triangle produces zero self-edges
	var self_edge_topo := _MeshBuilder.build_from_raw(
		PackedVector3Array([Vector3(0, 1, 0), Vector3(0.3, 1, 0), Vector3(0, 1, 0.3)]),
		PackedInt32Array([0, 1, 2, 0, 0, 1])
	)
	var self_edges: PackedInt32Array = self_edge_topo["edges"]
	var has_self_edge := false
	for ei in range(0, self_edges.size(), 2):
		if self_edges[ei] == self_edges[ei + 1]:
			has_self_edge = true
	_check(not self_edge_topo.is_empty() and not has_self_edge, "Degenerate triangle (0,0,1) emits zero self-edges")

	# Direct TinyNedoSolver zero-basis box SDF must never emit NaN in grad_u32
	var deg_box_solver := _Solver.new()
	deg_box_solver.initialize(local_rd, small_topo, v3_bytes, "res://addons/tinynedo/shaders", false, false)
	var sim_deg_box := _Solver.pack_sim_params_bytes({
		"num_verts": deg_box_solver.num_verts, "num_faces": deg_box_solver.num_faces,
		"num_hinges": deg_box_solver.num_hinges, "num_edges": deg_box_solver.num_edges,
		"dt": 1.0 / 120.0, "rest_excl_r2": deg_box_solver.rest_excl_r2,
		"box_pos": Vector3(0.0, 0.5, 0.0), "box_active": true, "box_half": Vector3.ZERO,
		"box_rot0": Vector3.ZERO, "box_rot1": Vector3.ZERO, "box_rot2": Vector3.ZERO,
	})
	var zero_vel := PackedFloat32Array()
	zero_vel.resize(deg_box_solver.num_verts * 4)
	zero_vel.fill(0.0)
	var deg_grad := deg_box_solver.run_physics_grad_only_sync(small_topo["positions"], zero_vel, sim_deg_box, empty_caps, false, false)
	var deg_grad_finite := true
	for k in deg_grad.size():
		if is_nan(deg_grad[k]) or is_inf(deg_grad[k]):
			deg_grad_finite = false
			break
	_check(deg_grad_finite, "Degenerate zero-basis Box SDF gradient stays finite (zero NaNs)")
	deg_box_solver.dispose()

	# Non-indexed triangle soup mesh synthesis
	var non_idx_arr := []
	non_idx_arr.resize(Mesh.ARRAY_MAX)
	non_idx_arr[Mesh.ARRAY_VERTEX] = PackedVector3Array([Vector3(0, 1, 0), Vector3(0.3, 1, 0), Vector3(0, 1, 0.3)])
	var non_idx_mesh := ArrayMesh.new()
	non_idx_mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, non_idx_arr)
	var non_idx_topo := _MeshBuilder.build_from_mesh(non_idx_mesh)
	_check(not non_idx_topo.is_empty() and int(non_idx_topo["num_faces"]) == 1, "Non-indexed mesh synthesizes triangle indices cleanly")

	local_rd.free()


# ============================================================================
# 3. TinyNedoCloth Node, Colliders, BoneAttachment, Rendering & Demo Tests
# ============================================================================

func _test_cloth_node_and_rendering() -> void:
	print("\n--- [3] TinyNedoCloth Node, Colliders, Lighting, Shadows & Demo ---")
	var root_n := Node3D.new()
	get_root().add_child(root_n)

	# 3a. Preset overrides must NOT be clobbered by initialize_solver()
	var mi1 := MeshInstance3D.new()
	mi1.mesh = _MeshBuilder.create_drape_mesh(4, 4, 0.5, 0.5, 0.5)
	root_n.add_child(mi1)
	var c1 := _Cloth.new()
	c1.auto_initialize = false
	c1.target_mesh_instance = mi1
	c1.fabric_preset = _Cloth.FabricPreset.SILK
	c1.wind_drag = 0.16
	c1.wind_lift = 0.08
	c1.stretch_mu = 45.0
	root_n.add_child(c1)
	_check(c1.initialize_solver(), "TinyNedoCloth initializes on main RenderingDevice")
	_check(
		is_equal_approx(c1.wind_drag, 0.16) and is_equal_approx(c1.wind_lift, 0.08) and is_equal_approx(c1.stretch_mu, 45.0),
		"initialize_solver() preserves explicit fabric/wind overrides under non-CUSTOM preset"
	)

	# 3b. custom_cloth_material is actually wired to target_mesh_instance.material_override
	var mi2 := MeshInstance3D.new()
	mi2.mesh = _MeshBuilder.create_drape_mesh(4, 4, 0.5, 0.5, 0.5)
	root_n.add_child(mi2)
	var custom_mat := ShaderMaterial.new()
	custom_mat.shader = load("res://addons/tinynedo/shaders/cloth_surface.gdshader")
	var c2 := _Cloth.new()
	c2.auto_initialize = false
	c2.target_mesh_instance = mi2
	c2.custom_cloth_material = custom_mat
	root_n.add_child(c2)
	c2.initialize_solver()
	_check(mi2.material_override == custom_mat and custom_mat.get_shader_parameter("pos_tex") != null, "custom_cloth_material is applied to target_mesh_instance with pos_tex bound")

	# 3c. Compound RigidBody3D (multiple CollisionShape3D children), disabled shapes, and hidden parents
	var rb := RigidBody3D.new()
	rb.linear_velocity = Vector3(2.5, 0.0, 0.0)
	var cs_dis := CollisionShape3D.new()
	cs_dis.disabled = true
	var ss0 := SphereShape3D.new(); ss0.radius = 0.5
	cs_dis.shape = ss0
	rb.add_child(cs_dis)
	var cs_cap1 := CollisionShape3D.new()
	var cap1 := CapsuleShape3D.new(); cap1.radius = 0.1; cap1.height = 0.4
	cs_cap1.shape = cap1
	rb.add_child(cs_cap1)
	var cs_cap2 := CollisionShape3D.new()
	cs_cap2.position = Vector3(0.5, 0.0, 0.0)
	var cap2 := CapsuleShape3D.new(); cap2.radius = 0.1; cap2.height = 0.4
	cs_cap2.shape = cap2
	rb.add_child(cs_cap2)
	root_n.add_child(rb)

	var hidden_parent := Node3D.new()
	hidden_parent.visible = false
	var cs_hid := CollisionShape3D.new()
	var ss_hid := SphereShape3D.new(); ss_hid.radius = 0.3
	cs_hid.shape = ss_hid
	hidden_parent.add_child(cs_hid)
	root_n.add_child(hidden_parent)

	c1.colliders.assign([rb, cs_hid])
	var gathered := c1._gather_colliders(1.0 / 60.0)
	var caps_arr: Array = gathered["capsules"]
	_check(
		is_equal_approx(float(gathered["sphere_r"]), 0.0) and caps_arr.size() == 2 and is_equal_approx((caps_arr[0]["vel"] as Vector3).x, 2.5),
		"Compound RigidBody3D extracts all enabled shapes (2 capsules, vel=2.5), ignores disabled & hidden-parent shapes"
	)

	# 3d. Multi-step collider velocity stays accurate when delta = 2 * fixed_dt (30 FPS catch-up)
	var mover := StaticBody3D.new()
	var mcs := CollisionShape3D.new()
	var mss := SphereShape3D.new(); mss.radius = 0.2
	mcs.shape = mss
	mover.add_child(mcs)
	mover.position = Vector3.ZERO
	root_n.add_child(mover)
	c1.colliders.assign([mover])
	c1._prev_collider_pos.clear()
	c1._gather_colliders(1.0 / 60.0)
	mover.position = Vector3(1.0 / 30.0, 0.0, 0.0)
	var g_multi := c1._gather_colliders(1.0 / 30.0)
	_check(absf((g_multi["sphere_vel"] as Vector3).x - 1.0) < 1.0e-4, "Elapsed-time collider velocity exact at 30 FPS (got %.4f m/s)" % (g_multi["sphere_vel"] as Vector3).x)

	# 3e. Scaled MeshInstance3D (0.01 FBX scale) & far-moving Skeleton3D/BoneAttachment3D AABB
	var skel := Skeleton3D.new()
	var b0 := skel.add_bone("Shoulder")
	skel.set_bone_rest(b0, Transform3D(Basis.IDENTITY, Vector3(0.0, 1.0, 0.0)))
	skel.set_bone_pose_position(b0, Vector3(0.0, 1.0, 0.0))
	root_n.add_child(skel)
	var ba := BoneAttachment3D.new()
	ba.bone_name = "Shoulder"
	skel.add_child(ba)
	await process_frame

	var mi_fbx := MeshInstance3D.new()
	mi_fbx.scale = Vector3(0.01, 0.01, 0.01)
	mi_fbx.mesh = _MeshBuilder.create_drape_mesh(4, 4, 100.0, 100.0, 100.0)
	root_n.add_child(mi_fbx)
	var c_fbx := _Cloth.new()
	c_fbx.auto_initialize = false
	c_fbx.target_mesh_instance = mi_fbx
	c_fbx.pin_mode = _Cloth.PinMode.ALL_CORNERS
	c_fbx.pin_bone_attachment = ba
	root_n.add_child(c_fbx)
	c_fbx.initialize_solver()
	var waabb0 := mi_fbx.global_transform * mi_fbx.custom_aabb
	_check(waabb0.has_point(Vector3(0.0, 1.0, 0.0)), "0.01-scaled MeshInstance3D world custom_aabb encloses cloth at (0,1,0)")
	skel.set_bone_pose_position(b0, Vector3(80.0, 1.0, 0.0))
	await process_frame
	await process_frame
	var waabb1 := mi_fbx.global_transform * mi_fbx.custom_aabb
	_check(waabb1.has_point(Vector3(80.0, 1.0, 0.0)), "Moving Skeleton3D+BoneAttachment3D updates custom_aabb to enclose (80,1,0)")

	c1.queue_free()
	c2.queue_free()
	c_fbx.queue_free()
	await process_frame

	# 3e2. Reassigning target_mesh_instance before initialize_solver() restores previous mesh cleanly
	var orig_mat_a := StandardMaterial3D.new()
	orig_mat_a.albedo_color = Color(0.2, 0.7, 0.3)
	var orig_aabb_a := AABB(Vector3(-0.25, -0.25, -0.25), Vector3(0.5, 0.5, 0.5))
	var mesh_a := MeshInstance3D.new()
	mesh_a.mesh = _MeshBuilder.create_drape_mesh(4, 4, 0.5, 0.5, 0.5)
	mesh_a.material_override = orig_mat_a
	mesh_a.custom_aabb = orig_aabb_a
	root_n.add_child(mesh_a)

	var orig_mat_b := StandardMaterial3D.new()
	orig_mat_b.albedo_color = Color(0.3, 0.4, 0.9)
	var orig_aabb_b := AABB(Vector3(-0.4, -0.4, -0.4), Vector3(0.8, 0.8, 0.8))
	var mesh_b := MeshInstance3D.new()
	mesh_b.mesh = _MeshBuilder.create_drape_mesh(4, 4, 0.6, 0.6, 0.6)
	mesh_b.material_override = orig_mat_b
	mesh_b.custom_aabb = orig_aabb_b
	root_n.add_child(mesh_b)

	var c_rebind := _Cloth.new()
	c_rebind.auto_initialize = false
	c_rebind.target_mesh_instance = mesh_a
	root_n.add_child(c_rebind)
	_check(c_rebind.initialize_solver(), "Rebind test: initializes cleanly on mesh_a")
	var cloth_mat_a := c_rebind.get_cloth_material()
	_check(
		mesh_a.material_override == cloth_mat_a and cloth_mat_a != orig_mat_a and mesh_a.custom_aabb != orig_aabb_a,
		"Rebind test: cloth shader and expanded custom_aabb applied to mesh_a"
	)

	# Reassign target_mesh_instance BEFORE calling initialize_solver() and let a frame tick
	c_rebind.target_mesh_instance = mesh_b
	await process_frame
	_check(
		mesh_b.custom_aabb == orig_aabb_b and mesh_b.material_override == orig_mat_b,
		"Rebind test: reassigning target_mesh_instance before initialize_solver() does not mutate mesh_b"
	)
	_check(c_rebind.initialize_solver(), "Rebind test: re-initializes cleanly on mesh_b")
	var cloth_mat_b := c_rebind.get_cloth_material()
	_check(
		mesh_a.material_override == orig_mat_a and mesh_a.custom_aabb == orig_aabb_a and cloth_mat_a.get_shader_parameter("cloth_pose_version") == 0,
		"Rebind test: previous mesh_a restores original material_override & custom_aabb and disables old cloth shader"
	)
	_check(
		mesh_b.material_override == cloth_mat_b and cloth_mat_b != orig_mat_b and cloth_mat_b.get_shader_parameter("cloth_pose_version") > 0,
		"Rebind test: new mesh_b receives active cloth shader instead of mesh_a's saved material"
	)

	# Clearing target_mesh_instance before exit must still restore mesh_b cleanly
	c_rebind.target_mesh_instance = null
	c_rebind.queue_free()
	await process_frame
	_check(
		mesh_b.material_override == orig_mat_b and mesh_b.custom_aabb == orig_aabb_b,
		"Rebind test: _cleanup_solver() on exit restores bound mesh_b even if target_mesh_instance was set to null"
	)

	# Freeing the bound MeshInstance3D before cloth cleanup must not error
	var mesh_freed := MeshInstance3D.new()
	mesh_freed.mesh = _MeshBuilder.create_drape_mesh(2, 2, 0.4, 0.4, 0.5)
	root_n.add_child(mesh_freed)
	var c_freed_target := _Cloth.new()
	c_freed_target.auto_initialize = false
	c_freed_target.target_mesh_instance = mesh_freed
	root_n.add_child(c_freed_target)
	_check(c_freed_target.initialize_solver(), "Freed-target test: initializes on mesh_freed")
	mesh_freed.free()
	c_freed_target.queue_free()
	await process_frame
	_check(true, "Freed-target test: _cleanup_solver() handles freed bound MeshInstance3D cleanly")

	# 3e3. Runtime set_pinned_vertices() after pin_bone_attachment moves preserves rest-pose bone-local offsets
	var pin_bone := Node3D.new()
	pin_bone.position = Vector3(1.0, 2.0, -0.5)
	pin_bone.rotation = Vector3(0.0, 0.35, 0.0)
	root_n.add_child(pin_bone)

	var mi_pin := MeshInstance3D.new()
	mi_pin.mesh = _MeshBuilder.create_drape_mesh(4, 4, 0.8, 0.8, 2.2)
	mi_pin.position = Vector3(1.0, 0.0, -0.5)
	root_n.add_child(mi_pin)

	var c_pin := _Cloth.new()
	c_pin.auto_initialize = false
	c_pin.paused = true
	c_pin.target_mesh_instance = mi_pin
	c_pin.pin_mode = _Cloth.PinMode.CUSTOM_INDICES
	c_pin.pinned_vertex_indices = PackedInt32Array([0])
	c_pin.pin_bone_attachment = pin_bone
	root_n.add_child(c_pin)
	_check(c_pin.initialize_solver(), "Bone-pin runtime test: initializes cleanly with rest bone transform")

	var bone_rest_xform := pin_bone.global_transform
	var bone_rest_inv := bone_rest_xform.affine_inverse()
	var topo_pos: PackedFloat32Array = c_pin._topo["positions"]
	var v0_rest := Vector3(topo_pos[0], topo_pos[1], topo_pos[2])
	var v4_rest := Vector3(topo_pos[16], topo_pos[17], topo_pos[18])
	var expected_local_v0: Vector3 = bone_rest_inv * v0_rest
	var expected_local_v4: Vector3 = bone_rest_inv * v4_rest
	_check(
		c_pin._pin_offsets.size() == 1 and (c_pin._pin_offsets[0]["local"] as Vector3).distance_to(expected_local_v0) < 1.0e-5,
		"Bone-pin runtime test: initial vertex 0 bone-local offset matches rest pose"
	)

	# Translate and rotate the bone significantly, then update pinned vertices at runtime
	pin_bone.position = Vector3(6.5, 2.8, 3.25)
	pin_bone.rotation = Vector3(0.18, 1.15, -0.12)
	var bone_moved_xform := pin_bone.global_transform
	c_pin.set_pinned_vertices(PackedInt32Array([0, 4]))

	var local_by_idx := {}
	for entry in c_pin._pin_offsets:
		local_by_idx[int(entry["idx"])] = entry["local"] as Vector3
	var err_local_v0 := (local_by_idx.get(0, Vector3.INF) as Vector3).distance_to(expected_local_v0)
	var err_local_v4 := (local_by_idx.get(4, Vector3.INF) as Vector3).distance_to(expected_local_v4)
	_check(
		local_by_idx.size() == 2 and err_local_v0 < 1.0e-5 and err_local_v4 < 1.0e-5,
		"Bone-pin runtime test: set_pinned_vertices() after bone movement preserves rest-pose local offsets (err0=%.6f, err4=%.6f)" % [err_local_v0, err_local_v4]
	)

	# Step once on GPU and confirm both pinned vertices land on the moved bone targets (not snapped back to rest world origin)
	c_pin._step_once(1.0 / 60.0)
	await process_frame
	await process_frame
	var expected_world_v0: Vector3 = bone_moved_xform * expected_local_v0
	var expected_world_v4: Vector3 = bone_moved_xform * expected_local_v4
	var gpu_v0 := _read_cloth_pos_tex_vertex(c_pin, 0)
	var gpu_v4 := _read_cloth_pos_tex_vertex(c_pin, 4)
	if is_finite(gpu_v0.x) and is_finite(gpu_v4.x):
		var gpu_err0 := gpu_v0.distance_to(expected_world_v0)
		var gpu_err4 := gpu_v4.distance_to(expected_world_v4)
		_check(
			gpu_err0 < 1.0e-3 and gpu_err4 < 1.0e-3,
			"Bone-pin runtime test: GPU pinned vertices track moved bone targets accurately (err0=%.5f m, err4=%.5f m)" % [gpu_err0, gpu_err4]
		)
	else:
		_check(false, "Bone-pin runtime test: failed to read back Texture2DRD position image")

	c_pin.queue_free()
	mi_pin.queue_free()
	pin_bone.queue_free()
	mesh_a.queue_free()
	mesh_b.queue_free()
	await process_frame

	# 3e4. Rebinding when mesh_a owns a user-provided ShaderMaterial (_owns_material_override == false)
	var user_smat := ShaderMaterial.new()
	user_smat.shader = load("res://addons/tinynedo/shaders/cloth_surface.gdshader")
	var orig_aabb_u1 := AABB(Vector3(-0.3, -0.3, -0.3), Vector3(0.6, 0.6, 0.6))
	var mi_u1 := MeshInstance3D.new()
	mi_u1.mesh = _MeshBuilder.create_drape_mesh(4, 4, 0.5, 0.5, 0.5)
	mi_u1.material_override = user_smat
	mi_u1.custom_aabb = orig_aabb_u1
	root_n.add_child(mi_u1)
	var mi_u2 := MeshInstance3D.new()
	mi_u2.mesh = _MeshBuilder.create_drape_mesh(4, 4, 0.5, 0.5, 0.5)
	root_n.add_child(mi_u2)
	var c_u := _Cloth.new()
	c_u.auto_initialize = false
	c_u.paused = true
	c_u.target_mesh_instance = mi_u1
	root_n.add_child(c_u)
	_check(c_u.initialize_solver(), "User-ShaderMaterial rebind test: initializes on mi_u1")
	c_u.target_mesh_instance = mi_u2
	_check(c_u.initialize_solver(), "User-ShaderMaterial rebind test: re-initializes on mi_u2")
	_check(
		mi_u1.material_override == user_smat and mi_u1.custom_aabb == orig_aabb_u1 and user_smat.get_shader_parameter("cloth_pose_version") == 0,
		"User-ShaderMaterial rebind test: mi_u1 keeps user ShaderMaterial (deform disabled) and restores custom_aabb"
	)
	_check(
		mi_u2.material_override == c_u.get_cloth_material() and mi_u2.material_override != user_smat and c_u.get_cloth_material().get_shader_parameter("cloth_pose_version") > 0,
		"User-ShaderMaterial rebind test: mi_u2 gets its own active cloth ShaderMaterial"
	)
	c_u.queue_free()
	mi_u1.queue_free()
	mi_u2.queue_free()
	await process_frame

	# 3e5. PinMode.NONE at init + moved bone -> set_pinned_vertices(), runtime bone assignment, bone swap, detach/reattach, and freed bone
	var bone_none := Node3D.new()
	bone_none.position = Vector3(0.0, 1.0, 0.0)
	root_n.add_child(bone_none)
	var mi_none := MeshInstance3D.new()
	mi_none.mesh = _MeshBuilder.create_drape_mesh(4, 4, 0.6, 0.6, 1.2)
	root_n.add_child(mi_none)
	var c_none := _Cloth.new()
	c_none.auto_initialize = false
	c_none.paused = true
	c_none.target_mesh_instance = mi_none
	c_none.pin_mode = _Cloth.PinMode.NONE
	c_none.pin_bone_attachment = bone_none
	root_n.add_child(c_none)
	_check(c_none.initialize_solver(), "PinMode.NONE bone test: initializes cleanly")
	var none_rest_inv := bone_none.global_transform.affine_inverse()
	var none_v0_rest := Vector3(c_none._topo["positions"][0], c_none._topo["positions"][1], c_none._topo["positions"][2])
	bone_none.position = Vector3(4.0, 2.0, -1.0)
	bone_none.rotation = Vector3(0.0, 0.8, 0.0)
	c_none.set_pinned_vertices(PackedInt32Array([0]))
	c_none._step_once(1.0 / 60.0)
	await process_frame
	await process_frame
	var exp_none_v0: Vector3 = bone_none.global_transform * (none_rest_inv * none_v0_rest)
	var gpu_none_v0 := _read_cloth_pos_tex_vertex(c_none, 0)
	var err_none := gpu_none_v0.distance_to(exp_none_v0) if is_finite(gpu_none_v0.x) else INF
	_check(err_none < 1.0e-3, "PinMode.NONE bone test: set_pinned_vertices() after bone move uses rest transform (err=%.5f m)" % err_none)

	# Detaching to null and re-attaching the moved same bone preserves its rest inverse transform
	c_none.pin_bone_attachment = null
	_check(c_none._pin_offsets.is_empty(), "Bone detach to null clears _pin_offsets")
	c_none.pin_bone_attachment = bone_none
	var err_reattach := (c_none._pin_offsets[0]["local"] as Vector3).distance_to(none_rest_inv * none_v0_rest)
	_check(c_none._pin_offsets.size() == 1 and err_reattach < 1.0e-5, "Re-attaching moved bone preserves original rest-pose local offset (err=%.6f)" % err_reattach)

	# Swapping to a different bone at runtime rebuilds offsets relative to the new bone (no teleport)
	var bone_swap := Node3D.new()
	bone_swap.position = Vector3(5.0, 1.0, 0.0)
	root_n.add_child(bone_swap)
	c_none.pin_bone_attachment = bone_swap
	var swap_expected_local: Vector3 = bone_swap.global_transform.affine_inverse() * none_v0_rest
	var err_swap := (c_none._pin_offsets[0]["local"] as Vector3).distance_to(swap_expected_local)
	_check(c_none._pin_offsets.size() == 1 and err_swap < 1.0e-5, "Runtime bone swap rebuilds offsets for new bone without stale offset teleport (err=%.6f)" % err_swap)

	# Assigning pin_bone_attachment at runtime when it was null at initialize_solver() works immediately
	var bone_late := Node3D.new()
	bone_late.position = Vector3(0.0, 1.0, 0.0)
	root_n.add_child(bone_late)
	var mi_late := MeshInstance3D.new()
	mi_late.mesh = _MeshBuilder.create_drape_mesh(4, 4, 0.6, 0.6, 1.0)
	root_n.add_child(mi_late)
	var c_late := _Cloth.new()
	c_late.auto_initialize = false
	c_late.paused = true
	c_late.target_mesh_instance = mi_late
	c_late.pin_mode = _Cloth.PinMode.CUSTOM_INDICES
	c_late.pinned_vertex_indices = PackedInt32Array([0])
	c_late.pin_bone_attachment = null
	root_n.add_child(c_late)
	c_late.initialize_solver()
	var late_v0_rest := Vector3(c_late._topo["positions"][0], c_late._topo["positions"][1], c_late._topo["positions"][2])
	c_late.pin_bone_attachment = bone_late
	bone_late.position = Vector3(3.0, 1.0, 0.0)
	c_late._step_once(1.0 / 60.0)
	await process_frame
	await process_frame
	var gpu_late_v0 := _read_cloth_pos_tex_vertex(c_late, 0)
	var err_late := gpu_late_v0.distance_to(late_v0_rest + Vector3(3.0, 0.0, 0.0)) if is_finite(gpu_late_v0.x) else INF
	_check(err_late < 1.0e-3, "Runtime pin_bone_attachment assignment after null-init tracks bone immediately (err=%.5f m)" % err_late)

	# Freeing the assigned bone and assigning null/new bone must not error
	bone_late.free()
	c_late.pin_bone_attachment = null
	_check(c_late._pin_offsets.is_empty(), "Clearing freed pin_bone_attachment handles freed instance cleanly")

	c_none.queue_free()
	mi_none.queue_free()
	bone_none.queue_free()
	bone_swap.queue_free()
	c_late.queue_free()
	mi_late.queue_free()
	await process_frame

	# 3e6. Degenerate zero-size sphere/box colliders are skipped & hidden-then-shown collider has no velocity spike
	var s_zero := CollisionShape3D.new()
	var sh_zero := SphereShape3D.new(); sh_zero.radius = 0.0
	s_zero.shape = sh_zero
	root_n.add_child(s_zero)
	var s_real := CollisionShape3D.new()
	s_real.position = Vector3(0.0, 0.3, 0.0)
	var sh_real := SphereShape3D.new(); sh_real.radius = 0.25
	s_real.shape = sh_real
	root_n.add_child(s_real)
	var b_zero := CollisionShape3D.new()
	var bh_zero := BoxShape3D.new(); bh_zero.size = Vector3(0.0, 0.4, 0.4)
	b_zero.shape = bh_zero
	root_n.add_child(b_zero)
	var b_real := CollisionShape3D.new()
	b_real.position = Vector3(0.0, 0.2, 0.0)
	var bh_real := BoxShape3D.new(); bh_real.size = Vector3(0.4, 0.3, 0.4)
	b_real.shape = bh_real
	root_n.add_child(b_real)

	var c_deg := _Cloth.new()
	c_deg.auto_initialize = false
	c_deg.colliders.assign([s_zero, s_real, b_zero, b_real])
	root_n.add_child(c_deg)
	var g_deg := c_deg._gather_colliders(1.0 / 60.0)
	_check(
		is_equal_approx(float(g_deg["sphere_r"]), 0.25) and (g_deg["capsules"] as Array).is_empty() and bool(g_deg["box_active"]),
		"Degenerate zero-size sphere/box colliders skipped so valid colliders keep primary slots"
	)
	# Hide s_real while moving it 10 m, then show again -> velocity must start at zero (no stale spike)
	s_real.visible = false
	c_deg._gather_colliders(1.0 / 60.0)
	s_real.position = Vector3(10.0, 0.3, 0.0)
	s_real.visible = true
	var g_reshow := c_deg._gather_colliders(1.0 / 60.0)
	_check((g_reshow["sphere_vel"] as Vector3).length() < 1.0e-5, "Hidden-then-shown collider velocity resets cleanly (no stale teleport spike)")
	c_deg.queue_free()
	s_zero.queue_free()
	s_real.queue_free()
	b_zero.queue_free()
	b_real.queue_free()
	await process_frame

	# 3f. CapeMesh outward lighting from -Z key light (regression test for inside-out normal bug)
	var env := WorldEnvironment.new()
	var e := Environment.new()
	e.background_mode = Environment.BG_COLOR
	e.background_color = Color(0.0, 0.0, 0.0)
	e.ambient_light_source = Environment.AMBIENT_SOURCE_DISABLED
	env.environment = e
	root_n.add_child(env)

	var light := DirectionalLight3D.new()
	light.position = Vector3(0.0, 1.0, -3.0)
	light.light_energy = 2.0
	root_n.add_child(light)
	light.look_at(Vector3(0.0, 1.0, 0.0), Vector3.UP)

	var cam := Camera3D.new()
	cam.position = Vector3(0.0, 0.9, -2.2)
	root_n.add_child(cam)
	cam.look_at(Vector3(0.0, 0.9, -0.175), Vector3.UP)
	cam.current = true

	var mi_cape := MeshInstance3D.new()
	mi_cape.mesh = _MeshBuilder.create_cape_mesh(8, 8, 0.76, 1.12)
	root_n.add_child(mi_cape)
	var c_cape := _Cloth.new()
	c_cape.auto_initialize = false
	c_cape.paused = true
	c_cape.target_mesh_instance = mi_cape
	root_n.add_child(c_cape)
	c_cape.initialize_solver()
	await process_frame
	await process_frame
	var cape_img := get_root().get_texture().get_image()
	var cape_px := cape_img.get_pixel(cape_img.get_width() / 2, cape_img.get_height() / 2)
	_check(cape_px.r > 0.35, "Cape back face is properly illuminated by -Z key light (R=%.3f)" % cape_px.r)

	# 3g. Negative-scale MeshInstance3D lighting with world_vertex_coords
	mi_cape.scale = Vector3(-1.0, 1.0, 1.0)
	c_cape.initialize_solver()
	await process_frame
	await process_frame
	var neg_img := get_root().get_texture().get_image()
	var neg_px := neg_img.get_pixel(neg_img.get_width() / 2, neg_img.get_height() / 2)
	_check(neg_px.r > 0.35, "Negatively scaled MeshInstance3D (-1,1,1) is properly illuminated (R=%.3f)" % neg_px.r)
	# Remove the earlier test bodies before dropping the demo sphere into the same physics space.
	root_n.queue_free()
	await process_frame

	# 3h. Demo scene with animated and dynamic colliders.
	var demo_packed := load("res://demo/cape_demo.tscn") as PackedScene
	var demo := demo_packed.instantiate()
	get_root().add_child(demo)
	await process_frame
	for _df in 4:
		await process_frame
	_check(demo.cloth_node.get_vertex_count() == 1015 and demo.cloth_node.is_v3_active(), "Demo Cape scene runs v3 with 1,015 verts")
	demo._load_demo_scene(demo.DemoScene.SPHERE_DRAPE)
	var drop_height: float = demo.sphere_collider_node.position.y
	for tick in 30:
		await physics_frame
	_check(drop_height > 0.29 and absf(demo.sphere_collider_node.position.y - 0.24) < 0.01, "Jolt sphere settles on the floor at its radius")
	await process_frame
	demo._btn_stride.pressed.emit()
	await process_frame
	_check(not demo.cloth_node._sphere_spin_enabled and demo.sphere_collider_node.angular_velocity.is_zero_approx(), "Demo Sphere Drape Motion OFF disables GPU sphere spin")
	demo._btn_stride.pressed.emit()
	await process_frame
	_check(demo.cloth_node._sphere_spin_enabled and demo.sphere_collider_node.angular_velocity.y > 1.0, "Demo Sphere Drape Motion ON re-enables GPU sphere spin")
	demo._load_demo_scene(demo.DemoScene.BOX_DRAPE)
	await process_frame
	await process_frame
	_check(demo.cloth_node.get_vertex_count() == 1089 and demo.cloth_node.box_collider == demo.box_collider_node, "Demo Box Drape scene switches cleanly with 1,089 verts")

	demo.queue_free()
	await process_frame
	await process_frame


# ============================================================================
# 4. Official tinyNeDO Conformance Runner (TNPK Packs -> TNPK Results)
# ============================================================================

func _run_conformance_scenes(out_root: String, is_rerun: bool, tag: String) -> void:
	print("\n--- [4] Official Conformance Suite (5 Cloth Scenes vs f16 Goldens) ---")
	var proj_root := ProjectSettings.globalize_path("res://")
	var repo_root := proj_root.path_join("../..").simplify_path()
	var pack_dir := repo_root.path_join("conformance/out/packs")
	var base_out_dir: String
	if not out_root.is_empty():
		base_out_dir = out_root if out_root.is_absolute_path() else repo_root.path_join(out_root).simplify_path()
	elif is_rerun:
		base_out_dir = repo_root.path_join("conformance/out/rerun")
	else:
		base_out_dir = repo_root.path_join("conformance/out/results")
	var suffix := ("-" + tag) if not tag.is_empty() else ""
	var out_dir := base_out_dir.path_join("godot-f16" + suffix)
	DirAccess.make_dir_recursive_absolute(out_dir)

	var weight_bytes := FileAccess.get_file_as_bytes(_Cloth.WEIGHTS_V3)
	var scenes := ["cloth_hang", "cloth_sphere", "cloth_capsule", "cloth_pin_drag", "cloth_two_layer"]

	var rd := RenderingServer.create_local_rendering_device()
	var dev_name := rd.get_device_name()

	for sid in scenes:
		var pack_path := pack_dir.path_join(sid + ".tnpk")
		if not FileAccess.file_exists(pack_path):
			_check(false, "Missing scene pack: %s (run `node conformance/pack_scenes.mjs`)" % pack_path)
			continue

		var t0 := Time.get_ticks_msec()
		var pack_bytes := FileAccess.get_file_as_bytes(pack_path)
		var pack := _decode_tnpk(pack_bytes)
		var topo := _topo_from_pack(pack)

		# Kernel forward & gradient tests
		var ks := _Solver.new()
		var ok := ks.initialize(rd, topo, weight_bytes, "res://addons/tinynedo/shaders", false, false)
		_check(ok and ks.is_v3, "Conformance %s: v3 solver initialized" % sid)

		var ls_arr: PackedFloat32Array = pack["k.log_scale_in"]
		var ls_vec := Vector3(ls_arr[0], ls_arr[1], ls_arr[2])
		var fwd := ks.run_nedo_forward_only_sync(pack["k.grad_in"], pack["k.last_grad"], pack["k.last_update"], ls_vec)
		var ls2_arr: PackedFloat32Array = pack["k2.log_scale_in"]
		var ls2_vec := Vector3(ls2_arr[0], ls2_arr[1], ls2_arr[2])
		var fwd2 := ks.run_nedo_forward_only_sync(pack["k2.grad_in"], pack["k2.last_grad"], pack["k2.last_update"], ls2_vec)

		var step_cfg := _pack_step_config(pack, topo)
		var cap1_bytes := _capsules_bytes_for_frame(pack, 1)
		var vel_grad := PackedFloat32Array()
		vel_grad.resize(ks.num_verts * 4)
		vel_grad.fill(0.0)
		var pinned_arr: PackedFloat32Array = pack["m.pinned"]
		for i in ks.num_verts:
			vel_grad[i * 4 + 3] = pinned_arr[i]
		var grad_out := ks.run_physics_grad_only_sync(
			pack["k.pos_perturbed"], vel_grad, step_cfg["sim_bytes"], cap1_bytes, false, false
		)
		ks.dispose()

		# Full trajectory
		var ts := _Solver.new()
		ts.initialize(rd, topo, weight_bytes, "res://addons/tinynedo/shaders", false, false)
		var frames_u32: PackedInt32Array = pack["t.frames"]
		var n_frames := frames_u32[0]
		var checkpoints: PackedInt32Array = pack["t.checkpoints"]
		var traj_pos := PackedFloat32Array()
		traj_pos.resize(checkpoints.size() * ts.num_verts * 3)
		var cp_idx := 0
		for frame in range(1, n_frames + 1):
			var cap_b := _capsules_bytes_for_frame(pack, frame)
			var pin_b := _pin_targets_bytes_for_frame(pack, frame)
			ts.step_local_sync(
				step_cfg["sim_bytes"], step_cfg["dat_bytes"], cap_b, pin_b,
				int(step_cfg["substeps"]), int(step_cfg["iterations"]),
				true, bool(step_cfg["enable_ee"]), 4
			)
			if cp_idx < checkpoints.size() and checkpoints[cp_idx] == frame:
				var p := ts.read_positions_sync()
				var base := cp_idx * ts.num_verts * 3
				for i in ts.num_verts:
					traj_pos[base + i * 3 + 0] = p[i * 4 + 0]
					traj_pos[base + i * 3 + 1] = p[i * 4 + 1]
					traj_pos[base + i * 3 + 2] = p[i * 4 + 2]
				cp_idx += 1
		ts.dispose()

		var fwd_ls_raw: PackedFloat32Array = fwd["log_scale"]
		var fwd2_ls_raw: PackedFloat32Array = fwd2["log_scale"]
		var fwd_ls := PackedFloat32Array([fwd_ls_raw[4], fwd_ls_raw[5], fwd_ls_raw[6]])
		var fwd2_ls := PackedFloat32Array([fwd2_ls_raw[4], fwd2_ls_raw[5], fwd2_ls_raw[6]])

		var records := {
			"meta.backend": [2, "godot".to_utf8_buffer()],
			"meta.variant": [2, "f16".to_utf8_buffer()],
			"meta.device": [2, dev_name.to_utf8_buffer()],
			"meta.weights": [2, "f16".to_utf8_buffer()],
			"meta.pack_fnv1a64": [1, _fnv1a64_words(pack_bytes)],
			"fwd.update": [0, fwd["update"]],
			"fwd.log_scale": [0, fwd_ls],
			"fwd2.update": [0, fwd2["update"]],
			"fwd2.log_scale": [0, fwd2_ls],
			"grad.grad": [0, grad_out],
			"traj.checkpoints": [1, checkpoints],
			"traj.pos": [0, traj_pos],
		}
		var out_path := out_dir.path_join(sid + ".tnpk")
		var fa := FileAccess.open(out_path, FileAccess.WRITE)
		if fa == null:
			_check(false, "Conformance %s: failed to open %s for writing" % [sid, out_path])
			continue
		fa.store_buffer(_encode_tnpk(records))
		fa.close()
		var mode_label := " [rerun]" if is_rerun and out_root.is_empty() else ""
		print("[CONFORMANCE] godot-f16%s%s %-16s %.2f s" % [suffix, mode_label, sid, float(Time.get_ticks_msec() - t0) / 1000.0])

	rd.free()


func _topo_from_pack(pack: Dictionary) -> Dictionary:
	var positions: PackedFloat32Array = pack["m.positions"]
	var faces: PackedInt32Array = pack["m.faces"]
	var hinges: PackedInt32Array = pack["m.hinges"]
	var edges: PackedInt32Array = pack["m.edges"]
	var cluster_inv: PackedFloat32Array = pack["m.cluster_inv_size"]
	var super_inv: PackedFloat32Array = pack["m.super_inv_size"]
	var rest_excl: PackedFloat32Array = pack["m.rest_excl_r2"]
	return {
		"num_verts": positions.size() / 4,
		"num_faces": faces.size() / 4,
		"num_hinges": hinges.size() / 4,
		"num_edges": edges.size() / 2,
		"positions": positions,
		"rest_pos": pack["m.rest_pos"],
		"rest_excl_r2": rest_excl[0],
		"pinned": pack["m.pinned"],
		"faces": faces,
		"face_dm_inv": pack["m.face_dm_inv"],
		"face_area": pack["m.face_area"],
		"hinges": hinges,
		"hinge_weight": pack["m.hinge_weight"],
		"edges": edges,
		"csr_row_ptr": pack["m.csr_row_ptr"],
		"csr_neighbors": pack["m.csr_neighbors"],
		"num_clusters": cluster_inv.size(),
		"cluster_id": pack["m.cluster_id"],
		"cluster_inv_size": cluster_inv,
		"coarse_row_ptr": pack["m.coarse_row_ptr"],
		"coarse_neighbors": pack["m.coarse_neighbors"],
		"num_supers": super_inv.size(),
		"super_id": pack["m.super_id"],
		"super_inv_size": super_inv,
		"super_row_ptr": pack["m.super_row_ptr"],
		"super_neighbors": pack["m.super_neighbors"],
		"normal_sign": 1.0,
	}


func _pack_step_config(pack: Dictionary, topo: Dictionary) -> Dictionary:
	var substeps: int = (pack["p.substeps"] as PackedInt32Array)[0]
	var iterations: int = (pack["p.iterations"] as PackedInt32Array)[0]
	var frame_dt: float = (pack["p.dt"] as PackedFloat32Array)[0]
	var sub_dt := frame_dt / float(substeps)
	var sp: PackedFloat32Array = pack["p.sphere"]
	var sv: PackedFloat32Array = pack["p.sphere_vel"]
	var wind: PackedFloat32Array = pack["p.wind"]
	var ee_en: bool = ((pack["p.ee_enabled"] as PackedInt32Array)[0] != 0) and (int(topo["num_edges"]) > 0)
	var n_caps: int = (pack["p.capsules"] as PackedFloat32Array).size() / 12 if pack.has("p.capsules") else 0
	var use_pins: bool = pack.has("t.pin_vel")
	var query_r: float = (pack["p.query_radius"] as PackedFloat32Array)[0]

	var sim_bytes := _Solver.pack_sim_params_bytes({
		"num_verts": topo["num_verts"], "num_faces": topo["num_faces"],
		"num_hinges": topo["num_hinges"], "num_edges": topo["num_edges"],
		"dt": sub_dt,
		"gravity": (pack["p.gravity"] as PackedFloat32Array)[0],
		"damping": (pack["p.damping"] as PackedFloat32Array)[0],
		"mu": (pack["p.mu"] as PackedFloat32Array)[0],
		"ka": (pack["p.ka"] as PackedFloat32Array)[0],
		"contact_r": (pack["p.contact_r"] as PackedFloat32Array)[0],
		"contact_k": (pack["p.contact_k"] as PackedFloat32Array)[0],
		"friction": (pack["p.friction"] as PackedFloat32Array)[0],
		"friction_eps": 0.01,
		"query_radius": query_r,
		"curv_thresh": 0.0,
		"pull_target": Vector3.ZERO, "pull_stiffness": 0.0, "pull_vertex": 0xffffffff,
		"rest_excl_r2": topo["rest_excl_r2"],
		"sphere_pos": Vector3(sp[0], sp[1], sp[2]), "sphere_r": sp[3],
		"sphere_vel": Vector3(sv[0], sv[1], sv[2]),
		"sdf_stiffness": (pack["p.sdf_k"] as PackedFloat32Array)[0],
		"box_pos": Vector3(0.0, -10.0, 0.0), "box_active": false,
		"box_half": Vector3(0.1, 0.1, 0.1), "pinch_radius": 0.12,
		"enable_ee": ee_en, "num_capsules": n_caps, "use_pin_targets": use_pins,
		"wind": Vector3(wind[0], wind[1], wind[2]),
		"wind_drag": (pack["p.wind_drag"] as PackedFloat32Array)[0],
		"warp_scale": (pack["p.warp_scale"] as PackedFloat32Array)[0],
		"weft_scale": (pack["p.weft_scale"] as PackedFloat32Array)[0],
		"wind_lift": (pack["p.wind_lift"] as PackedFloat32Array)[0],
		"floor_y": (pack["p.floor_y"] as PackedFloat32Array)[0],
	})
	var dat_bytes := _Solver.pack_dat_params_bytes({
		"num_verts": topo["num_verts"], "num_faces": topo["num_faces"],
		"dt": sub_dt, "gamma": 0.85, "query_radius": query_r,
		"sphere_r": sp[3], "floor_y": (pack["p.floor_y"] as PackedFloat32Array)[0],
		"num_capsules": n_caps, "sphere_pos": Vector3(sp[0], sp[1], sp[2]),
		"box_pos": Vector3(0.0, -10.0, 0.0), "box_active": false,
	})
	return {
		"sim_bytes": sim_bytes, "dat_bytes": dat_bytes,
		"substeps": substeps, "iterations": iterations, "enable_ee": ee_en,
	}


func _capsules_bytes_for_frame(pack: Dictionary, frame: int) -> PackedByteArray:
	if not pack.has("p.capsules"):
		return _Solver.pack_capsule_set_bytes([])
	var c0: PackedFloat32Array = pack["p.capsules"]
	var dt: float = (pack["p.dt"] as PackedFloat32Array)[0]
	var t := float(frame - 1) * dt
	var caps: Array = []
	for idx in range(0, c0.size(), 12):
		var v := Vector3(c0[idx + 8], c0[idx + 9], c0[idx + 10])
		var a := Vector3(c0[idx + 0] + v.x * t, c0[idx + 1] + v.y * t, c0[idx + 2] + v.z * t)
		var b := Vector3(c0[idx + 4] + v.x * t, c0[idx + 5] + v.y * t, c0[idx + 6] + v.z * t)
		caps.append({"a": a, "b": b, "radius": c0[idx + 3], "vel": v})
	return _Solver.pack_capsule_set_bytes(caps)


func _pin_targets_bytes_for_frame(pack: Dictionary, frame: int) -> PackedByteArray:
	if not pack.has("t.pin_vel"):
		return PackedByteArray()
	var rest_pos: PackedFloat32Array = pack["m.rest_pos"]
	var pinned: PackedFloat32Array = pack["m.pinned"]
	var pin_vel: PackedFloat32Array = pack["t.pin_vel"]
	var dt: float = (pack["p.dt"] as PackedFloat32Array)[0]
	var t := float(frame) * dt
	var out := PackedFloat32Array()
	out.resize(pinned.size() * 4)
	out.fill(0.0)
	for i in pinned.size():
		if pinned[i] <= 0.5:
			continue
		var o := i * 4
		out[o + 0] = rest_pos[o + 0] + pin_vel[0] * t
		out[o + 1] = rest_pos[o + 1] + pin_vel[1] * t
		out[o + 2] = rest_pos[o + 2] + pin_vel[2] * t
		out[o + 3] = 1.0
	return out.to_byte_array()


# ============================================================================
# Minimal TNPK Codec (mirrors `conformance/lib/tnpk.mjs`)
# ============================================================================

func _pad4(n: int) -> int:
	return (n + 3) & ~3


func _decode_tnpk(bytes: PackedByteArray) -> Dictionary:
	var out := {}
	if bytes.size() < 12 or bytes.slice(0, 4).get_string_from_ascii() != "TNPK":
		push_error("TNPK: bad magic")
		return out
	var count := bytes.decode_u32(8)
	var off := 12
	for _r in count:
		var name_len := bytes.decode_u32(off); off += 4
		var rec_name := bytes.slice(off, off + name_len).get_string_from_utf8()
		off += _pad4(name_len)
		var dtype := bytes.decode_u32(off); off += 4
		var elem_count := bytes.decode_u32(off); off += 4
		var byte_len := elem_count * (1 if dtype == 2 else 4)
		var slice := bytes.slice(off, off + byte_len)
		off += _pad4(byte_len)
		if dtype == 0:
			out[rec_name] = slice.to_float32_array()
		elif dtype == 1:
			out[rec_name] = slice.to_int32_array()
		else:
			out[rec_name] = slice
	return out


func _encode_tnpk(records: Dictionary) -> PackedByteArray:
	var parts: Array = []
	var total := 12
	for rec_name in records.keys():
		var pair: Array = records[rec_name]
		var dtype: int = pair[0]
		var data_bytes: PackedByteArray
		var elem_count: int
		if dtype == 0:
			var arr: PackedFloat32Array = pair[1]
			data_bytes = arr.to_byte_array()
			elem_count = arr.size()
		elif dtype == 1:
			var arr: PackedInt32Array = pair[1]
			data_bytes = arr.to_byte_array()
			elem_count = arr.size()
		else:
			data_bytes = pair[1]
			elem_count = data_bytes.size()
		var name_bytes: PackedByteArray = (rec_name as String).to_utf8_buffer()
		parts.append([name_bytes, dtype, elem_count, data_bytes])
		total += 4 + _pad4(name_bytes.size()) + 8 + _pad4(data_bytes.size())

	var out := PackedByteArray()
	out.resize(total)
	out.fill(0)
	out[0] = 84; out[1] = 78; out[2] = 80; out[3] = 75 # "TNPK"
	out.encode_u32(4, 1)
	out.encode_u32(8, parts.size())
	var off := 12
	for p in parts:
		var nb: PackedByteArray = p[0]
		var db: PackedByteArray = p[3]
		out.encode_u32(off, nb.size()); off += 4
		for k in nb.size():
			out[off + k] = nb[k]
		off += _pad4(nb.size())
		out.encode_u32(off, int(p[1])); off += 4
		out.encode_u32(off, int(p[2])); off += 4
		for k in db.size():
			out[off + k] = db[k]
		off += _pad4(db.size())
	return out


func _read_cloth_pos_tex_vertex(cloth_node, vertex_idx: int) -> Vector3:
	var rd := RenderingServer.get_rendering_device()
	var solver = cloth_node.get_solver()
	if rd == null or solver == null:
		return Vector3(NAN, NAN, NAN)
	var rid: RID = solver.get_position_texture_rid()
	if not rid.is_valid():
		return Vector3(NAN, NAN, NAN)
	var raw := rd.texture_get_data(rid, 0)
	var f := raw.to_float32_array()
	var off := vertex_idx * 4
	if off + 2 >= f.size():
		return Vector3(NAN, NAN, NAN)
	return Vector3(f[off + 0], f[off + 1], f[off + 2])


func _fnv1a64_words(bytes: PackedByteArray) -> PackedInt32Array:
	# 64-bit unsigned FNV-1a split into 32-bit limbs to avoid GDScript signed int64 overflow
	var lo: int = 0x84222325
	var hi: int = 0xcbf29ce4
	const PRIME_LO := 0x000001b3
	const PRIME_HI := 0x00000100
	for b in bytes:
		lo = (lo ^ b) & 0xffffffff
		var a0 := lo & 0xffff
		var a1 := (lo >> 16) & 0xffff
		var p0 := PRIME_LO & 0xffff
		var low_part := a0 * p0
		var mid_part := a1 * p0 + (low_part >> 16)
		var new_lo := (low_part & 0xffff) | ((mid_part & 0xffff) << 16)
		var carry := mid_part >> 16
		var new_hi := (hi * PRIME_LO + lo * PRIME_HI + carry) & 0xffffffff
		lo = new_lo
		hi = new_hi
	var out := PackedByteArray()
	out.resize(8)
	out.encode_u32(0, lo)
	out.encode_u32(4, hi)
	return out.to_int32_array()
