extends Node3D
## Runnable Godot 4 demo matching `examples/three/index.html` and the tinyNeDO
## WebGPU sandbox:
##   1. Hero Cape — bone-pinned crimson cape, 7 dynamic capsule colliders, wind & anisotropy
##   2. Sphere Drape — silk sheet draping over a spinning metallic sphere collider
##   3. Box Drape — linen cloth draping over a tilted oriented rigid box collider
## All physics, Planar-DAT contact safety, smooth normals, and vertex deformation
## run 100% on-GPU via Godot 4 Forward+ RenderingDevice + Texture2DRD. (Apache-2.0)

const _ClothScript := preload("res://addons/tinynedo/tiny_nedo_cloth.gd")
const _MeshBuilder := preload("res://addons/tinynedo/tiny_nedo_mesh_builder.gd")

enum DemoScene {
	CAPE = 0,
	SPHERE_DRAPE = 1,
	BOX_DRAPE = 2,
}

@onready var camera: Camera3D = $OrbitCamera
@onready var cloth_mesh_instance: MeshInstance3D = $ClothMesh
@onready var cloth_node: _ClothScript = $TinyNedoCloth
@onready var rig_root: Node3D = $HeroRig
@onready var torso_group: Node3D = $HeroRig/TorsoGroup
@onready var left_leg: Node3D = $HeroRig/LeftLeg
@onready var right_leg: Node3D = $HeroRig/RightLeg
@onready var sphere_collider_node: RigidBody3D = $SphereCollider
@onready var box_collider_node: StaticBody3D = $BoxCollider

var _active_scene: DemoScene = DemoScene.CAPE
var _active_preset: int = _ClothScript.FabricPreset.SILK
var _stride_enabled: bool = true
var _wind_speed: float = 3.4
var _sim_time: float = 0.0
var _capsule_bodies: Array[Node3D] = []

var _hud_fps: Label
var _hud_stats: Label
var _hud_wind_val: Label
var _hud_iter_val: Label
var _btn_stride: Button
var _scene_buttons: Array[Button] = []
var _preset_buttons: Array[Button] = []
var _btn_style_normal: StyleBoxFlat
var _btn_style_active: StyleBoxFlat


func _ready() -> void:
	($KeyLight as DirectionalLight3D).look_at(Vector3(0.0, 0.8, 0.0), Vector3.UP)
	($RimLight as DirectionalLight3D).look_at(Vector3(0.0, 0.8, 0.0), Vector3.UP)
	_setup_studio_floor()
	_setup_rig_capsules()
	_build_hud()
	_load_demo_scene(DemoScene.CAPE)


func _setup_studio_floor() -> void:
	var floor_mesh := $FloorMesh as MeshInstance3D
	if floor_mesh != null:
		var mat := StandardMaterial3D.new()
		mat.albedo_color = Color(0.085, 0.105, 0.145)
		mat.roughness = 0.72
		mat.metallic = 0.15
		floor_mesh.material_override = mat


func _setup_rig_capsules() -> void:
	var cap_mat := StandardMaterial3D.new()
	cap_mat.albedo_color = Color(0.58, 0.64, 0.72)
	cap_mat.roughness = 0.28
	cap_mat.metallic = 0.78

	_capsule_bodies.clear()
	var torso_body := _make_animatable_body(torso_group, "TorsoBody")
	_add_capsule_part(torso_body, "TorsoCap", Vector3(0.0, 0.19, 0.0), Vector3.ZERO, 0.162, 0.664, cap_mat)
	_add_capsule_part(torso_body, "ShoulderCap", Vector3(0.0, 0.36, 0.0), Vector3(0.0, 0.0, PI * 0.5), 0.085, 0.53, cap_mat)
	_add_sphere_part(torso_body, "HeadCap", Vector3(0.0, 0.56, 0.02), 0.125, cap_mat)

	var left_leg_body := _make_animatable_body(left_leg, "LeftLegBody")
	_add_capsule_part(left_leg_body, "LeftThighCap", Vector3(0.0, -0.22, 0.0), Vector3.ZERO, 0.088, 0.516, cap_mat)
	_add_capsule_part(left_leg_body, "LeftShinCap", Vector3(0.0, -0.62, 0.0), Vector3.ZERO, 0.075, 0.49, cap_mat)

	var right_leg_body := _make_animatable_body(right_leg, "RightLegBody")
	_add_capsule_part(right_leg_body, "RightThighCap", Vector3(0.0, -0.22, 0.0), Vector3.ZERO, 0.088, 0.516, cap_mat)
	_add_capsule_part(right_leg_body, "RightShinCap", Vector3(0.0, -0.62, 0.0), Vector3.ZERO, 0.075, 0.49, cap_mat)

	_capsule_bodies.append_array([torso_body, left_leg_body, right_leg_body])

	# Style standalone sphere & box colliders
	var sphere_vis := sphere_collider_node.get_node_or_null("MeshInstance3D") as MeshInstance3D
	if sphere_vis != null:
		var smat := StandardMaterial3D.new()
		smat.albedo_color = Color(0.75, 0.78, 0.84)
		smat.roughness = 0.22
		smat.metallic = 0.85
		sphere_vis.material_override = smat

	var box_vis := box_collider_node.get_node_or_null("MeshInstance3D") as MeshInstance3D
	if box_vis != null:
		var bmat := StandardMaterial3D.new()
		bmat.albedo_color = Color(0.45, 0.55, 0.68)
		bmat.roughness = 0.35
		bmat.metallic = 0.65
		box_vis.material_override = bmat


func _make_animatable_body(parent: Node3D, body_name: String) -> AnimatableBody3D:
	var body := AnimatableBody3D.new()
	body.name = body_name
	body.sync_to_physics = false
	parent.add_child(body)
	return body


func _add_capsule_part(parent: Node3D, part_name: String, pos: Vector3, rot: Vector3, radius: float, height: float, mat: Material) -> void:
	var cs := CollisionShape3D.new()
	cs.name = part_name
	cs.position = pos
	cs.rotation = rot
	var shape := CapsuleShape3D.new()
	shape.radius = radius
	shape.height = height
	cs.shape = shape

	var mi := MeshInstance3D.new()
	var cm := CapsuleMesh.new()
	cm.radius = radius * 0.94
	cm.height = maxf(height * 0.96, cm.radius * 2.0)
	mi.mesh = cm
	mi.material_override = mat
	cs.add_child(mi)

	parent.add_child(cs)


func _add_sphere_part(parent: Node3D, part_name: String, pos: Vector3, radius: float, mat: Material) -> void:
	var cs := CollisionShape3D.new()
	cs.name = part_name
	cs.position = pos
	var shape := SphereShape3D.new()
	shape.radius = radius
	cs.shape = shape

	var mi := MeshInstance3D.new()
	var sm := SphereMesh.new()
	sm.radius = radius * 0.94
	sm.height = radius * 1.88
	mi.mesh = sm
	mi.material_override = mat
	cs.add_child(mi)

	parent.add_child(cs)


func _reset_scene_transforms() -> void:
	_sim_time = 0.0
	rig_root.position = Vector3.ZERO
	rig_root.rotation = Vector3.ZERO
	torso_group.rotation = Vector3.ZERO
	left_leg.rotation = Vector3.ZERO
	right_leg.rotation = Vector3.ZERO
	sphere_collider_node.position = Vector3(0.0, 0.30, 0.0)
	sphere_collider_node.rotation = Vector3.ZERO
	sphere_collider_node.linear_velocity = Vector3.ZERO
	sphere_collider_node.angular_velocity = Vector3.UP * (1.4 if _stride_enabled else 0.0)
	sphere_collider_node.sleeping = false
	box_collider_node.position = Vector3(0.0, 0.22, 0.0)
	box_collider_node.rotation = Vector3(0.18, 0.45, -0.14)


func _load_demo_scene(scene_kind: DemoScene) -> void:
	_active_scene = scene_kind
	# Visibility alone does not remove a collider from the Jolt space.
	rig_root.process_mode = PROCESS_MODE_INHERIT if scene_kind == DemoScene.CAPE else PROCESS_MODE_DISABLED
	sphere_collider_node.process_mode = PROCESS_MODE_INHERIT if scene_kind == DemoScene.SPHERE_DRAPE else PROCESS_MODE_DISABLED
	box_collider_node.process_mode = PROCESS_MODE_INHERIT if scene_kind == DemoScene.BOX_DRAPE else PROCESS_MODE_DISABLED
	_reset_scene_transforms()

	cloth_node.sphere_colliders.clear()
	cloth_node.capsule_colliders.clear()
	cloth_node.colliders.clear()
	cloth_node.box_collider = null
	cloth_node.set_sphere_spin(false, 0.0)
	cloth_mesh_instance.transform = Transform3D.IDENTITY

	match scene_kind:
		DemoScene.CAPE:
			rig_root.visible = true
			sphere_collider_node.visible = false
			box_collider_node.visible = false

			cloth_mesh_instance.mesh = _MeshBuilder.create_cape_mesh(28, 34, 0.76, 1.12)
			cloth_node.target_mesh_instance = cloth_mesh_instance
			cloth_node.pin_mode = _ClothScript.PinMode.VERTEX_COLOR_RED
			cloth_node.pin_bone_attachment = torso_group
			cloth_node.capsule_colliders.assign(_capsule_bodies)
			cloth_node.fabric_preset = _ClothScript.FabricPreset.SILK
			_active_preset = _ClothScript.FabricPreset.SILK
			cloth_node.wind_velocity = Vector3(0.9, 0.15, -_wind_speed)
			cloth_node.wind_drag = 0.24
			cloth_node.wind_lift = 0.12
			cloth_node.floor_y = 0.0
			cloth_node.initialize_solver()
			_set_cloth_color(Color(0.725, 0.110, 0.110), Color(0.992, 0.643, 0.686))
			if camera.has_method("set_orbit"):
				camera.set_orbit(Vector3(0.0, 0.94, -0.22), 2.78, 2.45, 0.24)

		DemoScene.SPHERE_DRAPE:
			rig_root.visible = false
			sphere_collider_node.visible = true
			box_collider_node.visible = false

			cloth_mesh_instance.mesh = _MeshBuilder.create_drape_mesh(32, 32, 0.92, 0.92, 0.68)
			cloth_node.target_mesh_instance = cloth_mesh_instance
			cloth_node.pin_mode = _ClothScript.PinMode.NONE
			cloth_node.pin_bone_attachment = null
			cloth_node.sphere_colliders.assign([sphere_collider_node])
			cloth_node.fabric_preset = _ClothScript.FabricPreset.SILK
			_active_preset = _ClothScript.FabricPreset.SILK
			cloth_node.wind_velocity = Vector3(_wind_speed * 0.25, 0.0, 0.0)
			cloth_node.wind_drag = 0.16
			cloth_node.wind_lift = 0.08
			cloth_node.floor_y = 0.0
			cloth_node.initialize_solver()
			_set_cloth_color(Color(0.20, 0.48, 0.78), Color(0.75, 0.88, 1.0))
			if camera.has_method("set_orbit"):
				camera.set_orbit(Vector3(0.0, 0.34, 0.0), 1.95, 0.65, 0.42)

		DemoScene.BOX_DRAPE:
			rig_root.visible = false
			sphere_collider_node.visible = false
			box_collider_node.visible = true

			cloth_mesh_instance.mesh = _MeshBuilder.create_drape_mesh(32, 32, 0.96, 0.96, 0.68)
			cloth_node.target_mesh_instance = cloth_mesh_instance
			cloth_node.pin_mode = _ClothScript.PinMode.NONE
			cloth_node.pin_bone_attachment = null
			cloth_node.box_collider = box_collider_node
			cloth_node.fabric_preset = _ClothScript.FabricPreset.LINEN
			_active_preset = _ClothScript.FabricPreset.LINEN
			cloth_node.wind_velocity = Vector3(_wind_speed * 0.2, 0.0, 0.0)
			cloth_node.wind_drag = 0.16
			cloth_node.wind_lift = 0.08
			cloth_node.floor_y = 0.0
			cloth_node.initialize_solver()
			_set_cloth_color(Color(0.84, 0.40, 0.28), Color(0.98, 0.82, 0.72))
			if camera.has_method("set_orbit"):
				camera.set_orbit(Vector3(0.0, 0.30, 0.0), 2.05, 0.72, 0.44)

	_update_hud_labels()


func _set_cloth_color(albedo: Color, sheen: Color) -> void:
	var mat := cloth_node.get_cloth_material()
	if mat != null:
		mat.set_shader_parameter("albedo_color", albedo)
		mat.set_shader_parameter("sheen_color", sheen)


func _process(delta: float) -> void:
	_sim_time += delta

	if _active_scene == DemoScene.CAPE:
		if _stride_enabled:
			var phase := _sim_time * 3.2
			rig_root.position.y = absf(sin(phase)) * 0.045
			rig_root.rotation.y = sin(_sim_time * 0.65) * 0.55
			torso_group.rotation.z = sin(phase) * 0.05
			torso_group.rotation.x = 0.08 + cos(phase * 2.0) * 0.025
			left_leg.rotation.x = sin(phase) * 0.48
			right_leg.rotation.x = -sin(phase) * 0.48

		var gust := 0.85 + 0.35 * sin(_sim_time * 2.2) + 0.20 * cos(_sim_time * 3.9)
		var cross_wind := 0.45 * _wind_speed * sin(_sim_time * 1.7)
		cloth_node.wind_velocity = Vector3(cross_wind, 0.02 * _wind_speed, -_wind_speed * gust)
	elif _active_scene == DemoScene.SPHERE_DRAPE:
		# The solver uses one velocity slot for either translation or spin.
		cloth_node.set_sphere_spin(_stride_enabled and sphere_collider_node.linear_velocity.is_zero_approx(), sphere_collider_node.angular_velocity.y)
		cloth_node.wind_velocity = Vector3(_wind_speed * 0.35, 0.0, 0.0)
	elif _active_scene == DemoScene.BOX_DRAPE:
		if _stride_enabled:
			box_collider_node.rotation.y = 0.45 + sin(_sim_time * 0.9) * 0.35
		cloth_node.wind_velocity = Vector3(_wind_speed * 0.35, 0.0, 0.0)

	if _hud_fps != null:
		_hud_fps.text = "%d FPS" % Engine.get_frames_per_second()


func _build_hud() -> void:
	var canvas := CanvasLayer.new()
	add_child(canvas)

	_btn_style_normal = StyleBoxFlat.new()
	_btn_style_normal.bg_color = Color(1.0, 1.0, 1.0, 0.07)
	_btn_style_normal.border_color = Color(1.0, 1.0, 1.0, 0.15)
	_btn_style_normal.set_border_width_all(1)
	_btn_style_normal.set_corner_radius_all(6)
	_btn_style_normal.set_content_margin_all(5)

	_btn_style_active = StyleBoxFlat.new()
	_btn_style_active.bg_color = Color(0.88, 0.11, 0.28, 0.92)
	_btn_style_active.border_color = Color(0.98, 0.44, 0.52, 1.0)
	_btn_style_active.set_border_width_all(1)
	_btn_style_active.set_corner_radius_all(6)
	_btn_style_active.set_content_margin_all(5)

	var panel := PanelContainer.new()
	panel.position = Vector2(16, 16)
	panel.custom_minimum_size = Vector2(300, 0)
	var style := StyleBoxFlat.new()
	style.bg_color = Color(0.06, 0.08, 0.12, 0.82)
	style.border_color = Color(1.0, 1.0, 1.0, 0.14)
	style.set_border_width_all(1)
	style.set_corner_radius_all(10)
	style.set_content_margin_all(12)
	panel.add_theme_stylebox_override("panel", style)
	canvas.add_child(panel)

	var vbox := VBoxContainer.new()
	vbox.add_theme_constant_override("separation", 8)
	panel.add_child(vbox)

	var title := Label.new()
	title.text = "tinyNeDO   /   RTX Godot 4.8"
	title.add_theme_font_size_override("font_size", 15)
	vbox.add_child(title)

	var sub := Label.new()
	sub.text = "GPU CLOTH    ·    JOLT PHYSICS    ·    VULKAN"
	sub.add_theme_color_override("font_color", Color(0.62, 0.70, 0.82))
	sub.add_theme_font_size_override("font_size", 11)
	vbox.add_child(sub)

	# Scene buttons
	var scene_row := HBoxContainer.new()
	scene_row.add_theme_constant_override("separation", 4)
	vbox.add_child(scene_row)
	for entry in [[DemoScene.CAPE, "Cape"], [DemoScene.SPHERE_DRAPE, "Sphere"], [DemoScene.BOX_DRAPE, "Box"]]:
		var btn := Button.new()
		btn.text = entry[1]
		btn.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		var sk: DemoScene = entry[0]
		btn.pressed.connect(func() -> void: _load_demo_scene(sk))
		scene_row.add_child(btn)
		_scene_buttons.append(btn)

	# Wind slider
	var wind_row := HBoxContainer.new()
	vbox.add_child(wind_row)
	_hud_wind_val = Label.new()
	_hud_wind_val.text = "Wind: %.1f m/s" % _wind_speed
	_hud_wind_val.custom_minimum_size = Vector2(120, 0)
	wind_row.add_child(_hud_wind_val)
	var wind_slider := HSlider.new()
	wind_slider.min_value = 0.0
	wind_slider.max_value = 10.0
	wind_slider.step = 0.2
	wind_slider.value = _wind_speed
	wind_slider.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	wind_slider.value_changed.connect(func(v: float) -> void:
		_wind_speed = v
		_hud_wind_val.text = "Wind: %.1f m/s" % v
	)
	wind_row.add_child(wind_slider)

	# Iterations slider
	var iter_row := HBoxContainer.new()
	vbox.add_child(iter_row)
	_hud_iter_val = Label.new()
	_hud_iter_val.text = "V-Cycle Iters: %d" % cloth_node.iterations
	_hud_iter_val.custom_minimum_size = Vector2(120, 0)
	iter_row.add_child(_hud_iter_val)
	var iter_slider := HSlider.new()
	iter_slider.min_value = 4
	iter_slider.max_value = 16
	iter_slider.step = 1
	iter_slider.value = cloth_node.iterations
	iter_slider.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	iter_slider.value_changed.connect(func(v: float) -> void:
		cloth_node.iterations = int(v)
		_hud_iter_val.text = "V-Cycle Iters: %d" % int(v)
	)
	iter_row.add_child(iter_slider)

	# Fabric presets
	var preset_row := HBoxContainer.new()
	preset_row.add_theme_constant_override("separation", 4)
	vbox.add_child(preset_row)
	for entry in [
		[_ClothScript.FabricPreset.SILK, "Silk"],
		[_ClothScript.FabricPreset.LINEN, "Linen"],
		[_ClothScript.FabricPreset.DENIM, "Denim"],
		[_ClothScript.FabricPreset.TWILL, "Twill"],
	]:
		var btn := Button.new()
		btn.text = entry[1]
		btn.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		var fp: _ClothScript.FabricPreset = entry[0]
		btn.pressed.connect(func() -> void:
			_active_preset = fp
			cloth_node.apply_fabric_preset(fp)
			_update_hud_labels()
		)
		preset_row.add_child(btn)
		_preset_buttons.append(btn)

	# Action toggles
	var act_row := HBoxContainer.new()
	act_row.add_theme_constant_override("separation", 6)
	vbox.add_child(act_row)
	_btn_stride = Button.new()
	_btn_stride.text = "Motion: ON"
	_btn_stride.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_btn_stride.pressed.connect(func() -> void:
		_stride_enabled = not _stride_enabled
		_btn_stride.text = "Motion: ON" if _stride_enabled else "Motion: OFF"
		if _active_scene == DemoScene.SPHERE_DRAPE:
			sphere_collider_node.angular_velocity = Vector3.UP * (1.4 if _stride_enabled else 0.0)
		_update_hud_labels()
	)
	act_row.add_child(_btn_stride)

	var btn_reset := Button.new()
	btn_reset.text = "Reset"
	btn_reset.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	btn_reset.pressed.connect(func() -> void:
		_reset_scene_transforms()
		cloth_node.reset_cloth()
	)
	act_row.add_child(btn_reset)

	var rd := RenderingServer.get_rendering_device()
	var env: Environment = $WorldEnvironment.environment
	if rd != null and rd.has_feature(RenderingDevice.SUPPORTS_RAYTRACING_PIPELINE) and "pathtracing_enabled" in env:
		var tracing := CheckButton.new()
		var rr := Streamline.get_capability(Streamline.STREAMLINE_CAPABILITY_DLSS_RR) and Streamline.get_capability(Streamline.STREAMLINE_CAPABILITY_DLSS)
		var raster_scale := get_viewport().scaling_3d_mode
		tracing.text = "Path tracing + DLSS RR" if rr else "Path tracing"
		tracing.toggled.connect(func(enabled: bool) -> void:
			if rr:
				get_viewport().scaling_3d_mode = Viewport.SCALING_3D_MODE_DLSS if enabled else raster_scale
			else:
				env.pathtracing_denoiser = RenderingServer.PT_DENOISER_NONE
			env.pathtracing_enabled = enabled
		)
		vbox.add_child(tracing)

	# Telemetry footer
	var foot := HBoxContainer.new()
	vbox.add_child(foot)
	_hud_fps = Label.new()
	_hud_fps.text = "-- FPS"
	_hud_fps.add_theme_color_override("font_color", Color(0.52, 0.94, 0.68))
	foot.add_child(_hud_fps)

	_hud_stats = Label.new()
	_hud_stats.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_hud_stats.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
	_hud_stats.add_theme_color_override("font_color", Color(0.65, 0.72, 0.84))
	_hud_stats.add_theme_font_size_override("font_size", 11)
	foot.add_child(_hud_stats)


func _update_hud_labels() -> void:
	if _hud_stats == null:
		return
	var tier := "v3 3-Lvl" if cloth_node.is_v3_active() else "v2 2-Lvl"
	_hud_stats.text = "%d verts · %s FP16" % [cloth_node.get_vertex_count(), tier]
	for idx in _scene_buttons.size():
		_scene_buttons[idx].add_theme_stylebox_override(
			"normal", _btn_style_active if idx == int(_active_scene) else _btn_style_normal
		)
	var preset_order := [
		_ClothScript.FabricPreset.SILK,
		_ClothScript.FabricPreset.LINEN,
		_ClothScript.FabricPreset.DENIM,
		_ClothScript.FabricPreset.TWILL,
	]
	for idx in _preset_buttons.size():
		_preset_buttons[idx].add_theme_stylebox_override(
			"normal", _btn_style_active if preset_order[idx] == _active_preset else _btn_style_normal
		)
	if _btn_stride != null:
		_btn_stride.add_theme_stylebox_override(
			"normal", _btn_style_active if _stride_enabled else _btn_style_normal
		)
