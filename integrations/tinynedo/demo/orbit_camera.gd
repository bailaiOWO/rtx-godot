extends Camera3D
## Smooth mouse-drag orbit & scroll-wheel zoom camera for the tinyNeDO demo. (Apache-2.0)

@export var target: Vector3 = Vector3(0.0, 0.94, -0.20)
@export var distance: float = 2.85
@export var yaw: float = 2.22
@export var pitch: float = 0.24
@export var min_distance: float = 1.0
@export var max_distance: float = 8.0

var _dragging: bool = false


func _ready() -> void:
	_update_transform()


func _input(event: InputEvent) -> void:
	if event is InputEventMouseButton:
		var mb := event as InputEventMouseButton
		if not mb.pressed and (mb.button_index == MOUSE_BUTTON_LEFT or mb.button_index == MOUSE_BUTTON_RIGHT):
			_dragging = false


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventMouseButton:
		var mb := event as InputEventMouseButton
		if mb.button_index == MOUSE_BUTTON_LEFT or mb.button_index == MOUSE_BUTTON_RIGHT:
			_dragging = mb.pressed
		elif mb.button_index == MOUSE_BUTTON_WHEEL_UP and mb.pressed:
			distance = clampf(distance * 0.92, min_distance, max_distance)
			_update_transform()
		elif mb.button_index == MOUSE_BUTTON_WHEEL_DOWN and mb.pressed:
			distance = clampf(distance * 1.08, min_distance, max_distance)
			_update_transform()
	elif event is InputEventMouseMotion and _dragging:
		var mm := event as InputEventMouseMotion
		yaw -= mm.relative.x * 0.007
		pitch = clampf(pitch + mm.relative.y * 0.007, -0.35, 1.35)
		_update_transform()


func set_orbit(new_target: Vector3, new_dist: float, new_yaw: float, new_pitch: float) -> void:
	target = new_target
	distance = clampf(new_dist, min_distance, max_distance)
	yaw = new_yaw
	pitch = clampf(new_pitch, -0.35, 1.35)
	_update_transform()


func _update_transform() -> void:
	var cp := cos(pitch)
	var offset := Vector3(
		distance * cp * sin(yaw),
		distance * sin(pitch),
		distance * cp * cos(yaw)
	)
	global_position = target + offset
	look_at(target, Vector3.UP)
