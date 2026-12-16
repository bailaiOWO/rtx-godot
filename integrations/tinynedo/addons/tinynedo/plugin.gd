@tool
extends EditorPlugin
## Include the network weights when exporting a Godot project. (Apache-2.0)

class WeightExporter extends EditorExportPlugin:
	func _get_name() -> String:
		return "TinyNedoWeights"

	func _export_begin(_features: PackedStringArray, _debug: bool, _path: String, _flags: int) -> void:
		for model in [TinyNedoCloth.WEIGHTS_V2, TinyNedoCloth.WEIGHTS_V3]:
			add_file(model, FileAccess.get_file_as_bytes(model), false)


var _exporter := WeightExporter.new()


func _enter_tree() -> void:
	add_export_plugin(_exporter)


func _exit_tree() -> void:
	remove_export_plugin(_exporter)
