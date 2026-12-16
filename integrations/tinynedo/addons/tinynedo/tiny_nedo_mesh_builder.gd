class_name TinyNedoMeshBuilder
extends RefCounted
## Converts any indexed Godot 4 Mesh (PlaneMesh, ArrayMesh, imported glTF/OBJ)
## into Tiny-NeDO v2/v3 multigrid cloth topology buffers:
##   - Local orthonormal tangent-frame Dm^-1 & rest area per triangle
##   - Interior dihedral hinges + bending weights
##   - Unique surface edges for Edge-Edge (EE) self-contact
##   - Fine 1-ring CSR adjacency (sorted, with self-loops)
##   - Level-1 coarse cluster graph (~16 verts/cluster) & Level-2 super-clusters (v3)
## Matches `mesh.js` (`buildClothFromIndexedMesh` / `buildCoarseGraph`, Apache-2.0).

const PIN_VERTEX_COLOR_RED := 0
const PIN_TOP_EDGE := 1
const PIN_TOP_CORNERS := 2
const PIN_ALL_CORNERS := 3
const PIN_LEFT_EDGE := 4
const PIN_CUSTOM_INDICES := 5
const PIN_NONE := 6


static func build_from_mesh(mesh: Mesh, local_to_world: Transform3D = Transform3D.IDENTITY, opts: Dictionary = {}) -> Dictionary:
	if mesh == null or mesh.get_surface_count() == 0:
		push_error("TinyNedoMeshBuilder: Mesh is null or has no surfaces.")
		return {}

	var arrays := mesh.surface_get_arrays(0)
	if arrays.is_empty() or arrays[Mesh.ARRAY_VERTEX] == null:
		push_error("TinyNedoMeshBuilder: Surface 0 has no vertex array.")
		return {}

	var raw_verts: PackedVector3Array = arrays[Mesh.ARRAY_VERTEX]
	var raw_indices: PackedInt32Array = arrays[Mesh.ARRAY_INDEX] if arrays[Mesh.ARRAY_INDEX] != null else PackedInt32Array()
	var colors: PackedColorArray = arrays[Mesh.ARRAY_COLOR] if arrays[Mesh.ARRAY_COLOR] != null else PackedColorArray()

	if raw_verts.size() < 3:
		push_error("TinyNedoMeshBuilder: Mesh has fewer than 3 vertices.")
		return {}

	if raw_indices.is_empty():
		if raw_verts.size() % 3 != 0:
			push_error("TinyNedoMeshBuilder: Non-indexed mesh vertex count is not a multiple of 3.")
			return {}
		push_warning("TinyNedoMeshBuilder: Mesh has no index buffer; synthesizing sequential triangle indices (unwelded faces will not share edges).")
		raw_indices.resize(raw_verts.size())
		for i in raw_verts.size():
			raw_indices[i] = i

	var world_verts := PackedVector3Array()
	world_verts.resize(raw_verts.size())
	for i in raw_verts.size():
		world_verts[i] = local_to_world * raw_verts[i]

	var merged_opts := opts.duplicate()
	if not colors.is_empty():
		merged_opts["vertex_colors"] = colors

	return build_from_raw(world_verts, raw_indices, merged_opts)


static func build_from_raw(world_verts: PackedVector3Array, indices: PackedInt32Array, opts: Dictionary = {}) -> Dictionary:
	var num_verts := world_verts.size()
	var num_faces := indices.size() / 3
	if num_verts < 3 or num_faces < 1:
		push_error("TinyNedoMeshBuilder: Invalid topology (verts=%d, faces=%d)." % [num_verts, num_faces])
		return {}
	if indices.size() % 3 != 0:
		push_warning("TinyNedoMeshBuilder: Index count %d is not a multiple of 3; ignoring trailing indices." % indices.size())

	for k in num_faces * 3:
		var vi := indices[k]
		if vi < 0 or vi >= num_verts:
			push_error("TinyNedoMeshBuilder: Triangle index %d out of range [0, %d)." % [vi, num_verts])
			return {}

	var density: float = float(opts.get("density", 0.24))
	var kb: float = float(opts.get("bending_stiffness", 1.2e-4))
	var layer_id: float = float(opts.get("layer_id", 0.0))
	var cluster_size: int = max(int(opts.get("cluster_size", 16)), 2)
	var pin_mode: int = int(opts.get("pin_mode", PIN_VERTEX_COLOR_RED))
	var pin_tol: float = max(float(opts.get("pin_edge_tolerance", 0.015)), 1.0e-5)
	var explicit_pins: PackedInt32Array = opts.get("pinned_vertex_indices", PackedInt32Array())
	var colors: PackedColorArray = opts.get("vertex_colors", PackedColorArray())

	# Compute bounding box for geometric pin modes
	var min_p := world_verts[0]
	var max_p := world_verts[0]
	for i in range(1, num_verts):
		var p := world_verts[i]
		min_p = min_p.min(p)
		max_p = max_p.max(p)

	var explicit_pin_set: Dictionary = {}
	for pi in explicit_pins:
		if pi >= 0 and pi < num_verts:
			explicit_pin_set[pi] = true

	var pinned := PackedFloat32Array()
	pinned.resize(num_verts)
	var is_horizontal := (max_p.z - min_p.z) >= (max_p.y - min_p.y)
	for i in num_verts:
		var p := world_verts[i]
		var is_pin := explicit_pin_set.has(i)
		if not is_pin:
			match pin_mode:
				PIN_VERTEX_COLOR_RED:
					is_pin = (colors.size() == num_verts and colors[i].r > 0.5)
				PIN_TOP_EDGE:
					is_pin = p.y >= max_p.y - pin_tol
				PIN_TOP_CORNERS:
					is_pin = (p.y >= max_p.y - pin_tol) and (p.x <= min_p.x + pin_tol or p.x >= max_p.x - pin_tol)
				PIN_ALL_CORNERS:
					if is_horizontal:
						is_pin = (p.x <= min_p.x + pin_tol or p.x >= max_p.x - pin_tol) and (p.z <= min_p.z + pin_tol or p.z >= max_p.z - pin_tol)
					else:
						is_pin = (p.x <= min_p.x + pin_tol or p.x >= max_p.x - pin_tol) and (p.y <= min_p.y + pin_tol or p.y >= max_p.y - pin_tol)
				PIN_LEFT_EDGE:
					is_pin = p.x <= min_p.x + pin_tol
				PIN_CUSTOM_INDICES, PIN_NONE:
					is_pin = false
		pinned[i] = 1.0 if is_pin else 0.0

	var positions := PackedFloat32Array()
	positions.resize(num_verts * 4)
	var rest_pos := PackedFloat32Array()
	rest_pos.resize(num_verts * 4)
	var mass_acc := PackedFloat32Array()
	mass_acc.resize(num_verts)
	mass_acc.fill(0.0)

	for i in num_verts:
		var p := world_verts[i]
		var b := i * 4
		positions[b + 0] = p.x
		positions[b + 1] = p.y
		positions[b + 2] = p.z
		positions[b + 3] = 0.0
		rest_pos[b + 0] = p.x
		rest_pos[b + 1] = p.y
		rest_pos[b + 2] = p.z
		rest_pos[b + 3] = layer_id

	var faces := PackedInt32Array()
	faces.resize(num_faces * 4)
	var face_dm_inv := PackedFloat32Array()
	face_dm_inv.resize(num_faces * 4)
	face_dm_inv.fill(0.0)
	var face_area := PackedFloat32Array()
	face_area.resize(num_faces)

	var adj: Array = []
	adj.resize(num_verts)
	for i in num_verts:
		adj[i] = {i: true}

	# edge_key -> Array of [opp, area, lo, hi]
	var edge_map: Dictionary = {}
	var edge_len_sum := 0.0
	var edge_len_count := 0

	for fi in num_faces:
		var i0 := indices[fi * 3 + 0]
		var i1 := indices[fi * 3 + 1]
		var i2 := indices[fi * 3 + 2]
		var fb := fi * 4
		faces[fb + 0] = i0
		faces[fb + 1] = i1
		faces[fb + 2] = i2
		faces[fb + 3] = 0

		var p0 := world_verts[i0]
		var p1 := world_verts[i1]
		var p2 := world_verts[i2]
		var a := p1 - p0
		var b := p2 - p0
		var l1 := a.length()
		var u1 := (a / l1) if l1 > 1.0e-9 else Vector3.RIGHT
		var proj := b.dot(u1)
		var h := (b - u1 * proj).length()
		var area := 0.5 * l1 * h
		face_area[fi] = area

		if l1 > 1.0e-8 and h > 1.0e-8:
			face_dm_inv[fb + 0] = 1.0 / l1
			face_dm_inv[fb + 1] = 0.0
			face_dm_inv[fb + 2] = -proj / (l1 * h)
			face_dm_inv[fb + 3] = 1.0 / h

		var tri_mass := (density * area) / 3.0
		mass_acc[i0] += tri_mass
		mass_acc[i1] += tri_mass
		mass_acc[i2] += tri_mass

		var edge_u := [i0, i1, i2]
		var edge_v := [i1, i2, i0]
		var edge_o := [i2, i0, i1]
		for e in 3:
			var u: int = edge_u[e]
			var v: int = edge_v[e]
			var opp: int = edge_o[e]
			if u == v:
				continue
			adj[u][v] = true
			adj[v][u] = true
			var lo := mini(u, v)
			var hi := maxi(u, v)
			var key := (lo << 32) | hi
			if not edge_map.has(key):
				edge_map[key] = []
				edge_len_sum += (world_verts[hi] - world_verts[lo]).length()
				edge_len_count += 1
			edge_map[key].append([opp, area, lo, hi])

	var avg_mass := 0.0
	for i in num_verts:
		avg_mass += mass_acc[i]
	avg_mass = maxf(avg_mass / float(maxi(num_verts, 1)), 1.0e-4)
	for i in num_verts:
		positions[i * 4 + 3] = maxf(mass_acc[i], avg_mass * 0.2)

	var edges := PackedInt32Array()
	var hinges := PackedInt32Array()
	var hinge_weight := PackedFloat32Array()
	var hinge_geom := PackedFloat32Array()

	for list in edge_map.values():
		var first_entry: Array = list[0]
		var lo: int = first_entry[2]
		var hi: int = first_entry[3]
		edges.append(lo)
		edges.append(hi)
		if list.size() == 2:
			var e0: Array = list[0]
			var e1: Array = list[1]
			var elen2 := (world_verts[hi] - world_verts[lo]).length_squared()
			var geom_factor := (3.0 * elen2) / maxf(float(e0[1]) + float(e1[1]), 1.0e-8)
			hinges.append(int(e0[0]))
			hinges.append(int(e1[0]))
			hinges.append(lo)
			hinges.append(hi)
			hinge_geom.append(geom_factor)
			hinge_weight.append(kb * geom_factor)

	# Build sorted fine 1-ring CSR (with self-loops)
	var csr_row_ptr := PackedInt32Array()
	csr_row_ptr.resize(num_verts + 1)
	var csr_neighbors := PackedInt32Array()
	for i in num_verts:
		csr_row_ptr[i] = csr_neighbors.size()
		var keys: Array = adj[i].keys()
		keys.sort()
		for k in keys:
			csr_neighbors.append(int(k))
	csr_row_ptr[num_verts] = csr_neighbors.size()

	# Level-1 coarse clusters (~16 verts/cluster) & Level-2 super-clusters (v3)
	var coarse := build_coarse_graph(num_verts, csr_row_ptr, csr_neighbors, cluster_size)
	var super_g := build_coarse_graph(
		int(coarse["num_clusters"]),
		coarse["coarse_row_ptr"],
		coarse["coarse_neighbors"],
		cluster_size
	)

	var avg_edge := (edge_len_sum / float(edge_len_count)) if edge_len_count > 0 else 0.04
	# Godot's `cull_disabled` flips NORMAL on `!FRONT_FACING`, which is determined
	# strictly by the rendered triangles' geometric CW winding `cross(c - a, b - a)`.
	# Keeping normal_sign = +1.0 guarantees front & back faces are always lit outward
	# regardless of source ARRAY_NORMAL conventions or negative instance scale.
	var normal_sign := 1.0

	return {
		"num_verts": num_verts,
		"num_faces": num_faces,
		"num_hinges": hinge_weight.size(),
		"num_edges": edges.size() / 2,
		"positions": positions,
		"rest_pos": rest_pos,
		"rest_excl_r2": pow(avg_edge * 2.35, 2.0),
		"pinned": pinned,
		"faces": faces,
		"face_dm_inv": face_dm_inv,
		"face_area": face_area,
		"hinges": hinges,
		"hinge_weight": hinge_weight,
		"hinge_geom": hinge_geom,
		"edges": edges,
		"csr_row_ptr": csr_row_ptr,
		"csr_neighbors": csr_neighbors,
		"num_clusters": int(coarse["num_clusters"]),
		"cluster_id": coarse["cluster_id"],
		"cluster_inv_size": coarse["cluster_inv_size"],
		"coarse_row_ptr": coarse["coarse_row_ptr"],
		"coarse_neighbors": coarse["coarse_neighbors"],
		"num_supers": int(super_g["num_clusters"]),
		"super_id": super_g["cluster_id"],
		"super_inv_size": super_g["cluster_inv_size"],
		"super_row_ptr": super_g["coarse_row_ptr"],
		"super_neighbors": super_g["coarse_neighbors"],
		"avg_edge": avg_edge,
		"normal_sign": normal_sign,
		"world_aabb": AABB(min_p, max_p - min_p),
	}


static func build_coarse_graph(num_nodes: int, row_ptr: PackedInt32Array, neighbors: PackedInt32Array, target_size: int = 16) -> Dictionary:
	var cluster_id := PackedInt32Array()
	cluster_id.resize(num_nodes)
	cluster_id.fill(-1)

	var cluster_sizes: Array[int] = []
	var queue := PackedInt32Array()
	queue.resize(num_nodes)

	for seed_node in num_nodes:
		if cluster_id[seed_node] != -1:
			continue
		var cid := cluster_sizes.size()
		var qh := 0
		var qt := 0
		cluster_id[seed_node] = cid
		queue[qt] = seed_node
		qt += 1
		var sz := 1

		while qh < qt and sz < target_size:
			var u := queue[qh]
			qh += 1
			var st := row_ptr[u]
			var en := row_ptr[u + 1]
			for k in range(st, en):
				if sz >= target_size:
					break
				var nb := neighbors[k]
				if cluster_id[nb] == -1:
					cluster_id[nb] = cid
					queue[qt] = nb
					qt += 1
					sz += 1
		cluster_sizes.append(sz)

	var num_clusters := cluster_sizes.size()
	var cluster_inv_size := PackedFloat32Array()
	cluster_inv_size.resize(num_clusters)
	var coarse_sets: Array = []
	coarse_sets.resize(num_clusters)
	for c in num_clusters:
		cluster_inv_size[c] = 1.0 / float(maxi(cluster_sizes[c], 1))
		coarse_sets[c] = {c: true}

	for u in num_nodes:
		var cu := cluster_id[u]
		for k in range(row_ptr[u], row_ptr[u + 1]):
			var cv := cluster_id[neighbors[k]]
			coarse_sets[cu][cv] = true
			coarse_sets[cv][cu] = true

	var coarse_row_ptr := PackedInt32Array()
	coarse_row_ptr.resize(num_clusters + 1)
	var coarse_neighbors := PackedInt32Array()
	for c in num_clusters:
		coarse_row_ptr[c] = coarse_neighbors.size()
		var arr: Array = coarse_sets[c].keys()
		arr.sort()
		for nb in arr:
			coarse_neighbors.append(int(nb))
	coarse_row_ptr[num_clusters] = coarse_neighbors.size()

	return {
		"num_clusters": num_clusters,
		"cluster_id": cluster_id,
		"cluster_inv_size": cluster_inv_size,
		"coarse_row_ptr": coarse_row_ptr,
		"coarse_neighbors": coarse_neighbors,
	}


static func create_cape_mesh(nx: int = 28, ny: int = 34, width: float = 0.76, height: float = 1.12) -> ArrayMesh:
	## Builds a tapered hero cape ArrayMesh matching `examples/three/index.html`
	## with top-shoulder vertices painted Vertex Color Red = 1.0 for pinning.
	var cols := nx + 1
	var rows := ny + 1
	var num_verts := cols * rows

	var verts := PackedVector3Array()
	var norms := PackedVector3Array()
	var uvs := PackedVector2Array()
	var colors := PackedColorArray()
	verts.resize(num_verts)
	norms.resize(num_verts)
	uvs.resize(num_verts)
	colors.resize(num_verts)

	for j in rows:
		var v := float(j) / float(ny) # 0 at top shoulders, 1 at bottom hem
		var width_scale := 0.56 + 0.58 * v
		var wy := 1.43 - v * height
		var wz := -0.175 - 0.03 * sin(v * PI)
		for i in cols:
			var u := float(i) / float(nx)
			var wx := (u - 0.5) * width * width_scale
			var idx := j * cols + i
			verts[idx] = Vector3(wx, wy, wz)
			norms[idx] = Vector3(0.0, 0.0, -1.0)
			uvs[idx] = Vector2(u, v)
			var pin_red := 1.0 if v < 0.025 else 0.0
			colors[idx] = Color(pin_red, 0.0, 0.0, 1.0)

	var indices := PackedInt32Array()
	indices.resize(nx * ny * 6)
	var p := 0
	for j in ny:
		for i in nx:
			var a := j * cols + i
			var b := a + 1
			var c := a + cols
			var d := c + 1
			# Clockwise when viewed from -Z (cape back facing camera): cross(p2-p0, p1-p0) -> -Z
			indices[p + 0] = a; indices[p + 1] = c; indices[p + 2] = b
			indices[p + 3] = b; indices[p + 4] = c; indices[p + 5] = d
			p += 6

	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = verts
	arrays[Mesh.ARRAY_NORMAL] = norms
	arrays[Mesh.ARRAY_TEX_UV] = uvs
	arrays[Mesh.ARRAY_COLOR] = colors
	arrays[Mesh.ARRAY_INDEX] = indices

	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	return mesh


static func create_drape_mesh(nx: int = 32, ny: int = 32, size_x: float = 0.9, size_z: float = 0.9, y0: float = 0.72) -> ArrayMesh:
	## Builds a horizontal cloth sheet for sphere/box drape scenes (CW facing +Y).
	var cols := nx + 1
	var rows := ny + 1
	var num_verts := cols * rows

	var verts := PackedVector3Array()
	var norms := PackedVector3Array()
	var uvs := PackedVector2Array()
	var colors := PackedColorArray()
	verts.resize(num_verts)
	norms.resize(num_verts)
	uvs.resize(num_verts)
	colors.resize(num_verts)

	for j in rows:
		var v := float(j) / float(ny)
		for i in cols:
			var u := float(i) / float(nx)
			var idx := j * cols + i
			verts[idx] = Vector3((u - 0.5) * size_x, y0, (v - 0.5) * size_z)
			norms[idx] = Vector3(0.0, 1.0, 0.0)
			uvs[idx] = Vector2(u, v)
			colors[idx] = Color(0.0, 0.0, 0.0, 1.0)

	var indices := PackedInt32Array()
	indices.resize(nx * ny * 6)
	var p := 0
	for j in ny:
		for i in nx:
			var a := j * cols + i
			var b := a + 1
			var c := a + cols
			var d := c + 1
			indices[p + 0] = a; indices[p + 1] = b; indices[p + 2] = c
			indices[p + 3] = b; indices[p + 4] = d; indices[p + 5] = c
			p += 6

	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = verts
	arrays[Mesh.ARRAY_NORMAL] = norms
	arrays[Mesh.ARRAY_TEX_UV] = uvs
	arrays[Mesh.ARRAY_COLOR] = colors
	arrays[Mesh.ARRAY_INDEX] = indices

	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	return mesh
