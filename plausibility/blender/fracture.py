"""Voronoi fracture, owned outright rather than via an add-on.

Blender's Cell Fracture add-on moved to the extensions platform in 4.2+ and is not in this
4.5 build. That turns out to be for the better: this pairing depends on branch B consuming
zero randomness from the shared stream, and an add-on operator with its own internal RNG is
exactly the kind of hidden draw that broke the first liquid batch. Here the seed points are
passed in, so the fracture is a pure function of them.

The algorithm is the same one the add-on uses. A Voronoi cell around a seed point p is the
intersection of half-spaces: for every other seed q, keep the side of the perpendicular
bisector of pq that contains p. So take a copy of the mesh and bisect it once per neighbour,
clearing the far side each time. What is left is the cell, open where each cut passed
through, so the boundary gets filled to close it back into a solid.

Cut faces are tagged so they can take a different material -- freshly broken ceramic shows a
matte unglazed interior, and shards that are glazed on all sides look like plastic.
"""
import bmesh
import bpy
import math
import random
from mathutils import Vector

# Only bisect against this many nearest neighbours. Every seed's plane is geometrically
# valid, but a distant one almost never cuts the cell, and the cost is O(cells x planes).
# Capping it can only leave a cell slightly too large, never produce broken geometry.
NEIGHBOURS = 16
MIN_SHARD_VOLUME = 1e-9      # m^3; below this the "shard" is numerical debris


def sample_points(n, bbox_min, bbox_max, rng, ob=None, bias=None, bias_strength=0.0,
                  max_tries=60):
    """Seed points inside the SOLID part of the object, by rejection sampling.

    `bias` pulls points toward a location -- used to put more, smaller shards near the
    impact face, since a dropped mug does not break into evenly sized pieces: the side that
    hits the floor is the side that pulverises.

    Rejection matters for hollow shapes. A cup's cavity is nearly three times the volume of
    its walls, so uniform box sampling put 27 of 40 seeds in thin air; those cells came back
    empty and the requested 40 shards silently became 13.
    """
    pts = []
    for _ in range(n):
        for _try in range(max_tries):
            p = Vector((rng.uniform(bbox_min.x, bbox_max.x),
                        rng.uniform(bbox_min.y, bbox_max.y),
                        rng.uniform(bbox_min.z, bbox_max.z)))
            if bias is not None and bias_strength > 0.0:
                p = p.lerp(bias, bias_strength * rng.random())
            if ob is None or _inside(ob, p):
                pts.append(p)
                break
    return pts


def _cell_solid(p, others, half_extent):
    """The Voronoi cell around p as a CONVEX solid, ignoring the source mesh.

    Cutting the source mesh directly does not work for anything hollow, which is most
    ceramics. A plane through the wall of a cup leaves an annular cross-section -- two
    separate boundary loops -- and filling them independently lays a disc over the cavity,
    while filling them together bridges across it. Either way the cup silts up into a solid
    lump: measured at 183% of the original volume, with the hollow gone.

    Starting from a cube and cutting that instead sidesteps the whole problem. A convex
    solid cut by a plane always leaves exactly one boundary loop, and filling one convex
    loop is unambiguous. The result is intersected with the real mesh afterwards, where a
    proper Boolean handles the cavity correctly.
    """
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=half_extent * 2.0)
    bmesh.ops.translate(bm, verts=bm.verts, vec=p)

    for q in others:
        d = q - p
        if d.length < 1e-9:
            continue
        geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
        if not geom:
            break
        # Normal points toward q, so the far half-space is the one cleared.
        res = bmesh.ops.bisect_plane(bm, geom=geom, dist=1e-6,
                                     plane_co=(p + q) * 0.5, plane_no=d.normalized(),
                                     clear_outer=True, clear_inner=False)
        cut_edges = [e for e in res["geom_cut"] if isinstance(e, bmesh.types.BMEdge)]
        if cut_edges:
            try:
                bmesh.ops.edgeloop_fill(bm, edges=cut_edges)
            except RuntimeError:
                pass

    if len(bm.verts) < 4 or not bm.faces:
        bm.free()
        return None
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    return bm


def _inside(ob, pt, eps=1e-6):
    """Is `pt` (object space) inside the closed mesh?

    closest_point_on_mesh gives the nearest surface point and its normal; a point on the
    inside sits behind that surface. Used to reject seed points that land in a cup's cavity
    -- sampling the bounding box uniformly put 27 of 40 there, and each of those produced an
    empty cell that was silently dropped.
    """
    ok, loc, nor, _ = ob.closest_point_on_mesh(pt)
    if not ok:
        return False
    return (pt - loc).dot(nor) < eps


def fracture(ob, n_cells, seed, bias_to=None, bias_strength=0.0,
             inner_material=None, name_prefix="shard", tag=None):
    """Split `ob` into up to `n_cells` shards. Returns the list of new objects.

    `seed` is an explicit integer, never a draw from a shared stream -- see the module
    docstring. `ob` is removed; the shards replace it.
    """
    rng = random.Random(seed)
    # Sync before reading matrix_world. A caller that has just set ob.location without
    # letting the depsgraph catch up leaves matrix_world at identity, and then every cell is
    # built at the origin while the Boolean target evaluates wherever the object really is.
    # The intersections all come back empty and the fracture silently produces nothing --
    # which is exactly what it did, and it looks like a geometry bug rather than a stale
    # transform.
    bpy.context.view_layer.update()
    mesh = ob.data
    mw = ob.matrix_world.copy()

    bb = [Vector(c) for c in ob.bound_box]
    lo = Vector((min(v.x for v in bb), min(v.y for v in bb), min(v.z for v in bb)))
    hi = Vector((max(v.x for v in bb), max(v.y for v in bb), max(v.z for v in bb)))

    bias_local = None
    if bias_to is not None:
        bias_local = mw.inverted() @ Vector(bias_to)

    pts = sample_points(n_cells, lo, hi, rng, ob=ob, bias=bias_local,
                        bias_strength=bias_strength)

    # Original volume, for the conservation check the caller gates on.
    bm0 = bmesh.new()
    bm0.from_mesh(mesh)
    vol0 = abs(bm0.calc_volume(signed=True))
    bm0.free()

    # The interior material goes on every face the fracture creates. Freshly broken ceramic
    # shows matte unglazed body; shards glazed on all six sides read as plastic.
    mats = [m for m in mesh.materials if m]
    inner_index = None
    if inner_material is not None:
        names = [m.name for m in mats]
        if inner_material.name in names:
            inner_index = names.index(inner_material.name)
        else:
            mats.append(inner_material)
            inner_index = len(mats) - 1

    half_extent = max((hi - lo).length, 1e-3)
    shards, vol_sum = [], 0.0
    for i, p in enumerate(pts):
        others = sorted((q for j, q in enumerate(pts) if j != i),
                        key=lambda q: (q - p).length_squared)[:NEIGHBOURS]
        bm = _cell_solid(p, others, half_extent)
        if bm is None:
            continue

        cell_me = bpy.data.meshes.new(f"{name_prefix}_{i}_cell")
        bm.to_mesh(cell_me)
        bm.free()
        cell_ob = bpy.data.objects.new(f"{name_prefix}_{i}", cell_me)
        bpy.context.collection.objects.link(cell_ob)
        cell_ob.matrix_world = mw

        # Boolean against the real mesh. This is what preserves a cavity: the cell is a
        # convex lump, the intersection with a hollow cup is a piece of its wall.
        mod = cell_ob.modifiers.new("cut", "BOOLEAN")
        mod.operation = "INTERSECT"
        mod.object = ob
        mod.solver = "EXACT"
        dg = bpy.context.evaluated_depsgraph_get()
        ev = cell_ob.evaluated_get(dg)
        baked = bpy.data.meshes.new_from_object(ev)
        cell_ob.modifiers.remove(mod)

        bmv = bmesh.new()
        bmv.from_mesh(baked)
        vol = abs(bmv.calc_volume(signed=True))
        n_faces = len(bmv.faces)
        bmv.free()
        if vol < MIN_SHARD_VOLUME or n_faces == 0:
            bpy.data.objects.remove(cell_ob, do_unlink=True)
            bpy.data.meshes.remove(baked, do_unlink=True)
            continue

        old = cell_ob.data
        cell_ob.data = baked
        bpy.data.meshes.remove(old, do_unlink=True)

        cell_ob.data.materials.clear()
        for m in mats:
            cell_ob.data.materials.append(m)
        if inner_index is not None:
            # The Boolean keeps the source's material on surviving original faces and gives
            # the newly cut faces index 0, so anything still pointing at 0 that did not come
            # from the source surface is interior. Distinguish by normal agreement with the
            # source at that spot: an original face sits ON the source surface.
            for f in cell_ob.data.polygons:
                c = f.center
                ok, loc, _nor, _idx = ob.closest_point_on_mesh(c)
                if not ok or (c - loc).length > 1e-4:
                    f.material_index = inner_index

        if tag:
            cell_ob[tag] = 1
        shards.append(cell_ob)
        vol_sum += vol

    bpy.data.objects.remove(ob, do_unlink=True)
    return shards, vol0, vol_sum


def shrink_shard_clearance(ob, clearance):
    """Pull a shard in by a fixed DISTANCE, not a fixed fraction.

    A proportional shrink scales the gap with the shard, which is wrong in both directions.
    At 30 cells a 1.5% shrink on a 1.5 cm fragment is 0.11 mm and invisible; at 7 cells the
    same 1.5% on a 4 cm piece is 0.6 mm of gap between neighbours, and the object reads as
    already cracked on frame 1 -- before it has been dropped. The insertion has to look
    whole until it lands.

    Clearance is what the physics actually needs: enough to separate two collision margins,
    and no more. Expressing it in metres makes the visible gap constant regardless of how
    coarsely the object is cut.
    """
    c = shard_centroid_local(ob)
    r = max((Vector(v.co) - c).length for v in ob.data.vertices)
    factor = max(0.90, 1.0 - clearance / max(r, 1e-6))
    _scale_about(ob, c, factor)


def shard_centroid_local(ob):
    c = Vector((0.0, 0.0, 0.0))
    for v in ob.data.vertices:
        c += v.co
    return c / max(len(ob.data.vertices), 1)


def _scale_about(ob, c, factor):
    me = ob.data
    for v in me.vertices:
        v.co = c + (v.co - c) * factor
    me.update()


def shrink_shard(ob, factor):
    """Scale a shard's mesh about its own centroid, in place.

    Voronoi cells share exact faces, so neighbours start in perfect contact. Bonded pairs
    have collisions disabled and do not care, but bond_pairs only links each shard to its k
    nearest, which leaves plenty of geometrically adjacent pairs unbonded -- and those begin
    the simulation touching, with their collision margins overlapping. The contact solver
    reads that as deep interpenetration and fires separating impulses on frame one. With
    heavy shards it is absorbed; with a 4.5 g plate fragment it is an explosion.

    A fraction of a millimetre of clearance removes the contact without being visible: at
    0.985 a 2 cm shard pulls in by 0.15 mm. Do this AFTER measuring volume for the
    conservation gate, or the shrink is indistinguishable from cells that failed to tile.
    """
    me = ob.data
    c = Vector((0.0, 0.0, 0.0))
    for v in me.vertices:
        c += v.co
    c /= max(len(me.vertices), 1)
    for v in me.vertices:
        v.co = c + (v.co - c) * factor
    me.update()


def shard_centroid(ob):
    bb = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
    return sum(bb, Vector()) / len(bb)


def shard_radius(ob):
    c = shard_centroid(ob)
    return max((ob.matrix_world @ Vector(v) - c).length for v in ob.bound_box)


def bond_pairs(shards, k=4):
    """Which shards are neighbours, as each shard's k nearest by centroid.

    The first version bonded any pair whose bounding SPHERES overlapped, reasoning that
    over-bonding was the safe direction. It is not. Voronoi cells are angular, so their
    bounding spheres overlap almost universally -- that test bonded 275 of the 435 possible
    pairs of 30 shards, giving every shard ~18 constraints. Bullet's sequential-impulse
    solver does not converge on a graph that over-determined: when the bonds finally broke
    they released the accumulated error all at once and threw the pieces 27 metres.

    k nearest centroids approximates Delaunay adjacency, which is the true neighbour
    relation for Voronoi cells, and keeps the graph sparse enough to solve.
    """
    cents = [shard_centroid(s) for s in shards]
    pairs = set()
    for i, ci in enumerate(cents):
        order = sorted(range(len(cents)), key=lambda j: (cents[j] - ci).length_squared)
        for j in order[1:k + 1]:
            pairs.add((min(i, j), max(i, j)))
    return sorted(pairs)
