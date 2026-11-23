"""Blender renderer for dataset_tasks2. Replays logged physics; simulates nothing.

    blender -b --factory-startup --python render.py -- --scene-dir DIR [--samples 32]

Reads DIR/spec.json, DIR/traj.npz (pos [F,N,3], quat [F,N,4] in pybullet (x,y,z,w) order,
optional part_pos/part_quat [F,P,...]) and DIR/mask_ids.json ({object or part name: id}).
Writes DIR/rgb_real.mp4, DIR/segmentation_real.npz (key "seg", (81,480,832) uint8),
DIR/proj.npz (per-frame projected centre of every object, pixels) and DIR/render.json
(camera matrices, timings). Video frame f (0-based) shows simulation time f / FPS: the
renderer keys Blender frame f+1 from traj[f], and both outputs are written from the
same Blender frames, so masks and video share one time axis by construction (asserted
again by validate.py).
"""
import argparse
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C                                         # noqa: E402


def clear():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def material(name, rgb, rough=0.45, spec=0.4):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bs = m.node_tree.nodes.get("Principled BSDF")
    bs.inputs["Base Color"].default_value = (*rgb, 1.0)
    bs.inputs["Roughness"].default_value = rough
    try:
        bs.inputs["Specular IOR Level"].default_value = spec
    except KeyError:
        pass
    return m


def add_box(name, half, mat):
    bpy.ops.mesh.primitive_cube_add(size=2.0)
    ob = bpy.context.object
    ob.name = name
    ob.scale = half
    bpy.ops.object.transform_apply(scale=True)
    ob.data.materials.append(mat)
    return ob


def add_object(o, mat):
    s = o["size_m"]
    if o["shape"] == "cube":
        bpy.ops.mesh.primitive_cube_add(size=s)
        ob = bpy.context.object
        bev = ob.modifiers.new("bevel", "BEVEL")          # visual only, < 4% of the edge
        bev.width = s * 0.04
        bev.segments = 2
    elif o["shape"] == "sphere":
        bpy.ops.mesh.primitive_uv_sphere_add(radius=s / 2, segments=32, ring_count=16)
        ob = bpy.context.object
        bpy.ops.object.shade_smooth()
    elif o["shape"] == "cylinder":
        bpy.ops.mesh.primitive_cylinder_add(radius=s / 2, depth=s, vertices=32)
        ob = bpy.context.object
        bpy.ops.object.shade_smooth()
    else:
        raise ValueError(o["shape"])
    ob.name = o["name"]
    ob.data.materials.append(mat)
    ob.rotation_mode = "QUATERNION"
    return ob


def add_part(part, mat):
    """Compound of boxes under an empty that carries the part's pose."""
    bpy.ops.object.empty_add(type="PLAIN_AXES")
    root = bpy.context.object
    root.name = part["name"]
    root.rotation_mode = "QUATERNION"
    kids = []
    for k, b in enumerate(part["boxes"]):
        if "cyl" in b:
            bpy.ops.mesh.primitive_cylinder_add(radius=b["cyl"]["radius"], depth=b["cyl"]["height"],
                                                vertices=48)
            ob = bpy.context.object
            ob.name = f"{part['name']}_b{k}"
            ob.data.materials.append(mat)
        else:
            ob = add_box(f"{part['name']}_b{k}", b["half"], mat)
        ob.location = b["pos"]
        if "quat" in b:
            x, y, z, w = b["quat"]
            ob.rotation_mode = "QUATERNION"
            ob.rotation_quaternion = (w, x, y, z)
        ob.parent = root
        kids.append(ob)
    return root, kids


def setup_world(spec, rng_seed):
    scn = bpy.context.scene
    world = bpy.data.worlds.new("W")
    scn.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (0.78, 0.80, 0.84, 1.0)
    bg.inputs[1].default_value = 0.35
    rng = np.random.default_rng(rng_seed)
    bpy.ops.object.light_add(type="AREA", location=(float(rng.uniform(-0.6, 0.6)),
                                                    float(rng.uniform(-0.9, -0.3)), 2.2))
    key = bpy.context.object
    key.data.energy = 140.0
    key.data.size = 1.6
    key.rotation_euler = (math.radians(15), 0, 0)
    bpy.ops.object.light_add(type="SUN", location=(0, 0, 3))
    sun = bpy.context.object
    sun.data.energy = 1.2
    sun.data.angle = math.radians(8)
    sun.rotation_euler = (math.radians(float(rng.uniform(20, 40))), math.radians(float(rng.uniform(-20, 20))), 0)
    return scn


def setup_camera(scn, cam_spec):
    bpy.ops.object.camera_add(location=cam_spec["location"])
    cam = bpy.context.object
    scn.camera = cam
    cam.data.lens = cam_spec["lens_mm"]
    cam.data.sensor_width = cam_spec["sensor_width_mm"]
    cam.data.sensor_fit = "HORIZONTAL"
    d = Vector(cam_spec["target"]) - Vector(cam_spec["location"])
    cam.rotation_mode = "QUATERNION"
    cam.rotation_quaternion = d.to_track_quat("-Z", "Y")
    return cam


def configure(scn, samples):
    scn.render.engine = "CYCLES"
    scn.cycles.device = "CPU"
    scn.cycles.samples = samples
    scn.cycles.use_adaptive_sampling = True
    scn.cycles.adaptive_threshold = 0.02
    scn.cycles.use_denoising = True
    try:
        scn.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    scn.cycles.max_bounces = 4
    scn.render.resolution_x, scn.render.resolution_y = C.RES_X, C.RES_Y
    scn.render.resolution_percentage = 100
    scn.render.fps = C.FPS
    scn.frame_start, scn.frame_end = 1, C.NFRAMES
    scn.render.use_motion_blur = False
    scn.render.image_settings.file_format = "PNG"
    scn.render.image_settings.color_mode = "RGB"
    scn.render.image_settings.color_depth = "8"
    # Standard, not AgX: AgX desaturates bright colours, and every colour name in the
    # questions has to match what is on screen.
    scn.view_settings.view_transform = "Standard"
    scn.view_settings.look = "None"
    scn.view_settings.exposure = float(os.environ.get("RENDER_EXPOSURE", "-0.8"))
    scn.render.filter_size = 1.0


def setup_index_output(scn, out_dir):
    """IndexOB pass -> 8-bit PNG per frame (id/255), colour management bypassed."""
    os.makedirs(out_dir, exist_ok=True)
    bpy.context.view_layer.use_pass_object_index = True
    scn.use_nodes = True
    nt = scn.node_tree
    rl = next((n for n in nt.nodes if n.type == "R_LAYERS"), None) or nt.nodes.new("CompositorNodeRLayers")
    comp = next((n for n in nt.nodes if n.type == "COMPOSITE"), None) or nt.nodes.new("CompositorNodeComposite")
    nt.links.new(rl.outputs["Image"], comp.inputs["Image"])
    div = nt.nodes.new("CompositorNodeMath")
    div.operation = "DIVIDE"
    div.inputs[1].default_value = 255.0
    fo = nt.nodes.new("CompositorNodeOutputFile")
    fo.base_path = out_dir
    fo.format.file_format = "PNG"
    fo.format.color_mode = "BW"
    fo.format.color_depth = "16"
    fo.format.compression = 0
    try:
        fo.format.color_management = "OVERRIDE"
        fo.format.view_settings.view_transform = "Standard"
        fo.format.view_settings.look = "None"
    except Exception as e:
        print(f"  WARN mask colour management not overridden ({e})")
    fo.file_slots[0].path = "idx_"
    nt.links.new(rl.outputs["IndexOB"], div.inputs[0])
    nt.links.new(div.outputs[0], fo.inputs[0])
    return fo


def collect_index_masks(idx_dir):
    files = sorted(glob.glob(os.path.join(idx_dir, "idx_*.png")))
    frames = []
    for f in files:
        img = bpy.data.images.load(f)
        try:
            img.colorspace_settings.name = "Non-Color"
        except Exception:
            pass
        w, h = img.size
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        v = np.flipud(buf.reshape(h, w, 4)[:, :, 0]) * 255.0
        if np.abs(v - np.rint(v)).max() > 0.02:
            raise RuntimeError(f"index pass is not integer-valued in {f}: masks would be blended")
        frames.append(np.rint(v).astype(np.uint8))
        bpy.data.images.remove(img)
    return files, (np.stack(frames, 0) if frames else None)


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-dir", required=True)
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--preview", default="", help="comma list of 0-based frames; PNGs only")
    a = ap.parse_args(argv)
    sd = a.scene_dir
    spec = json.load(open(os.path.join(sd, "spec.json")))
    tr = np.load(os.path.join(sd, "traj.npz"))
    ids = json.load(open(os.path.join(sd, "mask_ids.json")))
    pos, quat = tr["pos"][:C.NFRAMES], tr["quat"][:C.NFRAMES]
    assert pos.shape[0] == C.NFRAMES, pos.shape

    clear()
    scn = setup_world(spec, spec["seed"])
    tb = spec["table"]
    table = add_box("TABLE", [tb["size"][0] / 2, tb["size"][1] / 2, tb["thick"] / 2],
                    material("table", C.TABLE_TONE, rough=0.7, spec=0.2))
    table.location = (0, 0, -tb["thick"] / 2)
    bpy.ops.mesh.primitive_plane_add(size=12.0, location=(0, 0, -0.75))
    floor = bpy.context.object
    floor.data.materials.append(material("floor", C.FLOOR_TONE, rough=0.8, spec=0.1))
    for sx in (-1, 1):                                    # cosmetic legs, not simulated
        for sy in (-1, 1):
            leg = add_box("LEG", [0.025, 0.025, (0.75 - tb["thick"]) / 2], bpy.data.materials["table"])
            leg.location = (sx * (tb["size"][0] / 2 - 0.06), sy * (tb["size"][1] / 2 - 0.06),
                            -tb["thick"] - (0.75 - tb["thick"]) / 2)

    objs = []
    for o in spec["objects"]:
        ob = add_object(o, material("m_" + o["name"], C.PALETTE[o["colour"]],
                                    rough=o.get("roughness", 0.4)))
        ob.pass_index = ids[o["name"]]
        objs.append(ob)
    parts = []
    for part in spec.get("parts", []):
        root, kids = add_part(part, material("m_" + part["name"], tuple(part["rgb"]), rough=0.55))
        for k in kids:
            k.pass_index = 0 if part.get("background") else ids[part["name"]]
        if "rim_torus" in part:                     # render-only rounded rim, same id
            rt = part["rim_torus"]
            bpy.ops.mesh.primitive_torus_add(major_radius=rt["major"], minor_radius=rt["minor"],
                                             major_segments=64, minor_segments=12,
                                             location=(0, 0, rt["z"]))
            tor = bpy.context.object
            tor.data.materials.append(bpy.data.materials["m_" + part["name"]])
            bpy.ops.object.shade_smooth()
            tor.parent = root
            tor.pass_index = 0 if part.get("background") else ids[part["name"]]
        parts.append(root)
    # table, legs and floor keep the default pass_index 0 = background

    # dense keys: one per frame, so no interpolation ever produces an unlogged pose
    for f in range(C.NFRAMES):
        for i, ob in enumerate(objs):
            ob.location = [float(x) for x in pos[f, i]]
            x, y, z, w = [float(v) for v in quat[f, i]]
            ob.rotation_quaternion = (w, x, y, z)
            ob.keyframe_insert("location", frame=f + 1)
            ob.keyframe_insert("rotation_quaternion", frame=f + 1)
        for p, root in enumerate(parts):
            root.location = [float(x) for x in tr["part_pos"][f, p]]
            x, y, z, w = [float(v) for v in tr["part_quat"][f, p]]
            root.rotation_quaternion = (w, x, y, z)
            root.keyframe_insert("location", frame=f + 1)
            root.keyframe_insert("rotation_quaternion", frame=f + 1)
    for ob in objs + parts:
        if ob.animation_data and ob.animation_data.action:
            for fc in ob.animation_data.action.fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = "CONSTANT"

    cam = setup_camera(scn, spec["camera"])
    configure(scn, a.samples)
    idx_dir = os.path.join(sd, "_idx")
    frames_dir = os.path.join(sd, "_frames")
    shutil.rmtree(idx_dir, ignore_errors=True)
    shutil.rmtree(frames_dir, ignore_errors=True)
    setup_index_output(scn, idx_dir)

    # projected centres, from the same Blender frames that get rendered
    from bpy_extras.object_utils import world_to_camera_view as w2c
    proj = np.full((C.NFRAMES, len(objs), 2), np.nan, np.float32)
    for f in range(C.NFRAMES):
        scn.frame_set(f + 1)
        for i, ob in enumerate(objs):
            u = w2c(scn, cam, ob.matrix_world.translation)
            if u.z > 0:
                proj[f, i] = (u.x * C.RES_X, (1.0 - u.y) * C.RES_Y)
    scn.frame_set(1)

    if a.preview:
        # compositor stays on: the index pass is written to _idx/ for the preview frames too
        for f in [int(x) for x in a.preview.split(",")]:
            scn.frame_set(f + 1)
            scn.render.filepath = os.path.join(sd, f"preview_{f:03d}.png")
            bpy.ops.render.render(write_still=True)
        print("PREVIEW OK")
        return 0
    os.makedirs(frames_dir, exist_ok=True)
    scn.render.filepath = os.path.join(frames_dir, "f")
    t0 = time.time()
    bpy.ops.render.render(animation=True)
    t_render = time.time() - t0
    files, seg = collect_index_masks(idx_dir)
    if seg is None or seg.shape != (C.NFRAMES, C.RES_Y, C.RES_X):
        print(f"RENDER FAIL masks shape {None if seg is None else seg.shape}")
        return 2
    np.savez_compressed(os.path.join(sd, "segmentation_real.npz"), seg=seg)
    np.savez_compressed(os.path.join(sd, "proj.npz"), proj=proj,
                        names=np.array([o["name"] for o in spec["objects"]]))
    pngs = sorted(glob.glob(os.path.join(frames_dir, "f*.png")))
    if len(pngs) != C.NFRAMES:
        print(f"RENDER FAIL {len(pngs)} rgb frames")
        return 2
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(C.FPS),
                    "-i", os.path.join(frames_dir, "f%04d.png"), "-c:v", "libx264", "-crf", "16",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    os.path.join(sd, "rgb_real.mp4")], check=True)
    # camera matrices for the metadata
    K = cam.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(), x=C.RES_X, y=C.RES_Y)
    info = {"render_s": round(t_render, 1), "samples": a.samples,
            "camera_matrix_world": [list(r) for r in cam.matrix_world],
            "camera_projection": [list(r) for r in K],
            "blender": bpy.app.version_string}
    json.dump(info, open(os.path.join(sd, "render.json"), "w"), indent=1)
    if not os.environ.get("KEEP_FRAMES"):
        shutil.rmtree(frames_dir, ignore_errors=True)
    shutil.rmtree(idx_dir, ignore_errors=True)
    print(f"RENDER OK {sd} {t_render:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []))
