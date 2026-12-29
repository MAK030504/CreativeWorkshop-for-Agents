"""Draws the maps of a material by looking straight down on a flat square that is painted with material.osl."""
import hashlib
import os

import bpy
import numpy as np
from PIL import Image

PATTERNS = {"brick": 0.12, "tile": 0.05, "wood": 0.05, "plaster": 0.2}      # how deep each is, as a part of the height of a row
RAYS = 4        # for each pixel; they keep the edges smooth
HERE = os.path.dirname(os.path.abspath(__file__))


class Unavailable(Exception):
    """This Blender cannot run a shader written as text."""


def draw(colours, settings, work):
    """The pictures by name, and how deep the relief is as a part of their width."""
    import _cycles
    if not bpy.app.build_options.cycles_osl:
        raise Unavailable
    pattern, size, rows = settings["pattern"], settings["size"], settings["rows"]
    if len(colours) == 1:
        colours = [*colours, tuple(0.45 * part for part in colours[0])]
    names = {"PATTERN": list(PATTERNS).index(pattern), "ROWS": rows, "GAP": float(settings["gap"]), "VARIATION": float(settings["variation"]),
             "WEAR": float(settings["wear"]), "SEED": settings["seed"], "COUNT": len(colours),
             "SHADES": "{" + ", ".join("color({:.9f}, {:.9f}, {:.9f})".format(*_to_light(colour)) for colour in colours) + "}"}
    with open(os.path.join(HERE, "material.osl"), encoding="utf-8") as f:
        text = f.read()
    seen = []
    for relief in (0, 1):
        source, ready = os.path.join(work, "material.osl"), os.path.join(work, "material.oso")
        with open(source, "w", encoding="utf-8") as f:
            f.write("".join(f"#define {name} {value}\n" for name, value in {**names, "RELIEF": relief}.items()) + text)
        if not _cycles.osl_compile(source, ready):
            raise Unavailable
        with open(ready, encoding="utf-8") as f:
            seen.append(_look(f.read(), size, os.path.join(work, "seen.exr")))
    height, rough = seen[1][..., 0], seen[1][..., 1]
    depth = PATTERNS[pattern] * settings["strength"] / rows
    return {"color": Image.fromarray(_bytes(_to_screen(seen[0]))),
            "normal": Image.fromarray(_bytes(_facing(height * depth * size, settings["green"] == "down"))),
            "height": Image.fromarray((height.clip(0, 1) * 65535).round().astype(np.uint16)),
            "roughness": Image.fromarray(_bytes(rough))}, depth


def _look(code, size, path):
    """What the painted square looks like from above, as numbers from the top row down."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    ground = bpy.data.meshes.new("ground")
    ground.from_pydata([(-1, -1, 0), (2, -1, 0), (2, 2, 0), (-1, 2, 0)], [], [(0, 1, 2, 3)])
    paint = bpy.data.materials.new("paint")
    paint.cycles.emission_sampling = "NONE"
    ground.materials.append(paint)
    nodes, link = paint.node_tree.nodes, paint.node_tree.links.new
    nodes.clear()
    script, place = nodes.new("ShaderNodeScript"), nodes.new("ShaderNodeNewGeometry")
    # Blender names the sockets with a module that is not in its Python package, so the code is handed over directly.
    script.bytecode, script.bytecode_hash = code, hashlib.sha256(code.encode()).hexdigest()[:32]
    link(place.outputs["Position"], script.inputs.new("NodeSocketVector", "Place"))
    glow, out = nodes.new("ShaderNodeEmission"), nodes.new("ShaderNodeOutputMaterial")
    link(script.outputs.new("NodeSocketColor", "Out"), glow.inputs["Color"])
    link(glow.outputs[0], out.inputs["Surface"])
    lens = bpy.data.cameras.new("camera")
    lens.type, lens.ortho_scale = "ORTHO", 1
    camera = bpy.data.objects.new("camera", lens)
    camera.location = 0.5, 0.5, 1
    for thing in (bpy.data.objects.new("ground", ground), camera):
        scene.collection.objects.link(thing)
    scene.camera = camera
    render, cycles = scene.render, scene.cycles
    render.engine = "CYCLES"
    render.resolution_x = render.resolution_y = size
    kind = render.image_settings
    kind.file_format, kind.color_depth, kind.exr_codec = "OPEN_EXR", "32", "NONE"
    cycles.device, cycles.shading_system, cycles.seed, cycles.samples = "CPU", True, 0, RAYS
    cycles.use_adaptive_sampling = cycles.use_denoising = False
    cycles.pixel_filter_type, cycles.max_bounces = "BOX", 0
    render.filepath = path.replace("{", "{{").replace("}", "}}")        # Blender fills in names between single ones
    bpy.ops.render.render(write_still=True)
    picture = bpy.data.images.load(path)
    numbers = np.empty(size * size * picture.channels, np.float32)
    picture.pixels.foreach_get(numbers)
    bpy.data.images.remove(picture)
    return numbers.reshape(size, size, -1)[::-1, :, :3]


def _facing(height, down):
    """The normal map of a relief in pixels. Its opposite edges belong together."""
    right = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) / 2
    up = (np.roll(height, 1, 0) - np.roll(height, -1, 0)) / 2
    facing = np.stack([-right, up if down else -up, np.ones_like(height)], -1)
    return (facing / np.linalg.norm(facing, axis=-1, keepdims=True) + 1) / 2


def _to_light(colour):
    return [part / 12.92 if part <= 0.04045 else ((part + 0.055) / 1.055) ** 2.4 for part in (value / 255 for value in colour)]


def _to_screen(light):
    light = light.clip(0, 1)
    return np.where(light <= 0.0031308, light * 12.92, 1.055 * light ** (1 / 2.4) - 0.055)


def _bytes(values):
    return (values.clip(0, 1) * 255).round().astype(np.uint8)
