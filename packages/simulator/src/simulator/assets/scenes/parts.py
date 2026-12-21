"""Build simple scenery from blocks, cylinders and lamps, without a 3D file.

A scene is a dictionary: name -> part. Positions are the middle of the part, sizes are full sizes, in metres:

    "table_top": {"size": (1.2, 0.7, 0.04), "pos": (9.0, 6.0, 0.88), "color": STEEL}

Optional keys: ``shape`` ("block", "cylinder" lying along y, or "lamp"), ``solid`` (False: things pass through it),
``friction`` (default: the simulator's own value).
"""

from __future__ import annotations

from collections.abc import Callable

import isaaclab.sim as sim_utils
from isaaclab.sim.spawners import SpawnerCfg
from isaaclab.sim.utils import clone
from isaaclab.utils import configclass


@clone
def spawn_parts(prim_path: str, cfg: PartsCfg, translation=None, orientation=None, **kwargs):
    root = sim_utils.create_prim(prim_path, "Xform", translation=translation, orientation=orientation)
    paints: dict[tuple, str] = {}
    for name, part in cfg.parts.items():
        path, size, shape = f"{prim_path}/{name}", part["size"], part.get("shape", "block")

        if shape == "lamp":  # a glowing rectangle that shines down
            light = {"inputs:width": size[0], "inputs:height": size[1], "inputs:intensity": 5000.0, "inputs:enableColorTemperature": True, "inputs:colorTemperature": 5600.0}
            sim_utils.create_prim(path, "RectLight", translation=part["pos"], attributes=light)
            continue
        if shape == "cylinder":
            sim_utils.create_prim(path, "Cylinder", translation=part["pos"], attributes={"radius": size[0] / 2, "height": size[1], "axis": "Y"})
        else:
            sim_utils.create_prim(path, "Cube", translation=part["pos"], scale=size, attributes={"size": 1.0})

        color = part["color"]
        if color not in paints:
            paints[color] = f"{prim_path}/Looks/paint_{len(paints)}"
            paint = sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=0.7)
            paint.func(paints[color], paint)
        sim_utils.bind_visual_material(path, paints[color])

        if part.get("solid", True):
            sim_utils.define_collision_properties(path, sim_utils.CollisionPropertiesCfg())
            if "friction" in part:
                friction = part["friction"]
                surface = sim_utils.RigidBodyMaterialCfg(static_friction=friction, dynamic_friction=friction, friction_combine_mode="min")
                surface.func(f"{path}/surface", surface)
                sim_utils.bind_physics_material(path, f"{path}/surface")
    return root


@configclass
class PartsCfg(SpawnerCfg):
    func: Callable = spawn_parts
    parts: dict[str, dict] = {}
