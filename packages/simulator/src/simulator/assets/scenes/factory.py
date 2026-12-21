"""A simple factory hall, 11 m x 9.4 m and 4 m high. The robot cell is in the middle, around x = 9, y = 6."""

from isaaclab.assets import AssetBaseCfg

from .parts import PartsCfg

CONCRETE = (0.33, 0.33, 0.32)
WALL = (0.62, 0.64, 0.62)
LOWER_WALL = (0.30, 0.34, 0.32)
DARK_STEEL = (0.16, 0.17, 0.18)
SAFETY_YELLOW = (0.80, 0.55, 0.03)
RACK_ORANGE = (0.75, 0.22, 0.03)
CARDBOARD = (0.48, 0.32, 0.17)
PLASTIC_GREEN = (0.10, 0.28, 0.17)
DOOR = (0.45, 0.47, 0.48)

_X0, _X1, _Y0, _Y1, _HIGH = 3.5, 14.5, 1.6, 11.0, 4.0
_XM, _YM, _LX, _LY = (_X0 + _X1) / 2, (_Y0 + _Y1) / 2, _X1 - _X0, _Y1 - _Y0

PARTS: dict[str, dict] = {
    "floor": {"size": (_LX, _LY, 0.1), "pos": (_XM, _YM, -0.05), "color": CONCRETE},
    "roof": {"size": (_LX, _LY, 0.1), "pos": (_XM, _YM, _HIGH + 0.05), "color": WALL, "solid": False},
    # The lamp whose brightness and colour change in every episode. It has the name of the lamp in the other scenes.
    "RectLight": {"shape": "lamp", "size": (3.0, 2.0), "pos": (9.0, 6.9, _HIGH - 0.12)},
    "lamp_frame": {"size": (3.1, 2.1, 0.08), "pos": (9.0, 6.9, _HIGH - 0.05), "color": DARK_STEEL, "solid": False},
    # Roller door behind the robot
    "door": {"size": (2.6, 0.06, 2.8), "pos": (9.0, _Y0 + 0.03, 1.4), "color": DOOR, "solid": False},
    "door_top": {"size": (2.9, 0.25, 0.3), "pos": (9.0, _Y0 + 0.12, 2.95), "color": SAFETY_YELLOW, "solid": False},
}

for _name, _size, _pos in (
    ("back", (_LX, 0.1), (_XM, _Y0 - 0.05)),
    ("front", (_LX, 0.1), (_XM, _Y1 + 0.05)),
    ("left", (0.1, _LY), (_X0 - 0.05, _YM)),
    ("right", (0.1, _LY), (_X1 + 0.05, _YM)),
):
    PARTS[f"wall_{_name}"] = {"size": (*_size, _HIGH), "pos": (*_pos, _HIGH / 2), "color": WALL}
    # A darker band at the bottom, as in many factories; it sticks out 1 cm on both sides.
    PARTS[f"wall_{_name}_low"] = {"size": (_size[0] + 0.02, _size[1] + 0.02, 1.1), "pos": (*_pos, 0.55), "color": LOWER_WALL, "solid": False}

for _i in range(7):  # slats of the roller door
    PARTS[f"door_slat_{_i}"] = {"size": (2.6, 0.08, 0.03), "pos": (9.0, _Y0 + 0.05, 0.35 + 0.38 * _i), "color": DARK_STEEL, "solid": False}

for _i, _x in enumerate((7.2, 10.8)):  # columns and roof beams
    PARTS[f"column_{_i}"] = {"size": (0.22, 0.22, _HIGH), "pos": (_x, 2.9, _HIGH / 2), "color": DARK_STEEL}
    PARTS[f"column_{_i}_guard"] = {"size": (0.26, 0.26, 0.9), "pos": (_x, 2.9, 0.45), "color": SAFETY_YELLOW}
    PARTS[f"beam_{_i}"] = {"size": (0.18, _LY, 0.25), "pos": (_x, _YM, _HIGH - 0.13), "color": DARK_STEEL, "solid": False}

for _side, _x in (("left", 5.5), ("right", 12.5)):  # shelves with boxes along the back wall
    for _i, (_dx, _dy) in enumerate(((-1.3, -0.4), (1.3, -0.4), (-1.3, 0.4), (1.3, 0.4))):
        PARTS[f"rack_{_side}_post_{_i}"] = {"size": (0.08, 0.08, 2.9), "pos": (_x + _dx, 2.3 + _dy, 1.45), "color": DARK_STEEL}
    for _i, _z in enumerate((0.35, 1.35, 2.35)):
        PARTS[f"rack_{_side}_shelf_{_i}"] = {"size": (2.7, 0.9, 0.08), "pos": (_x, 2.3, _z), "color": RACK_ORANGE}
        for _k, (_dx, _w, _h) in enumerate(((-0.85, 0.65, 0.55), (0.0, 0.75, 0.42), (0.85, 0.6, 0.62))):
            _color = PLASTIC_GREEN if (_i + _k) % 3 == 1 else CARDBOARD
            PARTS[f"rack_{_side}_box_{_i}_{_k}"] = {"size": (_w, 0.65, _h), "pos": (_x + _dx, 2.35, _z + 0.04 + _h / 2), "color": _color}

for _name, _size, _pos in (  # yellow lines on the floor around the robot cell
    ("back", (4.0, 0.08), (9.0, 4.9)),
    ("front", (4.0, 0.08), (9.0, 8.0)),
    ("left", (0.08, 3.18), (7.0, 6.45)),
    ("right", (0.08, 3.18), (11.0, 6.45)),
):
    PARTS[f"line_{_name}"] = {"size": (*_size, 0.004), "pos": (*_pos, 0.002), "color": SAFETY_YELLOW, "solid": False}

FACTORY_CFG = AssetBaseCfg(spawn=PartsCfg(parts=PARTS))
