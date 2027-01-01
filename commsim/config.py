"""All user-selectable settings. Units: metres, kilograms, seconds, degrees where named."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict, replace
import math
import yaml


@dataclass
class Cable:
    section: str = "round"          # "round" | "ribbon"
    width: float = 0.003            # round: diameter; ribbon: wide side
    thickness: float = 0.003        # ribbon: thin side (ignored for round)
    length: float = 1.5
    linear_density: float = 0.012   # kg/m
    young: float = 1.006e8            # effective modulus, sets bending stiffness
    shear: float = 3.40e7            # effective modulus, sets torsional stiffness
    damping: float = 0.1            # internal, resists fast bending
    settle_time: float = 0.5        # s, decay time of free motion under drag; a swing decays about half as fast
    set_curvature: float = 0.0      # 1/m, bend the cable keeps when laid free (0.1 m radius coil = 10)
    set_twist: float = 0.0          # turns along the whole cable left from earlier use
    set_seed: int = 0               # where the lasting bends are
    nodes: int = 76
    color: tuple = (0.10, 0.10, 0.12)
    marker: str = "none"            # "none" | "stripe" (coloured line along one edge/side)
    marker_color: tuple = (0.85, 0.08, 0.08)

    def _shape(self):
        """Second moments of area: bending across the soft direction, and the torsion constant."""
        if self.section == "ribbon":
            return self.width * self.thickness ** 3 / 12, self.width * self.thickness ** 3 / 3
        return math.pi * self.width ** 4 / 64, math.pi * self.width ** 4 / 32

    @property
    def bending_stiffness(self):        # EI, N m^2
        return self.young * self._shape()[0]

    @property
    def torsional_stiffness(self):      # GJ, N m^2 (torque per twist angle per length)
        return self.shear * self._shape()[1]


@dataclass
class Camera:
    x: float = 0.10                 # offset from the commutator axis
    y: float = 0.0
    z: float = 1.40
    look_x: float = 0.10            # point on the floor the camera looks at
    look_y: float = 0.0
    fov_deg: float = 0.0            # 0 = just wide enough to see the whole floor
    size: int = 960                 # square image, pixels
    fps: float = 30.0


@dataclass
class WallCamera:
    """180 degree fisheye (equidistant) set flush in the arena wall, facing the commutator axis."""
    azimuth_deg: float = 0.0
    z: float = 0.48
    tilt_deg: float = -20.0         # below the horizon is negative
    size: int = 1280                # square image, pixels across 180 degrees


@dataclass
class Arena:
    radius: float = 0.40
    wall_height: float = 0.50
    floor_color: tuple = (0.82, 0.82, 0.80)


@dataclass
class Commutator:
    z: float = 1.40
    max_speed: float = 1.0          # turns/s
    max_accel: float = 4.0          # turns/s^2
    latency: float = 0.07           # s from image to motor motion


@dataclass
class Animal:
    kind: str = "rat"               # "rat" | "mouse"
    jump_rate: float = 2.0          # jumps per minute
    jump_blackout: float = 0.4      # s of unusable tracking around a jump
    turn_bias: float = 0.10         # net turning preference, turns per metre walked
    seed: int = 0


@dataclass
class Config:
    cable: Cable = field(default_factory=Cable)
    camera: Camera = field(default_factory=Camera)
    arena: Arena = field(default_factory=Arena)
    commutator: Commutator = field(default_factory=Commutator)
    animal: Animal = field(default_factory=Animal)
    wall_cameras: tuple = ()

    def validate(self):
        c = self.cable
        if c.section not in ("round", "ribbon"):
            raise ValueError(f"cable.section must be 'round' or 'ribbon', got {c.section!r}")
        if c.marker not in ("none", "stripe"):
            raise ValueError(f"cable.marker must be 'none' or 'stripe', got {c.marker!r}")
        if self.animal.kind not in ("rat", "mouse"):
            raise ValueError(f"animal.kind must be 'rat' or 'mouse', got {self.animal.kind!r}")
        for w in self.wall_cameras:
            if not 0 < w.z <= self.arena.wall_height:
                raise ValueError(f"wall camera height {w.z} m is outside the wall (0 to {self.arena.wall_height} m)")
        reach = math.hypot(self.arena.radius, self.commutator.z)
        if c.length < reach * 1.005:
            raise ValueError(f"cable ({c.length:.2f} m) cannot reach the arena edge; "
                             f"needs more than {reach:.2f} m")
        return self

    def fov(self):
        k = self.camera
        if k.fov_deg > 0:
            return k.fov_deg
        off = self.arena.radius * 1.04 + math.hypot(k.x - k.look_x, k.y - k.look_y)
        off += math.hypot(k.look_x, k.look_y)
        return 2 * math.degrees(math.atan(off / k.z))


PRESETS = {
    "round3": Cable(),
    "ribbon20": Cable(section="ribbon", width=0.020, thickness=0.001, linear_density=0.025,
                      young=5e7, shear=1.7e7, color=(0.45, 0.46, 0.48)),
}


def load(path):
    """Read a YAML file; `cable.preset` picks a base and other keys override it."""
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    cab = dict(raw.get("cable") or {})
    ei, gj = cab.pop("bending_stiffness", None), cab.pop("torsional_stiffness", None)     # N m^2, what one can measure
    cable = replace(PRESETS[cab.pop("preset", "round3")], **cab); a, b = cable._shape()
    if ei is not None: cable = replace(cable, young=float(ei) / a)
    if gj is not None: cable = replace(cable, shear=float(gj) / b)
    return Config(cable, Camera(**(raw.get("camera") or {})), Arena(**(raw.get("arena") or {})),
                  Commutator(**(raw.get("commutator") or {})), Animal(**(raw.get("animal") or {})),
                  tuple(WallCamera(**w) for w in raw.get("wall_cameras") or ())).validate()


def to_dict(cfg):
    return asdict(cfg)
