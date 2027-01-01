"""Cable hanging from a commutator to a moving animal (MuJoCo discrete elastic rod).

Turn sign convention: counter-clockwise seen from above is positive, for both ends.
twist_command = animal turns - commutator turns. Zero means a relaxed cable.
"""
import numpy as np
import mujoco

ANIMALS = {  # body half-length, half-width, half-height, head radius, connector height
    "rat": (0.085, 0.030, 0.028, 0.022, 0.085),
    "mouse": (0.040, 0.014, 0.013, 0.011, 0.045),
}


def _rgba(c):
    return " ".join(f"{v:g}" for v in c) + " 1"


class CableSim:
    def __init__(self, cfg, timestep=0.001):
        cfg.validate()
        self.cfg, c = cfg, cfg.cable
        self.n = n = c.nodes
        self.ds = c.length / (n - 1)
        self.H = cfg.commutator.z
        self.dim = ANIMALS[cfg.animal.kind]
        zc = self.dim[4]
        drop = self.H - zc
        # Start straight (so the rest shape is straight), then ease the ends into place.
        ux, uz = np.sqrt(max(0.0, 1 - (drop / c.length) ** 2)), -drop / c.length
        self.p0 = np.array([[ux * i * self.ds, 0, self.H + uz * i * self.ds] for i in range(n)])
        self.m = mujoco.MjModel.from_xml_string(self._xml())
        self.m.opt.timestep = timestep
        self.d = mujoco.MjData(self.m)
        self._memory()
        twist = {self.m.joint(k).dofadr[0] for k in [f"cable_twist_{i}" for i in range(n - 2)] + ["cable_twist"]}
        self.m.dof_damping[[i for i in range(self.m.nv) if i not in twist]] = c.linear_density * self.ds / c.settle_time
        self.j0 = self.m.joint("cable_twist_0").qposadr[0]
        self.j1 = self.m.joint("cable_twist").qposadr[0]
        self.mc = {k: self.m.body(k).mocapid[0] for k in ("top", "end0", "end1", "animal")}
        names = [f"cable_twist_{i}" for i in range(n - 2)] + ["cable_twist"]
        self.tw_adr = np.array([self.m.joint(k).qposadr[0] for k in names])
        self.com_turns = self.animal_turns = 0.0
        self._settle()

    def _xml(self):
        cfg, c = self.cfg, self.cfg.cable
        pts = " ".join(f"{v:.6f}" for p in self.p0 for v in p)
        el = " ".join(f"{i} {i+1}" for i in range(self.n - 1))
        if c.section == "ribbon":
            rad = c.thickness / 2
            # Material axis 1 is the wide side.
            sec = f'section="box" sectionsize="{c.width/2} {rad}"'
            con = '<contact selfcollide="auto" condim="1" solref="0.003 1" solimp=".95 .99 .0005"/>'
        else:
            rad, sec = c.width / 2, ""
            con = '<contact selfcollide="auto" condim="1" ipc="true"/>'
        L, W, Hh, hr, _ = self.dim
        R, wh, nw = cfg.arena.radius, cfg.arena.wall_height, 48
        walls = ""
        for k in range(nw):
            a = 2 * np.pi * k / nw
            walls += (f'<geom type="box" size=".004 {R*np.pi/nw*1.02:.5f} {wh/2}" contype="0" conaffinity="0" '
                      f'pos="{(R+.004)*np.cos(a):.5f} {(R+.004)*np.sin(a):.5f} {wh/2}" euler="0 0 {np.degrees(a):.4f}" '
                      f'rgba=".72 .72 .72 1"/>')
        k = cfg.camera
        fw = np.array([k.look_x - k.x, k.look_y - k.y, -k.z]); fw /= np.linalg.norm(fw)
        up = np.array([0, 1.0, 0]); rt = np.cross(fw, up); rt /= np.linalg.norm(rt); up = np.cross(rt, fw)
        ax = " ".join(f"{v:.6f}" for v in (*rt, *up))
        fur = ".30 .22 .16 1"
        e0, e1, t1 = self.p0[-2], self.p0[-1], self.p0[1]
        s = lambda p: " ".join(f"{v:.6f}" for v in p)
        return f'''<mujoco>
<option integrator="discrete"/><size memory="40M"/><compiler autolimits="true"/>
<visual><global offwidth="{k.size}" offheight="{k.size}"/><headlight ambient=".45 .45 .45" diffuse=".25 .25 .25" specular="0 0 0"/>
<quality shadowsize="4096" offsamples="4"/><map znear=".005" zfar="20"/></visual>
<statistic extent="1.5" center="0 0 .5"/>
<worldbody>
<light pos=".5 .6 2.2" dir="-.2 -.25 -1" diffuse=".45 .45 .45" specular=".1 .1 .1" directional="true"/>
<geom name="floor" type="cylinder" size="{R+.01} .005" pos="0 0 -.005" rgba="{_rgba(cfg.arena.floor_color)}"/>{walls}
<camera name="cam" pos="{k.x} {k.y} {k.z}" xyaxes="{ax}" fovy="{cfg.fov():.4f}"/>
{self._wall_cameras()}
<body name="top" mocap="true" pos="{s(t1)}"/><body name="end0" mocap="true" pos="{s(e0)}"/>
<body name="end1" mocap="true" pos="{s(e1)}"/>
<body name="animal" mocap="true" pos="0 0 {Hh}">
<geom type="ellipsoid" size="{L} {W} {Hh}" pos="{-L*.75} 0 0" rgba="{fur}"/>
<geom type="ellipsoid" size="{hr*1.5} {hr} {hr}" pos="{hr*.6} 0 {hr*.4}" rgba="{fur}"/>
<geom type="sphere" size="{hr*.5}" pos="{-hr*.3} {hr*.95} {hr*.9}" rgba=".55 .40 .36 1" contype="0" conaffinity="0"/>
<geom type="sphere" size="{hr*.5}" pos="{-hr*.3} {-hr*.95} {hr*.9}" rgba=".55 .40 .36 1" contype="0" conaffinity="0"/>
<geom type="capsule" size="{W*.09}" fromto="{-L*1.7} 0 {-Hh*.6} {-L*2.9} 0 {-Hh*.75}" rgba=".62 .48 .44 1" contype="0" conaffinity="0"/>
<geom type="box" size="{hr*.5} {hr*.4} {hr*.35}" pos="0 0 {hr*1.6}" rgba=".10 .35 .20 1" contype="0" conaffinity="0"/>
</body>
<flexcomp name="cable" type="direct" dim="1" radius="{rad}" mass="{c.linear_density*c.length}" point="{pts}" element="{el}" rgba="{_rgba(c.color)}">
{con}<edge equality="true" solref=".002 1" solimp=".99 .999 .0001"/><elasticity young="{c.young}" shear="{c.shear}" damping="{c.damping}" {sec} yield="0 1000"/><pin id="0"/></flexcomp>
</worldbody>
<equality><connect body1="cable_1" body2="top" anchor="0 0 0" solref=".002 1" solimp=".99 .999 .0001"/>
<connect body1="cable_{self.n-2}" body2="end0" anchor="0 0 0" solref=".002 1" solimp=".99 .999 .0001"/><connect body1="cable_{self.n-1}" body2="end1" anchor="0 0 0" solref=".002 1" solimp=".99 .999 .0001"/></equality>
<actuator><position joint="cable_twist_0" kp=".05" kv=".0005"/><position joint="cable_twist" kp=".05" kv=".0005"/></actuator>
</mujoco>'''

    def _memory(self):
        """Lasting bends and twist. `yield` above only makes MuJoCo store a rest shape per node: two bends, one twist (radians)."""
        c, k = self.cfg.cable, self.n - 2
        a = self.m.flex_plasticadr[0] + 6 * (self.n - 1) + k          # after the edge frames and reference twists
        rest = self.d.plastic[a:a + 3 * k].reshape(k, 3); rng = np.random.default_rng(c.set_seed); s = np.linspace(0, 1, k)
        # A coil from storage (same direction everywhere) plus bends that vary along the cable.
        wave = lambda: sum(rng.normal() * np.sin(np.pi * j * s + rng.uniform(0, 2 * np.pi)) for j in range(1, 7)) / np.sqrt(3)
        u = rng.uniform(0, 2 * np.pi) if c.section == "round" else rng.choice([0, np.pi])
        b = np.stack([np.cos(u) + .6 * wave(), np.sin(u) + .6 * wave()], 1)
        if c.section == "ribbon":
            b[:, 1] = 0                                               # a ribbon only keeps bends across its thin side
        rest[:, :2] = c.set_curvature * self.ds * b / np.sqrt(1.36)
        rest[:, 2] = -2 * np.pi * c.set_twist / k

    @property
    def torque(self):
        """Torque a sensor in the commutator would read, N m. Positive means: turn counter-clockwise to relax."""
        return float(self.d.actuator_force[0])

    def _wall_cameras(self):
        """Five 90 degree views per wall camera; render.py joins them into one fisheye picture."""
        from .geometry import FisheyeModel
        out = ""
        for i, w in enumerate(self.cfg.wall_cameras):
            f = FisheyeModel(w, self.cfg.arena); r, u, d = f.R
            for k, (x, y) in enumerate(((r, u), (-d, u), (d, u), (r, -d), (r, d))):        # front, right, left, up, down
                out += f'<camera name="wall{i}_{k}" pos="{f.p[0]:.6f} {f.p[1]:.6f} {f.p[2]:.6f}" xyaxes="{" ".join(f"{v:.8f}" for v in (*x, *y))}" fovy="90"/>'
        return out

    def _set_ends(self, pos, yaw_turns):
        x, y, z = pos
        self.d.mocap_pos[self.mc["end1"]] = x, y, z
        self.d.mocap_pos[self.mc["end0"]] = x, y, z + self.ds
        a = 2 * np.pi * yaw_turns
        b = self.mc["animal"]
        self.d.mocap_pos[b] = x, y, z - self.dim[4] + self.dim[2]
        self.d.mocap_quat[b] = np.cos(a / 2), 0, 0, np.sin(a / 2)

    def _settle(self, t=1.5):
        top0, top1 = self.p0[1].copy(), np.array([0, 0, self.H - self.ds])
        e0, e1 = self.p0[-1].copy(), np.array([0.0, 0, self.dim[4]])
        f0, f1 = self.p0[-2].copy(), e1 + [0, 0, self.ds]
        steps = int(t / self.m.opt.timestep)
        for i in range(steps):
            s = min(1.0, i / (0.6 * steps)); s = s * s * (3 - 2 * s)
            self._set_ends(e1, 0)
            self.d.mocap_pos[self.mc["top"]] = top0 + s * (top1 - top0)
            self.d.mocap_pos[self.mc["end1"]] = e0 + s * (e1 - e0)
            self.d.mocap_pos[self.mc["end0"]] = f0 + s * (f1 - f0)
            mujoco.mj_step(self.m, self.d)
        self.pos = e1

    def advance(self, dt, pos, animal_turns, com_turns):
        """Move both ends linearly to new targets over dt."""
        k = max(1, round(dt / self.m.opt.timestep))
        p0, a0, c0 = np.array(self.pos, float), self.animal_turns, self.com_turns
        for i in range(1, k + 1):
            s = i / k
            self._set_ends(p0 + s * (np.asarray(pos) - p0), a0 + s * (animal_turns - a0))
            self.d.ctrl[0] = 2 * np.pi * (c0 + s * (com_turns - c0))
            self.d.ctrl[1] = 2 * np.pi * (a0 + s * (animal_turns - a0))
            # Tangents at both ends point down, so a turn seen from above is negative about them.
            self.d.ctrl[:] *= -1
            mujoco.mj_step(self.m, self.d)
        self.pos, self.animal_turns, self.com_turns = np.asarray(pos, float), animal_turns, com_turns

    @property
    def twist(self):
        return self.animal_turns - self.com_turns

    def points(self):
        return self.d.flexvert_xpos.reshape(-1, 3).copy()

    def material_frames(self):
        """Unit tangent and wide-side direction of every edge."""
        n = self.n - 1
        adr = self.m.flex_plasticadr[0]
        ref = self.d.plastic[adr:adr + 6 * n].reshape(n, 6)
        P = self.points()
        t = np.diff(P, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True)
        u = ref[:, 3:] - np.sum(ref[:, 3:] * t, 1, keepdims=True) * t
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        th = self.d.qpos[self.tw_adr][:, None]
        return t, np.cos(th) * u + np.sin(th) * np.cross(t, u)

    def internal_link(self):
        """Twist + writhe measured from the shape itself (turns, same sign as `twist`).

        Equals `twist` unless the cable has passed through itself, which changes it by 2.
        """
        P = self.points(); t, m1 = self.material_frames()
        tw = 0.0
        for i in range(len(t) - 1):
            b = np.cross(t[i], t[i + 1]); s = np.linalg.norm(b); v = m1[i]
            if s > 1e-10:
                b /= s; a = np.arctan2(s, t[i] @ t[i + 1])
                v = v * np.cos(a) + np.cross(b, v) * np.sin(a) + b * (b @ v) * (1 - np.cos(a))
            tw += np.arctan2(np.cross(v, m1[i + 1]) @ t[i + 1], v @ m1[i + 1])
        far = 50.0  # close the curve far away along the vertical end tangents
        Q = np.vstack([[P[0] + [0, 0, far]], P, [P[-1] - [0, 0, far]]])
        return -(tw / (2 * np.pi) + writhe(Q))


def writhe(P):
    A, B = P[:-1], P[1:]
    i, j = np.triu_indices(len(A), 2)
    r13, r14, r23, r24 = A[j] - A[i], B[j] - A[i], A[j] - B[i], B[j] - B[i]
    ns = [np.cross(r13, r14), np.cross(r14, r24), np.cross(r24, r23), np.cross(r23, r13)]
    ln = [np.linalg.norm(x, axis=1) for x in ns]
    ok = np.min(ln, 0) > 1e-15
    ns = [x[ok] / l[ok, None] for x, l in zip(ns, ln)]
    s = sum(np.arcsin(np.clip(np.sum(ns[k] * ns[(k + 1) % 4], 1), -1, 1)) for k in range(4))
    sg = np.sign(np.sum(np.cross(B[j] - A[j], B[i] - A[i]) * r13, 1))[ok]
    return float(np.sum(s * sg) / (2 * np.pi))
