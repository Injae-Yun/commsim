"""Top-view camera image. The cable is redrawn smoothly so that twist and markers are visible."""
import numpy as np
import mujoco
from scipy.interpolate import CubicSpline


class TopCamera:
    def __init__(self, sim, sub=4):
        self.sim, self.sub = sim, sub
        k = sim.cfg.camera
        self.r = mujoco.Renderer(sim.m, k.size, k.size, max_geom=6000)
        self.opt = mujoco.MjvOption()
        self.opt.flags[mujoco.mjtVisFlag.mjVIS_FLEXSKIN] = False
        self.opt.flags[mujoco.mjtVisFlag.mjVIS_FLEXVERT] = False
        self.opt.flags[mujoco.mjtVisFlag.mjVIS_FLEXEDGE] = False
        self.opt.flags[mujoco.mjtVisFlag.mjVIS_FLEXFACE] = False

    def _geom(self, kind, size, pos, mat, color):
        s = self.r.scene
        if s.ngeom >= s.maxgeom:
            raise RuntimeError("render scene is full")
        g = s.geoms[s.ngeom]
        mujoco.mjv_initGeom(g, kind, np.asarray(size, float), pos, mat.ravel(), np.array([*color, 1], np.float32))
        g.specular, g.shininess = 0.2, 0.3
        s.ngeom += 1

    def frame(self):
        sim, c = self.sim, self.sim.cfg.cable
        self.r.update_scene(sim.d, "cam", self.opt)
        P = sim.points(); t, m1 = sim.material_frames()
        s = np.arange(len(P)); sm = s[:-1] + 0.5
        q = np.linspace(0, len(P) - 1, self.sub * (len(P) - 1) + 1)
        C = CubicSpline(s, P)(q); mid = (C[1:] + C[:-1]) / 2
        T = np.diff(C, axis=0); ln = np.linalg.norm(T, axis=1); T /= ln[:, None]
        # Interpolate the material direction, handling up to half a turn per edge.
        qm = np.clip((q[1:] + q[:-1]) / 2, sm[0], sm[-1]); k = np.minimum(qm - 0.5, len(m1) - 1.001).astype(int)
        f = (qm - sm[k])[:, None]
        a, b, ta = m1[k], m1[k + 1], T
        a = a - np.sum(a * ta, 1, keepdims=True) * ta; a /= np.linalg.norm(a, axis=1, keepdims=True)
        b = b - np.sum(b * ta, 1, keepdims=True) * ta; b /= np.linalg.norm(b, axis=1, keepdims=True)
        ang = np.arctan2(np.sum(np.cross(a, b) * ta, 1), np.sum(a * b, 1))[:, None] * f
        M = np.cos(ang) * a + np.sin(ang) * np.cross(ta, a)
        N = np.cross(T, M)
        B, E = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CAPSULE
        for i in range(len(mid)):
            R = np.column_stack([M[i], N[i], T[i]])
            if c.section == "ribbon":
                h, w, l = c.thickness / 2, c.width / 2, ln[i] * 0.53
                self._geom(B, (w, h, l), mid[i], R, c.color)
                if c.marker == "stripe":
                    self._geom(B, (w * .08, h * 1.15, l), mid[i] + M[i] * w * .93, R, c.marker_color)
            else:
                r = c.width / 2
                self._geom(E, (r, r, ln[i] / 2), mid[i], R, c.color)
                if c.marker == "stripe":
                    self._geom(E, (r * .55, r * .55, ln[i] / 2), mid[i] + M[i] * r * .55, R, c.marker_color)
        return self.r.render()

    def project(self, X):
        """World points to pixel coordinates (ideal pinhole)."""
        k, m = self.sim.cfg.camera, self.sim.m
        R = np.zeros(9); mujoco.mju_quat2Mat(R, m.cam_quat[0]); R = R.reshape(3, 3)
        p = (np.atleast_2d(X) - m.cam_pos[0]) @ R
        f = k.size / 2 / np.tan(np.radians(m.cam_fovy[0]) / 2)
        return np.column_stack([k.size / 2 + f * p[:, 0] / -p[:, 2], k.size / 2 - f * p[:, 1] / -p[:, 2]])

    def close(self):
        self.r.close()
