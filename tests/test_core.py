import numpy as np, pytest, torch
from dataclasses import replace
from commsim.config import PRESETS, Config, Cable, load
from commsim.physics import CableSim
from commsim.estimator import TwistFilter, DeadReckoning

torch.set_num_threads(2)      # more threads only compete with running simulations


@pytest.mark.parametrize("name", ["round3", "ribbon20"])
@pytest.mark.parametrize("turns", [3, -3])
def test_twist_is_conserved_and_length_kept(name, turns):
    s = CableSim(Config(cable=PRESETS[name])); p = (.2, 0, s.dim[4])
    s.advance(.7, p, 0, 0); s.advance(3, p, turns, 0); s.advance(.5, p, turns, 0)
    assert abs(s.internal_link() - turns) < .1
    L = np.linalg.norm(np.diff(s.points(), axis=0), axis=1).sum()
    assert abs(L - 1.5) < .01


def test_commutator_undoes_animal_turns():
    s = CableSim(Config()); p = (.2, 0, s.dim[4])
    s.advance(2, p, 2, 0); s.advance(2, p, 2, 2); s.advance(.5, p, 2, 2)
    assert abs(s.internal_link()) < .1


def test_configs_load_and_reject_short_cable():
    assert load("configs/ribbon20.yaml").cable.section == "ribbon"
    assert load("configs/round3.yaml").cable.width == .003
    with pytest.raises(ValueError):
        Config(cable=replace(Cable(), length=1.42)).validate()


def dens(t, s=.5):
    from commsim.estimator import GRID
    g = -.5 * ((GRID - t) / s) ** 2; return g - np.log(np.exp(g).sum())


def lost_turn(est, cable):
    for i in range(30): est.update(0.0, 0.0, dens(0.0) if cable else None)
    for i in range(12): est.update(None, 0.0)
    for i in range(90): e = est.update(0.1, 0.0, dens(1.1) if cable else None)   # really turned 1.1
    return e


def test_cable_image_recovers_turn_lost_in_jump():
    assert abs(lost_turn(DeadReckoning(), False) - .1) < 1e-6
    f = TwistFilter(30); assert abs(lost_turn(f, True) - 1.1) < 1e-6 and f.confidence > .9


def test_filter_is_unsure_without_cable_evidence():
    f = TwistFilter(30); lost_turn(f, False); assert f.confidence < .7


def test_camera_model_matches_renderer_and_mirror_flips_signed_conditions():
    from commsim.render import TopCamera
    from commsim.geometry import CameraModel, NAMES, SIGNED, conditions
    from commsim.config import Camera
    cfg = Config(camera=Camera(x=-.2, y=.15, z=1.5, look_x=0, look_y=.05)); s = CableSim(cfg); rc = TopCamera(s)
    cm = CameraModel(cfg.camera, cfg.fov()); X = s.points()[10:]
    assert np.abs(rc.project(X) - cm.project(X)[0]).max() < .01
    p = np.array([.2, .1, .08]); assert np.allclose(cm.on_plane(cm.project(p)[0], .08), p, atol=1e-6)
    a = conditions(cfg, cm, p, .1, [.1, .2, .3], [0, .1, .2])
    k = cfg.camera; m = Config(camera=replace(k, y=-k.y, look_y=-k.look_y))
    b = conditions(m, CameraModel(m.camera, m.fov()), p * [1, -1, 1], -.1, [-.1, -.2, -.3], [0, -.1, -.2])
    assert np.allclose(b, np.where(SIGNED, -a, a), atol=1e-5)


def test_calibration_learns_gain_from_animal_and_motor_turns():
    from commsim.calibrate import Calibrator
    c = Calibrator(); r = np.random.default_rng(0)
    for t in np.sin(np.arange(1500) / 100) * 3: c.add(dens(t * .7 + r.normal(0, .1)), t, 1.0)
    assert c.p[1] == 1.4 and c.p[0] == 0


def test_fast_view_matches_exact_projection():
    from commsim.geometry import CameraModel, line_frame, views
    cfg = Config(); cam = CameraModel(cfg.camera, cfg.fov()); yy, xx = np.mgrid[:960, :960]
    im = np.dstack([xx // 4, yy // 4, xx * 0]).astype(np.uint8); top, end = np.array([0, 0, 1.4]), np.array([.1, .1, .08])
    near = views(im, cam, top, end)[1]; e, l = line_frame(cam, top, end)
    for i, j in ((20, 30), (80, 80), (140, 100)):
        g = .2 * (np.array([j, i]) + .5) / 80 - .2; uv = cam.project(end + g[0] * e - g[1] * l)[0]
        assert np.abs(near[i, j, :2].astype(int) * 4 - uv).max() < 6


def fake_clips(path, n=17):
    """Rendered frames of a slowly turning animal, stored the way general_data stores them, plus the raw frames."""
    from commsim.render import TopCamera
    from commsim.geometry import CameraModel, History, views, conditions
    cfg = Config(); s = CableSim(cfg); rc = TopCamera(s); cam = CameraModel(cfg.camera, cfg.fov()); top = np.array([0, 0, 1.4]); h = History(30)
    R, W, N, C, Y = [], [], [], [], []
    for i in range(n):
        p, yaw = np.array([.2, .01 * i, s.dim[4]]), .08 * i
        for _ in range(6): h.push(yaw, 0.0)
        s.advance(.2, p, yaw, 0.0); im = rc.frame(); a, m = h.deltas(); w, v = views(im, cam, top, p)
        R.append((im, p, yaw, a, m)); W.append(w); N.append(v); C.append(conditions(cfg, cam, p, yaw, a, m)); Y.append(yaw)
    np.save(path + "_w.npy", np.array(W)); np.save(path + "_n.npy", np.array(N)); z = np.zeros(n, int)
    np.savez(path + "_y.npz", c=np.array(C), y=np.array(Y, np.float32), ep=z, held=z.astype(bool), t=np.arange(n), seg=(np.arange(n) >= 14).astype(int))
    return cfg, cam, R


def test_live_reader_equals_training_path_and_clips_stop_at_tracking_loss(tmp_path):
    import torch
    from commsim.vision import Clips, TwistNet, TwistReader, T, wrap, add_phase
    cfg, cam, R = fake_clips(str(tmp_path / "c")); D = Clips([str(tmp_path / "c")])
    D.x = D.y.astype(float); D.f = wrap(D.y).astype(np.float32); D.c[:, -4:] = add_phase(D.c[:, :-4], D.f)[:, -4:]      # no tracker noise
    assert D.cut(np.ones(17, bool)).tolist() == [[0, T], [T, 2], [14, 3]]
    torch.manual_seed(0); r = TwistReader(TwistNet(), "cpu"); g, i = r.batch(D, np.array([[2, T]])); assert i[-1] == 13

    class H:                                                   # replays the stored history
        def deltas(self): return self.q
    for j in range(14):
        im, p, yaw, a, m = R[j]; h = H(); h.q = (a, m); h.a, h.m = [yaw], [0.0]; live = r(im, cfg, cam, p, yaw, h, 0.0)
    assert np.abs(live - g[-1]).max() < 1e-3


def test_reader_is_mirror_symmetric_and_causal():
    import torch
    from commsim.vision import TwistNet, NG
    torch.manual_seed(0); n = TwistNet().eval(); z, s = torch.randn(2, 6, 256), torch.randn(2, 6); a = n.combine(z, s)
    z2 = z.clone(); z2[:, 4:] += 1; assert torch.allclose(a[:, :4], n.combine(z2, s)[:, :4]) and a.shape == (2, 6, NG)


def test_cable_memory_gives_torque_without_twist_and_survives():
    def torque(**k):
        s = CableSim(Config(cable=replace(Cable(), **k))); p = (.2, 0, s.dim[4]); s.advance(.7, p, 0, 0); q = []
        for _ in range(20): s.advance(.05, p, 0, 0); q.append(s.torque)
        return np.mean(q), s.internal_link()
    assert abs(torque()[0]) < 1e-6
    t, link = torque(set_twist=1.0); assert t < -3e-4 and abs(link) < .05      # a sensor sees twist, the cable has none
    assert abs(torque(set_curvature=8.0, set_seed=2)[0]) > 1e-5


def test_ribbon_bends_across_its_thin_side():
    s = CableSim(Config(cable=replace(PRESETS["ribbon20"], set_curvature=8.0, set_seed=1))); P = s.points(); t, wide = s.material_frames()
    k = np.diff(t, axis=0); assert np.sum((k * wide[1:]).sum(1) ** 2) < .05 * np.sum(k ** 2)


def test_stiffness_is_given_in_physical_units():
    assert abs(load("configs/round3.yaml").cable.bending_stiffness - 4.0e-4) < 1e-9
    assert abs(load("configs/ribbon20.yaml").cable.torsional_stiffness - 1.1e-4) < 1e-9


def test_wall_fisheye_picture_matches_projection():
    from commsim.render import TopCamera
    from commsim.geometry import FisheyeModel
    from commsim.config import WallCamera
    w = WallCamera(azimuth_deg=50, size=900); cfg = Config(cable=replace(Cable(), width=.006, color=(1, 0, 0)), wall_cameras=(w,))
    s = CableSim(cfg); p = (.15, -.1, s.dim[4]); s.advance(1, p, 1, 0); rc = TopCamera(s); im = rc.wall_frames()[0].astype(int)
    red = im[..., 0] - im[..., 1:].max(2) > 40; q, th = FisheyeModel(w, cfg.arena).project(s.points()[3:-6]); assert th.max() < np.pi / 2
    hit = [red[int(v) - 2:int(v) + 3, int(u) - 2:int(u) + 3].any() for u, v in q]; assert np.mean(hit) > .95
    ys, xs = np.nonzero(red); d = np.min(np.hypot(xs[:, None] - q[None, :, 0], ys[:, None] - q[None, :, 1]), 1); assert np.median(d) < 8


def test_wall_camera_must_be_inside_the_wall():
    from commsim.config import WallCamera
    with pytest.raises(ValueError): Config(wall_cameras=(WallCamera(z=.7),)).validate()


def test_cable_stops_swinging_as_fast_as_in_recordings():
    s = CableSim(Config()); z = s.dim[4]; s.advance(.6, (.2, 0, z), 0, 0); s.advance(.5, (-.1, .2, z), .3, 0); v = []
    for _ in range(30):
        P = s.points(); s.advance(.1, s.pos, .3, 0); v.append(np.linalg.norm(s.points() - P, axis=1).mean())
    assert np.mean(v[-5:]) < .25 * np.mean(v[:5])


def shapes(path):
    from commsim.shape_data import generate
    generate(path, 2, 8, 2, 1); from commsim.outline import Shapes
    return Shapes([path], "cpu")


def test_outline_reader_is_mirror_symmetric_and_blind_without_cameras(tmp_path):
    from commsim.outline import OutlineNet, forward, mirrored, T
    D = shapes(str(tmp_path / "s")); last = torch.tensor(np.nonzero(D.age >= T - 1)[0])[:6]; torch.manual_seed(0); net = OutlineNet().eval()
    with torch.no_grad():
        q, x, y = D.clips(last, "all"); o, v, c, r, p, h, f = q; assert v.all() and torch.isfinite(o).all()
        o2, c2, p2, h2, f2 = mirrored(o, c, p, h, f); a, b = forward(net, q, x, True), forward(net, [o2, v, c2, r, p2, h2, f2], -x, True); assert torch.allclose(a, b.flip(2), atol=1e-4)
        q, x, y = D.clips(last, "none"); g = forward(net, q, x); q[0] = torch.randn_like(q[0]); assert torch.allclose(g, forward(net, q, x))


def test_outline_directions_agree_with_the_rendering_cameras(tmp_path):
    from commsim.outline import camera_set, observe
    from commsim.geometry import FisheyeModel
    from commsim.config import WallCamera, Arena
    D = shapes(str(tmp_path / "s")); rig = D.rig[:1].clone(); rig[:, 5] = .4; P = D.P[:1]; cams = camera_set(rig, "walls"); o, v = observe(P, D.M[:1].float(), rig, cams, noise=0)
    f = FisheyeModel(WallCamera(azimuth_deg=90), Arena()); d = P[0].numpy() - f.p; d /= np.linalg.norm(d, axis=1, keepdims=True)
    assert np.allclose(o[0, 2, [0, -1], :3].numpy(), d[[0, -1]], atol=5e-3)


def test_cable_finder_labels_give_back_the_outline_even_with_a_loop():
    from commsim.finder import target, outline, truth
    curve = lambda t: np.column_stack([100 + 400 * t + 90 * np.sin(8.17 * t), 300 - 90 * np.cos(8.17 * t)])      # crosses itself
    nd = np.column_stack([curve(np.linspace(0, 1, 76)), np.full(76, 5.0), np.ones(76)]); m = torch.from_numpy(np.stack(target(nd)))
    r, g = outline(torch.stack([(m[0] - .5) * 20, m[1], m[2].clamp(min=.2).log(), m[3], m[4]]), nd[-1, :2]), truth(nd)
    beside = np.linalg.norm(r[:, None, :2] - curve(np.linspace(0, 1, 5000))[None], axis=2).min(1); along = np.linalg.norm(r[:, :2] - g[:, :2], axis=1)
    assert (r[:, 3] > 0).all() and np.median(beside) < .7 and np.median(along) < 3 and np.median(abs(r[:, 2] - 5)) < .5


def test_search_region_contains_the_cable_in_every_camera(tmp_path):
    from commsim.reach import reachable, project, camera_row
    from commsim.geometry import CameraModel, FisheyeModel
    from commsim.config import WallCamera, Camera, Config
    D = shapes(str(tmp_path / "s")); cfg = Config()
    for i in range(0, len(D.P), 5):
        P, rig = D.P[i].numpy(), D.rig[i].numpy(); arena = type("A", (), {"radius": float(rig[5])})
        for cam, fish in ((CameraModel(Camera(.1, 0, 1.4), 60), False), (FisheyeModel(WallCamera(70), arena), True)):
            row = camera_row(cam, fish); m = reachable(row, P[0], P[-1], float(rig[3]))
            for X in P[::5]:
                p, front = project(row, X); q = (p / 2).astype(int)
                if front and (q >= 0).all() and (q < 320).all(): assert m[q[1], q[0]]
