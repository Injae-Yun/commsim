# commsim: reading tether twist from video for a motorised commutator

Animals in freely moving recordings are often tethered by a cable that twists as they turn. A motorised commutator
can unwind it, but it has to know how far the cable is twisted. This project estimates that from cameras instead of a
torque sensor, and trains the estimator in a physics simulation where the true twist is known.

![Simulated camera views](docs/simulated_views.png)

*Simulated top camera and two fisheye cameras set into the arena wall. Green dots: true cable position, used as training labels.*

**Status: work in progress, simulation only.** Nothing here has been tested on hardware or on real video with known
twist. Simulated camera pictures (top + two wall fisheyes) are now connected end-to-end to the motor controller in
closed-loop simulation, but the cable finder does not yet work reliably on real recordings.

## Why not a torque sensor?

The project started from a torque-based commutator that turned the wrong way. In the simulator, torque depends on more
than twist: bends the cable keeps from storage, and where the animal stands, also matter. The table shows a perfectly
calibrated sensor at 9 animal positions (4 random bend patterns in the "used" rows).

| Cable | True twist (turns) | Sensor reading, median | Range |
|---|---|---|---|
| 3 mm round, new | 1 | 0.90 | 0.87 to 0.95 |
| 3 mm round, used | 0 | 0.06 | −0.70 to 0.73 |
| 3 mm round, used | 1 | 0.59 | −0.02 to 1.35 |
| 20 × 1 mm ribbon, new | 0 | 0.00 | −0.98 to 0.67 |
| 20 × 1 mm ribbon, used | 1 | 1.17 | 0.77 to 1.63 |

"Used" means lasting bends of about 5 /m (20 cm radius). At three turns the direction was always right, so the problem
is mainly at low twist. Reproduce with `python tools/torque_bias.py`.

## Approach

1. **Count turns.** Twist = animal turns − motor turns. This is accurate until tracking fails, for example in a jump.
   Afterwards the fraction of a turn is still known from the heading, but whole turns may be lost.
2. **Find the cable** in each picture as an ordered curve from commutator to animal (`finder.py`).
3. **Read the missing whole turns** from the cable's shape over 2 s (`outline.py`). The network also gets the animal and
   motor rotation within those 2 s, so it sees how the shape responds to known turning.
4. **Planned:** check the answer by simulating the candidate twists and comparing them with the video, and hold the motor
   while the answer is uncertain.

Separating steps 2 and 3 means the twist reader trains on shapes alone. Cameras are placed at random during training, so
moving a camera should not require new simulations.

## Results

Both networks were tested on two cables whose sizes were **excluded when training the twist reader**, with twist over
±5 turns and unknown stiffness, damping and lasting bends. All of this is simulated.

### From pictures

Top + two wall cameras (`finder2` + 1D Conv `outline4_ft`, 24 rigs per cable). The cable finder's training did include similar cable sizes.

| | Round: exact turn | Round: within 1 | Round: direction | Ribbon: exact turn | Ribbon: direction |
|---|---|---|---|---|---|
| No cameras (control) | 21% | 39% | 63% | 19% | 58% |
| **Pictures (top + two wall)** | **75%** | **94%** | **99%** | **93%** | **97%** |
| Pictures with poor exposure, blur, noise | 73% | 93% | 99% | 94% | 98% |
| Ideal outlines (upper limit) | 82% | 98% | 99% | 99% | 100% |

The gap to the last row is what better cable detection could still gain. When the reader was over 90% confident on
pictures, it was right 98% of the time on the round cable (35% of clips) and 100% on the ribbon (59% of clips).

### Closed-loop control (simulation)

60 s episodes with jumps (tracking losses), unknown initial twist (0 to ±3 turns) and random lasting bends/leftover twist
(`--memory`), comparing heading-only turn counting against `finder2` + `outline4_ft` driving the motor (`run.py`):

| Cable | Method | Mean \|twist\| (turns) | 95th pct | Time > 1 turn | Estimate within 0.5 t |
|---|---|---:|---:|---:|---:|
| Round (8 seeds) | Heading only | 1.90 | 2.71 | 60% | 15% |
| **Round (8 seeds)** | **Pictures + filter** | **0.56** | **1.45** | **20%** | **72%** |
| Ribbon (4 seeds) | Heading only | 1.91 | 2.71 | 62% | 15% |
| **Ribbon (4 seeds)** | **Pictures + filter** | **0.39** | **1.35** | **11%** | **89%** |

### From ideal outlines, by camera

Twist reader trained on 2,648 rigs and tested on 60 rigs per cable, with 1.5 px noise.

| Cameras | Round: exact turn | Round: within 1 | Round: direction | Ribbon: exact turn | Ribbon: direction |
|---|---|---|---|---|---|
| None (control) | 16% | 36% | 61% | 18% | 59% |
| Top | 46% | 82% | 96% | 20% | 63% |
| Two wall | 64% | 89% | 98% | 95% | 97% |
| Top + two wall | 65% | 91% | 98% | 95% | 98% |

- **Wall cameras matter most for the ribbon.** From above it was barely better than the control.
- **For the round cable, direction is easier than the exact count.**
- **The control is essential.** Earlier versions scored well without looking at the cable, because the recent direction
  of turning gave the answer away. Every evaluation now includes a run with the cameras off.

### What does not work yet

- **Real recordings.** On the top-view recordings described below, the finder marked parts of the cable on the floor but also
  marked equipment and furniture outside the arena. Its output there is not usable. It was trained only on simulated rooms.
- **Heavily bent round cables in closed loop.** When a round cable has both strong lasting bends and leftover twist, the
  Bayesian filter (`TwistFilter`) can temporarily lock onto an adjacent integer turn with high confidence. Increasing the
  filter time constant `tau` reduces this.

## Where the numbers come from

Each value is marked as **given** (the setup being modelled), **video** (estimated from recordings) or **assumed**.

### Reference setup

| Parameter | Value | Source | Reason |
|---|---|---|---|
| Arena diameter | 0.80 m | given | |
| Commutator height, cable length | 1.40 m, 1.5 m | given | Reaching the arena edge takes 1.46 m, which leaves little slack |
| Cables | 3 mm round, 20 × 1 mm ribbon | given | |
| Top camera | 10 cm off axis, 1.40 m high | given | The commutator occupies the centre |
| Wall height | 0.50 m | given | |
| Wall cameras | 0.48 m high, 180° fisheye, 20° down | assumed | Flush in the wall, so the animal cannot reach a protruding camera. In an early comparison, 20 cm was worse and 70 cm only slightly better |
| Angle between wall cameras | 90° | assumed | A bend seen end-on by one is seen from the side by the other |
| Mass per length | 12 g/m round, 25 g/m ribbon | assumed | Equals 1700 and 1250 kg/m³, plausible for copper in plastic |
| Round bending stiffness (EI) | 4.0e-4 N·m² | video, weak | See below |
| Round torsional stiffness (GJ) | 2.7e-4 N·m² | assumed | 0.68 × EI |
| Ribbon EI, GJ | 8.3e-5, 1.1e-4 N·m² | assumed | Soft plastic, effective modulus 50 MPa |
| Settling time | 0.5 s | video, weak | See below |
| Motor | 1 turn/s, 4 turns/s², 70 ms delay | assumed | |
| Jumps | 0.3 to 1.6 turns in 0.25 to 0.45 s | assumed | Fast enough to break tracking and lose a turn |

### What was extracted from real video

The source is a set of top-view open-field recordings of a tethered mouse (640 × 480, 30 fps). They are not included here.
The cable itself was no longer available, so its mechanics had to be inferred from the pictures.

**Bending stiffness, from loop size.** A stiff cable makes wide loops and a soft one collapses into tight loops. Measured by
eye at six places, with the arena diameter as scale, loop radius was 2 to 9 cm (median about 4 cm). The simulation gives:

| EI (N·m²) | 3.8e-5 | 7.5e-5 | 1.5e-4 | 3.0e-4 | 6.0e-4 | 1.2e-3 | 2.4e-3 |
|---|---|---|---|---|---|---|---|
| Loop radius, median (cm) | 1.2 | 1.1 | 2.0 | 2.6 | 4.2 | 3.9 | 2.9 |
| Middle half (cm) | 0.3–3.9 | 0.6–3.7 | 0.9–5.2 | 1.5–6.9 | 2.5–8.2 | 2.1–10.9 | 1.6–10.2 |

This argues against the softest cables, but it does **not** pin down one value: the spread is wide and the median stops
rising above 6e-4. The chosen 4.0e-4 is a working value inside a plausible range of about 1.5e-4 to 1.2e-3.
Reproduce the simulated side with `python tools/loop_radius.py configs/round3.yaml`.

**Damping, from swinging.** When the animal stands still, the cable swings on and settles. An exponential decay was fitted
to cable speed over 25 or 26 still periods in each of three recordings:

| Recording | Decay time | Bootstrap 16–84% |
|---|---|---|
| A | 0.47 s | 0.35–0.67 s |
| B | 1.41 s | 0.86–2.37 s |
| C | not determined | 0.34–4.97 s |

`settle_time` is the decay time of free motion under drag. A lightly damped swing decays about half as fast, so 0.5 s
corresponds to roughly 1 s in this table. The measurement is
noisy because small head movements keep driving the cable. Script: `tools/swing_decay.py`.

**What video could not give.** The floor was overexposed (red channel at least 250 on 98% of it), so a white cable
disappeared against it, and the commutator was out of frame. Twist cannot be labelled in these recordings. For new
recordings, use a darker exposure, a cable that contrasts with the floor, and a view of the whole cable.

### Training ranges

Cable properties are usually unknown, so training covers ranges instead of one tuned cable. Each rig draws new values.

| Parameter | Range | Reason |
|---|---|---|
| Round diameter | 1.5–6 mm | Brackets 3 mm by a factor of two |
| Ribbon width, thickness | 6–25 mm, 0.5–1.5 mm | Brackets 20 × 1 mm |
| Stiffness | 0.4–8 × nominal | For 3 mm round this is 6e-5 to 1.2e-3 N·m², covering the plausible range above |
| GJ relative to EI | varied by 1.5 × either way | Cable construction is unknown |
| Mass per length | varied by 1.5 × either way | Same |
| Settling time | 0.3–1.5 s | About 0.6–3 s as swing decay. Covers recording B, and A only at the upper end of its interval |
| Lasting bends | up to 10 /m nominal, in 75% of rigs | Storage coils down to 10 cm radius |
| Leftover twist | SD 0.5 turn, in 75% of rigs | Earlier use. Not told to the network |
| Commutator height | 1.0–1.8 m | Brackets 1.40 m |
| Arena radius | 0.20–0.50 m | Small to large open fields |
| Cable length | 1.2–10% over the minimum reach | The reference cable has 3% |
| Top camera | 0–40 cm off axis, −10 to +60 cm from commutator height | Any practical mounting |
| Wall cameras | 30–55 cm high, tilt −34° to +11° | Near the top of common walls |
| Twist | ±5 turns | Beyond what a working controller should allow |
| Outline noise | 0.5–3 px | Imperfect cable detection |

The network is told cable type, size, length and camera positions, which can be measured with a ruler. It is not told stiffness,
damping, lasting bends or leftover twist.

Pictures are 0.2 s apart and 10 are used. In an early test on simulated outlines, going from one picture to four helped more
than going from four to eight.

## Limits

- Real cables have friction between strands and can take on new bends during a session. Neither is modelled.
- The same ends and the same twist can give different shapes, depending on the cable's past. This limits any method that
  relies on shape, and is strongest for ribbons.
- Animal motion is a simple walking and jumping model, not fitted to tracked animals.
- Simulated pictures are cleaner than real ones, so accuracy on a real rig will probably be lower.

## Run

Training was developed on Windows with an NVIDIA GPU.

```
pip install -r requirements.txt
python -m pytest -q
python -m commsim.run configs/round3.yaml --method heading --video out/demo.mp4   # closed loop, turn counting only

# twist reader
python -m commsim.shape_data --out data/shape_round3 --rigs 60 --seed 900000 --config configs/round3.yaml      # test sets
python -m commsim.shape_data --out data/shape_ribbon20 --rigs 60 --seed 900000 --config configs/ribbon20.yaml
python -m commsim.shape_data --out data/shape_a --rigs 1000                                                    # training
python -m commsim.shape_data --out data/shape_b --rigs 3000 --seed 400000
python -m commsim.outline models/outline_held.pt data/shape_a data/shape_b --exclude-held --steps 15000

# cable finder
python -m commsim.picture_data --out data/pic_round3 --rigs 12 --seed 950000 --config configs/round3.yaml
python -m commsim.picture_data --out data/pic_ribbon20 --rigs 12 --seed 950000 --config configs/ribbon20.yaml
python -m commsim.picture_data --out data/pic_a --rigs 900
python -m commsim.finder models/finder.pt data/pic_a

# full test from pictures
python -m commsim.pictures_to_twist configs/round3.yaml configs/ribbon20.yaml
```

Camera positions, cable type and size, arena and motor are set in `configs/*.yaml`.

## Code

| Part | Files in `commsim/` |
|---|---|
| Cable physics (MuJoCo elastic rod) and animal motion | `physics`, `animal` |
| Cameras, including wall fisheyes | `render`, `geometry` |
| Random rigs and training data | `general_data`, `shape_data`, `picture_data` |
| Cable finder, twist reader, full test | `finder`, `outline`, `pictures_to_twist` |
| Tracking, turn counting, motor control, closed loop | `tracker`, `estimator`, `run` |
| Earlier picture-to-twist reader, being replaced | `vision`, `target_data`, `evaluate` |
