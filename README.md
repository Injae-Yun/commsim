# commsim

Simulator and controller for a motorised commutator that reads cable twist from video instead of a torque sensor.

**Status: research code. Simulation only, not yet tested on hardware or on labelled real video.**

## Idea

- Base estimate: twist = animal turns − commutator turns, counted from the tracked heading.
- When tracking breaks (jumps), an unknown whole number of turns is lost. A network reads the cable's shape over the
  last 2.4 s and recovers that number.
- A torque sensor is not used: in this simulator, torque also depends on lasting bends, leftover twist and animal position.

## Run

```
pip install -r requirements.txt
python -m pytest -q
python -m commsim.run configs/round3.yaml --method heading --video out/demo.mp4     # turn counting only
python -m commsim.general_data --out data/clip_a --rigs 1500                          # random rigs for training
python -m commsim.vision models/general.pt data/clip_a                                # train the reader
python -m commsim.run configs/round3.yaml --method fusion --video out/demo.mp4
```

## Cable parameters (`configs/*.yaml`)

| key | unit | round3 | ribbon20 |
|---|---|---|---|
| width, thickness, length | m | 0.003, –, 1.5 | 0.020, 0.001, 1.5 |
| linear_density | kg/m | 0.012 | 0.025 |
| bending_stiffness (EI) | N·m² | 4.0e-4 | 8.3e-5 |
| torsional_stiffness (GJ) | N·m² | 2.7e-4 | 1.1e-4 |
| settle_time (swing decay) | s | 0.5 | 0.5 |
| set_curvature | 1/m | 0 | 0 |
| set_twist | turns | 0 | 0 |

The round cable's bending stiffness is a rough fit to loop sizes seen in recordings (plausible 1.5e-4 to 1.2e-3).
All other densities and stiffnesses are assumed. Training varies stiffness widely.
Not modelled: friction between strands, and bends that build up during a session.

## Layout

`physics` cable · `render` camera image · `animal` motion · `tracker` heading · `geometry` normalised views ·
`vision` twist reader · `estimator` fusion and motor control · `run` closed loop · `evaluate` comparisons
