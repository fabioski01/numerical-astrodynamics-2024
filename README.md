# Numerical astrodynamics: JUICE at Jupiter and a transfer to Venus

Orbit propagation studies in Python with [TudatPy](https://docs.tudat.space), the astrodynamics library of TU Delft. They cover the JUICE spacecraft at Ganymede and Callisto, trajectory corrections on the way from Earth to Venus, and the choice of a numerical integrator.

I wrote them for the course AE4868 Numerical Astrodynamics of the MSc Space Engineering at TU Delft in 2024, and improved them in December 2026.

![Accuracy against cost for six integrators](Assignment3/Figures/4_integrator_comparison.png)

## Results

### Choosing an integrator

Six integrators are compared on a Callisto flyby (8 hours) and on a low orbit around Ganymede (24 hours). The goal is a position error below 1 m, shown by the red line, with as few evaluations of the forces as possible.

| Phase | Chosen integrator | Evaluations | Largest error |
|---|---|---|---|
| Callisto flyby | Variable-step RKF5(6), tolerance 10⁻¹⁰ | 512 | 0.8 m |
| Ganymede orbit | Fixed-step RK8, 256 s | 4407 | 7 mm |

A variable step suits the flyby, where the forces change quickly near Callisto. On the almost circular orbit around Ganymede a fixed step is enough.

### Correcting the transfer to Venus

The transfer starts from a Lambert arc, which only includes the gravity of the Sun. With the planets, the Moon and radiation pressure added, the spacecraft drifts away from it.

**Velocity corrections.** The transfer is split into 10 arcs. At the start of each arc, the state transition matrix gives the velocity change that brings the spacecraft back to the Lambert arc. The total is 176 m/s, of which 93 m/s are spent in the first arc.

![Distance from the Lambert arc with corrections](Assignment2/Figures/3_iterated_linear_log.png)

**Low thrust.** A small constant acceleration replaces the velocity changes. With two arcs, 1000 random values are tried for the first arc, and the second arc is computed to reach the target.

| Strategy | Average acceleration (m/s²) | Distance from the target |
|---|---|---|
| One arc | 3.8 × 10⁻⁵ | 118,000 km |
| Two arcs | 3.9 × 10⁻⁵ | 3,700 km |
| Two arcs, lowest thrust found | 2.0 × 10⁻⁵ | 13 km |

![Average thrust against distance from the first guess](Assignment2/Figures/4_monte_carlo.png)

### JUICE around Ganymede

After 14 days in orbit, leaving out one force changes the position of JUICE by up to:

| Force left out | Change in position |
|---|---|
| Drag from the thin atmosphere of Ganymede | 2.5 km |
| Solar radiation pressure | 51 m |

Both accelerations were also computed separately from their formulas, and they match TudatPy to rounding error.

![Effect of drag and radiation pressure](Assignment1/Figures/3_drag_radiation_effect.png)

## Files

| Folder | Content |
|---|---|
| `Assignment1/` | JUICE around Ganymede: two-body orbit, perturbations, force checks, centre of propagation |
| `Assignment2/` | Earth to Venus: Lambert arc, perturbations, velocity corrections, low thrust, limits of the linear model |
| `Assignment3/` | Integrators: step size, tolerance, comparison, truncation error |
| `data/` | Trajectory of JUICE as a SPICE kernel |

Each script starts with a line that says what it does, and saves its plots in `Figures/`.

## Run it

```bash
conda env create -f environment.yml
conda activate numerical-astrodynamics
cd Assignment3
python integrator_analysis_Q4.py
```

Run each script from its own folder. In `Assignment1`, run `question1.py` and `question2.py` before `question4.py`. Most scripts take less than a minute. `interplanetary_transfer_Q5.py` takes about 2 minutes, and `interplanetary_transfer_Q4.py` about 10.

## Limitations

- The corrections assume perfect manoeuvres and a perfectly known position.
- The lowest thrust is the best of 1000 random tries, not a proven minimum.
- The low-thrust correction is computed in one linear step, without iterating, which is why one arc misses the target by so much.
- The atmosphere of Ganymede is a simple exponential model, and JUICE is treated as a sphere of 2000 kg.
- The Callisto errors stop improving at about 3 cm because the reference orbit is interpolated between its points.

## Credits

The course team at TU Delft provided the exercises, the starting code and the helper functions under "Functions provided by the course". These parts keep their original Tudat licence notice.
