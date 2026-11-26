# sec10_3_engee_verification — Engee verification of the hybrid closed loop

Section 10.3 of the book: the hybrid pipeline of Sections 10.1–10.2 is verified as an
Engee block model. The truth environment — the nominal kinematics with the vortex drift
(A = 1.0) and the odometry gain (kappa = 0.1) — lives in an Engee Function block
(truth_plant) feeding three integrators; the residual network 6-32-32-3 is trained
in the Engee notebook by the deterministic Flux protocol (the frozen held-out coverage
0.857 is asserted before export) and embedded as a second Engee Function block
(residual) sampled at the control period 0.5 s; the frozen closed-loop command program
(29 commands re-derived from path_hybrid_closed_python.csv by the displacement rule)
enters through two From Workspace channels.

## Contents (`engee/`)

- `robot_residual.engee` — the block model (Tsit5, MaxStep 5e-3, RelTol 1e-9,
  AbsTol 1e-10, StopTime 15.5 s).
- `truth_code.jl` — step code of the truth-plant Engee Function block.
- `residual_code.jl` — step code of the residual block (Engee-trained weights as
  matrix literals).
- `export_residual_weights.jl` — the notebook script that retrains the residual in
  the Engee session by the frozen protocol, asserts coverage 0.857, and exports
  the weights.
- `mb_commands_closed.txt` — the frozen closed-loop command program (v, w per 0.5 s).
- `robot_residual.csv` — the To CSV log of the verification run.
- `verification.txt` — the verification record.

## Verification

Path vs `path_hybrid_closed_python.csv` (30 nodes): max|dpx| = 4.5e-06,
max|dpy| = 5.5e-06, max|dh| < 1e-08; the final node (18.7137, 12.1229, 1.7279)
matches exactly. Residual along the rollout: mean 0.024, max 0.103 cells
(along-run coverage 0.856 against the held-out 0.857).

The snap-to-snap re-planning loop stays outside the block diagram: the model verifies
the truth plant and the trained residual on the frozen program.
