# sec10_4_cstr — the CLC pipeline for the CSTR

Twin experiment on the ch3/5/6 reactor: the truth multiplies the nominal
kinetics by m(c,T) = 1 + 0.25 sin(pi c) sin(pi (T-1)/0.5). A residual MLP
3-48-48-2 (600 epochs) learns the correction of ONE CONTROL PERIOD
(PD = TF/NOC = 0.25 s) map — the same period the OCP rollout uses, so the
hybrid map x+ = rk4_PD(x,u) + RNN(x,u) is consistent. The OCP (tf = 10 s,
N = 40 piecewise-constant controls, tracking to (0.7, 1.15), 0.05*u^2,
box |u| <= 0.4) is solved on the hybrid model and on the nominal model, and
both programs are applied open-loop to the truth.

Production solvers: scipy SLSQP (python), JuMP/Ipopt single-shooting with a
registered objective operator (julia), the ch5 own interior-point Newton
engine (csharp) with the exact Gauss-Newton Hessian built from forward
sensitivities through the FD-linearized period map (the engine's L-BFGS path
stalls on this objective — the ch6 6.1 failure mode; documented in the book).
The OCP inner loop uses the own f64 residual anchor on every platform; the
deterministic two-start protocol (zeros / full-heat) is used by all three
solvers.

Agreement: the nominal program is identical on the three platforms
(J_model = 0.029624, J_truth = 0.054402); the hybrid program agrees to
~1.5e-4 in J (Ipopt reports ALMOST_LOCALLY_SOLVED at tol 1e-9 — documented).

Key results: residual coverage 0.786 (own f64) / 0.788-0.791 (production f32);
OCP on truth: hybrid J = 0.0345 vs nominal J = 0.0544 (-37%); terminal error
(-0.034,+0.006) vs (-0.053,+0.027). Modes: `full` | `parallel W` (data
generation for 10.5).
