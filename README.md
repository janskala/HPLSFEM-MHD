# HPLSFEM-MHD
MHD solver based on the LS-FEM.

The DIRK methods use `Number of linearizations` as a per-stage limit. A
warning is printed if a stage reaches that limit without meeting the
linearization tolerance. For DIRK, the reported linearization update is the
largest final stage update, not a nonlinear residual. Resistivity remains
frozen at the old time level. Non-stiffly-accurate methods enforce the
current and divergence constraints during their final projection.

To run the DIRK regression test, configure with `-DHPLSFEM_BUILD_TESTS=ON`,
build the project, and run `ctest --output-on-failure -R dirk`.

`Time integration = 6` selects an experimental Rosenbrock-W2 path. It
currently supports only 2D Q1, constant or drift-dependent resistivity, free
boundaries, fixed meshes without hanging nodes, and unboosted current weights.
Set `Initial refinement = 0`, `Checkpoint save period = 0`, and leave
`Start state` empty;
restart, adaptive mesh refinement, and incremental assembly are not supported.
Other configurations are rejected. Current-density resistivity
(`eta method = 1`) and drift-resistivity activation crossings are rejected.
Drift-resistivity cap crossings (`eta method = 2`) are localized at the
step-doubled endpoint and restarted with a one-sided cap Jacobian. Cap event
handling is covered by serial and MPI smoke tests.

The initial MHD field is projected as usual; algebraic initialization changes
only current and auxiliary velocity variables. Weak boundary terms are kept.
Their fixed rate is the existing boundary matrix divided by `Rosenbrock boundary
reference timestep`, so the treatment differs from the existing integrators
when their timestep changes. `Rosenbrock max timestep`, relative and absolute
tolerances, and constraint tolerance control adaptive step doubling. Invalid
density or pressure causes a trial to be rejected, not a state correction.
