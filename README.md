# HPLSFEM-MHD
MHD solver based on the LS-FEM.

The DIRK methods use `Number of linearizations` as a per-stage limit. For DIRK,
the reported linearization update is the largest final stage update, not a
nonlinear residual. Resistivity remains frozen at the old time level.
Non-stiffly-accurate methods enforce the
current and divergence constraints during their final projection.

To run the DIRK regression test, configure with `-DHPLSFEM_BUILD_TESTS=ON`,
build the project, and run `ctest --output-on-failure -R dirk`.

The `J eta boost` and `J eta reference` parameters have been removed. Delete
them from existing parameter files; the regular `J` weight remains available.

## Dependency compatibility

The application has also been built with deal.II 9.8.0 and Trilinos 17.3.0
using deal.II's Tpetra backend. Trilinos 17 no longer provides Epetra,
AztecOO or ML. Use a deal.II installation configured with MPI, p4est,
parallel HDF5, zlib, and Trilinos Tpetra, Ifpack2 and MueLu. Enable
`DEAL_II_WITH_ZLIB` to retain compressed HDF5 output. Configure the
application with that installation, for example:

```sh
CC=mpicc CXX=mpicxx cmake -S . -B build-modern -DDEAL_II_DIR=/path/to/dealii \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=20 \
  -DHPLSFEM_BUILD_TESTS=ON -DHPLSFEM_ENABLE_TIMERS=ON
cmake --build build-modern -j
ctest --test-dir build-modern --output-on-failure
```

Use MPI compiler wrappers from the same installation as deal.II, Trilinos,
HDF5, p4est and the MPI launcher; ensure its libraries are visible at runtime.
A side-by-side cluster build used Open MPI 5.0.11, UCX 1.23.0, HDF5 2.3.0 and p4est
2.8.8. Its C/C++ compiler was GCC 14.2; Open MPI's Fortran bindings used
GFortran 8.3, so that mixed toolchain should be validated on other systems.
For HDF5 2.3 with CMake 3.31's FindHDF5, the deal.II configuration needed
`HDF5_ENABLE_PARALLEL=ON` after independently verifying parallel HDF5 support.

The side-by-side build passed small 2D and 3D theta/DIRK comparisons through
refinement, and 2D modern and legacy checkpoint restart comparisons. The
InfiniBand transport was checked across mlx4 and mlx5 nodes. These tests do
not replace production validation or a representative 64-rank scaling run.

## Large-cell surrogate

For theta and DIRK integration, the default replaces interior cells at least
16 times the current minimum cell diameter by a diagonal surrogate after the
first nonlinear iteration of each step or DIRK stage. It preserves each cell's
residual at that stage's first solution, but later nonlinear updates are
approximate. Boundary cells, the first iteration, the DIRK final projection
and divergence cleaning use full assembly. Mesh repartitioning estimates
full-cell work and constraints using the previous mesh, with weights 1000 and
250 respectively.

Set `Large cell surrogate = false` in `subsection Numerics` to use full
assembly and the original unweighted partitioning. `HPLSFEM_CONSTRAINT_WEIGHT`
may set a constraint penalty from 1 to 2000; without the surrogate it enables
constraint-only weighting. Incremental assembly is retained on the
`experimental/incremental-assembly` branch; setting it to true on this branch
is an error. Existing parameter files with it set to false remain valid.

Short theta-method numerical comparisons and a longer visual comparison have
been encouraging. All five DIRK methods were also compared against full
assembly for 20 steps on one 2D checkpoint using 64 ranks. These checks do not
establish long-term physical accuracy. Retain checkpoints and validate
conservation and solution accuracy for each problem.
A nonempty `Start state` must exist; a missing checkpoint is an error.
The `Etamax` log reports the maximum resistivity sampled during the current
step's assembly; resistivity is evaluated from the old-time state.

## Experimental current-density scaling

Set `Current density scaling = true` in `subsection Numerics` to solve with
`J = (3000/dt) * J_scaled`. The matrix and right-hand side are transformed
symmetrically; solution and checkpoint values remain in physical units. The
scale is one for zero-timestep divergence cleaning. The option is off by
default; it rejects timesteps for which `3000/dt` is non-finite, non-positive,
or greater than `1e12`.

Scaling changes the residual weighting seen by the iterative solver, not the
floating-point precision, and can change the numerical solution. The tested
setup used CG tolerance `1e-12` and up to 12 nonlinear iterations. Short
synthetic high-resistivity tests were faster, but showed differences in current
density and resistivity against a stricter reference. Validate accuracy and
convergence for each application; warnings report nonlinear iteration limits.

Timers are disabled by default. Configure with `-DHPLSFEM_ENABLE_TIMERS=ON`
to enable them for the scaling runner. Existing CMake build directories retain
their cached setting and may need to be reconfigured explicitly.

## MPI strong scaling

Build a release executable, then run, for example:

```sh
python3 tests/scaling.py --program ./HPLSFEM-MHD \
  --parameters tests/scaling.prm --output scaling-results \
  --max-ranks 4 --repeats 3
```

The output directory must not already exist. The runner executes the same
parameter file with 1, 2, 4, ... ranks up to the limit, in separate working
directories. Use `--mpiexec` and repeated `--mpiexec-arg=VALUE` options for
your MPI launcher and binding settings. Keep hardware, placement, filesystem
and thread settings consistent. The supplied small problem is a smoke test,
not a representative performance workload; use your own larger parameter file
for measurements. Relative checkpoint paths must be relative to each run
directory; use an absolute path for a shared input checkpoint.

The parameter file must select `Output format = h5` and run long enough for
at least one integration-time output and one refinement (scheduled every five
steps). The runner rejects runs without these events or HDF5 files, or with
missing or non-finite per-step diagnostics. It keeps
each log, HDF5 output and parameter file, and writes `summary.csv`. Repeats
are summarized by the median of each timing; speedup is the one-rank median
integration time divided by the rank's median, and efficiency is speedup
divided by the rank count. A warning indicates differing step/event counts,
initial/final mesh sizes or final simulation time: such runs may not represent
the same workload. Matching these values alone does not guarantee identical
adaptive meshes or solver iteration counts; inspect the logs as well.

Integration timing starts after initialization, initial refinement and initial
output, and includes all time-step work, scheduled output, refinement and any
checkpoints. Assembly and solver timings include work from the post-refinement
cleaning step; solver includes preconditioner setup. Refinement includes the
indicator, mesh adaptation, solution transfer and magnetic-field projection,
but not the subsequent cleaning step. Output includes postprocessing and HDF5
writing. Other work is included only in integration time. Times are wall-clock
seconds reduced to the slowest rank; phase maxima and medians are independent
and need not add up to the total. Existing deal.II timers synchronize timed
sections and can affect short measurements.

With tests enabled, `ctest --output-on-failure -R mpi_scaling` runs a small
one- and two-rank regression, if Python 3.7 or newer is available.

On the Slurm cluster, `sbatch tests/scaling-sbatch.sh` runs the larger
`tests/scaling-large.prm` example through 64 ranks with three repeats. The
script requests three nodes and assumes at least 24 physical cores per node;
it uses Open MPI 5 from the submission environment and TCP between nodes.
MPI ranks are distributed round-robin and bound to cores. Override the
partition with `sbatch --partition=...` if necessary. Set `SCALING_OUTPUT`,
`SCALING_PROGRAM`, `SCALING_PARAMETERS`, or `SCALING_REPEATS` in the
submission environment to choose a different output directory, executable,
workload or number of repeats. Run `sbatch` from the repository root.
`tests/scaling-large-4x.prm` doubles both domain dimensions while preserving
the initial and maximum cell sizes of `tests/scaling-large.prm`.
