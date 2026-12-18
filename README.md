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
steps). The runner rejects runs without these events or HDF5 files. It keeps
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
MPI ranks are distributed round-robin and bound to cores. Override the
partition with `sbatch --partition=...` if necessary. Set `SCALING_OUTPUT`,
`SCALING_PROGRAM`, `SCALING_PARAMETERS`, or `SCALING_REPEATS` in the
submission environment to choose a different output directory, executable,
workload or number of repeats. Run `sbatch` from the repository root.
`tests/scaling-large-4x.prm` doubles both domain dimensions while preserving
the initial and maximum cell sizes of `tests/scaling-large.prm`.
