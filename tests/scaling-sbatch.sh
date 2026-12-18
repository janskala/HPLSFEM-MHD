#!/bin/bash
#SBATCH --job-name=MHD-scaling
#SBATCH --partition=hpc_all
#SBATCH --nodes=3
#SBATCH --ntasks-per-node=24
#SBATCH --cpus-per-task=1
#SBATCH --time=00:30:00
#SBATCH --output=scaling-%j.log

set -euo pipefail
module load openmpi
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

cd "$SLURM_SUBMIT_DIR"
python3 tests/scaling.py \
  --program "${SCALING_PROGRAM:-./HPLSFEM-MHD}" \
  --parameters "${SCALING_PARAMETERS:-tests/scaling-large.prm}" \
  --output "${SCALING_OUTPUT:-scaling-results-$SLURM_JOB_ID}" \
  --max-ranks 64 --repeats "${SCALING_REPEATS:-3}" \
  --mpiexec-arg=--mca --mpiexec-arg=pml --mpiexec-arg=ob1 \
  --mpiexec-arg=--mca --mpiexec-arg=btl --mpiexec-arg=self,vader,tcp \
  --mpiexec-arg=--map-by --mpiexec-arg=node \
  --mpiexec-arg=--bind-to --mpiexec-arg=core
