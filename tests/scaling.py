#!/usr/bin/env python3
"""Run an MPI strong-scaling experiment in isolated working directories."""

import argparse
import csv
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys


TIMES = ("integration", "assembly", "solver", "refinement", "output")
COUNTS = ("steps", "outputs", "refinements", "h5", "initial_output", "initial_cells",
          "initial_dofs", "final_cells", "final_dofs")
STEP_DIAGNOSTICS = re.compile(
    r"^l\. it\.:.*?\bdt=(\S+)\s+vmax=(\S+)\s+Etamax=(\S+)\s+lin update=(\S+)",
    re.MULTILINE)


def validate_step_diagnostics(log, expected_steps):
    diagnostics = STEP_DIAGNOSTICS.findall(log)
    if len(diagnostics) != expected_steps:
        raise ValueError(f"expected {expected_steps} step diagnostics, found {len(diagnostics)}")
    for fields in diagnostics:
        values = [float(field) for field in fields]
        if not all(math.isfinite(value) for value in values) or values[0] <= 0:
            raise ValueError("non-finite or invalid step diagnostic")


def parse_timing(log):
    lines = [line for line in log.splitlines() if line.startswith("SCALING_TIMING ")]
    if len(lines) != 1:
        raise ValueError(f"expected one SCALING_TIMING line, found {len(lines)}")
    values = dict(item.split("=", 1) for item in lines[0].split()[1:])
    result = {name: float(values[name]) for name in (*TIMES, "final_time")}
    result.update({name: int(values[name]) for name in COUNTS})
    if (any(not math.isfinite(result[name]) or result[name] < 0 for name in TIMES)
            or result["integration"] <= 0 or not math.isfinite(result["final_time"])):
        raise ValueError("invalid timing data")
    if not result["steps"] or not result["outputs"] or not result["refinements"]:
        raise ValueError("integration must include steps, HDF5 output, and refinement")
    if result["h5"] != 1:
        raise ValueError("set Output format = h5 in the parameter file")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--program", required=True, type=Path)
    parser.add_argument("--parameters", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path,
                        help="new directory for logs, output files, and summary.csv")
    parser.add_argument("--max-ranks", type=int, default=4,
                        help="largest power of two to run (default: 4)")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--mpiexec", default="mpiexec")
    parser.add_argument("--mpiexec-arg", action="append", default=[],
                        help="launcher argument; use --mpiexec-arg=VALUE")
    args = parser.parse_args()
    if args.max_ranks < 1 or args.repeats < 1:
        parser.error("--max-ranks and --repeats must be positive")
    program = args.program.resolve(strict=True)
    parameters = args.parameters.resolve(strict=True)
    launcher = shutil.which(args.mpiexec)
    if launcher is None:
        parser.error(f"MPI launcher not found: {args.mpiexec}")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)

    env = os.environ.copy()
    env["HPLSFEM_SCALING_TIMING"] = "1"
    records = []
    baseline_workload = None
    rank = 1
    while rank <= args.max_ranks:
        samples = []
        for repeat in range(1, args.repeats + 1):
            run_dir = output / f"ranks-{rank}-repeat-{repeat}"
            (run_dir / "results").mkdir(parents=True)
            shutil.copyfile(parameters, run_dir / "params.prm")
            command = [launcher, *args.mpiexec_arg, "-n", str(rank),
                       str(program), "-p", str(run_dir / "params.prm")]
            print(f"Running {rank} ranks, repeat {repeat}", flush=True)
            log_path = run_dir / "run.log"
            with log_path.open("w") as log:
                completed = subprocess.run(command, cwd=run_dir, env=env,
                                           stdout=log, stderr=subprocess.STDOUT,
                                           check=False)
            if completed.returncode:
                raise RuntimeError(f"MPI run failed ({completed.returncode}); see {log_path}")
            try:
                log = log_path.read_text()
                sample = parse_timing(log)
                validate_step_diagnostics(log, sample["steps"])
            except (KeyError, ValueError) as exc:
                raise RuntimeError(f"Invalid benchmark run: {exc}; see {log_path}") from exc
            h5_files = list((run_dir / "results").glob("*.h5"))
            expected_h5 = sample["outputs"] + sample["initial_output"]
            if len(h5_files) < expected_h5 or any(f.stat().st_size == 0 for f in h5_files):
                raise RuntimeError(f"Missing or empty HDF5 output in {run_dir / 'results'}")
            workload = tuple(sample[name] for name in COUNTS)
            if baseline_workload is None:
                baseline_workload = (workload, sample["final_time"])
            elif (workload != baseline_workload[0] or
                  not math.isclose(sample["final_time"], baseline_workload[1],
                                   rel_tol=1e-8, abs_tol=1e-14)):
                print(f"WARNING: workload differs from the first run; see {log_path}",
                      file=sys.stderr)
            samples.append(sample)

        record = {"ranks": rank}
        record.update({name: statistics.median(sample[name] for sample in samples)
                       for name in TIMES})
        record.update({name: samples[0][name] for name in (*COUNTS, "final_time")})
        records.append(record)
        rank *= 2

    baseline = records[0]["integration"]
    for record in records:
        record["speedup"] = baseline / record["integration"]
        record["efficiency"] = record["speedup"] / record["ranks"]
    fields = ("ranks", *TIMES, "speedup", "efficiency", *COUNTS, "final_time")
    summary = output / "summary.csv"
    with summary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    print(f"Results: {summary}")
    for record in records:
        print(f'{record["ranks"]:4d} ranks: {record["integration"]:.3f} s, '
              f'speedup {record["speedup"]:.3f}, efficiency {record["efficiency"]:.1%}')


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError) as exc:
        sys.exit(f"Scaling test failed: {exc}")
