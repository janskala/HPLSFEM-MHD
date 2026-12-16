#include "rosenbrock.h"

#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/trilinos_precondition.h>
#include <deal.II/lac/trilinos_solver.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace mhd
{
  double rosenbrock_w2_gamma()
  {
    return 1.0 - 1.0 / std::sqrt(2.0);
  }

  void rosenbrock_w2_step(
      const RosenbrockVector &state,
      const double dt,
      const RosenbrockMatrix &jacobian,
      const RosenbrockMatrix &stage_matrix,
      const std::function<void(const RosenbrockVector &,
                               RosenbrockVector &)> &residual,
      const unsigned int max_iterations,
      const double absolute_tolerance,
      const double relative_tolerance,
      RosenbrockVector &stage,
      RosenbrockVector &result)
  {
    if (!std::isfinite(dt) || dt <= 0.0 || max_iterations == 0 ||
        !std::isfinite(absolute_tolerance) || absolute_tolerance <= 0.0 ||
        !std::isfinite(relative_tolerance) || relative_tolerance < 0.0 ||
        !residual || state.has_ghost_elements() || stage.has_ghost_elements() ||
        result.has_ghost_elements() ||
        state.locally_owned_elements() != stage.locally_owned_elements() ||
        state.locally_owned_elements() != result.locally_owned_elements())
      throw std::invalid_argument("Invalid Rosenbrock stage input.");
    if (&stage == &result || &state == &stage || &state == &result)
      throw std::invalid_argument("Rosenbrock input and outputs must be distinct.");
    const auto &owned = state.locally_owned_elements();
    for (const RosenbrockMatrix *matrix : {&jacobian, &stage_matrix})
      if (matrix->m() != state.size() || matrix->n() != state.size() ||
          matrix->locally_owned_domain_indices() != owned ||
          matrix->locally_owned_range_indices() != owned)
        throw std::invalid_argument("Rosenbrock matrix partition does not match state.");
    if (!std::isfinite(state.l2_norm()))
      throw std::invalid_argument("Non-finite Rosenbrock input state.");

    const double gamma = rosenbrock_w2_gamma();
    RosenbrockVector rhs, k1, k2, trial, jacobian_k1, check;
    for (RosenbrockVector *vector : {&rhs, &k1, &k2, &trial,
                                     &jacobian_k1, &check})
      vector->reinit(state, true);

    dealii::TrilinosWrappers::PreconditionILU preconditioner;
    preconditioner.initialize(stage_matrix);
    const auto solve = [&](RosenbrockVector &increment) {
      const double rhs_norm = rhs.l2_norm();
      if (!std::isfinite(rhs_norm))
        throw std::runtime_error("Non-finite Rosenbrock stage right-hand side.");
      increment = 0.0;
      if (rhs_norm == 0.0)
        return;
      const double tolerance =
          std::max(absolute_tolerance, relative_tolerance * rhs_norm);
      if (!std::isfinite(tolerance))
        throw std::runtime_error("Non-finite Rosenbrock solver tolerance.");
      dealii::SolverControl control(max_iterations, tolerance);
      dealii::TrilinosWrappers::SolverGMRES solver(control);
      solver.solve(stage_matrix, increment, rhs, preconditioner);
      stage_matrix.vmult(check, increment);
      check -= rhs;
      const double defect = check.l2_norm();
      if (!std::isfinite(defect) || defect > tolerance * 1.01)
        throw std::runtime_error("Rosenbrock stage linear residual exceeds tolerance.");
    };

    residual(state, rhs);
    rhs *= dt;
    solve(k1);
    trial = state;
    trial += k1;
    if (!std::isfinite(trial.l2_norm()))
      throw std::runtime_error("Non-finite Rosenbrock stage state.");
    residual(trial, rhs);
    jacobian.vmult(jacobian_k1, k1);
    rhs.add(-2.0 * gamma, jacobian_k1);
    rhs *= dt;
    solve(k2);
    trial = state;
    trial.add(0.5, k1);
    trial.add(0.5, k2);
    if (!std::isfinite(trial.l2_norm()))
      throw std::runtime_error("Non-finite Rosenbrock result.");
    result = trial;
    trial = state;
    trial += k1;
    stage = trial;
  }
}
