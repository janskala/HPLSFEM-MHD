#ifndef MHD_ROSENBROCK_H
#define MHD_ROSENBROCK_H

#include <deal.II/lac/trilinos_sparse_matrix.h>
#include <deal.II/lac/trilinos_vector.h>

#include <functional>

namespace mhd
{
  using RosenbrockVector = dealii::TrilinosWrappers::MPI::Vector;
  using RosenbrockMatrix = dealii::TrilinosWrappers::SparseMatrix;

  double rosenbrock_w2_gamma();

  // Advances autonomous M y' = f(y), with constant, possibly singular M.
  // The caller assembles J = df/dy and stage_matrix = M - gamma * dt * J
  // at state, using gamma = rosenbrock_w2_gamma().
  // All vectors must use the same owned (not ghosted) partition. The residual
  // callback is collective and must overwrite every owned entry of its output.
  // The caller must handle algebraic initialization, constraints and events.
  void rosenbrock_w2_step(
      const RosenbrockVector &state,
      double dt,
      const RosenbrockMatrix &jacobian,
      const RosenbrockMatrix &stage_matrix,
      const std::function<void(const RosenbrockVector &,
                               RosenbrockVector &)> &residual,
      unsigned int max_iterations,
      double absolute_tolerance,
      double relative_tolerance,
      RosenbrockVector &stage,
      RosenbrockVector &result);
}

#endif
