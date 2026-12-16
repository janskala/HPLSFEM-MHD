#include "rosenbrock.h"

#include <deal.II/base/mpi.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/vector.h>

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

using namespace dealii;

namespace
{
  std::array<double, 2> gather(const mhd::RosenbrockVector &vector)
  {
    std::array<double, 2> values{};
    for (const auto i : vector.locally_owned_elements())
      values[i] = vector[i];
    if (MPI_Allreduce(MPI_IN_PLACE, values.data(), 2, MPI_DOUBLE, MPI_SUM,
                      MPI_COMM_WORLD) != MPI_SUCCESS)
      throw std::runtime_error("Could not gather Rosenbrock test state.");
    return values;
  }

  void close(const double actual, const double expected, const double tolerance)
  {
    if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance)
      throw std::runtime_error("Rosenbrock test values differ.");
  }

  class TestProblem
  {
  public:
    TestProblem()
    {
      const unsigned int rank = Utilities::MPI::this_mpi_process(MPI_COMM_WORLD);
      const unsigned int size = Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD);
      if (size > 2)
        throw std::runtime_error("Test supports at most two MPI ranks.");
      owned.set_size(2);
      owned.add_range(2 * rank / size, 2 * (rank + 1) / size);
      owned.compress();
      DynamicSparsityPattern pattern(2, 2);
      for (const auto i : owned)
        for (unsigned int j = 0; j < 2; ++j)
          pattern.add(i, j);
      jacobian.reinit(owned, owned, pattern, MPI_COMM_WORLD);
      matrix.reinit(owned, owned, pattern, MPI_COMM_WORLD);
      state.reinit(owned, MPI_COMM_WORLD);
      stage.reinit(owned, MPI_COMM_WORLD);
      result.reinit(owned, MPI_COMM_WORLD);
    }

    void reset()
    {
      for (const auto i : owned)
        state[i] = i == 0 ? 0.5 : 0.25;
      state.compress(VectorOperation::insert);
    }

    void advance(const double dt)
    {
      const auto values = gather(state);
      const double gamma = mhd::rosenbrock_w2_gamma();
      const double entries[2][2] = {{-1.0, 1.0}, {2.0 * values[0], -1.0}};
      jacobian = 0.0;
      matrix = 0.0;
      for (const auto i : owned)
        for (unsigned int j = 0; j < 2; ++j)
        {
          jacobian.set(i, j, entries[i][j]);
          matrix.set(i, j, (i == 0 && j == 0 ? 1.0 : 0.0) -
                               gamma * dt * entries[i][j]);
        }
      jacobian.compress(VectorOperation::insert);
      matrix.compress(VectorOperation::insert);
      const auto residual = [&](const mhd::RosenbrockVector &y,
                                mhd::RosenbrockVector &f) {
        const auto v = gather(y);
        for (const auto i : owned)
          f[i] = i == 0 ? -v[0] + v[1] : v[0] * v[0] - v[1];
        f.compress(VectorOperation::insert);
      };
      mhd::rosenbrock_w2_step(state, dt, jacobian, matrix, residual,
                              30, 1e-14, 1e-12, stage, result);
    }

    IndexSet owned;
    mhd::RosenbrockMatrix jacobian, matrix;
    mhd::RosenbrockVector state, stage, result;
  };
}

int main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  TestProblem problem;
  problem.reset();
  const auto original = gather(problem.state);
  problem.advance(0.1);
  const auto unchanged = gather(problem.state);
  close(unchanged[0], original[0], 0.0);
  close(unchanged[1], original[1], 0.0);

  const double h = 0.1;
  const double gamma = 1.0 - 1.0 / std::sqrt(2.0);
  FullMatrix<double> a(2, 2), j(2, 2);
  j(0, 0) = -1.0;
  j(0, 1) = 1.0;
  j(1, 0) = 1.0;
  j(1, 1) = -1.0;
  for (unsigned int i = 0; i < 2; ++i)
    for (unsigned int k = 0; k < 2; ++k)
      a(i, k) = (i == 0 && k == 0 ? 1.0 : 0.0) - gamma * h * j(i, k);
  a.gauss_jordan();
  Vector<double> f(2), k1(2), k2(2), jk1(2);
  f[0] = -0.25 * h;
  a.vmult(k1, f);
  const double x = original[0] + k1[0], z = original[1] + k1[1];
  f[0] = -x + z;
  f[1] = x * x - z;
  j.vmult(jk1, k1);
  f.add(-2.0 * gamma, jk1);
  f *= h;
  a.vmult(k2, f);
  const auto stage = gather(problem.stage);
  const auto result = gather(problem.result);
  for (unsigned int i = 0; i < 2; ++i)
  {
    close(stage[i], original[i] + k1[i], 1e-11);
    close(result[i], original[i] + 0.5 * (k1[i] + k2[i]), 1e-11);
  }

  double previous = std::numeric_limits<double>::infinity();
  for (const unsigned int steps : {10U, 20U, 40U})
  {
    problem.reset();
    for (unsigned int i = 0; i < steps; ++i)
    {
      problem.advance(1.0 / steps);
      problem.state = problem.result;
    }
    const auto final = gather(problem.state);
    const double exact = 1.0 / (1.0 + std::exp(1.0));
    const double error = std::hypot(final[0] - exact, final[1] - exact * exact);
    if (!std::isfinite(error) || error >= previous / 3.0)
      throw std::runtime_error("Rosenbrock DAE convergence failed.");
    previous = error;
  }

  bool rejected = false;
  try
  {
    mhd::rosenbrock_w2_step(problem.state, 0.0, problem.jacobian, problem.matrix,
                            [](const mhd::RosenbrockVector &,
                               mhd::RosenbrockVector &) {},
                            30, 1e-14, 1e-12, problem.stage, problem.result);
  }
  catch (const std::invalid_argument &)
  {
    rejected = true;
  }
  if (!rejected)
    throw std::runtime_error("Zero timestep was accepted.");

  const auto zero_residual = [](const mhd::RosenbrockVector &,
                                mhd::RosenbrockVector &f) { f = 0.0; };
  mhd::rosenbrock_w2_step(problem.state, 0.1, problem.jacobian, problem.matrix,
                          zero_residual, 30, 1e-14, 1e-12,
                          problem.stage, problem.result);
  const auto stationary = gather(problem.result);
  const auto before = gather(problem.state);
  close(stationary[0], before[0], 0.0);
  close(stationary[1], before[1], 0.0);
  rejected = false;
  try
  {
    mhd::rosenbrock_w2_step(problem.state, 0.1, problem.jacobian, problem.matrix,
                            zero_residual, 30, 1e-14, 1e-12,
                            problem.stage, problem.stage);
  }
  catch (const std::invalid_argument &)
  {
    rejected = true;
  }
  if (!rejected)
    throw std::runtime_error("Aliased outputs were accepted.");

  const auto saved_stage = gather(problem.stage);
  const auto saved_result = gather(problem.result);
  bool failed = false;
  try
  {
    mhd::rosenbrock_w2_step(
        problem.state, 1e200, problem.jacobian, problem.matrix,
        [](const mhd::RosenbrockVector &, mhd::RosenbrockVector &f) {
          f = 1e200;
        },
        30, 1e-14, 1e-12, problem.stage, problem.result);
  }
  catch (const std::runtime_error &)
  {
    failed = true;
  }
  if (!failed)
    throw std::runtime_error("Non-finite stage right-hand side was accepted.");
  const auto stage_after_failure = gather(problem.stage);
  const auto result_after_failure = gather(problem.result);
  for (unsigned int i = 0; i < 2; ++i)
  {
    close(stage_after_failure[i], saved_stage[i], 0.0);
    close(result_after_failure[i], saved_result[i], 0.0);
  }
}
