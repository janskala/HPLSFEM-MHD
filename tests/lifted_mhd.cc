#include "lifted_mhd.h"

#include <deal.II/base/function.h>
#include <deal.II/base/mpi.h>
#include <deal.II/distributed/tria.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/numerics/vector_tools.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

using namespace dealii;

namespace
{
  class Field : public Function<2>
  {
  public:
    explicit Field(const unsigned int mode) : Function<2>(Nv + Nt), mode(mode) {}

    void vector_value(const Point<2> &p, Vector<double> &v) const override
    {
      const double base[Nv + Nt] = {
          1.2, 0.1, -0.07, 0.02, 0.8, 0.3, 0.1, 3.0, 0.03, -0.02, 0.04,
          0.01, -0.02, 0.03, -0.01, 0.02, -0.03, 0.01, -0.02};
      for (unsigned int c = 0; c < Nv + Nt; ++c)
      {
        const double perturbation =
            0.01 * std::sin((c + 1) * (0.4 + p[0] + 0.7 * p[1]));
        if (mode == 0)
          v[c] = base[c] + perturbation;
        else if (mode == 1)
          v[c] = std::cos((c + 1) * (0.3 + p[0] - 0.2 * p[1]));
        else if (mode == 2)
          v[c] = c < Nt ? 0.0 : perturbation;
        else if (mode == 4)
          v[c] = c == 0 ? 1.0 : c == 8 ? 0.05 :
                 (c == 9 || c == 10) ? 0.0 : base[c] + perturbation;
        else
          v[c] = c == 8 ? 1.0 : 0.0;
      }
    }

  private:
    unsigned int mode;
  };
}

int main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  if (argc != 2)
    throw std::runtime_error("Expected a parameter file.");
  char option[] = "-p";
  char *args[] = {argv[0], option, argv[1]};
  mhd::Params params(3, args);
  params.prm.enter_subsection("Simulation");
  params.prm.set("eta method", "0");
  params.prm.set("eta param 1", "0.07");
  params.prm.enter_subsection("BC");
  for (const char *side : {"x_min", "x_max", "y_min", "y_max"})
    params.prm.set(side, "1");
  params.prm.leave_subsection();
  params.prm.enter_subsection("Gravity");
  for (const char *axis : {"g_x", "g_y", "g_z"})
    params.prm.set(axis, "0");
  params.prm.leave_subsection();
  params.prm.leave_subsection();
  params.prm.enter_subsection("Numerics");
  params.prm.set("theta", "0.7");
  params.prm.set("Gauss int ord", "1");
  params.prm.enter_subsection("LS weights");
  params.prm.set("J eta boost", "1");
  params.prm.leave_subsection();
  params.prm.leave_subsection();

  parallel::distributed::Triangulation<2> mesh(MPI_COMM_WORLD);
  GridGenerator::hyper_cube(mesh);
  mesh.refine_global(2);
  FESystem<2> fe(FE_Q<2>(1), Nv + Nt);
  DoFHandler<2> dofs(mesh);
  dofs.distribute_dofs(fe);
  const IndexSet owned = dofs.locally_owned_dofs();
  mhd::RosenbrockVector state(owned, MPI_COMM_WORLD), direction(owned, MPI_COMM_WORLD),
      non_dynamic(owned, MPI_COMM_WORLD), f(owned, MPI_COMM_WORLD),
      plus_f(owned, MPI_COMM_WORLD), minus_f(owned, MPI_COMM_WORLD),
      plus(owned, MPI_COMM_WORLD), minus(owned, MPI_COMM_WORLD),
      product(owned, MPI_COMM_WORLD);
  VectorTools::interpolate(dofs, Field(0), state);
  VectorTools::interpolate(dofs, Field(1), direction);
  VectorTools::interpolate(dofs, Field(2), non_dynamic);
  mhd::LiftedMHDOperator2D op(dofs, params, 0.01);
  mhd::RosenbrockMatrix jacobian, mass;
  op.reinit_matrix(jacobian);
  op.reinit_matrix(mass);
  op.evaluate(state, f, &jacobian, &mass);
  jacobian.vmult(product, direction);
  const double epsilon = 1e-6;
  plus = state;
  minus = state;
  plus.add(epsilon, direction);
  minus.add(-epsilon, direction);
  op.evaluate(plus, plus_f);
  op.evaluate(minus, minus_f);
  plus_f -= minus_f;
  plus_f *= 0.5 / epsilon;
  plus_f -= product;
  if (plus_f.l2_norm() > 2e-6 * std::max(1.0, product.l2_norm()))
    throw std::runtime_error("Lifted MHD Jacobian does not match finite differences.");
  for (const char *method : {"1", "2"})
    for (const auto &settings :
         {std::pair<const char *, const char *>{"0.3", "0.001"},
          {"10", "0.001"}, {"0.3", "1"}})
    {
      params.prm.enter_subsection("Simulation");
      params.prm.set("eta method", method);
      params.prm.set("eta param 1", settings.first);
      params.prm.set("eta param 2", settings.second);
      params.prm.leave_subsection();
      mhd::LiftedMHDOperator2D variable_op(dofs, params, 0.01);
      variable_op.evaluate(state, f, &jacobian);
      jacobian.vmult(product, direction);
      variable_op.evaluate(plus, plus_f);
      variable_op.evaluate(minus, minus_f);
      plus_f -= minus_f;
      plus_f *= 0.5 / epsilon;
      plus_f -= product;
      std::vector<types::global_dof_index> cell_indices(fe.n_dofs_per_cell());
      for (const auto &cell : dofs.active_cell_iterators())
        if (cell->is_locally_owned())
        {
          cell->get_dof_indices(cell_indices);
          for (unsigned int i = 0; i < cell_indices.size(); ++i)
          {
            const unsigned int c = fe.system_to_component_index(i).first;
            if ((c < Nt || (c >= Nv && c < Nv + 4)) &&
                owned.is_element(cell_indices[i]))
            {
              plus_f[cell_indices[i]] = 0.0;
              product[cell_indices[i]] = 0.0;
            }
          }
        }
      plus_f.compress(VectorOperation::insert);
      product.compress(VectorOperation::insert);
      if (plus_f.l2_norm() > 2e-6 * std::max(1.0, product.l2_norm()))
        throw std::runtime_error(
            "Variable-resistivity lifted Jacobian does not match finite differences.");
    }
  params.prm.enter_subsection("Simulation");
  params.prm.set("eta method", "2");
  params.prm.set("eta param 1", "10");
  params.prm.set("eta param 2", "0.04");
  params.prm.leave_subsection();
  mhd::LiftedMHDOperator2D cap_op(dofs, params, 0.01);
  mhd::RosenbrockVector cap_state(owned, MPI_COMM_WORLD),
      cap_direction(owned, MPI_COMM_WORLD);
  VectorTools::interpolate(dofs, Field(4), cap_state);
  VectorTools::interpolate(dofs, Field(5), cap_direction);
  const auto samples = cap_op.drift_samples(cap_state);
  for (const int side : {-1, 1})
  {
    std::vector<mhd::LiftedCapSide> sides(
        samples.size(), side > 0 ? mhd::LiftedCapSide::capped :
                                  mhd::LiftedCapSide::active);
    cap_op.evaluate(cap_state, f, &jacobian, nullptr, &sides, 1e-12);
    jacobian.vmult(product, cap_direction);
    plus = cap_state;
    plus.add(side * 1e-7, cap_direction);
    cap_op.evaluate(plus, plus_f);
    plus_f -= f;
    plus_f *= side * 1e7;
    plus_f -= product;
    if (plus_f.l2_norm() > 2e-6 * std::max(1.0, product.l2_norm()))
      throw std::runtime_error("One-sided cap Jacobian does not match finite differences.");
  }
  std::vector<mhd::LiftedCapSide> invalid_sides(
      samples.size(), mhd::LiftedCapSide::automatic);
  if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0 && !samples.empty())
    invalid_sides.pop_back();
  bool invalid_rejected = false;
  try
  {
    cap_op.evaluate(cap_state, f, &jacobian, nullptr, &invalid_sides, 1e-12);
  }
  catch (const std::invalid_argument &)
  {
    invalid_rejected = true;
  }
  if (!invalid_rejected)
    throw std::runtime_error("Invalid cap-side selection was not rejected.");
  mass.vmult(product, non_dynamic);
  if (product.l2_norm() > 1e-14)
    throw std::runtime_error("Lifted mass matrix acts on algebraic variables.");

  const mhd::RosenbrockVector initial(state);
  op.initialize_algebraic(state, 60, 1e-10);
  double dynamic_change = 0.0;
  std::vector<types::global_dof_index> indices(fe.n_dofs_per_cell());
  for (const auto &cell : dofs.active_cell_iterators())
    if (cell->is_locally_owned())
    {
      cell->get_dof_indices(indices);
      for (unsigned int i = 0; i < indices.size(); ++i)
        if (fe.system_to_component_index(i).first < Nt &&
            owned.is_element(indices[i]))
          dynamic_change = std::max(dynamic_change,
                                    std::abs(state[indices[i]] - initial[indices[i]]));
    }
  if (Utilities::MPI::max(dynamic_change, MPI_COMM_WORLD) != 0.0)
    throw std::runtime_error("Algebraic initialization changed dynamic variables.");
  op.evaluate(state, f, &jacobian, &mass);
  for (const auto &cell : dofs.active_cell_iterators())
    if (cell->is_locally_owned())
    {
      cell->get_dof_indices(indices);
      for (unsigned int i = 0; i < indices.size(); ++i)
        if (fe.system_to_component_index(i).first < Nt &&
            owned.is_element(indices[i]))
          f[indices[i]] = 0.0;
    }
  f.compress(VectorOperation::insert);
  if (f.l2_norm() > 1e-10)
    throw std::runtime_error("Initialized lifted state is algebraically inconsistent.");

  const double dt = 1e-5;
  mhd::RosenbrockMatrix stage_matrix;
  op.reinit_matrix(stage_matrix);
  stage_matrix.copy_from(mass);
  stage_matrix.add(-mhd::rosenbrock_w2_gamma() * dt, jacobian);
  mhd::RosenbrockVector stage(owned, MPI_COMM_WORLD), next(owned, MPI_COMM_WORLD);
  mhd::rosenbrock_w2_step(
      state, dt, jacobian, stage_matrix,
      [&](const mhd::RosenbrockVector &input, mhd::RosenbrockVector &output) {
        op.evaluate(input, output);
      },
      2000, 1e-13, 1e-11, stage, next);
  op.evaluate(next, f);
  if (!std::isfinite(f.l2_norm()))
    throw std::runtime_error("Lifted MHD step produced a non-finite residual.");

  const auto integrate = [&](const unsigned int steps) {
    mhd::RosenbrockVector current(state), step_stage(owned, MPI_COMM_WORLD),
        step_result(owned, MPI_COMM_WORLD);
    const double h = 0.005 / steps;
    for (unsigned int i = 0; i < steps; ++i)
    {
      op.evaluate(current, f, &jacobian, &mass);
      stage_matrix.copy_from(mass);
      stage_matrix.add(-mhd::rosenbrock_w2_gamma() * h, jacobian);
      mhd::rosenbrock_w2_step(
          current, h, jacobian, stage_matrix,
          [&](const mhd::RosenbrockVector &input, mhd::RosenbrockVector &output) {
            op.evaluate(input, output);
          },
          2000, 1e-13, 1e-11, step_stage, step_result);
      current = step_result;
    }
    return current;
  };
  const auto reference = integrate(128);
  double previous = std::numeric_limits<double>::infinity();
  for (const unsigned int steps : {8U, 16U, 32U, 64U})
  {
    auto approximation = integrate(steps);
    approximation -= reference;
    const double error = approximation.l2_norm();
    if (!std::isfinite(error) || error >= previous / 2.5)
      throw std::runtime_error("Lifted MHD timestep refinement failed.");
    previous = error;
  }
}
