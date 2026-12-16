#include "lifted_mhd.h"

#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/lac/sparsity_tools.h>
#include <deal.II/lac/trilinos_precondition.h>
#include <deal.II/lac/trilinos_solver.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace mhd
{
  LiftedMHDOperator2D::LiftedMHDOperator2D(
      dealii::DoFHandler<2> &handler, Params &params,
      const double boundary_reference_dt)
    : dofs(handler),
      communicator(handler.get_communicator()),
      owned(handler.locally_owned_dofs()),
      physical_fe(dealii::FE_Q<2>(1), Nv),
      explicit_equations(params, communicator),
      implicit_equations(params, communicator),
      zero_eta_equations(params, communicator),
      unit_eta_equations(params, communicator),
      reference_dt(boundary_reference_dt)
  {
    if (!std::isfinite(reference_dt) || reference_dt <= 0.0 ||
        handler.get_fe().get_name() !=
            dealii::FESystem<2>(dealii::FE_Q<2>(1), Nv + Nt).get_name())
      throw std::invalid_argument("Lifted MHD requires Q1 fields and a positive boundary reference timestep.");
    params.prm.enter_subsection("Simulation");
    const int eta_method = params.prm.get_integer("eta method");
    const double eta = params.prm.get_double("eta param 1");
    const double eta_threshold = params.prm.get_double("eta param 2");
    gas_gamma = params.prm.get_double("gamma");
    params.prm.leave_subsection();
    const auto boundary_types = params.getBoundaryTypes();
    if (!std::isfinite(eta) || !std::isfinite(eta_threshold) ||
        !std::isfinite(gas_gamma) ||
        gas_gamma <= 1.0 ||
        std::any_of(boundary_types.begin(), boundary_types.begin() + 4,
                    [](const unsigned int type) { return type != 1; }))
      throw std::invalid_argument("Lifted MHD requires valid resistivity and free boundaries.");
    eta_model = makeResistivityModel(eta_method, eta, eta_threshold);
    variable_eta = eta_method != 0;
    params.prm.enter_subsection("Numerics");
    theta = params.prm.get_double("theta");
    quadrature_order = 1 + params.prm.get_integer("Gauss int ord");
    params.prm.enter_subsection("LS weights");
    const double j_boost = params.prm.get_double("J eta boost");
    params.prm.leave_subsection();
    params.prm.leave_subsection();
    if (quadrature_order < 2 || j_boost != 1.0)
      throw std::invalid_argument("Lifted MHD requires at least second-order quadrature and no J weight boost.");
    const double *weights = implicit_equations.getWeights();
    for (unsigned int i = 0; i < Nv; ++i)
      if (!std::isfinite(weights[i]) || weights[i] <= 0.0)
        throw std::invalid_argument("Lifted MHD requires positive finite equation weights.");

    explicit_equations.setThetaMethod(0.0);
    implicit_equations.setThetaMethod(1.0);
    zero_eta_equations.setConstantResistivity(0.0);
    unit_eta_equations.setConstantResistivity(1.0);
    zero_eta_equations.setThetaMethod(1.0);
    unit_eta_equations.setThetaMethod(1.0);
    for (auto *equations : {&explicit_equations, &implicit_equations,
                            &zero_eta_equations, &unit_eta_equations})
    {
      equations->setDt(1.0);
      equations->useNRLinearization(true);
      equations->reinitFEval(handler.get_fe().n_dofs_per_cell());
    }

    dealii::DoFTools::extract_locally_relevant_dofs(dofs, relevant);
    constraints.reinit(owned, relevant);
    dealii::DoFTools::make_hanging_node_constraints(dofs, constraints);
    constraints.close();
    if (dealii::Utilities::MPI::max(constraints.n_constraints(), communicator) != 0)
      throw std::invalid_argument("Lifted MHD does not yet support hanging-node constraints.");
    sparsity.reinit(dofs.n_dofs(), dofs.n_dofs(), relevant);
    dealii::DoFTools::make_sparsity_pattern(dofs, sparsity, constraints, false);
    dealii::SparsityTools::distribute_sparsity_pattern(sparsity, owned,
                                                       communicator, relevant);
    dynamic_owned.set_size(dofs.n_dofs());
    std::vector<dealii::types::global_dof_index> indices(
        handler.get_fe().n_dofs_per_cell());
    for (const auto &cell : dofs.active_cell_iterators())
      if (cell->is_locally_owned())
      {
        cell->get_dof_indices(indices);
        for (unsigned int i = 0; i < indices.size(); ++i)
          if (handler.get_fe().system_to_component_index(i).first < Nt &&
              owned.is_element(indices[i]))
            dynamic_owned.add_index(indices[i]);
      }
    dynamic_owned.compress();
  }

  void LiftedMHDOperator2D::reinit_matrix(RosenbrockMatrix &matrix) const
  {
    matrix.reinit(owned, owned, sparsity, communicator);
  }

  void LiftedMHDOperator2D::evaluate(
      const RosenbrockVector &state, RosenbrockVector &residual,
      RosenbrockMatrix *jacobian, RosenbrockMatrix *mass,
      const std::vector<LiftedCapSide> *cap_sides, const double cap_tolerance)
  {
    using namespace dealii;
    const auto *drift_model =
        std::get_if<CurrentDensityPerDensityResistivity>(&eta_model);
    if (cap_sides &&
        (!jacobian || !drift_model || !std::isfinite(cap_tolerance) ||
         cap_tolerance < 0.0 || !std::isfinite(drift_model->coefficient) ||
         drift_model->coefficient <= 0.0 ||
         !std::isfinite(drift_model->threshold)))
      throw std::invalid_argument("Invalid lifted MHD cap-side selection.");
    if (state.has_ghost_elements() || residual.has_ghost_elements() ||
        state.locally_owned_elements() != owned ||
        residual.locally_owned_elements() != owned || &state == &residual ||
        (jacobian != nullptr && jacobian == mass))
      throw std::invalid_argument("Invalid lifted MHD assembly input.");
    RosenbrockVector ghosted(owned, relevant, communicator);
    ghosted = state;
    const auto &fe = dofs.get_fe();
    const QGauss<2> quadrature(quadrature_order);
    FEValues<2> values(fe, quadrature,
                       update_values | update_gradients | update_JxW_values);
    std::vector<Vector<double>> all_values(quadrature.size(), Vector<double>(Nv + Nt));
    std::vector<std::vector<Tensor<1, 2>>> all_gradients(
        quadrature.size(), std::vector<Tensor<1, 2>>(Nv + Nt));

    bool invalid = false, invalid_cap = false;
    std::size_t sample = 0;
    for (const auto &cell : dofs.active_cell_iterators())
      if (cell->is_locally_owned())
      {
        values.reinit(cell);
        values.get_function_values(ghosted, all_values);
        for (const auto &v : all_values)
        {
          for (unsigned int k = 0; k < Nv + Nt; ++k)
            invalid = invalid || !std::isfinite(v[k]);
          if (v[0] < 0.1)
            invalid = true;
          else
          {
            const double kinetic =
                0.5 * (v[1] * v[1] + v[2] * v[2] + v[3] * v[3]) / v[0];
            const double magnetic =
                0.5 * (v[4] * v[4] + v[5] * v[5] + v[6] * v[6]);
            invalid = invalid || !std::isfinite(kinetic + magnetic) ||
                      v[7] - kinetic - magnetic < 1e-4 / (gas_gamma - 1.0);
          }
          if (cap_sides)
          {
            if (sample >= cap_sides->size())
              invalid_cap = true;
            else if ((*cap_sides)[sample] != LiftedCapSide::automatic)
            {
              const double cap = drift_model->threshold +
                                 0.1 / drift_model->coefficient;
              const double drift = v[0] > 0.0 ?
                  std::hypot(v[8], v[9], v[10]) / v[0] :
                  std::numeric_limits<double>::quiet_NaN();
              invalid_cap = invalid_cap ||
                  ((*cap_sides)[sample] != LiftedCapSide::active &&
                   (*cap_sides)[sample] != LiftedCapSide::capped) ||
                  !std::isfinite(cap) || cap <= drift_model->threshold ||
                  !std::isfinite(drift) || drift <= 0.0 ||
                  std::abs(drift - cap) > cap_tolerance;
              if (!invalid_cap)
              {
                double derivative[Nv];
                try
                {
                  drift_model->cap_derivative(
                      v, (*cap_sides)[sample] == LiftedCapSide::capped ?
                             CapDerivativeSide::capped : CapDerivativeSide::active,
                      cap_tolerance, derivative);
                }
                catch (const std::invalid_argument &)
                {
                  invalid_cap = true;
                }
                catch (const std::overflow_error &)
                {
                  invalid_cap = true;
                }
              }
            }
            ++sample;
          }
        }
      }
    if (cap_sides && sample != cap_sides->size())
      invalid_cap = true;
    if (Utilities::MPI::max(invalid ? 1U : 0U, communicator) != 0)
      throw InvalidLiftedMHDState("Lifted MHD state violates density or pressure floors.");
    if (cap_sides &&
        Utilities::MPI::max(invalid_cap ? 1U : 0U, communicator) != 0)
      throw std::invalid_argument("Invalid or nonlocal lifted MHD cap-side sample.");

    residual = 0.0;
    if (jacobian)
      *jacobian = 0.0;
    if (mass)
      *mass = 0.0;
    const unsigned int n = fe.n_dofs_per_cell();
    const unsigned int physical_n = physical_fe.n_dofs_per_cell();
    std::vector<unsigned int> physical_components(physical_n),
        physical_map(physical_n), velocity_map(physical_n);
    for (unsigned int i = 0; i < physical_n; ++i)
    {
      const auto component = physical_fe.system_to_component_index(i);
      physical_components[i] = component.first;
      physical_map[i] = fe.component_to_system_index(component.first,
                                                      component.second);
      if (component.first < Nt)
        velocity_map[i] = fe.component_to_system_index(Nv + component.first,
                                                        component.second);
    }
    std::vector<types::global_dof_index> indices(n);
    Vector<double> local_residual(n);
    FullMatrix<double> local_jacobian(n, n), local_mass(n, n);
    std::vector<Vector<double>> state_q(quadrature.size(), Vector<double>(Nv));
    std::vector<std::vector<Tensor<1, 2>>> state_g(
        quadrature.size(), std::vector<Tensor<1, 2>>(Nv));
    std::vector<Vector<double>> *states[] = {&state_q, &state_q, &state_q,
                                             &state_q, &state_q};
    std::vector<std::vector<Tensor<1, 2>>> *gradients[] = {
        &state_g, &state_g, &state_g, &state_g, &state_g};
    std::vector<FullMatrix<double>> o0(n, FullMatrix<double>(Ne, Nv)),
        o1(n, FullMatrix<double>(Ne, Nv)), eta_o0, eta_o1;
    if (jacobian && variable_eta)
    {
      eta_o0.resize(n, FullMatrix<double>(Ne, Nv));
      eta_o1.resize(n, FullMatrix<double>(Ne, Nv));
    }
    Vector<double> rhs0(Ne), rhs1(Ne), eta_rhs0(Ne), eta_rhs1(Ne);
    const double *weights = implicit_equations.getWeights();
    const QGauss<1> face_quadrature(quadrature_order);
    FEFaceValues<2> face_values(physical_fe, face_quadrature,
                                update_values | update_gradients |
                                    update_normal_vectors | update_JxW_values);
    std::vector<Vector<double>> face_state(face_quadrature.size(), Vector<double>(Nv));
    const Point<2> unused_point;

    sample = 0;
    for (const auto &cell : dofs.active_cell_iterators())
      if (cell->is_locally_owned())
      {
        values.reinit(cell);
        values.get_function_values(ghosted, all_values);
        values.get_function_gradients(ghosted, all_gradients);
        cell->get_dof_indices(indices);
        local_residual = 0.0;
        local_jacobian = 0.0;
        local_mass = 0.0;
        for (unsigned int q = 0; q < quadrature.size(); ++q)
          for (unsigned int k = 0; k < Nv; ++k)
          {
            state_q[q][k] = all_values[q][k];
            state_g[q][k] = all_gradients[q][k];
          }
        const double cell_weight = std::clamp(
            std::exp2(0.02 * (static_cast<double>(cell->level()) - 6)), 0.9, 1.1);
        for (unsigned int q = 0; q < quadrature.size(); ++q)
        {
          for (auto *equations : {&explicit_equations, &implicit_equations})
          {
            equations->set_state_vector_for_qp(states, gradients, q, false);
            equations->setFEvals(values, q);
          }
          explicit_equations.calucate_matrix_rhs(o0, rhs0);
          implicit_equations.calucate_matrix_rhs(o1, rhs1);
          double r[Nt], c[Ne - Nt]{};
          for (unsigned int k = 0; k < Nt; ++k)
            r[k] = all_values[q][Nv + k] - rhs1[k];
          for (unsigned int p = 0; p < physical_n; ++p)
          {
            const unsigned int j = physical_map[p], cj = physical_components[p];
            const double value = ghosted[indices[j]];
            for (unsigned int k = 0; k < Nt; ++k)
              r[k] += o1[j](k, cj) * value;
            for (unsigned int k = Nt; k < Ne; ++k)
              c[k - Nt] += o0[j](k, cj) * value;
          }
          const double eta = implicit_equations.getEta();
          const double jxw = values.JxW(q), weighted_jxw = cell_weight * jxw;
          double eta_gradient[Nv]{}, r_eta[Nt]{};
          if (jacobian && variable_eta)
          {
            std::visit([&](const auto &model) {
              model.derivative(state_q[q], eta_gradient);
            }, eta_model);
            if (cap_sides && (*cap_sides)[sample] != LiftedCapSide::automatic)
              drift_model->cap_derivative(
                  state_q[q],
                  (*cap_sides)[sample] == LiftedCapSide::capped ?
                      CapDerivativeSide::capped : CapDerivativeSide::active,
                  cap_tolerance, eta_gradient);
            for (auto *equations : {&zero_eta_equations, &unit_eta_equations})
            {
              equations->set_state_vector_for_qp(states, gradients, q, false);
              equations->setFEvals(values, q);
            }
            // The equation operator is affine in eta, so unit-minus-zero
            // gives its exact eta coefficient.
            zero_eta_equations.calucate_matrix_rhs(eta_o0, eta_rhs0);
            unit_eta_equations.calucate_matrix_rhs(eta_o1, eta_rhs1);
            for (unsigned int k = 0; k < Nt; ++k)
              r_eta[k] = eta_rhs0[k] - eta_rhs1[k];
            for (unsigned int t = 0; t < physical_n; ++t)
            {
              const unsigned int j = physical_map[t], cj = physical_components[t];
              for (unsigned int k = 0; k < Nt; ++k)
                r_eta[k] += (eta_o1[j](k, cj) - eta_o0[j](k, cj)) *
                            ghosted[indices[j]];
            }
          }
          for (unsigned int p = 0; p < physical_n; ++p)
          {
            const unsigned int i = physical_map[p], ci = physical_components[p];
            if (ci < Nt)
            {
              const unsigned int vi = velocity_map[p];
              const double phi = values.shape_value_component(i, q, ci);
              local_residual[i] += jxw * phi * all_values[q][Nv + ci];
              local_residual[vi] -= weighted_jxw * weights[ci] * phi * r[ci];
            }

            else
            {
              for (unsigned int k = 0; k < Nt; ++k)
                local_residual[i] -= weighted_jxw * theta * weights[k] *
                    (o1[i](k, ci) - o0[i](k, ci)) * r[k];
              for (unsigned int k = Nt; k < Ne; ++k)
                local_residual[i] -= weighted_jxw * weights[k] *
                                     o0[i](k, ci) * c[k - Nt];
            }
            if (!jacobian && !mass)
              continue;
            for (unsigned int t = 0; t < physical_n; ++t)
            {
              const unsigned int j = physical_map[t], cj = physical_components[t];
              if (ci < Nt)
              {
                const unsigned int vi = velocity_map[p];
                const double phi = values.shape_value_component(i, q, ci);
                if (jacobian)
                  local_jacobian(vi, j) -= weighted_jxw * weights[ci] * phi *
                                           (o1[j](ci, cj) - o0[j](ci, cj));
                if (cj < Nt)
                {
                  const unsigned int vj = velocity_map[t];
                  const double phi_j = values.shape_value_component(j, q, cj);
                  if (jacobian)
                  {
                    if (ci == cj)
                      local_jacobian(i, vj) += jxw * phi * phi_j;
                    local_jacobian(vi, vj) -= weighted_jxw * weights[ci] *
                                               phi * o0[j](ci, cj);
                  }
                  if (mass && ci == cj)
                    local_mass(i, j) += jxw * phi * phi_j;
                }
              }
              else if (jacobian)
              {
                double derivative = 0.0, velocity_derivative = 0.0;
                for (unsigned int k = 0; k < Nt; ++k)
                {
                  const double qi = o1[i](k, ci) - o0[i](k, ci);
                  derivative += theta * weights[k] * qi *
                                (o1[j](k, cj) - o0[j](k, cj));
                  if (cj < Nt)
                    velocity_derivative += theta * weights[k] * qi * o0[j](k, cj);
                }
                for (unsigned int k = Nt; k < Ne; ++k)
                  derivative += weights[k] * o0[i](k, ci) * o0[j](k, cj);
                int direction = -1;
                double sign = 0.0;
                if (ci == 8 && cj == 6) { direction = 1; sign = -1.0; }
                if (ci == 9 && cj == 6) { direction = 0; sign = 1.0; }
                if (ci == 10 && cj == 5) { direction = 0; sign = -1.0; }
                if (ci == 10 && cj == 4) { direction = 1; sign = 1.0; }
                if (direction >= 0)
                {
                  const double pi = values.shape_value_component(i, q, ci);
                  const double pj = values.shape_value_component(j, q, cj);
                  const auto di = values.shape_grad_component(i, q, ci);
                  const auto dj = values.shape_grad_component(j, q, cj);
                  derivative += theta * weights[7] * r[7] * sign * eta *
                                (di[direction] * pj + pi * dj[direction]);
                }
                local_jacobian(i, j) -= weighted_jxw * derivative;
                if (cj < Nt)
                  local_jacobian(i, velocity_map[t]) -=
                      weighted_jxw * velocity_derivative;
              }
              if (jacobian && variable_eta && eta_gradient[cj] != 0.0)
              {
                double derivative = 0.0;
                if (ci < Nt)
                  derivative = weights[ci] *
                      values.shape_value_component(i, q, ci) * r_eta[ci];
                else
                  for (unsigned int k = 0; k < Nt; ++k)
                    derivative += theta * weights[k] *
                        ((eta_o1[i](k, ci) - eta_o0[i](k, ci)) * r[k] +
                         (o1[i](k, ci) - o0[i](k, ci)) * r_eta[k]);
                local_jacobian(ci < Nt ? velocity_map[p] : i, j) -=
                    weighted_jxw * derivative * eta_gradient[cj] *
                    values.shape_value_component(j, q, cj);
              }
            }
          }
          ++sample;
        }

        for (unsigned int face = 0; face < GeometryInfo<2>::faces_per_cell; ++face)
          if (cell->face(face)->at_boundary())
          {
            const Triangulation<2>::active_cell_iterator tria_cell(
                &dofs.get_triangulation(), cell->level(), cell->index());
            face_values.reinit(tria_cell, face);
            FullMatrix<double> boundary_matrix(physical_n, physical_n);
            Vector<double> boundary_rhs(physical_n);
            const BoundaryAssemblyData<2> data{
                face_values, face_state, physical_components,
                cell->face(face)->measure(), 1, weights[11], 0.0,
                unused_point, unused_point};
            boundary.assemble(data, boundary_matrix, boundary_rhs);
            for (unsigned int p = 0; p < physical_n; ++p)
              if (physical_components[p] < Nt)
                for (unsigned int t = 0; t < physical_n; ++t)
                {
                  const double b = boundary_matrix(p, t) / reference_dt;
                  local_residual[velocity_map[p]] -=
                      b * ghosted[indices[physical_map[t]]];
                  if (jacobian)
                    local_jacobian(velocity_map[p], physical_map[t]) -= b;
                }
          }
        residual.add(indices, local_residual);
        if (jacobian)
          jacobian->add(indices, local_jacobian);
        if (mass)
          mass->add(indices, local_mass);
      }
    residual.compress(VectorOperation::add);
    if (jacobian)
      jacobian->compress(VectorOperation::add);
    if (mass)
      mass->compress(VectorOperation::add);
  }

  std::vector<double> LiftedMHDOperator2D::drift_samples(
      const RosenbrockVector &state) const
  {
    using namespace dealii;
    if (!std::holds_alternative<CurrentDensityPerDensityResistivity>(eta_model) ||
        state.has_ghost_elements() || state.locally_owned_elements() != owned)
      throw std::invalid_argument("Invalid lifted MHD drift sampling input.");
    RosenbrockVector ghosted(owned, relevant, communicator);
    ghosted = state;
    const QGauss<2> quadrature(quadrature_order);
    FEValues<2> values(dofs.get_fe(), quadrature, update_values);
    std::vector<Vector<double>> state_values(
        quadrature.size(), Vector<double>(Nv + Nt));
    std::vector<double> result;
    bool invalid = false;
    for (const auto &cell : dofs.active_cell_iterators())
      if (cell->is_locally_owned())
      {
        values.reinit(cell);
        values.get_function_values(ghosted, state_values);
        for (const auto &v : state_values)
        {
          const double drift = v[0] > 0.0 ?
              std::hypot(v[8], v[9], v[10]) / v[0] :
              std::numeric_limits<double>::quiet_NaN();
          invalid = invalid || !std::isfinite(drift);
          result.push_back(drift);
        }
      }
    if (Utilities::MPI::max(invalid ? 1U : 0U, communicator) != 0)
      throw InvalidLiftedMHDState("Invalid state while sampling resistivity drift.");
    return result;
  }

  void LiftedMHDOperator2D::initialize_algebraic(
      RosenbrockVector &state, const unsigned int max_iterations,
      const double tolerance)
  {
    using namespace dealii;
    if (max_iterations == 0 || !std::isfinite(tolerance) || tolerance <= 0.0 ||
        state.has_ghost_elements() || state.locally_owned_elements() != owned)
      throw std::invalid_argument("Invalid lifted MHD initialization input.");
    RosenbrockVector residual(owned, communicator), rhs(owned, communicator),
        correction(owned, communicator), trial(owned, communicator),
        trial_residual(owned, communicator);
    RosenbrockMatrix jacobian;
    reinit_matrix(jacobian);
    const auto algebraic_norm = [&](RosenbrockVector &vector) {
      for (const auto i : dynamic_owned)
        vector[i] = 0.0;
      vector.compress(VectorOperation::insert);
      return vector.l2_norm();
    };
    for (unsigned int iteration = 0; iteration < max_iterations; ++iteration)
    {
      evaluate(state, residual, &jacobian);
      const double defect = algebraic_norm(residual);
      if (!std::isfinite(defect))
        throw std::runtime_error("Non-finite lifted MHD initialization residual.");
      if (defect <= tolerance)
        return;
      for (const auto i : dynamic_owned)
        jacobian.clear_row(i, 1.0);
      rhs = residual;
      rhs *= -1.0;
      correction = 0.0;
      TrilinosWrappers::PreconditionILU preconditioner;
      preconditioner.initialize(jacobian);
      SolverControl control(2000, std::max(tolerance * 0.01, defect * 1e-11));
      TrilinosWrappers::SolverGMRES solver(control);
      solver.solve(jacobian, correction, rhs, preconditioner);
      for (const auto i : dynamic_owned)
        correction[i] = 0.0;
      correction.compress(VectorOperation::insert);
      bool accepted = false;
      for (double damping = 1.0; damping >= 1.0 / 1048576.0; damping *= 0.5)
      {
        trial = state;
        trial.add(damping, correction);
        try
        {
          evaluate(trial, trial_residual);
        }
        catch (const InvalidLiftedMHDState &)
        {
          continue;
        }
        const double trial_defect = algebraic_norm(trial_residual);
        if (std::isfinite(trial_defect) && trial_defect < defect)
        {
          state = trial;
          accepted = true;
          break;
        }
      }
      if (!accepted)
        throw std::runtime_error("Lifted MHD algebraic initialization line search failed.");
    }
    throw std::runtime_error("Lifted MHD algebraic initialization did not converge.");
  }

  double LiftedMHDOperator2D::algebraic_residual_norm(
      const RosenbrockVector &residual) const
  {
    if (residual.has_ghost_elements() ||
        residual.locally_owned_elements() != owned)
      throw std::invalid_argument("Invalid lifted MHD residual partition.");
    RosenbrockVector algebraic(owned, communicator);
    algebraic = residual;
    for (const auto i : dynamic_owned)
      algebraic[i] = 0.0;
    algebraic.compress(dealii::VectorOperation::insert);
    return algebraic.l2_norm();
  }
}
