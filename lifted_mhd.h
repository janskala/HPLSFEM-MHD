#ifndef MHD_LIFTED_MHD_H
#define MHD_LIFTED_MHD_H

#include "boundary.h"
#include "equations.h"
#include "rosenbrock.h"

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>

#include <stdexcept>

namespace mhd
{
  class InvalidLiftedMHDState : public std::runtime_error
  {
  public:
    using std::runtime_error::runtime_error;
  };

  enum class LiftedCapSide { automatic, active, capped };

  // The lifted field has the 11 MHD components followed by 8 velocities.
  class LiftedMHDOperator2D
  {
  public:
    LiftedMHDOperator2D(dealii::DoFHandler<2> &dofs, Params &params,
                        double boundary_reference_dt);

    void reinit_matrix(RosenbrockMatrix &matrix) const;
    void evaluate(const RosenbrockVector &state, RosenbrockVector &residual,
                  RosenbrockMatrix *jacobian = nullptr,
                  RosenbrockMatrix *mass = nullptr,
                  const std::vector<LiftedCapSide> *cap_sides = nullptr,
                  double cap_tolerance = 0.0);
    // Samples follow locally owned active-cell iteration and quadrature order.
    // The same order is used by cap_sides; mesh changes invalidate the order.
    std::vector<double> drift_samples(const RosenbrockVector &state) const;
    void initialize_algebraic(RosenbrockVector &state,
                              unsigned int max_iterations,
                              double tolerance);
    double algebraic_residual_norm(const RosenbrockVector &residual) const;

  private:
    dealii::DoFHandler<2> &dofs;
    MPI_Comm communicator;
    dealii::IndexSet owned, relevant, dynamic_owned;
    dealii::AffineConstraints<double> constraints;
    dealii::DynamicSparsityPattern sparsity;
    dealii::FESystem<2> physical_fe;
    MHDequations<2> explicit_equations, implicit_equations;
    MHDequations<2> zero_eta_equations, unit_eta_equations;
    ResistivityModel eta_model;
    bool variable_eta;
    FreeBoundaryCondition<2> boundary;
    double theta;
    double reference_dt;
    double gas_gamma;
    unsigned int quadrature_order;
  };
}

#endif
