#include "equations.h"

#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/grid/grid_generator.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace dealii;

void check_close(const double actual, const double expected)
{
  if (std::abs(actual-expected) > 2e-11*(1.0+std::abs(expected)))
    throw std::runtime_error("DIRK mismatch: " + std::to_string(actual) +
                             " vs " + std::to_string(expected));
}

void check_tableaux(mhd::Params &params)
{
  mhd::MHDequations<2> eq(params, MPI_COMM_WORLD);
  bool rejected=false;
  try
  {
    eq.setDIRKStage(0);
  }
  catch (const dealii::ExceptionBase &)
  {
    rejected=true;
  }
  if (!rejected)
    throw std::runtime_error("DIRK stage accepted without a method");
  rejected=false;
  try
  {
    eq.setDIRKMethod(5);
  }
  catch (const dealii::ExceptionBase &)
  {
    rejected=true;
  }
  if (!rejected)
    throw std::runtime_error("Invalid DIRK method accepted");
  for (unsigned int method=0; method<5; ++method)
  {
    eq.setDIRKMethod(method);
    const unsigned int n=eq.DIRK.maxStage;
    if (eq.isFinalStage())
      throw std::runtime_error("DIRK method started at final projection");
    eq.setDIRKStage(n);
    if (!eq.isFinalStage())
      throw std::runtime_error("DIRK final projection was not selected");
    eq.setDIRKStage(n-1);
    if (eq.isFinalStage())
      throw std::runtime_error("DIRK stage did not leave final projection");
    eq.setDIRKStage(0);
    double c[3]={}, ac[3]={}, ac2[3]={}, aac[3]={};
    for (unsigned int i=0; i<n; ++i)
    {
      for (unsigned int j=0; j<n; ++j)
        c[i]+=eq.DIRK.ab[method][i][j];
      check_close(c[i], eq.DIRK.tau[method][i]);
    }
    for (unsigned int i=0; i<n; ++i)
      for (unsigned int j=0; j<n; ++j)
      {
        ac[i]+=eq.DIRK.ab[method][i][j]*c[j];
        ac2[i]+=eq.DIRK.ab[method][i][j]*c[j]*c[j];
      }
    for (unsigned int i=0; i<n; ++i)
      for (unsigned int j=0; j<n; ++j)
        aac[i]+=eq.DIRK.ab[method][i][j]*ac[j];

    double b=0, bc=0, bc2=0, bac=0, bc3=0, bcac=0, bac2=0, baac=0;
    for (unsigned int i=0; i<n; ++i)
    {
      const double weight=eq.DIRK.ab[method][n][i];
      b+=weight;
      bc+=weight*c[i];
      bc2+=weight*c[i]*c[i];
      bac+=weight*ac[i];
      bc3+=weight*c[i]*c[i]*c[i];
      bcac+=weight*c[i]*ac[i];
      bac2+=weight*ac2[i];
      baac+=weight*aac[i];
    }
    check_close(b, 1.0);
    check_close(bc, 0.5);
    if (eq.DIRK.orders[method]>=3)
    {
      check_close(bc2, 1.0/3.0);
      check_close(bac, 1.0/6.0);
    }
    if (eq.DIRK.orders[method]>=4)
    {
      check_close(bc3, 0.25);
      check_close(bcac, 0.125);
      check_close(bac2, 1.0/12.0);
      check_close(baac, 1.0/24.0);
    }
  }
  rejected=false;
  try
  {
    eq.setDIRKStage(eq.DIRK.maxStage+1);
  }
  catch (const dealii::ExceptionBase &)
  {
    rejected=true;
  }
  if (!rejected)
    throw std::runtime_error("Invalid DIRK stage accepted");
}

template <int dim>
struct Evaluation
{
  std::vector<FullMatrix<double>> operators;
  Vector<double> rhs;
};

template <int dim>
Evaluation<dim> evaluate(mhd::Params &params, const double theta,
                         const int method, const unsigned int stage,
                         const bool newton)
{
  params.prm.enter_subsection("Numerics");
  params.prm.set("theta", std::to_string(theta));
  params.prm.leave_subsection();
  mhd::MHDequations<dim> eq(params, MPI_COMM_WORLD);
  eq.setDt(0.13);
  if (method>=0)
  {
    eq.setDIRKMethod(method);
    eq.setDIRKStage(stage);
  }
  eq.useNRLinearization(newton);

  Triangulation<dim> mesh;
  GridGenerator::hyper_cube(mesh);
  FESystem<dim> fe(FE_Q<dim>(1), Nv);
  QGauss<dim> quadrature(2);
  FEValues<dim> fe_values(fe, quadrature, update_values | update_gradients);
  fe_values.reinit(mesh.begin_active());
  eq.reinitFEval(fe.n_dofs_per_cell());

  std::vector<Vector<double>> old(1, Vector<double>(Nv));
  std::vector<Vector<double>> current(1, Vector<double>(Nv));
  std::vector<std::vector<Tensor<1, dim>>> old_grad(
      1, std::vector<Tensor<1, dim>>(Nv));
  auto current_grad=old_grad;
  for (unsigned int c=0; c<Nv; ++c)
  {
    old[0][c]=0.12*(c+1);
    current[0][c]=0.16*(c+1);
    for (unsigned int d=0; d<dim; ++d)
    {
      old_grad[0][c][d]=0.017*(c+1)+0.011*(c%3+1)*(d+1)*(d+1);
      current_grad[0][c][d]=-0.013*(c+2)+0.019*(c%4+1)*(d+1);
    }
  }
  old[0][0]=1.4;
  current[0][0]=1.7;
  old[0][7]=8.0;
  current[0][7]=9.0;

  std::vector<Vector<double>> *states[]={&old, &current, &old, &old, &old};
  std::vector<std::vector<Tensor<1, dim>>> *gradients[]={
      &old_grad, &current_grad, &old_grad, &old_grad, &old_grad};
  eq.set_state_vector_for_qp(states, gradients, 0, false);
  eq.setFEvals(fe_values, 0);
  Evaluation<dim> result{
      std::vector<FullMatrix<double>>(fe.n_dofs_per_cell(),
                                      FullMatrix<double>(Ne, Nv)),
      Vector<double>(Ne)};
  eq.calucate_matrix_rhs(result.operators, result.rhs);
  std::vector<unsigned int> components(fe.n_dofs_per_cell());
  for (unsigned int i=0; i<components.size(); ++i)
    components[i]=fe.system_to_component_index(i).first;
  std::vector<FullMatrix<double>> selected(
      fe.n_dofs_per_cell(), FullMatrix<double>(Ne, Nv));
  Vector<double> selected_rhs(Ne);
  eq.calculate_selected_matrix_rhs(selected, selected_rhs, components);
  for (unsigned int i=0; i<components.size(); ++i)
    for (unsigned int k=0; k<Ne; ++k)
      if (selected[i](k, components[i]) != result.operators[i](k, components[i]))
        throw std::runtime_error("Selected operator differs from full operator");
  for (unsigned int k=0; k<Ne; ++k)
    if (selected_rhs[k] != result.rhs[k])
      throw std::runtime_error("Selected operator changed RHS");
  return result;
}

template <int dim>
void check_stages(mhd::Params &params, const bool newton)
{
  const auto explicit_eval=evaluate<dim>(params, 0.0, -1, 0, newton);
  const auto implicit_eval=evaluate<dim>(params, 1.0, -1, 0, newton);
  Vector<double> old(Nv);
  for (unsigned int k=0; k<Nv; ++k)
    old[k]=0.12*(k+1);
  old[0]=1.4;
  old[7]=8.0;

  mhd::MHDequations<dim> eq(params, MPI_COMM_WORLD);
  for (unsigned int method=0; method<5; ++method)
  {
    eq.setDIRKMethod(method);
    const unsigned int n=eq.DIRK.maxStage;
    for (unsigned int stage=0; stage<=n; ++stage)
    {
      const auto actual=evaluate<dim>(params, 0.0, method, stage, newton);
      const bool final=stage==n;
      const double implicit_weight=final ? 0.0 : eq.DIRK.ab[method][stage][stage];
      double explicit_weight=0.0;
      for (unsigned int j=0; j<(final ? n : stage); ++j)
        explicit_weight+=eq.DIRK.ab[method][stage][j];

      for (unsigned int i=0; i<actual.operators.size(); ++i)
        for (unsigned int k=0; k<Ne; ++k)
          for (unsigned int l=0; l<Nv; ++l)
            check_close(actual.operators[i](k,l),
                        explicit_eval.operators[i](k,l) +
                            implicit_weight*(implicit_eval.operators[i](k,l)-
                                             explicit_eval.operators[i](k,l)));
      for (unsigned int k=0; k<Ne; ++k)
      {
        const double base=k<Nt ? old[k] : 0.0;
        check_close(actual.rhs[k],
                    base+implicit_weight*(implicit_eval.rhs[k]-base)+
                         explicit_weight*(explicit_eval.rhs[k]-base));
      }
    }
  }
}

template <int dim>
void check_stage_gravity(mhd::Params &params)
{
  mhd::MHDequations<dim> eq(params, MPI_COMM_WORLD);
  eq.setDt(0.13);
  std::vector<std::vector<Vector<double>>> states(
      5, std::vector<Vector<double>>(1, Vector<double>(Nv)));
  std::vector<std::vector<std::vector<Tensor<1, dim>>>> gradients(
      5, std::vector<std::vector<Tensor<1, dim>>>(
             1, std::vector<Tensor<1, dim>>(Nv)));
  for (unsigned int i=0; i<5; ++i)
  {
    states[i][0][0]=1.0+0.2*i;
    states[i][0][1]=0.3+0.1*i;
    states[i][0][2]=-0.2+0.15*i;
    states[i][0][3]=0.1-0.05*i;
    states[i][0][7]=5.0;
  }
  std::vector<Vector<double>> *v[]={
      &states[0], &states[1], &states[2], &states[3], &states[4]};
  std::vector<std::vector<Tensor<1, dim>>> *g[]={
      &gradients[0], &gradients[1], &gradients[2], &gradients[3],
      &gradients[4]};
  const double gravity[]={0.3, -0.2, 0.1};
  for (unsigned int method=0; method<5; ++method)
  {
    eq.setDIRKMethod(method);
    const unsigned int n=eq.DIRK.maxStage;
    for (unsigned int stage=0; stage<=n; ++stage)
    {
      eq.setDIRKStage(stage);
      eq.useNRLinearization(false);
      eq.set_state_vector_for_qp(v, g, 0, false);
      Vector<double> rhs(Ne);
      if (stage==n)
        eq.set_rhs_DIRK_last(rhs);
      else
        eq.set_rhs_DIRK(rhs);
      for (unsigned int k=0; k<Nt; ++k)
      {
        double expected=states[0][0][k];
        for (unsigned int j=0; j<stage; ++j)
        {
          double source=0.0;
          if (k>=1 && k<=3)
            source=gravity[k-1]*states[j+2][0][0];
          else if (k==7)
            for (unsigned int d=0; d<3; ++d)
              source+=gravity[d]*states[j+2][0][d+1];
          expected+=0.13*eq.DIRK.ab[method][stage][j]*source;
        }
        check_close(rhs[k], expected);
      }
    }
  }
}

void check_eta_max_reset(mhd::Params &params)
{
  params.prm.enter_subsection("Simulation");
  params.prm.set("eta method", "1");
  params.prm.set("eta param 1", "0.01");
  params.prm.set("eta param 2", "1.0");
  params.prm.leave_subsection();
  mhd::MHDequations<2> eq(params, MPI_COMM_WORLD);
  Vector<double> state(Nv);
  state[8] = Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0 ? 10.0 : 3.0;
  eq.getEta(state);
  check_close(eq.getEtaMax(), 0.09);
  eq.resetDtEstimate();
  state[8] = 3.0;
  eq.getEta(state);
  check_close(eq.getEtaMax(), 0.02);
  eq.resetDtEstimate();
  state[8] = 0.0;
  eq.getEta(state);
  check_close(eq.getEtaMax(), 0.0);
}

int main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  if (argc!=2)
    throw std::runtime_error("Expected parameter file path");
  char option[]="-p";
  char *args[]={argv[0], option, argv[1]};
  mhd::Params params(3, args);
  params.prm.enter_subsection("Simulation");
  params.prm.set("eta method", "0");
  params.prm.set("eta param 1", "0.07");
  params.prm.enter_subsection("Gravity");
  params.prm.set("g_x", "0.3");
  params.prm.set("g_y", "-0.2");
  params.prm.set("g_z", "0.1");
  params.prm.leave_subsection();
  params.prm.leave_subsection();
  check_tableaux(params);
  check_stages<2>(params, false);
  check_stages<2>(params, true);
  check_stages<3>(params, false);
  check_stages<3>(params, true);
  check_stage_gravity<2>(params);
  check_stage_gravity<3>(params);
  check_eta_max_reset(params);
  std::cout << "DIRK tableaux and operators passed in 2D and 3D.\n";
}
