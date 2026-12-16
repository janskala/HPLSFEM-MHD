#ifndef MHD_BOUNDARY_H
#define MHD_BOUNDARY_H

#include <deal.II/base/point.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/vector.h>

#include <memory>
#include <vector>

namespace mhd
{
  using namespace dealii;

  template <int dim>
  struct BoundaryAssemblyData
  {
    const FEFaceValues<dim> &face_values;
    const std::vector<Vector<double>> &state_values;
    const std::vector<unsigned int> &components;
    double face_measure;
    unsigned int fe_degree;
    double div_b_weight;
    double time;
    const Point<dim> &box_p1;
    const Point<dim> &box_p2;
  };

  template <int dim>
  class BoundaryCondition
  {
  public:
    virtual ~BoundaryCondition() = default;

    virtual bool needs_state_values() const { return false; }

    void assemble(const BoundaryAssemblyData<dim> &data,
                  FullMatrix<double> &cell_matrix,
                  Vector<double> &cell_rhs) const;

  protected:
    virtual void assemble_condition(const BoundaryAssemblyData<dim> &data,
                                    FullMatrix<double> &cell_matrix,
                                    Vector<double> &cell_rhs) const = 0;
  };

  template <int dim>
  class ConstantBoundaryCondition final : public BoundaryCondition<dim>
  {
  public:
    void assemble_condition(const BoundaryAssemblyData<dim> &data,
                            FullMatrix<double> &cell_matrix,
                            Vector<double> &cell_rhs) const override;
  };

  template <int dim>
  class FreeBoundaryCondition final : public BoundaryCondition<dim>
  {
  public:
    void assemble_condition(const BoundaryAssemblyData<dim> &data,
                            FullMatrix<double> &cell_matrix,
                            Vector<double> &cell_rhs) const override;
  };

  template <int dim>
  class NoFlowBoundaryCondition final : public BoundaryCondition<dim>
  {
  public:
    void assemble_condition(const BoundaryAssemblyData<dim> &data,
                            FullMatrix<double> &cell_matrix,
                            Vector<double> &cell_rhs) const override;
  };

  template <int dim>
  class MirrorBoundaryCondition final : public BoundaryCondition<dim>
  {
  public:
    void assemble_condition(const BoundaryAssemblyData<dim> &data,
                            FullMatrix<double> &cell_matrix,
                            Vector<double> &cell_rhs) const override;
  };

  template <int dim>
  class VortexBoundaryCondition final : public BoundaryCondition<dim>
  {
  public:
    bool needs_state_values() const override { return true; }

    void assemble_condition(const BoundaryAssemblyData<dim> &data,
                            FullMatrix<double> &cell_matrix,
                            Vector<double> &cell_rhs) const override;
  };

  template <int dim>
  std::unique_ptr<BoundaryCondition<dim>>
  makeBoundaryCondition(unsigned int type);
}

#endif
