#include "boundary.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace mhd
{
  namespace
  {
    template <int dim>
    double face_length(const BoundaryAssemblyData<dim> &data)
    {
      const double measure = std::max(data.face_measure, 1e-12);
      return (dim > 1) ? std::pow(measure, 1.0 / (dim - 1)) : measure;
    }

    template <int dim, typename ComponentPredicate>
    void add_normal_gradient_penalty(const BoundaryAssemblyData<dim> &data,
                                     FullMatrix<double> &cell_matrix,
                                     const ComponentPredicate &include,
                                     const double scale)
    {
      const unsigned int n_dofs = data.components.size();
      const double beta = scale * face_length(data) /
                          (static_cast<double>(data.fe_degree) + 1.0);
      std::vector<double> normal_derivatives(n_dofs);

      for (unsigned int q = 0; q < data.face_values.n_quadrature_points; ++q)
      {
        const Tensor<1, dim> normal = data.face_values.normal_vector(q);
        const double JxW = data.face_values.JxW(q);

        for (unsigned int i = 0; i < n_dofs; ++i)
          normal_derivatives[i] =
              data.face_values.shape_grad(i, q) * normal;

        for (unsigned int i = 0; i < n_dofs; ++i)
        {
          const unsigned int ci = data.components[i];
          if (!include(ci))
            continue;

          for (unsigned int j = 0; j < n_dofs; ++j)
            if (data.components[j] == ci)
              cell_matrix(i, j) +=
                  beta * normal_derivatives[i] * normal_derivatives[j] * JxW;
        }
      }
    }

    template <int dim>
    void add_divergence_boundary_penalty(
        const BoundaryAssemblyData<dim> &data,
        FullMatrix<double> &cell_matrix)
    {
      const unsigned int n_dofs = data.components.size();
      const double beta =
          0.01 * data.div_b_weight * face_length(data) /
          (static_cast<double>(data.fe_degree) + 1.0);

      for (unsigned int q = 0; q < data.face_values.n_quadrature_points; ++q)
      {
        const double JxW = data.face_values.JxW(q);
        for (unsigned int i = 0; i < n_dofs; ++i)
        {
          const unsigned int ci = data.components[i];
          if (ci < 4 || ci > 6 || ci - 4 >= dim)
            continue;

          const double divB_i =
              data.face_values.shape_grad(i, q)[ci - 4];
          if (divB_i == 0.0)
            continue;

          for (unsigned int j = 0; j < n_dofs; ++j)
          {
            const unsigned int cj = data.components[j];
            if (cj < 4 || cj > 6 || cj - 4 >= dim)
              continue;

            const double divB_j =
                data.face_values.shape_grad(j, q)[cj - 4];
            if (divB_j != 0.0)
              cell_matrix(i, j) += beta * divB_i * divB_j * JxW;
          }
        }
      }
    }

    template <int dim, typename TargetFunction>
    void add_momentum_value_penalty(const BoundaryAssemblyData<dim> &data,
                                    FullMatrix<double> &cell_matrix,
                                    Vector<double> &cell_rhs,
                                    const TargetFunction &target_function)
    {
      const unsigned int n_dofs = data.components.size();
      const double p = static_cast<double>(data.fe_degree);
      const double penalty = 10.0 * (p + 1.0) * (p + 1.0) /
                             face_length(data);

      for (unsigned int q = 0; q < data.face_values.n_quadrature_points; ++q)
      {
        const Vector<double> &state = data.state_values[q];
        const std::vector<double> target =
            target_function(data.face_values.quadrature_point(q), state);
        const double JxW = data.face_values.JxW(q);

        for (unsigned int i = 0; i < n_dofs; ++i)
        {
          const unsigned int ci = data.components[i];
          if (ci < 1 || ci > 3)
            continue;

          const double phi_i = data.face_values.shape_value(i, q);
          cell_rhs(i) += penalty * target[ci] * phi_i * JxW;

          for (unsigned int j = 0; j < n_dofs; ++j)
            if (data.components[j] == ci)
              cell_matrix(i, j) +=
                  penalty * phi_i * data.face_values.shape_value(j, q) * JxW;
        }
      }
    }
  }

  template <int dim>
  void BoundaryCondition<dim>::assemble(
      const BoundaryAssemblyData<dim> &data,
      FullMatrix<double> &cell_matrix,
      Vector<double> &cell_rhs) const
  {
    add_divergence_boundary_penalty(data, cell_matrix);
    assemble_condition(data, cell_matrix, cell_rhs);
  }

  template <int dim>
  void ConstantBoundaryCondition<dim>::assemble_condition(
      const BoundaryAssemblyData<dim> &data,
      FullMatrix<double> &cell_matrix,
      Vector<double> &) const
  {
    add_normal_gradient_penalty(
        data, cell_matrix, [](const unsigned int) { return true; }, 0.01);
  }

  template <int dim>
  void FreeBoundaryCondition<dim>::assemble_condition(
      const BoundaryAssemblyData<dim> &data,
      FullMatrix<double> &cell_matrix,
      Vector<double> &) const
  {
    const unsigned int n_dofs = data.components.size();
    const double beta_base =
        face_length(data) / (static_cast<double>(data.fe_degree) + 1.0);
    const double beta_rho = 0.01 * beta_base;
    const double beta_momentum = 0.02 * beta_base;
    std::vector<double> normal_derivatives(n_dofs);

    for (unsigned int q = 0; q < data.face_values.n_quadrature_points; ++q)
    {
      const Tensor<1, dim> normal = data.face_values.normal_vector(q);
      const double JxW = data.face_values.JxW(q);

      for (unsigned int i = 0; i < n_dofs; ++i)
        normal_derivatives[i] =
            data.face_values.shape_grad(i, q) * normal;

      for (unsigned int i = 0; i < n_dofs; ++i)
      {
        const unsigned int ci = data.components[i];
        const double beta_i =
            (ci == 0) ? beta_rho
                      : ((ci >= 1 && ci <= 3) ? beta_momentum : 0.0);

        if (beta_i != 0.0)
          for (unsigned int j = 0; j < n_dofs; ++j)
            if (data.components[j] == ci)
              cell_matrix(i, j) +=
                  beta_i * normal_derivatives[i] * normal_derivatives[j] *
                  JxW;
      }

    }
  }

  template <int dim>
  void NoFlowBoundaryCondition<dim>::assemble_condition(
      const BoundaryAssemblyData<dim> &data,
      FullMatrix<double> &cell_matrix,
      Vector<double> &cell_rhs) const
  {
    add_momentum_value_penalty(
        data,
        cell_matrix,
        cell_rhs,
        [](const Point<dim> &, const Vector<double> &) {
          return std::vector<double>(4, 0.0);
        });
  }

  template <int dim>
  void MirrorBoundaryCondition<dim>::assemble_condition(
      const BoundaryAssemblyData<dim> &data,
      FullMatrix<double> &cell_matrix,
      Vector<double> &cell_rhs) const
  {
    const unsigned int n_dofs = data.components.size();
    const double p = static_cast<double>(data.fe_degree);
    const double penalty = 10.0 * (p + 1.0) * (p + 1.0) /
                           face_length(data);

    for (unsigned int q = 0; q < data.face_values.n_quadrature_points; ++q)
    {
      const Tensor<1, dim> normal = data.face_values.normal_vector(q);
      const double JxW = data.face_values.JxW(q);

      for (unsigned int i = 0; i < n_dofs; ++i)
      {
        const unsigned int ci = data.components[i];
        if (ci < 1 || ci > dim)
          continue;

        const double phi_i = data.face_values.shape_value(i, q);
        for (unsigned int j = 0; j < n_dofs; ++j)
        {
          const unsigned int cj = data.components[j];
          if (cj < 1 || cj > dim)
            continue;

          const double phi_j = data.face_values.shape_value(j, q);
          cell_matrix(i, j) += penalty * normal[ci - 1] *
                               normal[cj - 1] * phi_i * phi_j * JxW;
        }
      }
    }
    (void)cell_rhs;
  }

  template <int dim>
  void VortexBoundaryCondition<dim>::assemble_condition(
      const BoundaryAssemblyData<dim> &data,
      FullMatrix<double> &cell_matrix,
      Vector<double> &cell_rhs) const
  {
    add_momentum_value_penalty(
        data,
        cell_matrix,
        cell_rhs,
        [&data](const Point<dim> &point, const Vector<double> &state) {
          constexpr double major_radius = 4.0;
          constexpr double depth_ratio = 0.5;
          constexpr double omega_0 = 0.05;
          constexpr double drive_width = 0.1;
          const double epsilon =
              std::sqrt(1.0 - depth_ratio * depth_ratio);
          const double y_fpc = major_radius * epsilon;
          const double omega =
              omega_0 * 0.5 * (1.0 + std::tanh(0.2 * (data.time - 20.0)));
          const double x = point[0] - 0.5 * (data.box_p1[0] + data.box_p2[0]);
          const double y = point[1] - 0.5 * (data.box_p1[1] + data.box_p2[1]);
          const double r1 =
              std::sqrt(epsilon * epsilon * (y - y_fpc) * (y - y_fpc) + x * x);
          const double r2 =
              std::sqrt(epsilon * epsilon * (y + y_fpc) * (y + y_fpc) + x * x);
          const double v1 = 0.5 * (1.0 + std::tanh((1.0 - r1) / drive_width));
          const double v2 = 0.5 * (1.0 + std::tanh((1.0 - r2) / drive_width));
          const double rho = std::max(state[0], 0.1);

          return std::vector<double>{
              0.0,
              -omega * epsilon *
                  ((y - y_fpc) * v1 + (y + y_fpc) * v2) * rho,
              omega / epsilon * (x * v1 + x * v2) * rho,
              0.0};
        });
  }

  template <int dim>
  std::unique_ptr<BoundaryCondition<dim>>
  makeBoundaryCondition(const unsigned int type)
  {
    switch (type)
    {
      case 0:
        return std::make_unique<ConstantBoundaryCondition<dim>>();
      case 1:
        return std::make_unique<FreeBoundaryCondition<dim>>();
      case 2:
        return std::make_unique<NoFlowBoundaryCondition<dim>>();
      case 3:
        return std::make_unique<MirrorBoundaryCondition<dim>>();
      case 4:
        return std::make_unique<VortexBoundaryCondition<dim>>();
      default:
        throw std::invalid_argument("Unknown boundary condition type");
    }
  }

  template class ConstantBoundaryCondition<2>;
  template class ConstantBoundaryCondition<3>;
  template class BoundaryCondition<2>;
  template class BoundaryCondition<3>;
  template class FreeBoundaryCondition<2>;
  template class FreeBoundaryCondition<3>;
  template class NoFlowBoundaryCondition<2>;
  template class NoFlowBoundaryCondition<3>;
  template class MirrorBoundaryCondition<2>;
  template class MirrorBoundaryCondition<3>;
  template class VortexBoundaryCondition<2>;
  template class VortexBoundaryCondition<3>;
  template std::unique_ptr<BoundaryCondition<2>>
  makeBoundaryCondition<2>(unsigned int);
  template std::unique_ptr<BoundaryCondition<3>>
  makeBoundaryCondition<3>(unsigned int);
}
