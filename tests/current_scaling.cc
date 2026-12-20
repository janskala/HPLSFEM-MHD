#include "current_scaling.h"

#include <deal.II/base/mpi.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

int main(int argc, char **argv)
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  if (mhd::current_scale(0.0) != 1.0 ||
      mhd::current_scale(1e-6) != 3e9)
    throw std::runtime_error("Incorrect timestep-dependent current scale.");

  for (const double dt : {-1.0, 1e-12, std::numeric_limits<double>::infinity(),
                          std::numeric_limits<double>::quiet_NaN()})
  {
    bool rejected = false;
    try
    {
      mhd::current_scale(dt);
    }
    catch (const dealii::ExceptionBase &)
    {
      rejected = true;
    }
    if (!rejected)
      throw std::runtime_error("Invalid timestep accepted.");
  }

  const std::vector<unsigned int> components = {7, 8, 9, 10, 0};
  const double scale = 1000.0;
  dealii::FullMatrix<double> matrix(components.size(), components.size());
  dealii::Vector<double> physical(components.size()), scaled(components.size());
  dealii::Vector<double> rhs(components.size()), expected_rhs(components.size());
  for (unsigned int i = 0; i < components.size(); ++i)
  {
    physical[i] = static_cast<double>(i) - 2.5;
    scaled[i] = physical[i] / (i >= 1 && i <= 3 ? scale : 1.0);
    for (unsigned int j = 0; j < components.size(); ++j)
      matrix(i, j) = i == j ? 7.0 : 1.0 / (i + j + 1.0);
  }
  matrix.vmult(rhs, physical);
  expected_rhs = rhs;
  mhd::scale_local_system(matrix, rhs, components, scale);
  dealii::Vector<double> product(components.size());
  matrix.vmult(product, scaled);
  for (unsigned int i = 0; i < components.size(); ++i)
  {
    const double factor = i >= 1 && i <= 3 ? scale : 1.0;
    const double tolerance = 1e-12 * std::max(1.0, std::abs(rhs[i]));
    if (std::abs(rhs[i] - factor * expected_rhs[i]) > tolerance ||
        std::abs(product[i] - rhs[i]) > tolerance)
      throw std::runtime_error("Scaled system does not preserve the physical solution.");
    for (unsigned int j = 0; j < components.size(); ++j)
      if (matrix(i, j) != matrix(j, i))
        throw std::runtime_error("Current scaling did not preserve symmetry.");
  }
}
