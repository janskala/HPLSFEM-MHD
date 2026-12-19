#include "surrogate.h"

#include <deal.II/base/mpi.h>

#include <cmath>
#include <stdexcept>

int main(int argc, char **argv)
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  dealii::FullMatrix<double> matrix(3, 3);
  matrix(0, 0) = 4;
  matrix(0, 1) = -2;
  matrix(1, 0) = -2;
  matrix(1, 1) = 5;
  matrix(1, 2) = 3;
  matrix(2, 1) = 3;
  matrix(2, 2) = 6;
  dealii::Vector<double> rhs(3), anchor(3), before(3), after(3);
  rhs[0] = 2;
  rhs[1] = -1;
  rhs[2] = 7;
  anchor[0] = 0.5;
  anchor[1] = -1.5;
  anchor[2] = 2;
  matrix.vmult(before, anchor);
  before -= rhs;
  mhd::make_diagonal_surrogate(matrix, rhs, anchor);
  matrix.vmult(after, anchor);
  after -= rhs;
  const double diagonal[] = {4, 5, 6};
  for (unsigned int i = 0; i < 3; ++i)
  {
    if (std::abs(before[i] - after[i]) > 1e-13)
      throw std::runtime_error("Surrogate did not preserve the anchor residual.");
    if (matrix(i, i) != diagonal[i])
      throw std::runtime_error("Surrogate did not preserve the diagonal.");
    for (unsigned int j = 0; j < 3; ++j)
      if (i != j && matrix(i, j) != 0.0)
        throw std::runtime_error("Surrogate matrix is not diagonal.");
  }

  matrix(0, 0) = -1;
  bool rejected = false;
  try
  {
    mhd::make_diagonal_surrogate(matrix, rhs, anchor);
  }
  catch (const dealii::ExceptionBase &)
  {
    rejected = true;
  }
  if (!rejected)
    throw std::runtime_error("Surrogate accepted a negative diagonal.");
}
