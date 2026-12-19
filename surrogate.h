#ifndef HPLSFEM_SURROGATE_H
#define HPLSFEM_SURROGATE_H

#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/vector.h>

#include <cmath>

namespace mhd
{
  inline void make_diagonal_surrogate(dealii::FullMatrix<double> &matrix,
                                      dealii::Vector<double> &rhs,
                                      const dealii::Vector<double> &anchor)
  {
    const unsigned int n = matrix.m();
    AssertThrow(matrix.n() == n && rhs.size() == n && anchor.size() == n,
                dealii::ExcMessage("Invalid surrogate dimensions."));
    dealii::Vector<double> residual(n);
    matrix.vmult(residual, anchor);
    // Keep A*anchor - rhs unchanged while replacing A by its diagonal.
    for (unsigned int i = 0; i < n; ++i)
    {
      const double diagonal = matrix(i, i);
      AssertThrow(std::isfinite(diagonal) && diagonal >= 0.0 &&
                      std::isfinite(anchor[i]) && std::isfinite(residual[i]) &&
                      std::isfinite(rhs[i]),
                  dealii::ExcMessage("Invalid surrogate diagonal or state."));
      rhs[i] = diagonal * anchor[i] - (residual[i] - rhs[i]);
      AssertThrow(std::isfinite(rhs[i]),
                  dealii::ExcMessage("Non-finite surrogate right-hand side."));
      for (unsigned int j = 0; j < n; ++j)
        if (i != j)
          matrix(i, j) = 0.0;
    }
  }
}

#endif
