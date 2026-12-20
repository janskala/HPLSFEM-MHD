#ifndef HPLSFEM_CURRENT_SCALING_H
#define HPLSFEM_CURRENT_SCALING_H

#include <deal.II/base/exceptions.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/vector.h>

#include <cmath>
#include <vector>

namespace mhd
{
  inline bool is_current_component(const unsigned int component)
  {
    return component >= 8 && component <= 10;
  }

  inline double current_scale(const double dt)
  {
    if (dt == 0.0)
      return 1.0;
    const double scale = 3000.0 / dt;
    AssertThrow(std::isfinite(scale) && scale > 0.0 && scale <= 1e12,
                dealii::ExcMessage("Invalid timestep-aware current scale."));
    return scale;
  }

  inline void scale_local_system(dealii::FullMatrix<double> &matrix,
                                 dealii::Vector<double> &rhs,
                                 const std::vector<unsigned int> &components,
                                 const double scale)
  {
    if (scale == 1.0)
      return;
    for (unsigned int i = 0; i < components.size(); ++i)
    {
      const double si = is_current_component(components[i]) ? scale : 1.0;
      rhs[i] *= si;
      for (unsigned int j = 0; j < components.size(); ++j)
        matrix(i, j) *= si * (is_current_component(components[j]) ? scale : 1.0);
    }
  }
}

#endif
