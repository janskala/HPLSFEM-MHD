#include "resistivity.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace mhd
{
  double ConstantResistivity::operator()(const Vector<double> &,
                                         double &maximum) const
  {
    maximum = value;
    return value;
  }

  double CurrentDensityResistivity::operator()(const Vector<double> &state,
                                               double &maximum) const
  {
    const double current_density =
        std::sqrt(state[8] * state[8] + state[9] * state[9] +
                  state[10] * state[10]);
    if (current_density <= threshold)
      return 0.0;

    const double eta = std::min((current_density - threshold) * coefficient,
                                0.1);
    maximum = std::max(maximum, eta);
    return eta;
  }

  double
  CurrentDensityPerDensityResistivity::operator()(const Vector<double> &state,
                                                  double &maximum) const
  {
    const double drift_velocity =
        std::sqrt(state[8] * state[8] + state[9] * state[9] +
                  state[10] * state[10]) /
        state[0];
    if (drift_velocity <= threshold)
      return 0.0;

    const double eta = std::min((drift_velocity - threshold) * coefficient,
                                0.1);
    maximum = std::max(maximum, eta);
    return eta;
  }

  ResistivityModel makeResistivityModel(const int method,
                                        const double parameter1,
                                        const double parameter2)
  {
    switch (method)
      {
        case 0:
          return ConstantResistivity{parameter1};
        case 1:
          return CurrentDensityResistivity{parameter1, parameter2};
        case 2:
          return CurrentDensityPerDensityResistivity{parameter1, parameter2};
        default:
          throw std::invalid_argument("Unknown resistivity method: " +
                                      std::to_string(method));
      }
  }
}
