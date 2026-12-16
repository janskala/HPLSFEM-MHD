#include "resistivity.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace mhd
{
  namespace
  {
    void active_drift_derivative(const Vector<double> &state,
                                 const double coefficient,
                                 const double current,
                                 double dEta[11])
    {
      const long double rho = state[0];
      const long double factor = static_cast<long double>(coefficient) / rho;
      dEta[0] = static_cast<double>(-factor * (current / rho));
      for (unsigned int i = 8; i <= 10; ++i)
        dEta[i] = static_cast<double>(factor * (state[i] / static_cast<long double>(current)));
    }
  }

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
        std::hypot(state[8], state[9], state[10]) /
        state[0];
    if (drift_velocity <= threshold)
      return 0.0;

    const double eta = std::min((drift_velocity - threshold) * coefficient,
                                0.1);
    maximum = std::max(maximum, eta);
    return eta;
  }

  void ConstantResistivity::derivative(const Vector<double> &,
                                       double dEta[11]) const
  {
    std::fill(dEta, dEta + 11, 0.0);
  }

  // These are branch derivatives; at either switch a one-sided choice is needed.
  void CurrentDensityResistivity::derivative(const Vector<double> &state,
                                             double dEta[11]) const
  {
    std::fill(dEta, dEta + 11, 0.0);
    const double j = std::sqrt(state[8] * state[8] + state[9] * state[9] +
                               state[10] * state[10]);
    if (j <= threshold || (j - threshold) * coefficient >= 0.1)
      return;
    const double factor = coefficient / j;
    dEta[8]  = factor * state[8];
    dEta[9]  = factor * state[9];
    dEta[10] = factor * state[10];
  }

  void CurrentDensityPerDensityResistivity::derivative(
      const Vector<double> &state, double dEta[11]) const
  {
    std::fill(dEta, dEta + 11, 0.0);
    const double rho = state[0];
    const double j = std::hypot(state[8], state[9], state[10]);
    const double vd = j / rho;
    if (vd <= threshold || (vd - threshold) * coefficient >= 0.1)
      return;
    active_drift_derivative(state, coefficient, j, dEta);
  }

  void CurrentDensityPerDensityResistivity::cap_derivative(
      const Vector<double> &state,
      const CapDerivativeSide side,
      const double drift_tolerance,
      double dEta[11]) const
  {
    if (state.size() < 11 || !std::isfinite(coefficient) || coefficient <= 0.0 ||
        !std::isfinite(threshold) || !std::isfinite(drift_tolerance) ||
        drift_tolerance < 0.0 || !std::isfinite(state[0]) || state[0] <= 0.0 ||
        !std::isfinite(state[8]) || !std::isfinite(state[9]) ||
        !std::isfinite(state[10]))
      throw std::invalid_argument("Invalid resistivity cap derivative input.");

    const double current = std::hypot(state[8], state[9], state[10]);
    const double drift = current / state[0];
    const double cap = threshold + 0.1 / coefficient;
    if (!std::isfinite(drift) || !std::isfinite(cap) || cap <= threshold ||
        current <= 0.0 ||
        std::abs(drift - cap) > drift_tolerance)
      throw std::invalid_argument("State is not at a differentiable resistivity cap.");

    std::fill(dEta, dEta + 11, 0.0);
    switch (side)
      {
        case CapDerivativeSide::active:
          active_drift_derivative(state, coefficient, current, dEta);
          if (!std::isfinite(dEta[0]) || !std::isfinite(dEta[8]) ||
              !std::isfinite(dEta[9]) || !std::isfinite(dEta[10]))
            throw std::overflow_error("Resistivity cap derivative is not finite.");
          break;
        case CapDerivativeSide::capped:
          break;
        default:
          throw std::invalid_argument("Unknown resistivity cap derivative side.");
      }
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
