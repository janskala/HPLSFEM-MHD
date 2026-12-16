#include "resistivity.h"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace
{
  void expect_invalid(const mhd::CurrentDensityPerDensityResistivity &model,
                      const dealii::Vector<double> &state,
                      const mhd::CapDerivativeSide side,
                      const double tolerance)
  {
    double derivative[11];
    bool rejected = false;
    try
    {
      model.cap_derivative(state, side, tolerance, derivative);
    }
    catch (const std::invalid_argument &)
    {
      rejected = true;
    }
    if (!rejected)
      throw std::runtime_error("Invalid cap derivative input was accepted.");
  }
}

int main()
{
  const mhd::CurrentDensityPerDensityResistivity model{10.0, 0.00675};
  dealii::Vector<double> state(11), direction(11);
  state[0] = 2.0;
  const double current = state[0] * (model.threshold + 0.1 / model.coefficient);
  state[8] = current * 3.0 / 13.0;
  state[9] = current * 4.0 / 13.0;
  state[10] = current * 12.0 / 13.0;
  direction[0] = -0.07;
  direction[8] = 0.11;
  direction[9] = -0.06;
  direction[10] = 0.08;

  double active[11], capped[11], maximum = 0.0;
  model.cap_derivative(state, mhd::CapDerivativeSide::active, 1e-12, active);
  model.cap_derivative(state, mhd::CapDerivativeSide::capped, 1e-12, capped);
  double active_direction = 0.0;
  for (unsigned int i = 0; i < 11; ++i)
  {
    active_direction += active[i] * direction[i];
    if (capped[i] != 0.0 || (i != 0 && i < 8 && active[i] != 0.0))
      throw std::runtime_error("Unexpected cap derivative component.");
  }
  if (!(active_direction > 0.0))
    throw std::runtime_error("Test direction does not cross the cap.");

  const double h = 1e-8;
  dealii::Vector<double> lower(state), upper(state);
  lower.add(-h, direction);
  upper.add(h, direction);
  const double eta = model(state, maximum);
  const double below = (eta - model(lower, maximum)) / h;
  const double above = (model(upper, maximum) - eta) / h;
  if (std::abs(below - active_direction) > 1e-7 || std::abs(above) > 1e-7)
    throw std::runtime_error("One-sided cap derivatives do not match differences.");

  expect_invalid(model, lower, mhd::CapDerivativeSide::active, 1e-12);
  expect_invalid(model, state, mhd::CapDerivativeSide::active, -1.0);
  expect_invalid(mhd::CurrentDensityPerDensityResistivity{0.0, 0.00675},
                 state, mhd::CapDerivativeSide::active, 1e-12);
  dealii::Vector<double> invalid(state);
  invalid[0] = 0.0;
  expect_invalid(model, invalid, mhd::CapDerivativeSide::active, 1e-12);
  invalid = state;
  invalid[9] = std::numeric_limits<double>::quiet_NaN();
  expect_invalid(model, invalid, mhd::CapDerivativeSide::capped, 1e-12);
  expect_invalid(model, state, static_cast<mhd::CapDerivativeSide>(-1), 1e-12);

  const mhd::CurrentDensityPerDensityResistivity large_model{1.0, 0.9};
  dealii::Vector<double> large(11);
  large[0] = 1e200;
  large[8] = 1e200;
  large_model.cap_derivative(large, mhd::CapDerivativeSide::active, 1e-12, active);
  if (std::abs(large_model(large, maximum) - 0.1) > 1e-12 ||
      std::abs(active[8] / 1e-200 - 1.0) > 1e-12 ||
      std::abs(active[0] / -1e-200 - 1.0) > 1e-12)
    throw std::runtime_error("Large finite cap state produced a wrong derivative.");

  dealii::Vector<double> tiny(11);
  tiny[0] = 1e-310;
  tiny[8] = 1e-312;
  bool overflow_rejected = false;
  try
  {
    mhd::CurrentDensityPerDensityResistivity{10.0, 0.0}.cap_derivative(
        tiny, mhd::CapDerivativeSide::active, 1e-12, active);
  }
  catch (const std::overflow_error &)
  {
    overflow_rejected = true;
  }
  if (!overflow_rejected)
    throw std::runtime_error("Non-finite cap derivative was accepted.");
}
