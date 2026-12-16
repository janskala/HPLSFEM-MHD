#ifndef MHD_RESISTIVITY_H
#define MHD_RESISTIVITY_H

#include <deal.II/lac/vector.h>

#include <variant>

namespace mhd
{
  using dealii::Vector;

  enum class CapDerivativeSide
  {
    active,
    capped
  };

  struct ConstantResistivity
  {
    double value = 0.0;

    double operator()(const Vector<double> &state, double &maximum) const;
    void derivative(const Vector<double> &, double dEta[11]) const;  // zeros
  };

  struct CurrentDensityResistivity
  {
    double coefficient = 0.0;
    double threshold = 0.0;

    double operator()(const Vector<double> &state, double &maximum) const;
    void derivative(const Vector<double> &state, double dEta[11]) const;
  };

  struct CurrentDensityPerDensityResistivity
  {
    double coefficient = 0.0;
    double threshold = 0.0;

    double operator()(const Vector<double> &state, double &maximum) const;
    void derivative(const Vector<double> &state, double dEta[11]) const;
    // drift_tolerance is an absolute tolerance on |j|/rho; the requested
    // branch derivative is evaluated at state, not at a projected cap state.
    void cap_derivative(const Vector<double> &state,
                        CapDerivativeSide side,
                        double drift_tolerance,
                        double dEta[11]) const;
  };

  using ResistivityModel =
      std::variant<ConstantResistivity,
                   CurrentDensityResistivity,
                   CurrentDensityPerDensityResistivity>;

  ResistivityModel makeResistivityModel(int method,
                                        double parameter1,
                                        double parameter2);
}

#endif
