// Cubic Hermite interpolation of the existing ESP radial polynomials.
// The two tables approximate the original energy and force separately.
#ifndef LMP_ESP_COMPACT_TABLE_H
#define LMP_ESP_COMPACT_TABLE_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace LAMMPS_NS {

class EspCompactTable {
 public:
  static constexpr int bins = 4096;

  EspCompactTable(double cutoff, double qq, const double *fc, int nf, const double *ec, int ne) :
      lo(0.04 * cutoff * cutoff), hi(cutoff * cutoff), forces(bins), energies(bins)
  {
    const double h = (hi - lo) / bins;
    inv_h = 1.0 / h;
    for (int i = 0; i < bins; ++i) {
      const double a = lo + i * h;
      forces[i] = segment(a, a + h, h, cutoff, qq, fc, nf);
      energies[i] = segment(a, a + h, h, cutoff, qq, ec, ne);
    }
  }

  bool contains(double rsq) const { return rsq > lo && rsq < hi; }
  void locate(double rsq, int &i, double &fraction) const
  {
    const double u = (rsq - lo) * inv_h;
    i = std::min(static_cast<int>(u), bins - 1);  // rounding at the outer cutoff
    fraction = u - i;
  }
  double force(int i, double t) const { return evaluate(forces[i], t); }
  double energy(int i, double t) const { return evaluate(energies[i], t); }
  std::size_t bytes() const { return (forces.capacity() + energies.capacity()) * sizeof(Cubic); }

 private:
  using Cubic = std::array<double, 4>;
  double lo, hi, inv_h;
  std::vector<Cubic> forces, energies;

  // Value of qq*p(2*r/cutoff - 1)/r and derivative with respect to s=r^2.
  static std::array<double, 2> value_slope(double s, double cutoff, double qq, const double *c, int n)
  {
    const double r = std::sqrt(s), x = 2 * r / cutoff - 1;
    double p = c[n-1], dp = 0.0;
    for (int j = n-2; j >= 0; --j) {
      dp = dp * x + p;
      p = p * x + c[j];
    }
    return {qq * p / r, qq * (dp / (cutoff * s) - p / (2 * s * r))};
  }

  static Cubic segment(double a, double b, double h, double cutoff, double qq, const double *c, int n)
  {
    const auto left = value_slope(a, cutoff, qq, c, n);
    const auto right = value_slope(b, cutoff, qq, c, n);
    const double d = right[0] - left[0], m0 = h * left[1], m1 = h * right[1];
    return {left[0], m0, 3 * d - 2 * m0 - m1, -2 * d + m0 + m1};
  }

  static double evaluate(const Cubic &c, double t)
  {
    return ((c[3] * t + c[2]) * t + c[1]) * t + c[0];
  }
};

}    // namespace LAMMPS_NS

#endif
