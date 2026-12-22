// Compare the continuous ESP polynomials with the interpolated values,
// including the first and last representable points around table boundaries.
#include "esp_compact_table.h"
#include "pswf.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

using LAMMPS_NS::EspCompactTable;

static void require(bool ok)
{
  if (!ok) throw std::runtime_error("Invalid compact ESP interpolation");
}

static double direct(double s, double cut, double qq, const std::vector<double> &coeff)
{
  const double r = std::sqrt(s);
  const double x = 2.0 * r / cut - 1;
  double value = coeff.front(), power = 1;
  for (std::size_t j = 1; j < coeff.size(); ++j) {
    power *= x;
    value += coeff[j] * power;
  }
  return (qq / r) * value;
}

int main()
{
  std::size_t points = 0;
  double max_force = 0, max_energy = 0;
  for (double eps : {1.e-2, 1.e-3, 1.4e-4, 1.e-8, 1.e-12, 1.e-16, 1.e-18}) {
    double c;
    prolc180(eps,c);
    std::vector<double> force, energy;
    force_poly(eps,0.1*eps,c,force);
    energy_poly(eps,0.01*eps,c,energy);
    for (double cut : {1., 3.1, 9., 10., 12.5}) {
      constexpr double qq = 332.06371;
      const EspCompactTable table(cut,qq,force.data(),static_cast<int>(force.size()),
                                  energy.data(),static_cast<int>(energy.size()));
      const double a = 0.04 * cut * cut, b = cut * cut;
      require(!table.contains(a) && !table.contains(b));
      require(!table.contains(std::nextafter(a,0.0)) && !table.contains(std::nextafter(b,2*b)));
      require(!table.contains(std::numeric_limits<double>::quiet_NaN()));
      auto test = [&](double s) {
        require(table.contains(s));
        double t;
        int bin;
        table.locate(s,bin,t);
        require(bin >= 0 && bin < EspCompactTable::bins && t >= 0 && t <= 1.0 + 1.e-10);
        // Normalize by the unscreened radial scale. Relative errors at zeros
        // of the screened functions are not a useful interpolation metric.
        const double scale = std::sqrt(s)/qq;
        const double df = std::abs(table.force(bin,t) - direct(s,cut,qq,force)) * scale;
        const double de = std::abs(table.energy(bin,t) - direct(s,cut,qq,energy)) * scale;
        require(std::isfinite(df) && std::isfinite(de));
        max_force = std::max(max_force,df);
        max_energy = std::max(max_energy,de);
        ++points;
      };
      test(std::nextafter(a,b));
      test(std::nextafter(b,a));
      for (int i = 1; i < 4 * EspCompactTable::bins; ++i)
        test(a + (b-a) * i / (4 * EspCompactTable::bins));
    }
  }
  std::cout << "Points " << points << ", max scaled force error " << max_force
            << ", max scaled energy error " << max_energy << '\n';
  require(max_force < 1.e-8 && max_energy < 1.e-8);
}
