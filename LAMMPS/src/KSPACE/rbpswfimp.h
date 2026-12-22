/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#ifdef KSPACE_CLASS

KSpaceStyle(rbpswfimp, RbpswfImp)

#else

#ifndef LMP_RBPSWFIMP_H
#define LMP_RBPSWFIMP_H

#include "esp.h"

#include <array>
#include <cstdint>
#include <vector>

namespace LAMMPS_NS {

class RbpswfImp : public ESP {
 public:
  explicit RbpswfImp(class LAMMPS *);
  ~RbpswfImp() override;

  void settings(int, char **) override;
  void init() override;
  void setup() override;
  void reset_grid() override;
  void compute(int, int) override;
  int timing_1d(int, double &) override;
  int timing_3d(int, double &) override;
  double memory_usage() override;

 protected:
  struct ModeInfo {
    std::array<int, 3> mode;
    double mass;
    double radius2;
    int direction;
    int stratum;
  };

  struct StratumInfo {
    std::vector<int> mode_indices;
    std::vector<double> cdf;
    double mass;
    double force_second_moment;
    std::uint64_t updates;
  };

  // P is the total reciprocal-mode budget: deterministic core plus tail draws.
  int P;
  int RankID;
  int core_requested;
  int radial_requested;
  int core_count;
  int tail_draws;

  double r_c;
  double c;
  double eps;
  double C0_pswf;
  double lambda0_pswf;
  double self_coeff;
  double S;
  double adapt_rate;

  std::array<int, 3> mode_limit;
  std::vector<ModeInfo> support;
  std::vector<int> core_indices;
  std::vector<StratumInfo> strata;

  // One entry per unique mode evaluated in the current batch.
  std::vector<std::array<int, 3>> work_modes;
  std::vector<double> work_coefficients;
  std::vector<int> work_counts;
  std::vector<int> work_strata;

  std::uint64_t base_seed;
  std::int64_t last_sample_timestep;
  std::int64_t last_statistics_timestep;
  bool seed_initialized;
  bool sample_valid;
  bool support_valid;
  double support_lx;
  double support_ly;
  double support_lz;
  double support_r_c;
  double support_c;

  void initialize_real_space_polynomials();
  void initialize_pswf_constants();
  void initialize_seed();
  void build_support_and_strata();
  int allocate_tail_draws(std::vector<int> &) const;
  int generate_batch(std::int64_t);
  void update_tail_statistics(const std::vector<double> &, std::int64_t);

  double mode_weight(int, int, int, double, double, double) const;
  int direction_sector(int, int, int, double, double, double) const;
};

}    // namespace LAMMPS_NS

#endif
#endif
