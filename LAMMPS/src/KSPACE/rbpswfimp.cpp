/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#include "rbpswfimp.h"

#include <mpi.h>

#include "atom.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "math_const.h"
#include "memory.h"
#include "pair.h"
#include "pswf.h"
#include "universe.h"
#include "update.h"
#include "utils.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__AVX512F__) && (defined(__x86_64__) || defined(_M_X64)) && \
    !defined(LMP_RBPSWF_FORCE_SCALAR) && !defined(LMP_RBPSWFIMP_FORCE_SCALAR)
#define LMP_RBPSWFIMP_USE_AVX512 1
#include <immintrin.h>
#else
#define LMP_RBPSWFIMP_USE_AVX512 0
#endif

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

using namespace LAMMPS_NS;
using namespace MathConst;

#if LMP_RBPSWFIMP_USE_AVX512
static inline __m512d rbpswfimp_sincos512_pd(__m512d x, __m512d *cos_out)
{
#if defined(__INTEL_COMPILER) || defined(__INTEL_LLVM_COMPILER)
  return _mm512_sincos_pd(cos_out, x);
#else
  double in[8], sine[8], cosine[8];
  _mm512_storeu_pd(in, x);
  for (int i = 0; i < 8; ++i) {
    sine[i] = std::sin(in[i]);
    cosine[i] = std::cos(in[i]);
  }
  *cos_out = _mm512_loadu_pd(cosine);
  return _mm512_loadu_pd(sine);
#endif
}
#endif

namespace {

constexpr std::uint64_t ADAPTIVE_WARMUP_STEPS = 16;

bool is_imp_keyword(const char *word)
{
  return std::strcmp(word, "core") == 0 || std::strcmp(word, "radial") == 0 ||
      std::strcmp(word, "adapt") == 0;
}

bool canonical_mode(int mx, int my, int mz)
{
  if (mx != 0) return mx > 0;
  if (my != 0) return my > 0;
  return mz > 0;
}

std::uint64_t process_id()
{
#if defined(_WIN32)
  return static_cast<std::uint64_t>(::_getpid());
#else
  return static_cast<std::uint64_t>(::getpid());
#endif
}

double uniform_unit_53(std::mt19937 &engine)
{
  // std::uniform_real_distribution does not promise the same mapping on
  // different C++ standard libraries.  This explicit 27+26 bit conversion
  // makes a fixed mt19937 stream produce the same [0,1) values everywhere.
  const std::uint64_t high = static_cast<std::uint64_t>(engine() >> 5);
  const std::uint64_t low = static_cast<std::uint64_t>(engine() >> 6);
  return (high * UINT64_C(67108864) + low) * (1.0 / 9007199254740992.0);
}

void store_u64_le(std::uint64_t value, unsigned char *bytes)
{
  for (int i = 0; i < 8; ++i) bytes[i] = static_cast<unsigned char>(value >> (8 * i));
}

std::uint64_t load_u64_le(const unsigned char *bytes)
{
  std::uint64_t value = 0;
  for (int i = 0; i < 8; ++i) value |= static_cast<std::uint64_t>(bytes[i]) << (8 * i);
  return value;
}

}    // namespace

RbpswfImp::RbpswfImp(LAMMPS *lmp) :
    ESP(lmp), P(0), RankID(1), core_requested(-1), radial_requested(-1), core_count(0),
    tail_draws(0), r_c(0.0), c(0.0), eps(1.0e-4), C0_pswf(1.0), lambda0_pswf(0.0), self_coeff(0.0),
    S(0.0), adapt_rate(0.15), mode_limit{0, 0, 0}, base_seed(0),
    last_sample_timestep(std::numeric_limits<std::int64_t>::min()),
    last_statistics_timestep(std::numeric_limits<std::int64_t>::min()), seed_initialized(false),
    sample_valid(false), support_valid(false), support_lx(0.0), support_ly(0.0), support_lz(0.0),
    support_r_c(0.0), support_c(0.0)
{
  triclinic_support = 0;
  group_group_enable = 0;
  warn_nonneutral = 0;

  // RBPSWFIMP does not allocate ESP's FFT/grid data.  Keep inherited table
  // counters in a defined empty state for ESP's destructor.
  num_of_force_poly = num_of_energy_poly = num_of_Fourier_poly = 0;
  poly_order = fourier_spreading_order = 0;
}

RbpswfImp::~RbpswfImp() = default;

void RbpswfImp::settings(int narg, char **arg)
{
  MPI_Comm_rank(world, &me);
  MPI_Comm_size(world, &nprocs);

  if (narg < 2) error->all(FLERR, "Illegal kspace_style rbpswfimp command");

  P = utils::inumeric(FLERR, arg[0], false, lmp);
  eps = utils::numeric(FLERR, arg[1], false, lmp);
  RankID = 1;
  core_requested = -1;
  radial_requested = -1;
  adapt_rate = 0.15;

  int next = 2;
  if (next < narg && !is_imp_keyword(arg[next])) {
    RankID = utils::inumeric(FLERR, arg[next], false, lmp);
    ++next;
  }

  while (next < narg) {
    if (next + 1 >= narg) error->all(FLERR, "rbpswfimp keyword {} requires a value", arg[next]);
    if (std::strcmp(arg[next], "core") == 0) {
      core_requested = utils::inumeric(FLERR, arg[next + 1], false, lmp);
    } else if (std::strcmp(arg[next], "radial") == 0) {
      radial_requested = utils::inumeric(FLERR, arg[next + 1], false, lmp);
    } else if (std::strcmp(arg[next], "adapt") == 0) {
      adapt_rate = utils::numeric(FLERR, arg[next + 1], false, lmp);
    } else {
      error->all(FLERR, "Unknown rbpswfimp keyword {}", arg[next]);
    }
    next += 2;
  }

  if (P <= 0) error->all(FLERR, "rbpswfimp: P must be positive");
  if (P > std::numeric_limits<int>::max() / 8)
    error->all(FLERR, "rbpswfimp: P exceeds the MPI buffer count range");
  if (!std::isfinite(eps) || eps < 1.0e-18 || eps > 0.64)
    error->all(FLERR, "rbpswfimp: eps must be in [1e-18, 0.64]");
  if (RankID <= 0 || RankID > nprocs) error->all(FLERR, "rbpswfimp: RankID must be in [1, nprocs]");
  if (core_requested < -1 || core_requested > P)
    error->all(FLERR, "rbpswfimp: core must be -1 (auto) or in [0, P]");
  if (radial_requested == 0 || radial_requested < -1 || radial_requested > 64)
    error->all(FLERR, "rbpswfimp: radial must be -1 (auto) or in [1, 64]");
  if (!std::isfinite(adapt_rate) || adapt_rate < 0.0 || adapt_rate > 1.0)
    error->all(FLERR, "rbpswfimp: adapt must be in [0, 1]");

  accuracy_relative = eps;
  spreading_accuracy = eps;
  order = estimate_order(accuracy_relative);

  support.clear();
  core_indices.clear();
  strata.clear();
  work_modes.clear();
  work_coefficients.clear();
  work_counts.clear();
  work_strata.clear();
  sample_valid = false;
  seed_initialized = false;
  support_valid = false;
  last_sample_timestep = std::numeric_limits<std::int64_t>::min();
  last_statistics_timestep = std::numeric_limits<std::int64_t>::min();
}

void RbpswfImp::init()
{
  MPI_Comm_rank(world, &me);
  MPI_Comm_size(world, &nprocs);

  if (slabflag == 3 || wireflag)
    error->all(FLERR, "KSpace style rbpswfimp does not support ew2d or wire corrections");
  if (update->whichflag == 2)
    error->all(FLERR, "KSpace style rbpswfimp does not support energy minimization");

  triclinic_check();
  if (domain->dimension == 2) error->all(FLERR, "Cannot use rbpswfimp with a 2d simulation");
  if (!atom->q_flag) error->all(FLERR, "KSpace style rbpswfimp requires atom attribute q");
  if (slabflag == 0 && domain->nonperiodic > 0)
    error->all(FLERR, "Cannot use non-periodic boundaries with rbpswfimp");
  if (slabflag) {
    if (domain->xperiodic != 1 || domain->yperiodic != 1 || domain->boundary[2][0] != 1 ||
        domain->boundary[2][1] != 1)
      error->all(FLERR, "Incorrect boundaries with slab rbpswfimp");
  }

  two_charge();
  triclinic = domain->triclinic;
  pair_check();
  int extract_dimension = 0;
  auto *pair_cutoff = static_cast<double *>(force->pair->extract("cut_coul", extract_dimension));
  if (pair_cutoff == nullptr)
    error->all(FLERR, "KSpace style rbpswfimp is incompatible with Pair style");
  cutoff = *pair_cutoff;
  qdist = 0.0;

  scale = 1.0;
  qqrd2e = force->qqrd2e;
  qsum_qsq();
  natoms_original = atom->natoms;
  accuracy = (accuracy_absolute >= 0.0) ? accuracy_absolute : accuracy_relative * two_charge_force;

  r_c = cutoff;
  if (!std::isfinite(r_c) || r_c <= 0.0)
    error->all(FLERR, "rbpswfimp requires a positive finite Coulomb cutoff");

  prolc180(eps, c);
  if (!std::isfinite(c) || c <= 0.0)
    error->all(FLERR, "rbpswfimp could not determine a positive PSWF bandwidth");
  select_c = c;

  initialize_real_space_polynomials();
  initialize_pswf_constants();
  initialize_seed();
  setup();
}

void RbpswfImp::initialize_real_space_polynomials()
{
  std::vector<double> coefficients;
  force_poly(eps, 0.1 * eps, c, coefficients);
  if (coefficients.empty())
    error->all(FLERR, "rbpswfimp generated an empty real-space force polynomial");
  memory->destroy(force_poly_coeff);
  num_of_force_poly = static_cast<int>(coefficients.size());
  memory->create(force_poly_coeff, num_of_force_poly, "rbpswfimp:force_poly_coeff");
  std::copy(coefficients.begin(), coefficients.end(), force_poly_coeff);

  coefficients.clear();
  energy_poly(eps, 0.01 * eps, c, coefficients);
  if (coefficients.empty())
    error->all(FLERR, "rbpswfimp generated an empty real-space energy polynomial");
  memory->destroy(energy_poly_coeff);
  num_of_energy_poly = static_cast<int>(coefficients.size());
  memory->create(energy_poly_coeff, num_of_energy_poly, "rbpswfimp:energy_poly_coeff");
  std::copy(coefficients.begin(), coefficients.end(), energy_poly_coeff);

  if (me == 0)
    utils::logmesg(lmp,
                   fmt::format("RBPSWFIMP real-space polynomial sizes: force = {}, "
                               "energy = {}\n",
                               num_of_force_poly, num_of_energy_poly));
}

void RbpswfImp::initialize_pswf_constants()
{
  C0_pswf = prolate0_int_eval(c, 1.0);
  std::vector<double> coefficients;
  fourier_poly(eps, 0.1 * eps, c, lambda0_pswf, coefficients);
  self_coeff = -prolate0_eval(c, 0.0) / (2.0 * C0_pswf * r_c);

  if (!std::isfinite(C0_pswf) || C0_pswf <= 0.0 || !std::isfinite(lambda0_pswf) ||
      lambda0_pswf <= 0.0 || !std::isfinite(self_coeff))
    error->all(FLERR, "rbpswfimp generated invalid PSWF constants");
}

void RbpswfImp::initialize_seed()
{
  if (seed_initialized) return;

  int seed_valid = 1;
  if (me == 0) {
    const char *seed_text = std::getenv("RBPSWF_SEED");
    if (seed_text && *seed_text) {
      char *end = nullptr;
      errno = 0;
      const unsigned long long parsed = std::strtoull(seed_text, &end, 10);
      if (seed_text[0] == '-' || errno != 0 || end == seed_text || *end != '\0') {
        seed_valid = 0;
      } else {
        base_seed = static_cast<std::uint64_t>(parsed);
      }
    } else {
      const auto now = std::chrono::high_resolution_clock::now().time_since_epoch().count();
      base_seed = static_cast<std::uint64_t>(now) ^ (process_id() << 32);
    }
  }
  MPI_Bcast(&seed_valid, 1, MPI_INT, 0, world);
  if (!seed_valid) error->all(FLERR, "Invalid RBPSWF_SEED environment variable");
  unsigned char seed_bytes[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  if (me == 0) store_u64_le(base_seed, seed_bytes);
  MPI_Bcast(seed_bytes, 8, MPI_BYTE, 0, world);
  base_seed = load_u64_le(seed_bytes);
  seed_initialized = true;

  if (me == 0)
    utils::logmesg(
        lmp,
        fmt::format("RBPSWFIMP RNG base seed = {}, partition = {}\n", base_seed, universe->iworld));
}

double RbpswfImp::mode_weight(int mx, int my, int mz, double lx, double ly, double lz) const
{
  if (mx == 0 && my == 0 && mz == 0) return 0.0;
  const double sx = static_cast<double>(mx) / lx;
  const double sy = static_cast<double>(my) / ly;
  const double sz = static_cast<double>(mz) / lz;
  const double k = 2.0 * MY_PI * std::sqrt(sx * sx + sy * sy + sz * sz);
  const double argument = r_c * k / c;
  if (!std::isfinite(argument) || argument > 1.0) return 0.0;

  const double weight = lambda0_pswf * prolate0_eval(c, std::min(argument, 1.0)) / C0_pswf;
  return (std::isfinite(weight) && weight > 0.0) ? weight : 0.0;
}

int RbpswfImp::direction_sector(int mx, int my, int mz, double lx, double ly, double lz) const
{
  const double ax = std::abs(static_cast<double>(mx) / lx);
  const double ay = std::abs(static_cast<double>(my) / ly);
  const double az = std::abs(static_cast<double>(mz) / lz);
  int dominant = 0;
  if (ay > ax && ay >= az)
    dominant = 1;
  else if (az > ax && az > ay)
    dominant = 2;

  // The canonical representative always has mx >= 0.  Retaining the signs of
  // y and z preserves all xy/xz/yz shear-sign information in the strata.
  const int sign_code = (my < 0 ? 1 : 0) | (mz < 0 ? 2 : 0);
  return 4 * dominant + sign_code;
}

void RbpswfImp::build_support_and_strata()
{
  const double lx = domain->xprd;
  const double ly = domain->yprd;
  const double lz = domain->zprd * slab_volfactor;
  volume = lx * ly * lz;
  if (!std::isfinite(volume) || volume <= 0.0)
    error->all(FLERR, "rbpswfimp requires a positive finite simulation volume");
  if (support_valid && lx == support_lx && ly == support_ly && lz == support_lz &&
      r_c == support_r_c && c == support_c)
    return;

  auto get_limit = [&](double length) {
    const double value = length * c / (r_c * 2.0 * MY_PI);
    if (!std::isfinite(value) || value > std::numeric_limits<int>::max() - 2.0)
      error->all(FLERR, "rbpswfimp reciprocal support exceeds integer indexing range");
    return static_cast<int>(std::ceil(value));
  };
  mode_limit = {get_limit(lx), get_limit(ly), get_limit(lz)};

  support.clear();
  core_indices.clear();
  strata.clear();
  S = 0.0;
  double compensation = 0.0;
  const double kscale[3] = {2.0 * MY_PI / lx, 2.0 * MY_PI / ly, 2.0 * MY_PI / lz};

  for (int mx = -mode_limit[0]; mx <= mode_limit[0]; ++mx) {
    for (int my = -mode_limit[1]; my <= mode_limit[1]; ++my) {
      for (int mz = -mode_limit[2]; mz <= mode_limit[2]; ++mz) {
        if (!canonical_mode(mx, my, mz)) continue;
        const double weight = mode_weight(mx, my, mz, lx, ly, lz);
        if (weight <= 0.0) continue;

        const double kx = mx * kscale[0];
        const double ky = my * kscale[1];
        const double kz = mz * kscale[2];
        const double mass = 2.0 * weight;
        const double corrected = mass - compensation;
        const double updated = S + corrected;
        compensation = (updated - S) - corrected;
        S = updated;
        support.push_back({{mx, my, mz},
                           mass,
                           kx * kx + ky * ky + kz * kz,
                           direction_sector(mx, my, mz, lx, ly, lz),
                           -1});
      }
    }
  }

  if (support.empty() || !std::isfinite(S) || S <= 0.0)
    error->all(FLERR,
               "rbpswfimp found no positive nonzero reciprocal mode; enlarge the "
               "box, reduce the Coulomb cutoff, or decrease eps");

  std::sort(support.begin(), support.end(), [](const ModeInfo &a, const ModeInfo &b) {
    if (a.radius2 != b.radius2) return a.radius2 < b.radius2;
    return a.mode < b.mode;
  });

  const int automatic_core = std::min(16, P / 10);
  const int desired_core = (core_requested >= 0) ? core_requested : automatic_core;
  core_count = std::min(desired_core, static_cast<int>(support.size()));
  tail_draws = P - core_count;
  core_indices.resize(core_count);
  std::iota(core_indices.begin(), core_indices.end(), 0);

  if (core_count == static_cast<int>(support.size())) {
    tail_draws = 0;
  } else if (tail_draws <= 0) {
    error->all(FLERR, "rbpswfimp core consumes P but reciprocal modes remain; reduce core");
  }

  if (tail_draws > 0) {
    std::array<std::vector<int>, 12> directional_modes;
    for (int i = core_count; i < static_cast<int>(support.size()); ++i)
      directional_modes[support[i].direction].push_back(i);

    int active_directions = 0;
    for (const auto &indices : directional_modes)
      if (!indices.empty()) ++active_directions;

    const bool preserve_directions = active_directions <= tail_draws;
    std::vector<std::vector<int>> groups;
    if (preserve_directions) {
      for (auto &indices : directional_modes)
        if (!indices.empty()) groups.push_back(std::move(indices));
    } else {
      groups.emplace_back();
      for (int i = core_count; i < static_cast<int>(support.size()); ++i)
        groups.back().push_back(i);
      active_directions = 1;
    }

    int radial_bins = radial_requested;
    if (radial_bins < 0) radial_bins = std::min(4, std::max(1, tail_draws / active_directions));
    radial_bins = std::min(radial_bins, std::max(1, tail_draws / active_directions));

    for (const auto &indices : groups) {
      const int group_bins = std::min(radial_bins, static_cast<int>(indices.size()));
      long double group_mass = 0.0L;
      for (const int index : indices) group_mass += support[index].mass;

      std::vector<std::vector<int>> buckets(group_bins);
      long double cumulative = 0.0L;
      for (const int index : indices) {
        const long double midpoint = cumulative + 0.5L * support[index].mass;
        int bin = static_cast<int>(group_bins * midpoint / group_mass);
        bin = std::max(0, std::min(group_bins - 1, bin));
        buckets[bin].push_back(index);
        cumulative += support[index].mass;
      }

      for (const auto &bucket : buckets) {
        if (bucket.empty()) continue;
        StratumInfo stratum;
        stratum.mode_indices = bucket;
        // Accumulating from the smallest positive masses first keeps every
        // discrete CDF atom representable and strictly increasing in double
        // precision, including the very small outer-support weights.
        std::sort(stratum.mode_indices.begin(), stratum.mode_indices.end(), [&](int a, int b) {
          if (support[a].mass != support[b].mass) return support[a].mass < support[b].mass;
          return support[a].mode < support[b].mode;
        });
        stratum.mass = 0.0;
        stratum.force_second_moment = 1.0;
        stratum.updates = 0;

        long double exact_mass = 0.0L;
        for (const int index : stratum.mode_indices) exact_mass += support[index].mass;
        stratum.mass = static_cast<double>(exact_mass);
        const double minimum_resolved_probability =
            std::ldexp(1.0, -std::numeric_limits<double>::digits);
        for (const int index : stratum.mode_indices) {
          if (support[index].mass / stratum.mass < minimum_resolved_probability)
            error->all(FLERR,
                       "rbpswfimp tail probability is below the RNG resolution; "
                       "increase eps or place more modes in core");
        }
        long double partial = 0.0L;
        stratum.cdf.reserve(bucket.size());
        for (const int index : stratum.mode_indices) {
          partial += support[index].mass;
          const double cdf_value = static_cast<double>(partial);
          if (!stratum.cdf.empty() && cdf_value <= stratum.cdf.back())
            error->all(FLERR, "rbpswfimp generated a non-increasing tail CDF");
          stratum.cdf.push_back(cdf_value);
        }
        stratum.cdf.back() = stratum.mass;

        const int stratum_id = static_cast<int>(strata.size());
        for (const int index : stratum.mode_indices) support[index].stratum = stratum_id;
        strata.push_back(std::move(stratum));
      }
    }

    if (strata.empty() || static_cast<int>(strata.size()) > tail_draws)
      error->all(FLERR, "rbpswfimp could not build valid nonempty tail strata");
    for (int i = core_count; i < static_cast<int>(support.size()); ++i)
      if (support[i].stratum < 0)
        error->all(FLERR, "rbpswfimp left a residual reciprocal mode unstratified");
  }

  long double accounted_mass = 0.0L;
  for (const int index : core_indices) accounted_mass += support[index].mass;
  for (const auto &stratum : strata) accounted_mass += stratum.mass;
  const long double mass_tolerance = 128.0L * std::numeric_limits<double>::epsilon() *
      std::max(std::fabs(accounted_mass), std::fabs(static_cast<long double>(S)));
  if (std::fabs(accounted_mass - static_cast<long double>(S)) > mass_tolerance)
    error->all(FLERR, "rbpswfimp core and tail masses do not reproduce the full support");

  sample_valid = false;
  last_sample_timestep = std::numeric_limits<std::int64_t>::min();
  last_statistics_timestep = std::numeric_limits<std::int64_t>::min();
  support_lx = lx;
  support_ly = ly;
  support_lz = lz;
  support_r_c = r_c;
  support_c = c;
  support_valid = true;

  if (me == 0)
    utils::logmesg(
        lmp,
        fmt::format("RBPSWFIMP c = {:.8g}, S = {:.12g}, canonical modes = {}, core = {}, "
                    "tail draws = {}, strata = {}, adapt = {:.3g}\n",
                    c, S, support.size(), core_count, tail_draws, strata.size(), adapt_rate));
}

void RbpswfImp::setup()
{
  build_support_and_strata();
}

void RbpswfImp::reset_grid()
{
  // RBPSWFIMP has no FFT grid.  Dynamic boxes are rejected in compute().
}

int RbpswfImp::allocate_tail_draws(std::vector<int> &allocation) const
{
  allocation.assign(strata.size(), 0);
  if (tail_draws == 0) return 0;

  const int nstrata = static_cast<int>(strata.size());
  std::fill(allocation.begin(), allocation.end(), 1);
  int remaining = tail_draws - nstrata;
  if (remaining <= 0) return 0;

  std::vector<double> scores(nstrata, 0.0);
  double total_score = 0.0;
  for (int h = 0; h < nstrata; ++h) {
    const double force_second_moment =
        (adapt_rate > 0.0 && strata[h].updates >= ADAPTIVE_WARMUP_STEPS)
        ? std::max(strata[h].force_second_moment, 1.0e-30)
        : 1.0;
    scores[h] = strata[h].mass * std::sqrt(force_second_moment);
    total_score += scores[h];
  }
  if (!std::isfinite(total_score) || total_score <= 0.0) {
    total_score = 0.0;
    for (int h = 0; h < nstrata; ++h) {
      scores[h] = strata[h].mass;
      total_score += scores[h];
    }
  }

  std::vector<std::pair<double, int>> remainders;
  remainders.reserve(nstrata);
  int assigned = 0;
  for (int h = 0; h < nstrata; ++h) {
    const double exact = remaining * scores[h] / total_score;
    const int whole = static_cast<int>(std::floor(exact));
    allocation[h] += whole;
    assigned += whole;
    remainders.emplace_back(exact - whole, h);
  }
  std::sort(remainders.begin(), remainders.end(), [](const auto &a, const auto &b) {
    if (a.first != b.first) return a.first > b.first;
    return a.second < b.second;
  });
  const int leftover = remaining - assigned;
  if (leftover < 0 || leftover > nstrata) return 1;
  for (int i = 0; i < leftover; ++i) ++allocation[remainders[i].second];
  return 0;
}

int RbpswfImp::generate_batch(std::int64_t timestep)
{
  std::vector<int> allocation;
  if (allocate_tail_draws(allocation) != 0) return 1;
  if (std::accumulate(allocation.begin(), allocation.end(), 0) != tail_draws) return 2;

  work_modes.clear();
  work_coefficients.clear();
  work_counts.clear();
  work_strata.clear();
  work_modes.reserve(P);
  work_coefficients.reserve(P);
  work_counts.reserve(P);
  work_strata.reserve(P);

  std::unordered_map<int, int> work_position;
  work_position.reserve(static_cast<std::size_t>(2 * P + 1));
  for (const int index : core_indices) {
    const int position = static_cast<int>(work_modes.size());
    work_position.emplace(index, position);
    work_modes.push_back(support[index].mode);
    work_coefficients.push_back(support[index].mass);
    work_counts.push_back(1);
    work_strata.push_back(-1);
  }

  const std::uint64_t step_bits = static_cast<std::uint64_t>(timestep);
  std::seed_seq seed_words{static_cast<std::uint32_t>(base_seed),
                           static_cast<std::uint32_t>(base_seed >> 32),
                           static_cast<std::uint32_t>(step_bits),
                           static_cast<std::uint32_t>(step_bits >> 32),
                           static_cast<std::uint32_t>(universe->iworld),
                           static_cast<std::uint32_t>(P),
                           static_cast<std::uint32_t>(core_count),
                           static_cast<std::uint32_t>(strata.size()),
                           UINT32_C(0x5242494d)};
  std::mt19937 engine(seed_words);

  for (int h = 0; h < static_cast<int>(strata.size()); ++h) {
    const int draws = allocation[h];
    const double coefficient = strata[h].mass / static_cast<double>(draws);
    for (int draw = 0; draw < draws; ++draw) {
      double target = (static_cast<double>(draw) + uniform_unit_53(engine)) * coefficient;
      if (target >= strata[h].mass) target = std::nextafter(strata[h].mass, 0.0);
      auto location = std::upper_bound(strata[h].cdf.begin(), strata[h].cdf.end(), target);
      if (location == strata[h].cdf.end()) location = strata[h].cdf.end() - 1;
      const int offset = static_cast<int>(location - strata[h].cdf.begin());
      const int support_index = strata[h].mode_indices[offset];
      const auto found = work_position.find(support_index);
      if (found == work_position.end()) {
        const int position = static_cast<int>(work_modes.size());
        work_position.emplace(support_index, position);
        work_modes.push_back(support[support_index].mode);
        work_coefficients.push_back(coefficient);
        work_counts.push_back(1);
        work_strata.push_back(h);
      } else {
        const int position = found->second;
        work_coefficients[position] += coefficient;
        ++work_counts[position];
      }
    }
  }

  if (work_modes.empty() || static_cast<int>(work_modes.size()) > P) return 3;
  return 0;
}

void RbpswfImp::update_tail_statistics(const std::vector<double> &mode_force_second_moment,
                                       std::int64_t timestep)
{
  if (adapt_rate <= 0.0 || tail_draws == 0 || timestep == last_statistics_timestep) return;

  if (me == 0) {
    std::vector<double> second_moment_sum(strata.size(), 0.0);
    std::vector<int> observations(strata.size(), 0);
    for (int j = 0; j < static_cast<int>(work_modes.size()); ++j) {
      const int h = work_strata[j];
      if (h < 0 || !std::isfinite(mode_force_second_moment[j]) || mode_force_second_moment[j] < 0.0)
        continue;
      const int count = work_counts[j];
      second_moment_sum[h] += count * mode_force_second_moment[j];
      observations[h] += count;
    }

    for (int h = 0; h < static_cast<int>(strata.size()); ++h) {
      if (observations[h] == 0) continue;
      const double observed_second_moment =
          std::max(second_moment_sum[h] / static_cast<double>(observations[h]), 1.0e-30);
      if (strata[h].updates < ADAPTIVE_WARMUP_STEPS) {
        const double old_weight = static_cast<double>(strata[h].updates);
        strata[h].force_second_moment =
            (old_weight * strata[h].force_second_moment + observed_second_moment) /
            (old_weight + 1.0);
      } else {
        strata[h].force_second_moment = (1.0 - adapt_rate) * strata[h].force_second_moment +
            adapt_rate * observed_second_moment;
      }
      ++strata[h].updates;
    }
  }

  // Rank 0 is the single source of the lagged force second moments.  This
  // prevents roundoff in a rotating sampling root from changing allocation.
  std::vector<double> synchronized_second_moment(strata.size());
  std::vector<unsigned char> synchronized_update_bytes(8 * strata.size());
  if (me == 0) {
    for (int h = 0; h < static_cast<int>(strata.size()); ++h) {
      synchronized_second_moment[h] = strata[h].force_second_moment;
      store_u64_le(strata[h].updates, &synchronized_update_bytes[8 * h]);
    }
  }
  MPI_Bcast(synchronized_second_moment.data(), static_cast<int>(strata.size()), MPI_DOUBLE, 0,
            world);
  MPI_Bcast(synchronized_update_bytes.data(), 8 * static_cast<int>(strata.size()), MPI_BYTE, 0,
            world);
  if (me != 0) {
    for (int h = 0; h < static_cast<int>(strata.size()); ++h) {
      strata[h].force_second_moment = synchronized_second_moment[h];
      strata[h].updates = load_u64_le(&synchronized_update_bytes[8 * h]);
    }
  }
  last_statistics_timestep = timestep;
}

void RbpswfImp::compute(int eflag, int vflag)
{
  ev_init(eflag, vflag);
  if (domain->box_change_size || domain->box_change_shape)
    error->all(FLERR, "KSpace style rbpswfimp does not support dynamically changing boxes");

  if (atom->natoms != natoms_original) {
    qsum_qsq();
    natoms_original = atom->natoms;
  }

  const double xprd = domain->xprd;
  const double yprd = domain->yprd;
  const double zprd = domain->zprd * slab_volfactor;
  const double current_volume = xprd * yprd * zprd;
  if (xprd != support_lx || yprd != support_ly || zprd != support_lz || current_volume != volume)
    error->all(FLERR, "rbpswfimp simulation box changed after setup");

  const std::int64_t timestep = static_cast<std::int64_t>(update->ntimestep);
  if (sample_valid && timestep < last_sample_timestep) {
    for (auto &stratum : strata) {
      stratum.force_second_moment = 1.0;
      stratum.updates = 0;
    }
    sample_valid = false;
    last_statistics_timestep = std::numeric_limits<std::int64_t>::min();
  }
  const int sampling_root = static_cast<int>(static_cast<std::uint64_t>(timestep) % RankID);
  const bool need_new_sample = !sample_valid || timestep != last_sample_timestep;
  int batch_status = 0;
  if (need_new_sample && me == sampling_root) batch_status = generate_batch(timestep);
  MPI_Bcast(&batch_status, 1, MPI_INT, sampling_root, world);
  if (batch_status == 1) error->all(FLERR, "rbpswfimp generated an invalid tail allocation");
  if (batch_status == 2)
    error->all(FLERR, "rbpswfimp tail allocation does not equal the nominal draw budget");
  if (batch_status == 3)
    error->all(FLERR, "rbpswfimp generated an invalid compressed reciprocal batch");

  int nwork = (me == sampling_root) ? static_cast<int>(work_modes.size()) : 0;
  MPI_Bcast(&nwork, 1, MPI_INT, sampling_root, world);
  if (nwork <= 0 || nwork > P)
    error->all(FLERR, "rbpswfimp received an invalid compressed batch size");
  if (me != sampling_root) {
    work_modes.resize(nwork);
    work_coefficients.resize(nwork);
    work_counts.resize(nwork);
    work_strata.resize(nwork);
  }

  static_assert(sizeof(std::array<int, 3>) == 3 * sizeof(int),
                "RBPSWFIMP MPI buffers require tightly packed integer triplets");
  MPI_Bcast(work_modes.data(), 3 * nwork, MPI_INT, sampling_root, world);
  MPI_Bcast(work_coefficients.data(), nwork, MPI_DOUBLE, sampling_root, world);
  MPI_Bcast(work_counts.data(), nwork, MPI_INT, sampling_root, world);
  MPI_Bcast(work_strata.data(), nwork, MPI_INT, sampling_root, world);
  last_sample_timestep = timestep;
  sample_valid = true;

  double **x = atom->x;
  double **f = atom->f;
  double *q = atom->q;
  const int nlocal = atom->nlocal;
  qqrd2e = force->qqrd2e;
  const double qscale = qqrd2e * scale;

  std::size_t atom_pad = ((static_cast<std::size_t>(nlocal) + 7) / 8) * 8;
  if (atom_pad < 8) atom_pad = 8;
  std::vector<std::array<double, 3>> positions(atom_pad);
  std::vector<std::array<double, 3>> force_increment(atom_pad);
  std::vector<double> charges(atom_pad);
  for (std::size_t i = 0; i < atom_pad; ++i) {
    if (i < static_cast<std::size_t>(nlocal)) {
      positions[i] = {x[i][0], x[i][1], x[i][2]};
      charges[i] = q[i];
    } else {
      positions[i] = {0.0, 0.0, 0.0};
      charges[i] = 0.0;
    }
    force_increment[i] = {0.0, 0.0, 0.0};
  }

  const double reciprocal_scale[3] = {2.0 * MY_PI / xprd, 2.0 * MY_PI / yprd, 2.0 * MY_PI / zprd};
  std::vector<std::array<double, 3>> wavevectors(nwork);
  std::vector<std::array<double, 3>> k_over_k2(nwork);
  std::vector<double> mode_k2(nwork);
  std::vector<double> force_metric(nwork);
  std::vector<double> force_prefactor(nwork);
  for (int j = 0; j < nwork; ++j) {
    wavevectors[j] = {work_modes[j][0] * reciprocal_scale[0],
                      work_modes[j][1] * reciprocal_scale[1],
                      work_modes[j][2] * reciprocal_scale[2]};
    const double k2 = wavevectors[j][0] * wavevectors[j][0] +
        wavevectors[j][1] * wavevectors[j][1] + wavevectors[j][2] * wavevectors[j][2];
    if (!std::isfinite(k2) || k2 <= 0.0)
      error->all(FLERR, "rbpswfimp generated a zero or invalid reciprocal mode");
    mode_k2[j] = k2;
    const double inv_k2 = 1.0 / k2;
    k_over_k2[j] = {wavevectors[j][0] * inv_k2, wavevectors[j][1] * inv_k2,
                    wavevectors[j][2] * inv_k2};
    force_metric[j] = k_over_k2[j][0] * k_over_k2[j][0] + k_over_k2[j][1] * k_over_k2[j][1] +
        ((slabflag != 2) ? k_over_k2[j][2] * k_over_k2[j][2] : 0.0);
    force_prefactor[j] = -2.0 * MY_PI * qscale * work_coefficients[j] / volume;
  }

  const int mode_pad = ((nwork + 7) / 8) * 8;
  std::vector<double> kx(mode_pad, 0.0), ky(mode_pad, 0.0), kz(mode_pad, 0.0);
  std::vector<double> rho_cos(mode_pad, 0.0), rho_sin(mode_pad, 0.0);
  for (int j = 0; j < nwork; ++j) {
    kx[j] = wavevectors[j][0];
    ky[j] = wavevectors[j][1];
    kz[j] = wavevectors[j][2];
  }

#if LMP_RBPSWFIMP_USE_AVX512
  for (int j = 0; j < nwork; j += 8) {
    __m512d real = _mm512_setzero_pd();
    __m512d imag = _mm512_setzero_pd();
    const __m512d kxv = _mm512_loadu_pd(&kx[j]);
    const __m512d kyv = _mm512_loadu_pd(&ky[j]);
    const __m512d kzv = _mm512_loadu_pd(&kz[j]);
    for (int i = 0; i < nlocal; ++i) {
      const __m512d xv = _mm512_set1_pd(positions[i][0]);
      const __m512d yv = _mm512_set1_pd(positions[i][1]);
      const __m512d zv = _mm512_set1_pd(positions[i][2]);
      const __m512d qv = _mm512_set1_pd(charges[i]);
      const __m512d phase = kxv * xv + kyv * yv + kzv * zv;
      __m512d cosine;
      const __m512d sine = rbpswfimp_sincos512_pd(phase, &cosine);
      real = real + qv * cosine;
      imag = imag + qv * sine;
    }
    _mm512_storeu_pd(&rho_cos[j], real);
    _mm512_storeu_pd(&rho_sin[j], imag);
  }
#else
  for (int j = 0; j < nwork; ++j) {
    double real = 0.0;
    double imag = 0.0;
    for (int i = 0; i < nlocal; ++i) {
      const double phase =
          kx[j] * positions[i][0] + ky[j] * positions[i][1] + kz[j] * positions[i][2];
      real += charges[i] * std::cos(phase);
      imag += charges[i] * std::sin(phase);
    }
    rho_cos[j] = real;
    rho_sin[j] = imag;
  }
#endif

  std::vector<std::array<double, 2>> rho(nwork), rho_all(nwork);
  for (int j = 0; j < nwork; ++j) rho[j] = {rho_cos[j], rho_sin[j]};
  static_assert(sizeof(std::array<double, 2>) == 2 * sizeof(double),
                "RBPSWFIMP MPI buffers require tightly packed double pairs");
  MPI_Allreduce(rho.data(), rho_all.data(), 2 * nwork, MPI_DOUBLE, MPI_SUM, world);

  const bool collect_tail_statistics =
      adapt_rate > 0.0 && tail_draws > 0 && timestep != last_statistics_timestep;
  std::vector<double> local_mode_force_second_moment(
      collect_tail_statistics ? static_cast<std::size_t>(nwork) : 0, 0.0);

#if LMP_RBPSWFIMP_USE_AVX512
  for (int i = 0; i < nlocal; i += 8) {
    double xlane[8], ylane[8], zlane[8];
    for (int lane = 0; lane < 8; ++lane) {
      xlane[lane] = positions[i + lane][0];
      ylane[lane] = positions[i + lane][1];
      zlane[lane] = positions[i + lane][2];
    }
    const __m512d xv = _mm512_loadu_pd(xlane);
    const __m512d yv = _mm512_loadu_pd(ylane);
    const __m512d zv = _mm512_loadu_pd(zlane);
    const __m512d qv = _mm512_loadu_pd(&charges[i]);
    __m512d fx = _mm512_setzero_pd();
    __m512d fy = _mm512_setzero_pd();
    __m512d fz = _mm512_setzero_pd();

    for (int j = 0; j < nwork; ++j) {
      const __m512d kxv = _mm512_set1_pd(kx[j]);
      const __m512d kyv = _mm512_set1_pd(ky[j]);
      const __m512d kzv = _mm512_set1_pd(kz[j]);
      const __m512d phase = -(kxv * xv + kyv * yv + kzv * zv);
      __m512d cosine;
      const __m512d sine = rbpswfimp_sincos512_pd(phase, &cosine);
      const __m512d rho_real = _mm512_set1_pd(rho_all[j][0]);
      const __m512d rho_imag = _mm512_set1_pd(rho_all[j][1]);
      const __m512d phase_projection = cosine * rho_imag + sine * rho_real;
      const __m512d charged_projection = qv * phase_projection;
      if (collect_tail_statistics) {
        const __m512d square = charged_projection * charged_projection;
        local_mode_force_second_moment[j] += _mm512_reduce_add_pd(square) * force_metric[j];
      }
      const __m512d common = charged_projection * _mm512_set1_pd(force_prefactor[j]);
      fx = fx + common * _mm512_set1_pd(k_over_k2[j][0]);
      fy = fy + common * _mm512_set1_pd(k_over_k2[j][1]);
      fz = fz + common * _mm512_set1_pd(k_over_k2[j][2]);
    }
    _mm512_storeu_pd(xlane, fx);
    _mm512_storeu_pd(ylane, fy);
    _mm512_storeu_pd(zlane, fz);
    for (int lane = 0; lane < 8; ++lane) {
      force_increment[i + lane][0] += xlane[lane];
      force_increment[i + lane][1] += ylane[lane];
      force_increment[i + lane][2] += zlane[lane];
    }
  }
#else
  for (int i = 0; i < nlocal; ++i) {
    double fx = 0.0;
    double fy = 0.0;
    double fz = 0.0;
    for (int j = 0; j < nwork; ++j) {
      const double phase =
          -(kx[j] * positions[i][0] + ky[j] * positions[i][1] + kz[j] * positions[i][2]);
      const double phase_projection =
          std::cos(phase) * rho_all[j][1] + std::sin(phase) * rho_all[j][0];
      const double charged_projection = charges[i] * phase_projection;
      if (collect_tail_statistics)
        local_mode_force_second_moment[j] +=
            charged_projection * charged_projection * force_metric[j];
      const double common = charged_projection * force_prefactor[j];
      fx += common * k_over_k2[j][0];
      fy += common * k_over_k2[j][1];
      fz += common * k_over_k2[j][2];
    }
    force_increment[i][0] += fx;
    force_increment[i][1] += fy;
    force_increment[i][2] += fz;
  }
#endif

  if (collect_tail_statistics) {
    std::vector<double> mode_force_second_moment(nwork);
    MPI_Allreduce(local_mode_force_second_moment.data(), mode_force_second_moment.data(), nwork,
                  MPI_DOUBLE, MPI_SUM, world);
    // Statistics are gathered only after the current batch is frozen.  They
    // can affect the next timestep's allocation but never the current one.
    update_tail_statistics(mode_force_second_moment, timestep);
  }

  for (int i = 0; i < nlocal; ++i) {
    f[i][0] += force_increment[i][0];
    f[i][1] += force_increment[i][1];
    if (slabflag != 2) f[i][2] += force_increment[i][2];
  }

  std::vector<std::array<double, 6>> virial_bracket(nwork);
  std::vector<unsigned char> virial_mode_valid(nwork, 0);
  for (int j = 0; j < nwork; ++j) {
    if (!vflag_either) continue;
    const double k2 = mode_k2[j];
    const double support_coordinate = std::sqrt(k2) * r_c / c;
    const double boundary_tolerance = 64.0 * std::numeric_limits<double>::epsilon();
    if (!std::isfinite(support_coordinate) || support_coordinate > 1.0 + boundary_tolerance)
      error->all(FLERR, "rbpswfimp sampled a reciprocal mode outside the PSWF support");
    const double argument = std::min(support_coordinate, 1.0);
    const double psi = prolate0_eval(c, argument);
    const double psi_derivative = prolate0_eval_derivative(c, argument);
    if (!std::isfinite(psi) || psi <= 0.0 || !std::isfinite(psi_derivative))
      error->all(FLERR, "rbpswfimp encountered an invalid PSWF virial weight");
    const double correction = argument * psi_derivative / psi;
    if (!std::isfinite(correction))
      error->all(FLERR, "rbpswfimp encountered a non-finite PSWF virial correction");

    const double kxx = wavevectors[j][0] * wavevectors[j][0] / k2;
    const double kyy = wavevectors[j][1] * wavevectors[j][1] / k2;
    const double kzz = wavevectors[j][2] * wavevectors[j][2] / k2;
    const double kxy = wavevectors[j][0] * wavevectors[j][1] / k2;
    const double kxz = wavevectors[j][0] * wavevectors[j][2] / k2;
    const double kyz = wavevectors[j][1] * wavevectors[j][2] / k2;
    virial_bracket[j] = {1.0 - 2.0 * kxx + correction * kxx, 1.0 - 2.0 * kyy + correction * kyy,
                         1.0 - 2.0 * kzz + correction * kzz, -2.0 * kxy + correction * kxy,
                         -2.0 * kxz + correction * kxz,      -2.0 * kyz + correction * kyz};
    virial_mode_valid[j] = 1;
  }

  if (eflag_global) {
    double reciprocal_energy = 0.0;
    for (int j = 0; j < nwork; ++j) {
      const double rho2 = rho_all[j][0] * rho_all[j][0] + rho_all[j][1] * rho_all[j][1];
      reciprocal_energy += MY_PI * work_coefficients[j] * rho2 / (volume * mode_k2[j]);
    }
    energy += qscale * (reciprocal_energy + self_coeff * qsqsum);
  }

  if (vflag_global) {
    for (int j = 0; j < nwork; ++j) {
      if (!virial_mode_valid[j]) continue;
      const double rho2 = rho_all[j][0] * rho_all[j][0] + rho_all[j][1] * rho_all[j][1];
      const double prefactor = MY_PI * qscale * work_coefficients[j] * rho2 / (volume * mode_k2[j]);
      for (int component = 0; component < 6; ++component)
        virial[component] += prefactor * virial_bracket[j][component];
    }
  }

  if (evflag_atom) {
    for (int i = 0; i < nlocal; ++i) {
      double reciprocal_atom_energy = 0.0;
      std::array<double, 6> atom_virial{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
      for (int j = 0; j < nwork; ++j) {
        const double phase =
            wavevectors[j][0] * x[i][0] + wavevectors[j][1] * x[i][1] + wavevectors[j][2] * x[i][2];
        const double projected_rho =
            q[i] * (rho_all[j][0] * std::cos(phase) + rho_all[j][1] * std::sin(phase)) / mode_k2[j];
        const double energy_weight = MY_PI * work_coefficients[j] / volume;
        if (eflag_atom) reciprocal_atom_energy += energy_weight * projected_rho;
        if (vflag_atom && virial_mode_valid[j]) {
          const double virial_weight = qscale * energy_weight * projected_rho;
          for (int component = 0; component < 6; ++component)
            atom_virial[component] += virial_weight * virial_bracket[j][component];
        }
      }
      if (eflag_atom) eatom[i] += qscale * (reciprocal_atom_energy + self_coeff * q[i] * q[i]);
      if (vflag_atom)
        for (int component = 0; component < 6; ++component)
          vatom[i][component] += atom_virial[component];
    }
  }

  if (slabflag == 1) slabcorr();
}

int RbpswfImp::timing_1d(int, double &elapsed)
{
  elapsed = 0.0;
  return 0;
}

int RbpswfImp::timing_3d(int, double &elapsed)
{
  elapsed = 0.0;
  return 0;
}

double RbpswfImp::memory_usage()
{
  double bytes = static_cast<double>(num_of_force_poly + num_of_energy_poly) * sizeof(double);
  bytes += (static_cast<double>(maxeatom) + 6.0 * static_cast<double>(maxvatom)) * sizeof(double);
  bytes += static_cast<double>(nfactors) * sizeof(int);
  bytes += support.capacity() * sizeof(ModeInfo);
  bytes += core_indices.capacity() * sizeof(int);
  bytes += strata.capacity() * sizeof(StratumInfo);
  for (const auto &stratum : strata) {
    bytes += stratum.mode_indices.capacity() * sizeof(int);
    bytes += stratum.cdf.capacity() * sizeof(double);
  }
  bytes += work_modes.capacity() * sizeof(std::array<int, 3>);
  bytes += work_coefficients.capacity() * sizeof(double);
  bytes += work_counts.capacity() * sizeof(int);
  bytes += work_strata.capacity() * sizeof(int);
  return bytes;
}
