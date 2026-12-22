#include "./rbpswf.h"
#include <mpi.h>

#include <cmath>
#include "atom.h"
#include "comm.h"
#include "force.h"
#include "pair.h"
#include "domain.h"
#include "math_const.h"
#include "memory.h"
#include "error.h"
#include "universe.h"
#include "update.h"
#include "utils.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <random>
#include <string>
#include <vector>

#if defined(__AVX512F__) && (defined(__x86_64__) || defined(_M_X64)) && \
    !defined(LMP_RBPSWF_FORCE_SCALAR)
#define LMP_RBPSWF_USE_AVX512 1
#include <immintrin.h>
#else
#define LMP_RBPSWF_USE_AVX512 0
#endif
#include <unistd.h>

#include "pswf.h"
#include "rbpswf_mh.h"

using namespace LAMMPS_NS;
using namespace MathConst;
using namespace std;

// RBE-aligned mixed precision: reciprocal work arrays and modal coefficients
// use BatchReal; LAMMPS state, sampling/normalization and final sums use double.
// Build with LMP_RBPSWF_DOUBLE for the double-precision control experiment.
#ifdef LMP_RBPSWF_DOUBLE
using BatchReal = double;
static constexpr int batch_lanes = 8;
#define BATCH_MPI_REAL MPI_DOUBLE
#else
using BatchReal = float;
static constexpr int batch_lanes = 16;
#define BATCH_MPI_REAL MPI_FLOAT
#endif

#ifdef LMP_RBPSWF_REQUIRE_RBE_MIXED
#if !LMP_RBPSWF_USE_AVX512 || defined(LMP_RBPSWF_DOUBLE)
#error "RBE-aligned build requires AVX512 float, not scalar or double"
#endif
static_assert(sizeof(BatchReal) == 4 && batch_lanes == 16, "RBE mixed precision");
#endif

#if LMP_RBPSWF_USE_AVX512
#ifdef LMP_RBPSWF_DOUBLE
using BatchVector = __m512d;
static inline BatchVector batch_load(const BatchReal *p) { return _mm512_loadu_pd(p); }
static inline void batch_store(BatchReal *p, BatchVector v) { _mm512_storeu_pd(p, v); }
static inline BatchVector batch_set1(BatchReal v) { return _mm512_set1_pd(v); }
static inline BatchVector batch_zero() { return _mm512_setzero_pd(); }
#else
using BatchVector = __m512;
static inline BatchVector batch_load(const BatchReal *p) { return _mm512_loadu_ps(p); }
static inline void batch_store(BatchReal *p, BatchVector v) { _mm512_storeu_ps(p, v); }
static inline BatchVector batch_set1(BatchReal v) { return _mm512_set1_ps(v); }
static inline BatchVector batch_zero() { return _mm512_setzero_ps(); }
#endif
static inline BatchVector batch_sincos(BatchVector x, BatchVector *cos_out)
{
#if defined(__INTEL_COMPILER) || defined(__INTEL_LLVM_COMPILER)
#ifdef LMP_RBPSWF_DOUBLE
	*cos_out = _mm512_cos_pd(x);
	return _mm512_sin_pd(x);
#else
	*cos_out = _mm512_cos_ps(x);
	return _mm512_sin_ps(x);
#endif
#else
	BatchReal in[batch_lanes], s[batch_lanes], c[batch_lanes];
	batch_store(in, x);
	for (int i = 0; i < batch_lanes; i++) {
		s[i] = std::sin(in[i]);
		c[i] = std::cos(in[i]);
	}
	*cos_out = batch_load(c);
	return batch_load(s);
#endif
}
#endif

#define SMALL 0.00001



Rbpswf::Rbpswf(LAMMPS* lmp) : ESP(lmp),
	P(0), RankID(1), me(0), use_mh(true), mh_thin(default_thin), box_update(false),
	r_c(0.0), c(0.0), eps(1.0e-4), bandwidth_override(0.0), C0_pswf(1.0), lambda0_pswf(0.0), self_coeff(0.0),
	S(0.0), pi(MY_PI), volume(0.0),
	mode_limit{0, 0, 0}, base_seed(0),
	last_sample_timestep(std::numeric_limits<std::int64_t>::min()),
	seed_initialized(false), sample_valid(false), normalization_valid(false),
	normalization_lx(0.0), normalization_ly(0.0), normalization_lz(0.0),
	normalization_r_c(0.0), normalization_c(0.0)
{
	// RBPSWF currently implements orthorhombic random-batch forces only.
	triclinic_support = 0;
	// ESP's group/group implementation depends on an FFT grid that RBPSWF does not use.
	group_group_enable = 0;
	// The RBE and ESP derivations both require an electrically neutral periodic cell.
	warn_nonneutral = 0;
	// RBPSWF does not allocate ESP FFT/grid data.  Keep inherited counters in a
	// defined empty state for destruction and introspection.
	num_of_force_poly = num_of_energy_poly = num_of_Fourier_poly = 0;
	poly_order = fourier_spreading_order = 0;
}

void Rbpswf::init()
{
	MPI_Comm_rank(world, &me);
	if (me == 0) {
		utils::logmesg(lmp, fmt::format(
		    "RBPSWF reciprocal kernel: {} / {} / {} lanes; state and normalization double\n",
		    LMP_RBPSWF_USE_AVX512 ? "AVX512" : "scalar",
		    sizeof(BatchReal) == sizeof(float) ? "float" : "double", batch_lanes));
		utils::logmesg(lmp, fmt::format(
		    "RBPSWF sampler: {}; MH thinning = {}; exact CDF initialization\n",
		    use_mh ? "note-MH rounded-normal independence" : "iid-CDF control",
		    use_mh ? mh_thin : 0));
	}
	if (slabflag == 3 || wireflag)
		error->all(FLERR, "KSpace style rbpswf does not support ew2d or wire corrections");
	if (box_update && (domain->triclinic || domain->dimension != 3 ||
	                   domain->nonperiodic || slabflag || wireflag))
		error->all(FLERR, "rbpswf box_update requires a fully periodic orthorhombic 3d box");
	if (me == 0 && box_update)
		utils::logmesg(lmp, "RBPSWF box_update: orthorhombic; exact current-box CDF rebuild\n");
	if (update->whichflag == 2)
		error->all(FLERR, "KSpace style rbpswf does not support energy minimization");

	triclinic_check();
	if (domain->dimension == 2)
		error->all(FLERR, "Cannot use rbpswf with a 2d simulation");
	if (!atom->q_flag)
		error->all(FLERR, "KSpace style rbpswf requires atom attribute q");
	if (slabflag == 0 && domain->nonperiodic > 0)
		error->all(FLERR, "Cannot use non-periodic boundaries with rbpswf");
	if (slabflag) {
		if (domain->xperiodic != 1 || domain->yperiodic != 1 ||
		    domain->boundary[2][0] != 1 || domain->boundary[2][1] != 1)
			error->all(FLERR, "Incorrect boundaries with slab rbpswf");
	}

	two_charge();
	triclinic = domain->triclinic;
	pair_check();
	int extract_dimension = 0;
	auto *pair_cutoff = static_cast<double *>(force->pair->extract("cut_coul", extract_dimension));
	if (pair_cutoff == nullptr)
		error->all(FLERR, "KSpace style rbpswf is incompatible with Pair style");
	cutoff = *pair_cutoff;
	qdist = 0.0;

	scale = 1.0;
	qqrd2e = force->qqrd2e;
	qsum_qsq();
	natoms_original = atom->natoms;
	accuracy = (accuracy_absolute >= 0.0) ? accuracy_absolute : accuracy_relative * two_charge_force;

	r_c = cutoff;
	if (!std::isfinite(r_c) || r_c <= 0.0)
		error->all(FLERR, "rbpswf requires a positive finite Coulomb cutoff");

	prolc180(eps, c);
	if (bandwidth_override > 0.0) c = bandwidth_override;
	if (!std::isfinite(c) || c <= 0.0)
		error->all(FLERR, "rbpswf could not determine a positive PSWF bandwidth");
	select_c = c;
	if (me == 0)
		utils::logmesg(lmp, bandwidth_override > 0.0 ?
		               "RBPSWF bandwidth selection: explicit\n" :
		               "RBPSWF bandwidth selection: legacy epsilon table\n");

	initialize_real_space_polynomials();
	initialize_pswf_constants();
	initialize_seed();
	setup();
}

void Rbpswf::initialize_real_space_polynomials()
{
	std::vector<double> coefficients;
	force_poly(eps, 0.1 * eps, c, coefficients);
	if (coefficients.empty())
		error->all(FLERR, "rbpswf generated an empty real-space force polynomial");
	memory->destroy(force_poly_coeff);
	num_of_force_poly = static_cast<int>(coefficients.size());
	memory->create(force_poly_coeff, num_of_force_poly, "rbpswf:force_poly_coeff");
	std::copy(coefficients.begin(), coefficients.end(), force_poly_coeff);

	coefficients.clear();
	energy_poly(eps, 0.01 * eps, c, coefficients);
	if (coefficients.empty())
		error->all(FLERR, "rbpswf generated an empty real-space energy polynomial");
	memory->destroy(energy_poly_coeff);
	num_of_energy_poly = static_cast<int>(coefficients.size());
	memory->create(energy_poly_coeff, num_of_energy_poly, "rbpswf:energy_poly_coeff");
	std::copy(coefficients.begin(), coefficients.end(), energy_poly_coeff);

	if (me == 0)
		utils::logmesg(lmp, fmt::format("RBPSWF real-space polynomial sizes: force = {}, "
		                                "energy = {}\n", num_of_force_poly,
		                                num_of_energy_poly));
}

void Rbpswf::settings(int narg, char** arg)
{
	MPI_Comm_rank(world, &me);
	int nprocs;
	MPI_Comm_size(world, &nprocs);
	RankID = 1;
	use_mh = true;
	mh_thin = default_thin;
	bandwidth_override = 0.0;
	box_update = false;
	bool box_update_seen = false;
	bool automatic = true;
	opt_cache = opt_soa = false; prefetch_ranks = 1; prefetch_valid = false;
	block_count = 0;

	if (narg < 2) error->all(FLERR, "Illegal kspace_style RBpswf command");

	P = utils::inumeric(FLERR, arg[0], false, lmp);
	eps = utils::numeric(FLERR, arg[1], false, lmp);

	int iarg = 2;
	if (iarg < narg && std::string(arg[iarg]) != "sampler" &&
	    std::string(arg[iarg]) != "thin" && std::string(arg[iarg]) != "bandwidth" &&
	    std::string(arg[iarg]) != "box_update" && std::string(arg[iarg]) != "opt_cache" &&
	    std::string(arg[iarg]) != "prefetch" && std::string(arg[iarg]) != "opt_soa")
		RankID = utils::inumeric(FLERR, arg[iarg++], false, lmp);
	while (iarg < narg) {
		const std::string keyword(arg[iarg++]);
		if (iarg == narg) error->all(FLERR, "rbpswf option {} requires a value", keyword);
		const std::string value(arg[iarg++]);
		if (keyword == "opt_cache" || keyword == "opt_soa") {
			if (value != "yes" && value != "no") error->all(FLERR, "RBEP opt flags require yes/no");
			if (keyword == "opt_cache") opt_cache = value == "yes";
			else opt_soa = value == "yes";
		} else if (keyword == "prefetch") {
			// An explicit numeric prefetch keeps the existing per-step broadcast.
			automatic = value == "auto";
			prefetch_ranks = automatic ? 1 : utils::inumeric(FLERR, value.c_str(), false, lmp);
			if (prefetch_ranks < 1 || prefetch_ranks > nprocs)
				error->all(FLERR, "RBEP prefetch must be in [1,nprocs]");
		} else if (keyword == "sampler") {
			if (value != "mh" && value != "iid")
				error->all(FLERR, "rbpswf sampler must be mh or iid");
			use_mh = (value == "mh");
		} else if (keyword == "thin") {
			mh_thin = utils::inumeric(FLERR, value.c_str(), false, lmp);
			if (mh_thin <= 0) error->all(FLERR, "rbpswf thin must be positive");
		} else if (keyword == "bandwidth") {
			if (bandwidth_override != 0.0)
				error->all(FLERR, "rbpswf bandwidth must not be specified twice");
			bandwidth_override = utils::numeric(FLERR, value.c_str(), false, lmp);
			// Stay within the nonzero range already covered by the PSWF table.
			if (!std::isfinite(bandwidth_override) || bandwidth_override < 1.0048 ||
			    bandwidth_override > 45.278)
				error->all(FLERR, "rbpswf bandwidth must be finite and in [1.0048, 45.278]");
		} else if (keyword == "box_update") {
			if (box_update_seen)
				error->all(FLERR, "rbpswf box_update must not be specified twice");
			if (value != "yes" && value != "no")
				error->all(FLERR, "rbpswf box_update must be yes or no");
			box_update_seen = true;
			box_update = (value == "yes");
		} else error->all(FLERR, "Unknown rbpswf sampling option");
	}

	if (P <= 0)
		error->all(FLERR, "rbpswf: P must be positive");
	if (P > std::numeric_limits<int>::max() / 3)
		error->all(FLERR, "rbpswf: P exceeds the MPI buffer count range");
	// The first PSWF table entry is effectively c=0 and has no reciprocal support.
	const double max_pswf_eps = 0.64;
	if (!std::isfinite(eps) || eps < 1.0e-18 || eps > max_pswf_eps)
		error->all(FLERR, "rbpswf: eps must be in [1e-18, 0.64]");
	if (RankID <= 0 || RankID > nprocs)
		error->all(FLERR, "rbpswf: RankID must be in [1, nprocs]");

	// Bound both the per-rank staging buffer and the MPI integer count. All
	// sampling ranks must be known before setup constructs the per-rank CDF.
	constexpr std::size_t max_block_bytes = 64u * 1024u * 1024u;
	block_width = automatic && RankID == 1 && use_mh && !box_update && nprocs >= auto_width &&
	              P <= std::numeric_limits<int>::max() / (3 * auto_width) &&
	              static_cast<std::size_t>(P) <= max_block_bytes / (sizeof(Mode) * auto_width)
	              ? auto_width : 1;
	if (me == 0) utils::logmesg(lmp, "RBEP optimization: cache={} prefetch={} soa={} mode_block={}\n",
	                          opt_cache ? 1 : 0, prefetch_ranks, opt_soa ? 1 : 0, block_width);
	pi = 3.141592653589793;
	k_samples.assign(P, std::array<int, 3>{0, 0, 0});
	sample_valid = false;
	normalization_valid = false;
	seed_initialized = false;
	last_sample_timestep = std::numeric_limits<std::int64_t>::min();

	// Forward the exact value.  std::to_string() rounded eps below about 5e-7 to zero.
	accuracy_relative = eps;
	spreading_accuracy = eps;
	order = estimate_order(accuracy_relative);
}

void Rbpswf::initialize_pswf_constants()
{
	C0_pswf = prolate0_int_eval(c, 1.0);
	std::vector<double> coeffs;
	fourier_poly(eps, 0.1 * eps, c, lambda0_pswf, coeffs);
	self_coeff = -prolate0_eval(c, 0.0) / (2.0 * C0_pswf * r_c);

	if (!std::isfinite(C0_pswf) || C0_pswf <= 0.0 ||
	    !std::isfinite(lambda0_pswf) || lambda0_pswf <= 0.0 ||
	    !std::isfinite(self_coeff))
		error->all(FLERR, "rbpswf generated invalid PSWF constants");
}

double Rbpswf::mode_weight(int mx, int my, int mz, double Lx, double Ly, double Lz) const
{
	if (mx == 0 && my == 0 && mz == 0) return 0.0;
	const double sx = static_cast<double>(mx) / Lx;
	const double sy = static_cast<double>(my) / Ly;
	const double sz = static_cast<double>(mz) / Lz;
	const double xi_norm = 2.0 * pi * std::sqrt(sx * sx + sy * sy + sz * sz);
	const double arg = r_c * xi_norm / c;
	if (!std::isfinite(arg) || arg > 1.0) return 0.0;

	const double weight = lambda0_pswf * prolate0_eval(c, std::min(arg, 1.0)) / C0_pswf;
	return (std::isfinite(weight) && weight > 0.0) ? weight : 0.0;
}

void Rbpswf::update_normalization()
{
	const double Lx = domain->xprd;
	const double Ly = domain->yprd;
	const double Lz = domain->zprd * slab_volfactor;
	if (!std::isfinite(Lx) || !std::isfinite(Ly) || !std::isfinite(Lz) ||
	    Lx <= 0.0 || Ly <= 0.0 || Lz <= 0.0)
		error->all(FLERR, "rbpswf requires positive finite orthogonal box lengths");
	volume = Lx * Ly * Lz;

	if (!std::isfinite(volume) || volume <= 0.0)
		error->all(FLERR, "rbpswf requires a positive finite simulation volume");
	if (normalization_valid && Lx == normalization_lx && Ly == normalization_ly &&
	    Lz == normalization_lz && r_c == normalization_r_c && c == normalization_c)
		return;

	auto get_limit = [&](double length) {
		const double value = length * c / (r_c * 2.0 * pi);
		if (!std::isfinite(value) || value > std::numeric_limits<int>::max() - 2.0)
			error->all(FLERR, "rbpswf reciprocal support exceeds integer indexing range");
		return static_cast<int>(std::ceil(value));
	};
	mode_limit = {get_limit(Lx), get_limit(Ly), get_limit(Lz)};
	S = 0.0;
	double normalization_compensation = 0.0;
	prefetch_valid = false;
	block_count = 0;
	support_modes.clear();
	support_cdf.clear();
	std::vector<double> support_weights;

	// Only ranks that can become a sampling root store the exact support CDF.
	// Rank 0 broadcasts S to the remaining ranks after enumerating one octant
	// with sign multiplicities.
	if (me < sampling_ranks()) {
		workspace.weights.reset(mode_limit, opt_cache ? 64u*1024u*1024u : 0u);
		const auto sigma = RbpswfMH::proposal_sigma({Lx,Ly,Lz}, r_c, c, eps);
		workspace.proposals.reset(mode_limit, sigma, RbpswfMH::log_mass,
		                          opt_cache ? 1024u*1024u : 0u);
		for (int mx = 0; mx <= mode_limit[0]; ++mx) {
			for (int my = 0; my <= mode_limit[1]; ++my) {
				for (int mz = 0; mz <= mode_limit[2]; ++mz) {
					const double weight = mode_weight(mx, my, mz, Lx, Ly, Lz);
					workspace.weights.store(mx, my, mz, weight);
					if (weight <= 0.0) continue;
					const int multiplicity =
						(mx ? 2 : 1) * (my ? 2 : 1) * (mz ? 2 : 1);
					const double contribution = multiplicity * weight;
					const double corrected = contribution - normalization_compensation;
					const double updated = S + corrected;
					normalization_compensation = (updated - S) - corrected;
					S = updated;
					support_modes.push_back({mx, my, mz});
					support_weights.push_back(contribution);
				}
			}
		}

	}

	int local_support_ok =
		(me >= sampling_ranks() || (!support_modes.empty() && std::isfinite(S) && S > 0.0)) ? 1 : 0;
	int support_ok = 0;
	MPI_Allreduce(&local_support_ok, &support_ok, 1, MPI_INT, MPI_MIN, world);
	MPI_Bcast(&S, 1, MPI_DOUBLE, 0, world);
	if (!support_ok || !std::isfinite(S) || S <= 0.0)
		error->all(FLERR, "rbpswf found no positive nonzero reciprocal mode; enlarge the box, "
		                   "reduce the Coulomb cutoff, or decrease eps");

	// Build a monotone CDF in a second pass.  The compensated normalization is
	// retained in S, while positive long-double partial sums avoid a decreasing
	// CDF for very small tail weights.
	int local_cdf_ok = 1;
	if (me < sampling_ranks()) {
		long double cdf_total = 0.0L;
		for (const double contribution : support_weights) cdf_total += contribution;
		if (!std::isfinite(cdf_total) || cdf_total <= 0.0L) {
			local_cdf_ok = 0;
		} else {
			long double cumulative = 0.0L;
			support_cdf.reserve(support_weights.size());
			for (const double contribution : support_weights) {
				cumulative += contribution;
				const double cdf_value = static_cast<double>(
					static_cast<long double>(S) * cumulative / cdf_total);
				if (!std::isfinite(cdf_value) ||
				    (!support_cdf.empty() && cdf_value < support_cdf.back()))
					local_cdf_ok = 0;
				support_cdf.push_back(cdf_value);
			}
		}
	}
	int cdf_ok = 0;
	MPI_Allreduce(&local_cdf_ok, &cdf_ok, 1, MPI_INT, MPI_MIN, world);
	if (!cdf_ok)
		error->all(FLERR, "rbpswf generated an invalid reciprocal sampling CDF");
	if (me < sampling_ranks()) support_cdf.back() = S;

	normalization_lx = Lx;
	normalization_ly = Ly;
	normalization_lz = Lz;
	normalization_r_c = r_c;
	normalization_c = c;
	normalization_valid = true;
	sample_valid = false;

	if (me == 0)
		utils::logmesg(lmp, fmt::format("RBPSWF PSWF bandwidth c = {:.8g}, "
		                                "normalization S = {:.12g}\n", c, S));
}

void Rbpswf::setup()
{
	update_normalization();
}

void Rbpswf::reset_grid()
{
	// RBPSWF does not use ESP's distributed FFT grid.  Rebuilding that grid
	// would invalidate polynomial pointers cached by the ESP pair style.
}

void Rbpswf::initialize_seed()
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
			base_seed = static_cast<std::uint64_t>(now) ^
			            (static_cast<std::uint64_t>(::getpid()) << 32);
		}
	}
	MPI_Bcast(&seed_valid, 1, MPI_INT, 0, world);
	if (!seed_valid) error->all(FLERR, "Invalid RBPSWF_SEED environment variable");
	MPI_Bcast(&base_seed, sizeof(base_seed), MPI_BYTE, 0, world);
	seed_initialized = true;

	if (me == 0)
		utils::logmesg(lmp, fmt::format("RBPSWF RNG base seed = {}, partition = {}\n",
		                                base_seed, universe->iworld));
}

void Rbpswf::draw_batch(std::int64_t timestep, Mode *batch)
{
	const double xprd=domain->xprd, yprd=domain->yprd, zprd=domain->zprd*slab_volfactor;
	const std::uint64_t step_bits = static_cast<std::uint64_t>(timestep);
	std::seed_seq seed_words{
		static_cast<std::uint32_t>(base_seed),
		static_cast<std::uint32_t>(base_seed >> 32),
		static_cast<std::uint32_t>(step_bits),
		static_cast<std::uint32_t>(step_bits >> 32),
		static_cast<std::uint32_t>(universe->iworld),
		static_cast<std::uint32_t>(P)
	};
	std::mt19937 engine(seed_words);
	std::uniform_real_distribution<double> choose_mode(0.0, S);
	std::bernoulli_distribution choose_negative(0.5);
	auto draw_iid = [&]() {
		std::array<int, 3> draw;
		const double target = choose_mode(engine);
		auto position = std::upper_bound(support_cdf.begin(), support_cdf.end(), target);
		if (position == support_cdf.end()) position = support_cdf.end() - 1;
		const auto &octant_mode = support_modes[position - support_cdf.begin()];
		for (int component = 0; component < 3; ++component) {
			const int magnitude = octant_mode[component];
			draw[component] =
				(magnitude != 0 && choose_negative(engine)) ? -magnitude : magnitude;
		}
		return draw;
	};
	if (!use_mh) {
		for (int i = 0; i < P; ++i) batch[i] = draw_iid();
	} else {
		try {
			const auto sigma = RbpswfMH::proposal_sigma({xprd, yprd, zprd}, r_c, c, eps);
			RbpswfMH::Sampler sampler(sigma);
			auto current = draw_iid();
			auto target = [&](const std::array<int, 3> &m) {
				return workspace.weights.get(m, [&](const std::array<int,3> &v) {
					return mode_weight(v[0], v[1], v[2], xprd, yprd, zprd);
				});
			};
			auto proposal = [&](const std::array<int,3> &m) {
				return workspace.proposals.get(m, [&](const std::array<int,3> &v) {
					return RbpswfMH::log_proposal(v, sigma);
				});
			};
			double weight = target(current);
			double log_q = proposal(current);
			for (int i = 0; i < P; ++i) {
				for (int j = 0; j < mh_thin; ++j)
					sampler.step(current, weight, log_q, engine, target, proposal);
				batch[i] = current;  // also retain rejected transitions
			}
		} catch (const std::exception &e) {
			error->one(FLERR, fmt::format("rbpswf MH sampling failed: {}", e.what()));
		}
	}
}

void Rbpswf::select_batch(std::int64_t timestep)
{
	static_assert(sizeof(Mode) == 3 * sizeof(int), "MPI expects packed mode triplets");
	auto &K = k_samples;
	if (sample_valid && timestep == last_sample_timestep) return;

	// Every slot contains a different timestep's batch. Only one rank writes
	// each slot, so the integer sum distributes it without changing a mode.
	const bool fixed = !domain->box_change_size && !domain->box_change_shape;
	if (block_width > 1 && fixed && update->whichflag == 1 && !update->setupflag &&
	    timestep > 0 && timestep > update->firststep && timestep <= update->laststep) {
		if (!block_count || timestep < block_start || timestep - block_start >= block_count) {
			block_start = timestep;
			block_count = static_cast<int>(std::min<std::int64_t>(
			    block_width, update->laststep - timestep + 1));
			mode_block.assign(static_cast<std::size_t>(block_count) * P, Mode{});
			if (me < block_count)
				draw_batch(timestep + me, mode_block.data() + me * P);
			MPI_Allreduce(MPI_IN_PLACE, mode_block.data(), 3 * P * block_count,
			              MPI_INT, MPI_SUM, world);
		}
		std::copy_n(mode_block.data() + (timestep - block_start) * P, P, K.begin());
	} else {
		block_count = 0;
		const int width = fixed && timestep >= 0 &&
		                  timestep <= std::numeric_limits<std::int64_t>::max()-prefetch_ranks
		                  ? prefetch_ranks : 1;
		int this_rank = static_cast<int>(static_cast<std::uint64_t>(timestep) % RankID);
		if (width > 1) {
			const std::int64_t first = timestep - timestep % width;
			this_rank = static_cast<int>(timestep-first);
			if (!prefetch_valid || first != prefetch_start) {
				if (me < width) {
					prefetched_batch.resize(P);
					draw_batch(first+me, prefetched_batch.data());
				}
				prefetch_start = first;
				prefetch_valid = true;
			}
			if (me == this_rank) K = prefetched_batch;
		} else if (me == this_rank) {
			draw_batch(timestep, K.data());
		}
		MPI_Bcast(K.data(), 3 * P, MPI_INT, this_rank, world);
	}
	last_sample_timestep = timestep;
	sample_valid = true;
}

void Rbpswf::compute(int eflag, int vflag)
{
	ev_init(eflag, vflag);
	// Domain::init(), which defines these flags, runs after KSpace::init().
	if (!box_update && (domain->box_change_size || domain->box_change_shape))
		error->all(FLERR, "KSpace style rbpswf does not support dynamically changing boxes");
	// The reciprocal implementation uses Cartesian components of an orthogonal
	// box. Never let an opt-in bypass unsupported shear, slab, or wire geometry.
	if (box_update && (domain->triclinic || domain->box_change_shape ||
	                   domain->dimension != 3 || domain->nonperiodic || slabflag || wireflag))
		error->all(FLERR, "rbpswf box_update supports only fully periodic orthorhombic size changes");
	// FixNH calls setup() after remapping. Also refresh here for other box
	// changers and same-timestep calls: update_normalization invalidates the
	// cached batch whenever any box length changes. Sampling probabilities,
	// proposal widths, reciprocal vectors, volume and virial then use this box.

	// if atom count has changed, update qsum and qsqsum
	if (atom->natoms != natoms_original) {
		qsum_qsq();
		natoms_original = atom->natoms;
	}

	double xprd = domain->xprd;
	double yprd = domain->yprd;
	double zprd = domain->zprd * slab_volfactor;
	update_normalization();

	double V = volume;
	auto &K = k_samples;
	select_batch(static_cast<std::int64_t>(update->ntimestep));

	/*  Set Pointer */
	double** x = atom->x;
	double** f = atom->f;
	double* q = atom->q;
	int nlocal = atom->nlocal;
	double qqrd2e = force->qqrd2e;

	int tmp = ((nlocal + batch_lanes - 1) / batch_lanes) * batch_lanes;
	// Pad both atoms and modes to the selected SIMD lane width.
	if (tmp < batch_lanes) tmp = batch_lanes;

	workspace.atoms(tmp);
	auto &X=workspace.X; auto &F=workspace.F; auto &Q=workspace.Q;
	auto &SX=workspace.SX; auto &SY=workspace.SY; auto &SZ=workspace.SZ;
	if (opt_soa) { SX.resize(tmp); SY.resize(tmp); SZ.resize(tmp); }

	for (int i = 0; i < tmp; i++) {
		if (i < nlocal) {
			X[i][0] = x[i][0]; X[i][1] = x[i][1]; X[i][2] = x[i][2];
			F[i][0] = 0.0f;    F[i][1] = 0.0f;    F[i][2] = 0.0f;
			Q[i]    = q[i];
		} else {
			X[i][0] = 0.0f;    X[i][1] = 0.0f;    X[i][2] = 0.0f;
			F[i][0] = 0.0f;    F[i][1] = 0.0f;    F[i][2] = 0.0f;
			Q[i]    = 0.0f;
		}
	}

	if (opt_soa) for (int i=0; i<tmp; ++i) {
		SX[i]=X[i][0]; SY[i]=X[i][1]; SZ[i]=X[i][2];
	}
	BatchReal pxyz[3] = {
		static_cast<BatchReal>(2 * pi / xprd),
		static_cast<BatchReal>(2 * pi / yprd),
		static_cast<BatchReal>(2 * pi / zprd)
	};

	int Ppad = ((P + batch_lanes - 1) / batch_lanes) * batch_lanes;
	workspace.modes(P, Ppad);
	auto &Rho=workspace.Rho; auto &Rho_All=workspace.Rho_All;
	auto &midterm=workspace.midterm;

	BatchReal K2;
	auto &Kx=workspace.Kx;

	for (int i = 0; i < P; i++) {
		Kx[i][0] = K[i][0] * pxyz[0];
		Kx[i][1] = K[i][1] * pxyz[1];
		Kx[i][2] = K[i][2] * pxyz[2];

		K2 = 1.0f / (Kx[i][0] * Kx[i][0] + Kx[i][1] * Kx[i][1] + Kx[i][2] * Kx[i][2]);

		midterm[i][0] = Kx[i][0] * K2;
		midterm[i][1] = Kx[i][1] * K2;
		midterm[i][2] = Kx[i][2] * K2;
	}

	auto &KxKx0=workspace.KxKx0; auto &KxKx1=workspace.KxKx1; auto &KxKx2=workspace.KxKx2;
	auto &Rho_Cos=workspace.Rho_Cos; auto &Rho_Sin=workspace.Rho_Sin;
	for (int i = 0; i < Ppad; i++) {
		if (i < P) {
			KxKx0[i] = Kx[i][0];
			KxKx1[i] = Kx[i][1];
			KxKx2[i] = Kx[i][2];
		} else {
			KxKx0[i] = 0.0f;
			KxKx1[i] = 0.0f;
			KxKx2[i] = 0.0f;
		}
	}

	/* 计算 ρ(k)（局部），再全局求和 */
#if LMP_RBPSWF_USE_AVX512
	for (int i = 0; i < P; i += batch_lanes) {
		BatchVector Real, Imag, X0, X1, X2, qqv, Cos, Sin, Moment, KXKX0, KXKX1, KXKX2;
		Real = Imag = batch_zero();
		// Use unaligned loads/stores: vector storage is not guaranteed 64B aligned.
		KXKX0 = batch_load(&KxKx0[i]);
		KXKX1 = batch_load(&KxKx1[i]);
		KXKX2 = batch_load(&KxKx2[i]);

		for (int j = 0; j < nlocal; j++) {
			X0 = batch_set1(X[j][0]);
			X1 = batch_set1(X[j][1]);
			X2 = batch_set1(X[j][2]);
			qqv = batch_set1(Q[j]);
			Moment = KXKX0 * X0 + KXKX1 * X1 + KXKX2 * X2;
#if defined(LMP_RBPSWF_JOINT_SINCOS) && (defined(__INTEL_COMPILER) || defined(__INTEL_LLVM_COMPILER))
#ifdef LMP_RBPSWF_DOUBLE
			Sin = _mm512_sincos_pd(&Cos, Moment);
#else
			Sin = _mm512_sincos_ps(&Cos, Moment);
#endif
#else
			Sin = batch_sincos(Moment, &Cos);
#endif
			Real = Real + qqv * Cos;
			Imag = Imag + qqv * Sin;
		}
		batch_store(&Rho_Cos[i], Real);
		batch_store(&Rho_Sin[i], Imag);
	}
#else
	for (int i = 0; i < P; i++) {
		double real = 0.0;
		double imag = 0.0;
		for (int j = 0; j < nlocal; j++) {
			const double moment = KxKx0[i] * X[j][0] + KxKx1[i] * X[j][1] +
			                     KxKx2[i] * X[j][2];
			real += Q[j] * std::cos(moment);
			imag += Q[j] * std::sin(moment);
		}
		Rho_Cos[i] = real;
		Rho_Sin[i] = imag;
	}
#endif

	for (int i = 0; i < P; i++) {
		Rho[i][0] = Rho_Cos[i];
		Rho[i][1] = Rho_Sin[i];
	}

	static_assert(sizeof(std::array<BatchReal, 2>) == 2 * sizeof(BatchReal),
	              "RBPSWF MPI buffers require tightly packed reciprocal pairs");
	MPI_Allreduce(Rho.data(), Rho_All.data(), 2 * P, BATCH_MPI_REAL, MPI_SUM, world);

	double MIDTERM = -2.0 * pi * (S / (P + 0.0)) * qqrd2e * scale / V;

#if LMP_RBPSWF_USE_AVX512
	for (int i = 0; i < nlocal; i += batch_lanes) {
		BatchReal X1[batch_lanes], X2[batch_lanes], X3[batch_lanes];
		if (!opt_soa) for (int j = 0; j < batch_lanes; j++) {
			X1[j] = X[i + j][0];
			X2[j] = X[i + j][1];
			X3[j] = X[i + j][2];
		}

		BatchVector X_0, X_1, X_2, Fx, Fy, Fz, qqv, Kxv, Kyv, Kzv, moment, Cos, Sin;
		BatchVector midterm_512, Rho_All_0, Rho_All_1, Imag, midterm_0, midterm_1, midterm_2;

		X_0 = batch_load(opt_soa ? &SX[i] : &X1[0]);
		X_1 = batch_load(opt_soa ? &SY[i] : &X2[0]);
		X_2 = batch_load(opt_soa ? &SZ[i] : &X3[0]);
		Fx = Fy = Fz = batch_zero();
		qqv = batch_load(&Q[i]);

		for (int j = 0; j < P; j++) {
			Kxv = batch_set1(KxKx0[j]);
			Kyv = batch_set1(KxKx1[j]);
			Kzv = batch_set1(KxKx2[j]);
			moment = -(Kxv * X_0 + Kyv * X_1 + Kzv * X_2);

#if defined(LMP_RBPSWF_JOINT_SINCOS) && (defined(__INTEL_COMPILER) || defined(__INTEL_LLVM_COMPILER))
#ifdef LMP_RBPSWF_DOUBLE
			Sin = _mm512_sincos_pd(&Cos, moment);
#else
			Sin = _mm512_sincos_ps(&Cos, moment);
#endif
#else
			Sin = batch_sincos(moment, &Cos);
#endif

			midterm_512 = batch_set1(MIDTERM);
			Rho_All_0   = batch_set1(Rho_All[j][0]);
			Rho_All_1   = batch_set1(Rho_All[j][1]);
			Imag = (Cos * Rho_All_1 + Sin * Rho_All_0) * midterm_512;

			midterm_0 = batch_set1(midterm[j][0]);
			midterm_1 = batch_set1(midterm[j][1]);
			midterm_2 = batch_set1(midterm[j][2]);
			Fx = Fx + qqv * Imag * midterm_0;
			Fy = Fy + qqv * Imag * midterm_1;
			Fz = Fz + qqv * Imag * midterm_2;
		}

		batch_store(&X1[0], Fx);
		batch_store(&X2[0], Fy);
		batch_store(&X3[0], Fz);

		for (int j = 0; j < batch_lanes; j++) {
			F[i + j][0] += X1[j];
			F[i + j][1] += X2[j];
			F[i + j][2] += X3[j];
		}
	}
#else
	const double midterm_scale = MIDTERM;
	for (int i = 0; i < nlocal; i++) {
		double fx = 0.0;
		double fy = 0.0;
		double fz = 0.0;
		for (int j = 0; j < P; j++) {
			const double moment = -(KxKx0[j] * X[i][0] + KxKx1[j] * X[i][1] +
			                       KxKx2[j] * X[i][2]);
			const double cos_moment = std::cos(moment);
			const double sin_moment = std::sin(moment);
			const double imag =
				(cos_moment * Rho_All[j][1] + sin_moment * Rho_All[j][0]) * midterm_scale;
			const double common = Q[i] * imag;
			fx += common * midterm[j][0];
			fy += common * midterm[j][1];
			fz += common * midterm[j][2];
		}
		F[i][0] += fx;
		F[i][1] += fy;
		F[i][2] += fz;
	}
#endif

	for (int i = 0; i < nlocal; i++) {
		f[i][0] += F[i][0];
		f[i][1] += F[i][1];
		if (slabflag != 2) f[i][2] += F[i][2];
	}

	// Random-batch energy and virial estimators for the same sampled modes.
	const double qscale = qqrd2e * scale;
	const double reciprocal_prefactor = pi * S / (static_cast<double>(P) * V);
	const BatchReal virial_prefactor = reciprocal_prefactor * qscale;
	auto &mode_k2=workspace.mode_k2;
	auto &virial_bracket=workspace.virial_bracket;
	auto &virial_mode_valid=workspace.virial_mode_valid;

	for (int j = 0; j < P; ++j) {
		const BatchReal kx = Kx[j][0];
		const BatchReal ky = Kx[j][1];
		const BatchReal kz = Kx[j][2];
		const BatchReal k2 = kx * kx + ky * ky + kz * kz;
		mode_k2[j] = k2;
		if (!vflag_either || k2 <= 0.0) continue;

		// Domain validation and PSWF evaluation use exact integer modes/current
		// box in double, just like the sampler. Do not loosen support tolerance
		// to accommodate rounding in the separate float arithmetic work arrays.
		const double ex = 2.0 * pi * K[j][0] / xprd;
		const double ey = 2.0 * pi * K[j][1] / yprd;
		const double ez = 2.0 * pi * K[j][2] / zprd;
		const double xarg = std::sqrt(ex * ex + ey * ey + ez * ez) * r_c / c;
		const double boundary_tolerance = 64.0 * std::numeric_limits<double>::epsilon();
		if (!std::isfinite(xarg) || xarg > 1.0 + boundary_tolerance)
			error->all(FLERR, "rbpswf sampled a reciprocal mode outside the PSWF support");
		const double support_arg = std::min(xarg, 1.0);
		const double psi = prolate0_eval(c, support_arg);
		const double psi_der = prolate0_eval_derivative(c, support_arg);
		if (!std::isfinite(psi) || psi <= 0.0 || !std::isfinite(psi_der))
			error->all(FLERR, "rbpswf encountered an invalid PSWF virial weight");

		const double corr = support_arg * psi_der / psi;
		if (!std::isfinite(corr))
			error->all(FLERR, "rbpswf encountered a non-finite PSWF virial correction");
		const BatchReal modal_corr = static_cast<BatchReal>(corr);
		const BatchReal ux = kx * kx / k2;
		const BatchReal uy = ky * ky / k2;
		const BatchReal uz = kz * kz / k2;
		const BatchReal uxy = kx * ky / k2;
		const BatchReal uxz = kx * kz / k2;
		const BatchReal uyz = ky * kz / k2;
		virial_bracket[j] = {
			BatchReal(1) - BatchReal(2) * ux + modal_corr * ux,
			BatchReal(1) - BatchReal(2) * uy + modal_corr * uy,
			BatchReal(1) - BatchReal(2) * uz + modal_corr * uz,
			-BatchReal(2) * uxy + modal_corr * uxy,
			-BatchReal(2) * uxz + modal_corr * uxz,
			-BatchReal(2) * uyz + modal_corr * uyz
		};
		virial_mode_valid[j] = 1;
	}

	if (eflag_global) {
		double reciprocal_energy = 0.0;
		for (int j = 0; j < P; ++j) {
			if (mode_k2[j] <= 0.0) continue;
			const BatchReal rho2 = Rho_All[j][0] * Rho_All[j][0] +
			                      Rho_All[j][1] * Rho_All[j][1];
			reciprocal_energy += reciprocal_prefactor * rho2 / mode_k2[j];
		}
		energy += qscale * (reciprocal_energy + self_coeff * qsqsum);
	}

	if (vflag_global) {
		for (int j = 0; j < P; ++j) {
			if (!virial_mode_valid[j]) continue;
			const BatchReal rho2 = Rho_All[j][0] * Rho_All[j][0] +
			                      Rho_All[j][1] * Rho_All[j][1];
			const BatchReal atom_sum = rho2 / mode_k2[j];
			for (int component = 0; component < 6; ++component)
				virial[component] += virial_prefactor * atom_sum * virial_bracket[j][component];
		}
	}

	// Per-atom estimators use the same batch, and therefore sum to the global
	// random-batch energy and virial (up to floating-point roundoff).
	if (evflag_atom) {
		for (int i = 0; i < nlocal; ++i) {
			double reciprocal_atom_energy = 0.0;
			std::array<double, 6> atom_virial{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
			for (int j = 0; j < P; ++j) {
				if (mode_k2[j] <= 0.0) continue;
				const double phase = static_cast<double>(Kx[j][0]) * x[i][0] +
				                     static_cast<double>(Kx[j][1]) * x[i][1] +
				                     static_cast<double>(Kx[j][2]) * x[i][2];
				const double projected_rho = q[i] *
					(static_cast<double>(Rho_All[j][0]) * std::cos(phase) +
					 static_cast<double>(Rho_All[j][1]) * std::sin(phase)) / mode_k2[j];

				if (eflag_atom) reciprocal_atom_energy += reciprocal_prefactor * projected_rho;
				if (vflag_atom && virial_mode_valid[j]) {
					for (int component = 0; component < 6; ++component)
						atom_virial[component] +=
							virial_prefactor * projected_rho * virial_bracket[j][component];
				}
			}

			if (eflag_atom)
				eatom[i] += qscale * (reciprocal_atom_energy + self_coeff * q[i] * q[i]);
			if (vflag_atom)
				for (int component = 0; component < 6; ++component)
					vatom[i][component] += atom_virial[component];
		}
	}


	if (slabflag == 1) slabcorr();

}

/* ---------------------------------------------------------------------- */
Rbpswf::~Rbpswf() = default;


/* ---------------------------------------------------------------------- */

int Rbpswf::timing_1d(int, double &elapsed)
{
	elapsed = 0.0;
	return 0;
}


/* ---------------------------------------------------------------------- */

int Rbpswf::timing_3d(int, double &elapsed)
{
	elapsed = 0.0;
	return 0;
}


/* ---------------------------------------------------------------------- */

double Rbpswf::memory_usage()
{
	double bytes = static_cast<double>(num_of_force_poly + num_of_energy_poly) * sizeof(double);
	bytes += workspace.memory_bytes() + prefetched_batch.capacity()*sizeof(std::array<int,3>);
	bytes += mode_block.capacity() * sizeof(Mode);
	bytes += (static_cast<double>(maxeatom) + 6.0 * static_cast<double>(maxvatom)) *
	         sizeof(double);
	bytes += static_cast<double>(nfactors) * sizeof(int);
	bytes += k_samples.capacity() * sizeof(std::array<int, 3>);
	bytes += support_modes.capacity() * sizeof(std::array<int, 3>);
	bytes += support_cdf.capacity() * sizeof(double);
	return bytes;
}

/* ---------------------------------------------------------------------- */

void Rbpswf::slabcorr()
{
	// compute local contribution to global dipole moment
	qqrd2e = force->qqrd2e;

	double* q = atom->q;
	double** x = atom->x;
	double zprd = domain->zprd * slab_volfactor;
	int nlocal = atom->nlocal;

	double dipole = 0.0;
	for (int i = 0; i < nlocal; i++) dipole += q[i] * x[i][2];

	// sum local contributions to get global dipole moment

	double dipole_all;
	MPI_Allreduce(&dipole, &dipole_all, 1, MPI_DOUBLE, MPI_SUM, world);

	// need to make non-neutral systems and/or
	//  per-atom energy translationally invariant

	double dipole_r2 = 0.0;
	if (eflag_atom || fabs(qsum) > SMALL) {
		for (int i = 0; i < nlocal; i++)
			dipole_r2 += q[i] * x[i][2] * x[i][2];

		// sum local contributions

		double tmp;
		MPI_Allreduce(&dipole_r2, &tmp, 1, MPI_DOUBLE, MPI_SUM, world);
		dipole_r2 = tmp;
	}

	// compute corrections

	const double e_slabcorr = MY_2PI * (dipole_all * dipole_all -
		qsum * dipole_r2 - qsum * qsum * zprd * zprd / 12.0) / volume;
	const double qscale = qqrd2e * scale;

	if (eflag_global) energy += qscale * e_slabcorr;

	// per-atom energy
	if (eflag_atom) {
		double efact = qscale * MY_2PI / volume;
		for (int i = 0; i < nlocal; ++i)
			eatom[i] += efact * q[i] *
				(x[i][2] * dipole_all - 0.5 * (dipole_r2 + qsum * x[i][2] * x[i][2]) -
				 qsum * zprd * zprd / 12.0);
	}

	// add on force corrections

	double ffact = qscale * (-4.0 * MY_PI / volume);
	double** f = atom->f;

	for (int i = 0; i < nlocal; i++) f[i][2] += ffact * q[i] * (dipole_all - qsum * x[i][2]);

}
