// Independence Metropolis-Hastings for the RB+PSWF note's lattice target.
// No SIMD or MPI here: proposals, weights and accept/reject arithmetic are double.
#ifndef LMP_RBPSWF_MH_H
#define LMP_RBPSWF_MH_H

#include <array>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>

namespace LAMMPS_NS {
namespace RbpswfMH {

using Mode = std::array<int, 3>;

inline std::array<double, 3> proposal_sigma(const std::array<double, 3> &length,
                                            double cutoff, double c, double eps)
{
  if (!(cutoff > 0.0) || !(c > 0.0) || !(eps > 0.0 && eps < 1.0) ||
      !std::isfinite(cutoff) || !std::isfinite(c))
    throw std::invalid_argument("invalid MH proposal parameters");
  const double pi = std::acos(-1.0);
  const double sigma = c / std::sqrt(2.0 * std::log(1.0 / eps));
  std::array<double, 3> result;
  for (int d = 0; d < 3; ++d) {
    result[d] = length[d] / (2.0 * pi * cutoff) * sigma;
    if (!(result[d] > 0.0) || !std::isfinite(result[d]))
      throw std::invalid_argument("invalid MH lattice proposal width");
  }
  return result;
}

// Probability of round(N(0,sigma^2)) == m, NOT the density at integer m.
// erfc avoids subtracting two values rounded to 1 in Gaussian tails.
inline double log_mass(int m, double sigma)
{
  if (!(sigma > 0.0) || !std::isfinite(sigma))
    throw std::invalid_argument("invalid MH Gaussian width");
  const double magnitude = std::fabs(static_cast<double>(m));
  const double denom = std::sqrt(2.0) * sigma;
  const double q = (m == 0) ? std::erf(0.5 / denom) :
      0.5 * (std::erfc((magnitude - 0.5) / denom) -
             std::erfc((magnitude + 0.5) / denom));
  return q > 0.0 ? std::log(q) : -std::numeric_limits<double>::infinity();
}

inline double log_proposal(const Mode &m, const std::array<double, 3> &sigma)
{
  return log_mass(m[0], sigma[0]) + log_mass(m[1], sigma[1]) + log_mass(m[2], sigma[2]);
}

inline double log_acceptance(double current_weight, double candidate_weight,
                             double log_q_current, double log_q_candidate)
{
  if (!(current_weight > 0.0) || !std::isfinite(current_weight) ||
      !std::isfinite(log_q_current))
    throw std::runtime_error("invalid current MH state");
  if (candidate_weight == 0.0) return -std::numeric_limits<double>::infinity();
  if (!(candidate_weight > 0.0) || !std::isfinite(candidate_weight) ||
      !std::isfinite(log_q_candidate))
    throw std::runtime_error("invalid MH candidate weight/proposal probability");
  const double ratio = std::log(candidate_weight) - std::log(current_weight) +
      log_q_current - log_q_candidate;
  return ratio < 0.0 ? ratio : 0.0;
}

// Exposed separately so rejection retention and the Hastings direction are testable.
inline bool accept(Mode &current, double &weight, double &log_q, const Mode &candidate,
                   double candidate_weight, double log_q_candidate, double uniform)
{
  if (!(uniform >= 0.0 && uniform < 1.0))
    throw std::invalid_argument("MH uniform must be in [0,1)");
  if (candidate == Mode{0, 0, 0} || candidate_weight == 0.0) return false;
  const double log_a = log_acceptance(weight, candidate_weight, log_q, log_q_candidate);
  if (log_a == 0.0 || uniform == 0.0 || std::log(uniform) < log_a) {
    current = candidate;
    weight = candidate_weight;
    log_q = log_q_candidate;
    return true;
  }
  return false;
}

class Sampler {
 public:
  explicit Sampler(const std::array<double, 3> &sigma) : sigma_(sigma), normal_(0.0, 1.0)
  {
    for (double s : sigma_)
      if (!(s > 0.0) || !std::isfinite(s)) throw std::invalid_argument("invalid MH width");
  }

  template<class Engine, class Weight>
  bool step(Mode &current, double &weight, double &log_q, Engine &engine, Weight target)
  {
    return step(current, weight, log_q, engine, target,
                [this](const Mode &m) { return log_proposal(m, sigma_); });
  }

  template<class Engine, class Weight, class Proposal>
  bool step(Mode &current, double &weight, double &log_q, Engine &engine,
            Weight target, Proposal proposal)
  {
    // Legal-redraw independence proposal: condition the independence proposal on fixed positive
    // support A. q_A(m)=q(m)/Q(A), so Q(A) cancels from the Hastings ratio.
    // Only illegal proposals are retried; a legal MH rejection still counts.
    // Exhaustion is a hard failure, never a biased fallback or infinite loop.
    for (int attempt = 0; attempt < 1000000; ++attempt) {
      Mode candidate{};
      bool representable = true;
      for (int d = 0; d < 3; ++d) {
        const double rounded = std::round(normal_(engine) * sigma_[d]);
        if (!std::isfinite(rounded) || rounded < std::numeric_limits<int>::min() ||
            rounded > std::numeric_limits<int>::max()) representable = false;
        else candidate[d] = static_cast<int>(rounded);
      }
      if (!representable || candidate == Mode{0, 0, 0}) continue;
      const double proposed_weight = target(candidate);
      if (proposed_weight == 0.0) continue;
      return accept(current, weight, log_q, candidate, proposed_weight,
                    proposal(candidate), uniform_(engine));
    }
    throw std::runtime_error("RBEP legal-proposal redraw limit exceeded");
  }

 private:
  std::array<double, 3> sigma_;
  std::normal_distribution<double> normal_;
  std::uniform_real_distribution<double> uniform_{0.0, 1.0};
};

}  // namespace RbpswfMH
}  // namespace LAMMPS_NS
#endif
