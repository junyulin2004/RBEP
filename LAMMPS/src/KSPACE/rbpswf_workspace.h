// Reusable scratch space and exact-value caches; no RNG or force formulas.
#ifndef LMP_RBPSWF_WORKSPACE_H
#define LMP_RBPSWF_WORKSPACE_H
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace LAMMPS_NS {
namespace RbpswfWorkspace {

// Only sampling ranks allocate this table. If the existing support is too
// large, retain the original direct evaluator instead of allocating unbounded
// memory. Sign symmetry is exact for the original sum-of-squares expression.
class ModeWeights {
 public:
  void reset(const std::array<int, 3> &limit,
             std::size_t max_bytes = 64u * 1024u * 1024u) {
    limit_ = limit;
    enabled_ = false;
    weights_.clear();
    std::size_t count = 1;
    for (int n : limit) {
      if (n < 0) throw std::invalid_argument("negative mode-cache limit");
      const std::size_t width = static_cast<std::size_t>(n) + 1;
      if (width > (max_bytes / sizeof(double)) / count) return;
      count *= width;
    }
    weights_.assign(count, 0.0);
    enabled_ = true;
  }
  void store(int x, int y, int z, double value) {
    if (enabled_) weights_[index(x, y, z)] = value;
  }
  template<class Direct>
  double get(const std::array<int, 3> &m, Direct direct) const {
    if (!enabled_) return direct(m);
    std::array<int, 3> a;
    for (int d = 0; d < 3; ++d) {
      const std::int64_t v = m[d];
      const std::int64_t mag = v < 0 ? -v : v;
      if (mag > limit_[d]) return 0.0;
      a[d] = static_cast<int>(mag);
    }
    return weights_[index(a[0], a[1], a[2])];
  }
  bool enabled() const { return enabled_; }
  std::size_t memory_bytes() const { return weights_.capacity() * sizeof(double); }
 private:
  std::size_t index(int x, int y, int z) const {
    return (static_cast<std::size_t>(x) * (static_cast<std::size_t>(limit_[1]) + 1) + y) *
             (static_cast<std::size_t>(limit_[2]) + 1) + z;
  }
  std::array<int, 3> limit_{{0, 0, 0}};
  std::vector<double> weights_;
  bool enabled_ = false;
};

class ProposalMasses {
 public:
  template<class Mass>
  void reset(const std::array<int, 3> &limit, const std::array<double, 3> &sigma,
             Mass mass, std::size_t max_bytes = 1024u * 1024u) {
    enabled_ = false;
    for (auto &axis : values_) axis.clear();
    std::size_t count = 0;
    for (int n : limit) {
      if (n < 0) throw std::invalid_argument("negative proposal-cache limit");
      const std::size_t width = static_cast<std::size_t>(n) + 1;
      if (width > max_bytes / sizeof(double) - count) return;
      count += width;
    }
    for (int d = 0; d < 3; ++d) {
      values_[d].resize(static_cast<std::size_t>(limit[d]) + 1);
      for (int n = 0; n <= limit[d]; ++n) values_[d][n] = mass(n, sigma[d]);
    }
    enabled_ = true;
  }
  template<class Direct>
  double get(const std::array<int, 3> &m, Direct direct) const {
    if (!enabled_) return direct(m);
    std::array<std::size_t, 3> a;
    for (int d = 0; d < 3; ++d) {
      const std::int64_t v = m[d];
      const std::uint64_t mag = static_cast<std::uint64_t>(v < 0 ? -v : v);
      if (mag >= values_[d].size()) return direct(m);
      a[d] = static_cast<std::size_t>(mag);
    }
    // Preserve the original left-to-right addition and double operands.
    return values_[0][a[0]] + values_[1][a[1]] + values_[2][a[2]];
  }
  std::size_t memory_bytes() const {
    return (values_[0].capacity() + values_[1].capacity() + values_[2].capacity()) * sizeof(double);
  }
 private:
  std::array<std::vector<double>, 3> values_;
  bool enabled_ = false;
};

template<class Real> struct Buffers {
  std::vector<std::array<Real, 3>> X, F, midterm, Kx;
  std::vector<Real> SX, SY, SZ;
  std::vector<Real> Q, KxKx0, KxKx1, KxKx2, Rho_Cos, Rho_Sin, mode_k2;
  std::vector<std::array<Real, 2>> Rho, Rho_All;
  std::vector<std::array<Real, 6>> virial_bracket;
  std::vector<unsigned char> virial_mode_valid;
  ModeWeights weights;
  ProposalMasses proposals;
  void atoms(std::size_t n) { X.resize(n); F.resize(n); Q.resize(n); }
  void modes(std::size_t p, std::size_t padded) {
    midterm.resize(p); Kx.resize(p); Rho.resize(p); Rho_All.resize(p);
    KxKx0.resize(padded); KxKx1.resize(padded); KxKx2.resize(padded);
    Rho_Cos.resize(padded); Rho_Sin.resize(padded); mode_k2.resize(p);
    virial_bracket.resize(p);
    // Fresh std::vector used to zero these every compute call. Reuse must
    // not leak a previous pressure request into a force-only call.
    virial_mode_valid.assign(p, 0);
  }
  std::size_t memory_bytes() const {
    return sizeof(Real) * (3 * (X.capacity() + F.capacity() + midterm.capacity() + Kx.capacity()) +
       SX.capacity() + SY.capacity() + SZ.capacity() + Q.capacity() + KxKx0.capacity() + KxKx1.capacity() + KxKx2.capacity() +
       Rho_Cos.capacity() + Rho_Sin.capacity() + mode_k2.capacity() +
       2 * (Rho.capacity() + Rho_All.capacity()) + 6 * virial_bracket.capacity()) +
       virial_mode_valid.capacity() + weights.memory_bytes() + proposals.memory_bytes();
  }
};
}  // namespace RbpswfWorkspace
}  // namespace LAMMPS_NS
#endif
