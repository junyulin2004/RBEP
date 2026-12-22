#define RbpswfMH RbpswfMHBaseline
#include "reference/rbpswf_mh_redraw_baseline.h"
#undef RbpswfMH
#undef LMP_RBPSWF_MH_H
#include "rbpswf_mh.h"
#include "rbpswf_workspace.h"
#include <cstring>
#include <iostream>
#include <climits>

using namespace LAMMPS_NS;
using Mode = std::array<int, 3>;
void require(bool ok, const char *why) { if (!ok) throw std::runtime_error(why); }
bool same(double a, double b) { return std::memcmp(&a, &b, sizeof(double)) == 0; }

void paired_sampler() {
  for (const auto lengths : {std::array<double, 3>{60, 60, 60}, {45, 60, 90}, {61, 58, 63}}) {
    const auto sigma = RbpswfMH::proposal_sigma(lengths, 10., 9.5392, .001);
    const Mode limit{12, 15, 20};
    RbpswfWorkspace::ModeWeights weights;
    RbpswfWorkspace::ProposalMasses proposals;
    weights.reset(limit); proposals.reset(limit, sigma, RbpswfMH::log_mass);
    auto direct = [&](const Mode &m) {
      const double x = static_cast<double>(m[0])/lengths[0];
      const double y = static_cast<double>(m[1])/lengths[1];
      const double z = static_cast<double>(m[2])/lengths[2];
      const double r2 = x*x+y*y+z*z;
      return r2 > 0 && r2 < .025 ? std::exp(-100.*r2) : 0.;
    };
    for (int x=0;x<=limit[0];++x) for (int y=0;y<=limit[1];++y) for(int z=0;z<=limit[2];++z)
      weights.store(x,y,z,direct({x,y,z}));
    auto target = [&](const Mode &m) { return weights.get(m,direct); };
    auto logq = [&](const Mode &m) {
      return proposals.get(m,[&](const Mode &v) { return RbpswfMH::log_proposal(v,sigma); });
    };
    for (int x=-12;x<=12;++x) for(int y=-15;y<=15;++y) for(int z=-20;z<=20;++z) {
      const Mode m{x,y,z};
      require(same(target(m),direct(m)), "cached weight differs");
      require(same(logq(m),RbpswfMH::log_proposal(m,sigma)), "cached log proposal differs");
    }
    for (int seed : {417220,427331,437442}) for (int p : {25,100}) for (int thin : {2}) {
      std::seed_seq sa{seed,p,thin},sb{seed,p,thin};
      std::mt19937 ea(sa),eb(sb);
      RbpswfMHBaseline::Sampler baseline(sigma);
      RbpswfMH::Sampler cached(sigma);
      Mode a{1,0,0},b=a;double wa=direct(a),wb=target(b);
      double qa=RbpswfMHBaseline::log_proposal(a,sigma),qb=logq(b);
      for (int i=0;i<20*p*thin;++i) {
        const bool aa=baseline.step(a,wa,qa,ea,direct);
        const bool ab=cached.step(b,wb,qb,eb,target,logq);
        require(aa==ab && a==b && same(wa,wb) && same(qa,qb) && ea==eb,
                "cached MH changed transition or RNG consumption");
      }
    }
    // A small cap selects direct evaluation, not a truncated distribution.
    weights.reset(limit,8);
    require(!weights.enabled() && same(target({1,2,3}),direct({1,2,3})), "fallback changed weight");
    proposals.reset(limit,sigma,RbpswfMH::log_mass,8);
    require(same(logq({1,2,3}),RbpswfMH::log_proposal({1,2,3},sigma)), "proposal fallback");
  }
}

template<class Real> void buffers() {
  RbpswfWorkspace::Buffers<Real> w;
  w.atoms(512);w.modes(100,112);
  auto *xp=w.X.data();auto *kp=w.KxKx0.data();
  w.virial_mode_valid.assign(100,1);
  w.atoms(32);w.modes(25,32);
  require(xp==w.X.data() && kp==w.KxKx0.data(), "shrinking reallocated storage");
  for(auto v:w.virial_mode_valid) require(v==0,"stale virial flag");
  w.atoms(512);w.modes(100,112);
  require(xp==w.X.data() && kp==w.KxKx0.data(), "same-capacity reuse reallocated");
  w.atoms(1024);w.modes(400,400);
  require(w.Q.size()==1024 && w.KxKx0.size()==400 && w.memory_bytes()>0,"growth and memory accounting");
}

int main() {
  paired_sampler();buffers<float>();buffers<double>();
  RbpswfWorkspace::ModeWeights w;
  w.reset({2,2,2});w.store(1,0,0,1.);
  int calls=0;auto fallback=[&](const Mode &) { ++calls;return 7.; };
  require(w.get({INT_MIN,0,0},fallback)==0. && calls==0,"INT_MIN mode bounds");
  w.reset({INT_MAX,INT_MAX,INT_MAX});
  require(!w.enabled() && w.get({1,0,0},fallback)==7. && calls==1,"bounded allocation fallback");
  bool threw=false;try{w.reset({-1,2,2});}catch(const std::invalid_argument&){threw=true;}
  require(threw,"negative limits rejected");
  std::cout<<"CACHE_REDRAW_D2_SOFTWARE_PASS_NOT_PHYSICS\n";
}
