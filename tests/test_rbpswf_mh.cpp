#include "rbpswf_mh.h"
#include "pswf.h"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <vector>

using namespace LAMMPS_NS::RbpswfMH;

void require(bool condition, const char *message)
{
  if (!condition) throw std::runtime_error(message);
}

void analytic_tests()
{
  const double pi = std::acos(-1.0);
  const auto sigma = proposal_sigma({30., 60., 90.}, 10., 12., 1.e-4);
  const double s = 30./(2.*pi*10.)*12./std::sqrt(2.*std::log(1.e4));
  require(std::fabs(sigma[0]-s)<1.e-14 && sigma[1]==2.*sigma[0] && sigma[2]==3.*sigma[0], "scaled sigma");
  for (double width : {.15, .7, 2., 10.}) {
    double total = 0.;
    for (int m=-160; m<=160; ++m) {
      total += std::exp(log_mass(m, width));
      require(log_mass(m,width)==log_mass(-m,width), "proposal sign symmetry");
    }
    require(std::fabs(total-1.)<2.e-14, "proposal normalization");
  }
  require(std::fabs(std::exp(log_mass(0,1.))-.3829249225480262)<1.e-15, "zero-cell mass");
  require(std::fabs(std::exp(log_mass(1,1.))-.2417303374571288)<1.e-15, "integer-cell mass");
  require(std::isfinite(log_mass(20,1.)), "stable Gaussian tail mass");
  // Uniform p, q(current)=.1, q(candidate)=.4 => A=.25, NOT 1 or 4.
  require(std::fabs(log_acceptance(2.,2.,std::log(.1),std::log(.4))-std::log(.25))<1.e-15, "Hastings direction");
  Mode current{1,0,0}; double w=2., q=std::log(.1);
  require(!accept(current,w,q,{2,0,0},2.,std::log(.4),.5), "reject test");
  require(current==Mode{1,0,0} && w==2. && q==std::log(.1), "retain all state on reject");
  require(!accept(current,w,q,{0,0,0},0.,0.,0.), "zero vector excluded");
  require(!accept(current,w,q,{100,0,0},0.,0.,0.), "outside support excluded");
  require(accept(current,w,q,{2,0,0},2.,std::log(.4),.2) && current==Mode{2,0,0}, "accept test");
  bool threw=false;
  try { proposal_sigma({30.,30.,30.},10.,12.,1.); } catch (const std::invalid_argument &) { threw=true; }
  require(threw,"invalid epsilon rejected");
}

void pswf_test(const std::array<double,3> &length, double eps, unsigned seed)
{
  const double rc=10., pi=std::acos(-1.0);
  double c; prolc180(eps,c);
  const auto sigma=proposal_sigma(length,rc,c,eps);
  auto radius2=[&](const Mode &m) {
    double r=0.; for(int d=0;d<3;++d) r+=std::pow(2.*pi*rc*m[d]/length[d]/c,2);
    return r;
  };
  auto target=[&](const Mode &m) {
    const double r2=radius2(m);
    return (r2==0. || r2>1.) ? 0. : prolate0_eval(c,std::sqrt(r2));
  };
  std::vector<Mode> modes;
  std::vector<double> weights, cdf;
  std::array<int,3> limit;
  for(int d=0;d<3;++d) limit[d]=static_cast<int>(std::ceil(length[d]*c/(2.*pi*rc)));
  double sum=0., exact_r2=0., exact_inverse_r2=0.;
  std::array<double,8> expected{};
  for(int x=-limit[0];x<=limit[0];++x)
    for(int y=-limit[1];y<=limit[1];++y)
      for(int z=-limit[2];z<=limit[2];++z) {
        Mode m{x,y,z}; const double w=target(m); if(w<=0.) continue;
        modes.push_back(m); weights.push_back(w); sum+=w; cdf.push_back(sum);
        const double r2=radius2(m);
        exact_r2+=w*r2; exact_inverse_r2+=w/r2;
        expected[std::min(7,static_cast<int>(r2*8))]+=w;
      }
  require(!modes.empty(),"nonempty PSWF support");
  exact_r2/=sum; exact_inverse_r2/=sum; for(double &v:expected) v/=sum;
  // Detailed balance for the real nonseparable PSWF target on an anisotropic lattice.
  for(std::size_t i=0;i<modes.size();i+=std::max<std::size_t>(1,modes.size()/100)) {
    const std::size_t j=(i*71+13)%modes.size();
    const double qi=log_proposal(modes[i],sigma),qj=log_proposal(modes[j],sigma);
    const double forward=weights[i]*std::exp(qj+log_acceptance(weights[i],weights[j],qi,qj));
    const double reverse=weights[j]*std::exp(qi+log_acceptance(weights[j],weights[i],qj,qi));
    require(std::fabs(forward-reverse)<=1.e-12*std::max(forward,reverse),"PSWF detailed balance");
  }
  std::mt19937 engine(seed);
  std::uniform_real_distribution<double> uniform(0.,sum);
  auto draw_iid=[&]() { return modes[std::min<std::size_t>(modes.size()-1,std::upper_bound(cdf.begin(),cdf.end(),uniform(engine))-cdf.begin())]; };
  Mode current=draw_iid(); double w=target(current), q=log_proposal(current,sigma);
  Sampler sampler(sigma);
  constexpr int count=200000,thin=5;
  std::array<int,8> observed{};
  double empirical_r2=0., empirical_inverse_r2=0.; long accepted=0,retained=0;
  for(int i=0;i<count;++i) {
    // Also exercise exact stationary restarts, as used at every LAMMPS timestep.
    if(i%100==0) { current=draw_iid();w=target(current);q=log_proposal(current,sigma); }
    for(int j=0;j<thin;++j) {
      const auto previous=current;
      const bool success=sampler.step(current,w,q,engine,target);
      accepted+=success;
      if(!success) { ++retained; require(current==previous,"step rejection retention"); }
    }
    require(current!=Mode{0,0,0} && target(current)>0.,"all output samples in target support");
    const double r2=radius2(current);
    observed[std::min(7,static_cast<int>(r2*8))]++;
    empirical_r2+=r2; empirical_inverse_r2+=1./r2;
  }
  empirical_r2/=count; empirical_inverse_r2/=count;
  double tv=0.;for(int i=0;i<8;++i) tv+=std::fabs(observed[i]/double(count)-expected[i]);tv*=.5;
  const double err_r2=std::fabs(empirical_r2/exact_r2-1.);
  const double err_inverse=std::fabs(empirical_inverse_r2/exact_inverse_r2-1.);
  require(tv<.015 && err_r2<.02 && err_inverse<.02,"PSWF empirical distribution/moments");
  require(accepted>0 && retained>0,"test must exercise accept and reject");
  std::cout<<"PSWF eps="<<eps<<" box="<<length[0]<<","<<length[1]<<","<<length[2]
           <<" support="<<modes.size()<<" TV="<<tv<<" r2_rel="<<err_r2
           <<" inverse_r2_rel="<<err_inverse<<" acceptance="<<double(accepted)/(count*thin)<<"\n";
  // Same RNG seed + initial state + transition sequence must replay exactly.
  std::mt19937 e1(seed),e2(seed); Sampler a(sigma),b(sigma);
  Mode ma=modes[0],mb=ma;double wa=target(ma),wb=wa,qa=log_proposal(ma,sigma),qb=qa;
  for(int i=0;i<200;++i) {
    a.step(ma,wa,qa,e1,target);b.step(mb,wb,qb,e2,target);
    require(ma==mb && wa==wb && qa==qb,"deterministic replay");
  }
}

int main()
{
  try {
    analytic_tests();
    pswf_test({30.,30.,30.},.00014,17220);
    pswf_test({30.,42.,60.},1.e-6,17221);
    pswf_test({30.,30.,30.},1.e-12,17222);
    std::cout<<"PASS note-MH analytic, detailed-balance, PSWF distribution and replay tests\n";
  } catch(const std::exception &e) { std::cerr<<"FAIL "<<e.what()<<"\n";return 1; }
}
