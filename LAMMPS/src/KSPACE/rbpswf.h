#ifdef KSPACE_CLASS

KSpaceStyle(rbpswf,Rbpswf)

#else

#ifndef LMP_RBPSWF_H
#define LMP_RBPSWF_H

#include "esp.h"
#include "rbpswf_workspace.h"

#include <array>
#include <algorithm>
#include <cstdint>
#include <vector>

namespace LAMMPS_NS {

class Rbpswf : public ESP {
public:
	Rbpswf(class LAMMPS *);
	virtual ~Rbpswf();
	void settings(int, char**) override;
	void init() override;
	void setup() override;
	void reset_grid() override;
	void compute(int, int) override;
	int timing_1d(int, double &) override;
	int timing_3d(int, double &) override;
	double memory_usage() override;
	void slabcorr() override;

protected:
	// ---- 控制参数 ----
	int P;          // 每步采样个数
	int RankID;     // 参与采样的 rank 数
	int me;         // 本地 rank
	bool use_mh;    // note MH sampler (default); iid retained for controlled comparison
	static constexpr int default_thin = 5;
	int mh_thin;    // count all legal MH transitions, including rejections
	bool box_update; // explicit opt-in for fully periodic orthorhombic size changes

	// RB-PSWF 必需参数（settings() 或 init() 里设定/默认）
	double r_c;     // 实空间截断半径（可默认取 pair 的 cut_coul）
	double c;       // PSWF 带宽
	double eps;     // PSWF 逼近容差
	double bandwidth_override; // 0: legacy eps table; otherwise explicit continuous c
	double C0_pswf; // PSWF 归一化常数
	double lambda0_pswf;// PSWF 本征值
	double self_coeff; // 自能量系数

	// ---- 运行时量 ----
	double S;
	double pi;
	double volume;

	// 采样/通信缓冲与可复现的逐时间步随机流
	std::vector<std::array<int, 3>> k_samples;
	std::vector<std::array<int, 3>> support_modes;
	std::vector<double> support_cdf;
	std::array<int, 3> mode_limit;
	std::uint64_t base_seed;
	std::int64_t last_sample_timestep;
	bool seed_initialized;
	bool sample_valid;
	bool normalization_valid;
	double normalization_lx, normalization_ly, normalization_lz;
	double normalization_r_c, normalization_c;

	void initialize_pswf_constants();
	void initialize_real_space_polynomials();
	void update_normalization();
	void initialize_seed();
	using Mode = std::array<int, 3>;
	void draw_batch(std::int64_t, Mode *);
	void select_batch(std::int64_t);
	int sampling_ranks() const { return std::max({RankID, prefetch_ranks, block_width}); }
	// Per-instance, never shared between partitions, runs or LAMMPS objects.
	static constexpr int auto_width = 8;
	int block_width = 1, block_count = 0;
	std::int64_t block_start = 0;
	std::vector<Mode> mode_block;
	bool opt_cache = false, opt_soa = false;
	int prefetch_ranks = 1;
	bool prefetch_valid = false;
	std::int64_t prefetch_start = 0;
	std::vector<std::array<int, 3>> prefetched_batch;
#ifdef LMP_RBPSWF_DOUBLE
	RbpswfWorkspace::Buffers<double> workspace;
#else
	RbpswfWorkspace::Buffers<float> workspace;
#endif
	double mode_weight(int, int, int, double, double, double) const;

};

} // namespace LAMMPS_NS
#endif
#endif
