# RBEP

This repository provides two LAMMPS implementations for simulating charged systems with periodic boundary conditions. The **random batch Ewald method with prolates (RBEP)** uses a prolate spheroidal wave function (PSWF) splitting and samples reciprocal-space modes. The **random batch Ewald (RBE)** implementation serves as a comparison.

| Method | LAMMPS command | Source | Example |
| --- | --- | --- | --- |
| RBEP | `kspace_style rbpswf` | [Reciprocal solver](LAMMPS/src/KSPACE/rbpswf.cpp) · [Pair style](LAMMPS/src/KSPACE/pair_lj_cut_coul_esp.cpp) | [Two charges](LAMMPS/in.rbpswf_smoke) |
| RBE | `kspace_style rbe` | [Reciprocal solver](rbe/src/KSPACE/rbe.cpp) | [Two charges](rbe/in.rbe_smoke) |

The two implementations use separate LAMMPS source trees. Build each in its own directory. The examples define all particles and parameters in the input file. They check the installation. Reproducing a production simulation requires the model, initial configuration and run protocol for that system.

## Build and run RBEP

The scalar double-precision build below requires Linux, CMake, Ninja, a C++17 compiler and MPI. On Ubuntu 24.04, install `build-essential`, `cmake`, `ninja-build`, `libopenmpi-dev` and `openmpi-bin`. The build uses the bundled KISS FFT.

```sh
git clone https://github.com/junyulin2004/RBEP.git
cd RBEP
cmake -S LAMMPS/cmake -B LAMMPS/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_MPI=on -DPKG_KSPACE=on \
  -DPKG_MOLECULE=on -DPKG_RIGID=on -DFFT=KISS -DDOWNLOAD_POTENTIALS=off \
  -DCMAKE_CXX_FLAGS="-DLMP_RBPSWF_DOUBLE -DLMP_RBPSWF_FORCE_SCALAR"
cmake --build LAMMPS/build --parallel 4
RBPSWF_SEED=12345 mpiexec -n 2 LAMMPS/build/lmp -log none -in LAMMPS/in.rbpswf_smoke
```

The input uses `coul/esp` and `run 0` to evaluate the energy at fixed positions. Check that the log reports two atoms and a line starting with `Loop time`.

### Use RBEP in an input script

For a system with Lennard-Jones and Coulomb interactions, the following two lines select the pair and reciprocal-space styles. Set the pair coefficients and other force-field parameters for the system separately.

```text
pair_style lj/cut/coul/esp 10 10
kspace_style rbpswf 100 0.001
```

Here `100` is the number of sampled wave vectors per batch. The solver uses `0.001` to select the splitting parameters. This tolerance does not bound the random force error. The default Metropolis–Hastings sampler retains a sample after every five transitions. The [solver guide](docs/RBEP_UNIFIED.md) describes the available sampling options, automatic optimizations and fallback paths.

## Run the regression tests

Run the following commands from the repository root in the same environment as the RBEP build. The Python tests use the standard library. The last command requires eight MPI process slots.

```sh
python3 -B -m unittest discover -s tests -p 'test_rbpswf_*source.py'
mkdir -p build/tests
g++ -std=c++17 -O2 -I LAMMPS/src/KSPACE tests/test_esp_compact_table.cpp LAMMPS/src/KSPACE/pswf.cpp -o build/tests/compact
g++ -std=c++17 -O2 -I LAMMPS/src/KSPACE tests/test_rbpswf_mh.cpp LAMMPS/src/KSPACE/pswf.cpp -o build/tests/mh
g++ -std=c++17 -O2 -I LAMMPS/src/KSPACE tests/test_rbpswf_workspace.cpp -o build/tests/workspace
build/tests/compact
build/tests/mh
build/tests/workspace
python3 -B tests/test_rbpswf_unified.py LAMMPS/build/lmp
```

The tests check the implementation, sampling, interpolation, force and energy calculations, and reproducibility for a fixed setup. They do not establish accuracy or performance for a particular production system.

## Build and run the RBE comparison

The RBE vector kernel uses AVX-512 and Intel vector math functions. Use an AVX-512-capable x86-64 processor with the Intel oneAPI C/C++ compiler, Intel MPI and oneMKL. Start a fresh shell at the repository root and adjust the oneAPI path if necessary.

```sh
source /opt/intel/oneapi/setvars.sh
cmake -S rbe/cmake -B rbe/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=mpiicx -DCMAKE_CXX_COMPILER=mpiicpx \
  -DCMAKE_CXX_FLAGS="-march=skylake-avx512" -DBUILD_MPI=on -DLAMMPS_MACHINE=mpi \
  -DPKG_KSPACE=on -DPKG_MOLECULE=on -DPKG_RIGID=on -DFFT=KISS -DDOWNLOAD_POTENTIALS=off
cmake --build rbe/build --parallel 4
OMP_NUM_THREADS=1 mpiexec -n 2 rbe/build/lmp_mpi -log none -in rbe/in.rbe_smoke
```

The example integrates two particles for two steps and prints energies at steps 0, 1 and 2.

## Source and licensing

The RBEP tree derives from LAMMPS 30 Mar 2026. The RBE tree derives from LAMMPS 23 Jun 2022, Update 4. The release focuses on these two builds and their tests. It omits the full upstream example collections, potential datasets and optional tools. For the upstream project, see [LAMMPS](https://www.lammps.org/).

The source includes contributions from Jiuyang Liang to the RBPSWF sampler and ESP integration. See the [RBEP tree license](LAMMPS/LICENSE) and [RBE tree license](rbe/LICENSE) for the GNU General Public License, version 2. Bundled third-party components retain their own notices and terms.
