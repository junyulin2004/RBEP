# RBEP solver guide

The RBEP implementation lives in [LAMMPS/src/KSPACE](../LAMMPS/src/KSPACE/). Use the [RBEP build instructions](../README.md#build-and-run-rbep) before running the examples below.

## Sampling

```text
pair_style lj/cut/coul/esp 10 10
kspace_style rbpswf 100 0.001
```

The two cutoffs use the distance units of the LAMMPS input. The reciprocal-space style takes the batch size and the splitting tolerance. The default sampler is `sampler mh thin 5`. The solver initializes the chain from the target cumulative distribution. It counts a rejected move as a transition at the current mode. It resamples proposals at zero, outside the support or outside the representable range. Thinning does not guarantee independence of the retained modes.

To compare sampling intervals, use `kspace_style rbpswf 100 0.001 1 sampler mh thin 2`. To draw independent modes from the cumulative distribution, use `kspace_style rbpswf 100 0.001 1 sampler iid`. The optional integer after the tolerance specifies the number of sampling ranks.

For a reference run with direct polynomial evaluation and per-step broadcasting, use the following settings in the same system.

```text
pair_style lj/cut/coul/esp 10 10
pair_modify table 0
kspace_style rbpswf 100 0.001 1 sampler mh thin 5 prefetch 1
```

Record `RBPSWF_SEED`, the executable version, compiler and standard library, box geometry, sampling options, MPI layout and initial configuration. Changing the sampling interval changes the selected modes even with the same seed.

## Automatic optimizations

| Calculation | When enabled | Fallback |
| --- | --- | --- |
| Wave-vector batches for up to eight time steps | Default `prefetch auto`, MH sampling, one sampling rank, fixed box, `box_update no`, at least eight MPI ranks and sufficient counter and buffer capacity | Generate and broadcast each step. A numeric `prefetch` selects the explicit prefetch path. |
| Compact short-range table | Direct pairing of `lj/cut/coul/esp` with `rbpswf`, default table settings, Coulomb cutoff at least 1, no hybrid pair style or rRESPA | `pair_modify table 0` evaluates the polynomials directly. Other supported nonzero table settings use the bitmap table. |
| Groups of up to 32 neighbors | Compact table, Newton pair on, two atom types, only one type with nonzero self LJ interaction, equal LJ and Coulomb cutoffs for every pair, and no energy or pairwise tallies required on that step | Use the general neighbor loop and requested tallies. |

The sampler distributes integer mode triples using an MPI reduction. The solver recomputes the structure factors and forces using the coordinates at each step. A partial final block covers only the remaining steps. Changes to box dimensions or normalization invalidate the buffer. The wave-vector buffer is limited to 64 MiB per rank. Sampling ranks also store the retained modes and their cumulative distribution.

The compact table uses 4,096 cubic Hermite intervals in squared distance. For distances between 0.2 times the Coulomb cutoff and the cutoff it interpolates force and energy separately. At and below the inner boundary it evaluates the original polynomials. The special-bond Coulomb correction is evaluated directly. The grouped loop preserves neighbor order and checks the current LJ coefficients.

## Check the log

`mode_block=8` indicates that the run qualifies for block sampling. Initialization and `run 0` still use the per-step path. The solver prints `packed 32-neighbor` when it actually enters the grouped loop. Requesting energy or per-atom stress on every step can keep the run on the general loop.

The [source manifest](RBEP_UNIFIED_SOURCE.json) records the seven core source-file hashes and parameter defaults that the [regression tests](../README.md#run-the-regression-tests) check.
