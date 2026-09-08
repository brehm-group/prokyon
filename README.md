Prokyon is a free and open-source library for on-the-fly machine learning of interatomic potentials from ab initio simulations.
It currently includes an optimized implementation of the [FLARE](https://github.com/mir-group/flare) model based on atomic
cluster expansion (ACE) and sparse Gaussian process regression.

## Installation

> [!NOTE]
> Besides Eigen3 (which is included in a subfolder), the library is self-contained and no external dependencies are required.

### CMake

Configure
```bash
cmake -S . -B build
```

Configure with tests
```bash
cmake -S . -B build -DBUILD_TESTS=ON
```

Build
```bash
cmake --build build -j 4
```

Install to a custom location (default = `bin/`)
```bash
cmake --install build --prefix /your-custom-path/
```

Run the tests
```bash
ctest --test-dir build --output-on-failure
```

### make

```bash
make release
```

## Command line arguments of the executable

The first three arguments are required, all the others are optional and have reasonable default values:

```
  -postrj <string>        Specify the file name of the position XYZ trajectory
  -frctrj <string>        Specify the file name of the force XYZ trajectory
  -cell <real>            Specify the cubic cell vector in Angstrom (not given for non-periodic systems)
  -nsteps <integer>       How many frames to use from the input trajectory (default: -1 = all)
  -nstride <integer>      Use every n-th frame from the input trajectory (default: 1 = all)
  -test <integer>         How many frames to use for validation (default: 10)
  -opthyp <integer>       Optimize hyperparameters after n DFT steps (default: 0 = off)
  -shuffle <integer>      Randomly shuffle the input frames (1 or 0, default: 0 = no)
  -energy <integer>       Train and predict also total energy (1 or 0, default: 1 = yes)
  -mode <integer>         Operating mode (1=old, 2=testotf, 3=rehearsal, 4=testunc; default is 1)
  -restart <string>       Reads the specified restart file of reference structures and environments
  -noise_e <real>         Specify the energy noise in kJ mol^-1 atom^-1 (default: 0.5)
  -noise_f <real>         Specify the force noise in kJ mol^-1 angstrom^-1 (default: 0.5)
  -newqr <integer>        Use Cholesky QR decomposition approach (1 or 0, default: 0 = no)
  -threads <integer>      Sets the number of OpenMP threads to use, overrides OMP_NUM_THREAD

  -kernel <string>        Add a new kernel. Available: { ndp, ndp_icm, se } (default/recommended: ndp)
  -kernel_sig <real>      Specify the kernel Sigma value (default: 2.0)
  -kernel_pow <integer>   Specify the kernel exponent (1 or 2, default: 2), not used by se kernel
  -kernel_ls <real>       Specify the length scale (default: 1.0), only used by se kernel
  -kernel_icm <reals> --  ICM off-diagonal coefficients, e.g. c_12 c_13 c_23 for 3 species, for ndp_icm kernel
                          (default: identity, i.e. no cross-species coupling)

  -descriptor <string>    Add a new descriptor set. Available: { b1, b2, b2_simple, b2_norm, b3, 2body, 3body, 3body_w, 4body }
  -nbas_rad <integer>     Number of radial basis functions to use (default: 12)
  -nbas_ang <integer>     Specify the L_max for the angular basis (default: 3)
  -cutoff <real>          Specify the cutoff radius in Angstrom (default: 3.7)
  -cutoff <reals> --      Specify one cutoff per entry of the cutoff matrix, as required by "-cutoff_mode".
  -cutoff_mode <integer>  How the cutoff matrix is built from those values:
                            1 = uniform (default), a single value for all pairs
                            2 = per-pair, n*(n+1)/2 values, upper triangle incl. diagonal, e.g. "c_11 c_12 c_13 c_22 c_23 c_33" for 3 species
                            3 = per-central-type, n values, the cutoff of each species as the central atom
                            4 = per-neighbor-type, n values, the cutoff of each species as a neighbor
                          Species are ordered by first appearance in the trajectory, as listed at startup.
                          Only the B-family descriptors support the non-uniform modes.
                          The "ndp_icm" kernel supports only modes 1 and 4, the ones that leave every
                          central species on the same radial basis per neighbor species.

  -custom_cutoff ... --   Specify name of custom cutoff function, followed by hyperparameters, then "--".
                            (available: quadratic, hard, cosine, polynomial, power)
  -custom_radial ... --   Specify name of custom radial basis, followed by hyperparameters, then "--".
                            (available: chebyshev, weighted_chebyshev, equispaced_gaussians, weighted_positive_chebyshev,
                                        positive_chebyshev, bessel, fourier_quarter, fourier_half, fourier)

  -threshold <real>       Threshold for uncertain environments (default: 0 = all)
  -nenvs <integer>        Add only the up to n most uncertain environments per frame (default: 0 = all)
  -stage2 <integer>       Start using threshold only after n full frames (default: 0 = off)

  -thresh_dft <real>      Uncertainty threshold for triggering a DFT step (defaults: Local: 0.01, SoR: 15.0)
  -thresh_env <real>      Uncertainty threshold for selecting uncertain environments (defaults: Local: 0.002, SoR: 5.0)
  -n_high_err <integer>   Number of atom environments with highest force error to be added to the sparse set (default: 0)
  -err_thresh <real>      Error threshold for selecting high-error atom environments in kJ mol^-1 Angstrom^-1 (default: 20.0)

  -cur <integer>          CUR sparsification by ridge-leverage scores: { 0 = off, 1 = Kuu-based, 2 = Kuf-based (KnK), 3 = Kuu/Kuf-based (Kuu+KnK) } (default: 1)
  -cur_seq_scores <int>   Update the scores after each removed environment, greedy sequential scoring (1 or 0, default: 1 = yes)
  -cur_buffer <integer>   Minimum number of newly collected sparse environments per kernel before performing CUR sparsification (default: 400)
  -avg_nenvs <integer>    Reference number of sparse environments; to set composition-weighted per-type caps (default: 2000, 0 = flat cap at min_nenvs)
  -min_nenvs <integer>    Lower bound for the per-type cap (default: 500)
```

### Examples

Using the default (B2) descriptor and default parameters:

```bash
prokyon -postrj pos.xyz -frctrj frc.xyz -cell 15.00
```

Using multi descriptors (B1 + B2) and custom descriptor parameters:

```bash
prokyon -postrj pos.xyz -frctrj frc.xyz -cell 15.00 -mode 3 -descriptor b1 -cutoff 7.0 -nbas_rad 28 -thresh_env 0.0005 -kernel ndp -descriptor b2 -cutoff 3.7 -nbas_rad 12 -thresh_env 0.001 -kernel ndp
```

Giving each species (here 3) a visibility range as a *neighbor*, which applies no matter what the central atom is.
The species are numbered in order of first appearance in the trajectory, and the resolved cutoff matrix is printed
at startup so the ordering can be checked:

```bash
prokyon -postrj pos.xyz -frctrj frc.xyz -cell 15.00 -cutoff_mode 4 -cutoff 4.5 2.0 3.5 -- -nbas_rad 14
```