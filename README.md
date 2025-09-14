This is our on-the-fly machine learning library Prokyon.

## Installation

> [!NOTE]
> Besides Eigen3 (which is included in a subfolder), the library is self-contained and no external dependencies are required.

### make

1. Type:

```bash
make release
```

## Command line arguments of the resulting executable

The first three arguments are required, all the others are optional and have reasonable default values:

```
  -postrj <string>      Specify the file name of the position XYZ trajectory
  -frctrj <string>      Specify the file name of the force XYZ trajectory
  -cell <real>          Specify the cubic cell vector in Angstrom

  -nsteps <integer>     How many frames to use from the input trajectory (default: -1 = all)
  -nstride <integer>    Use every n-th frame from the input trajectory (default: 1 = all)
  -test <integer>       How many frames to use for validation (default: 10)

  -nbas_rad <integer>   Number of radial basis functions to use (default: 12)
  -nbas_ang <integer>   Specify the L_max for the angular basis (default: 3)
  -kernel_sig <real>    Specify the kernel Sigma value (default: 2.0)
  -kernel_pow <integer> Specify the kernel exponent (1 or 2, default: 2)
  -cutoff <real>        Specify the cutoff radius in Angstrom (default: 3.7)
  -noise_e <real>       Specify the energy noise in kJ mol^-1 atom^-1 (default: 0.5)
  -noise_f <real>       Specify the force noise in kJ mol^-1 angstrom^-1 (default: 0.5)

  -custom_cutoff ...    Specify name of custom cutoff function, followed by hyperparameters, then "--".
                          (available: quadratic, hard, cosine, polynomial, power)
  -custom_radial ...    Specify name of custom radial basis, followed by hyperparameters, then "--".
                          (available: chebyshev, weighted_chebyshev, equispaced_gaussians, weighted_positive_chebyshev,
                                      positive_chebyshev, bessel, fourier_quarter, fourier_half, fourier)

  -threshold <real>     Threshold for uncertain environments (default: 0 = all)
  -nenvs <integer>      Add only the up to n most uncertain environments per frame (default: 0 = all)
  -stage2 <integer>     Start using threshold only after n full frames (default: 0 = off)
```

