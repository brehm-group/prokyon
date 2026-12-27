<div align="center">

<img src="docs/source/_static/images/logo-readme.svg" alt="Prokyon" width="200">

**On-the-fly machine learning of interatomic potentials**

[![Latest release](https://img.shields.io/github/v/release/brehm-group/prokyon?color=6C4798)](https://github.com/brehm-group/prokyon/releases)
[![Documentation](https://img.shields.io/badge/docs-online-43A199)](https://brehm-group.github.io/prokyon/)
[![License: MIT](https://img.shields.io/badge/license-MIT-6C4798)](LICENSE)
![C++17](https://img.shields.io/badge/C%2B%2B-17-6C4798)
![Interface: C, C++, Fortran](https://img.shields.io/badge/interface-C%20%7C%20C%2B%2B%20%7C%20Fortran-43A199)
<!-- [![Docs build status](https://github.com/brehm-group/prokyon/actions/workflows/sphinx.yml/badge.svg?branch=main)](https://github.com/brehm-group/prokyon/actions/workflows/sphinx.yml) -->

</div>

Prokyon is a free and open-source C++ library for on-the-fly machine learning of interatomic potentials. It runs
inside an existing atomistic simulation program, the *host*, such as CP2K. While the host runs an *ab initio* molecular
dynamics simulation, Prokyon learns a potential from the reference forces and energies. Once the potential is reliable,
it replaces most of the expensive reference calculations.

## Features

- **On-the-fly learning:** in each step, the model's own uncertainty decides whether to predict or to request a
  reference calculation.
- **xFLARE model:** a highly optimized and extended implementation of [FLARE](https://github.com/mir-group/flare),
  with atomic cluster expansion (ACE) descriptors and sparse Gaussian process regression.
- **Plain C interface** for host programs in C, C++ and Fortran.
- **Stand-alone executable** that replays existing trajectories without a host program, useful for model parameter
  tuning and diverse subset sampling.
- **Few dependencies:** Eigen and L-BFGS-B are bundled; OpenBLAS (or another BLAS with LAPACK) speeds up the large
  matrix operations.

## Quick start

You need a C++17 compiler (GCC or Clang) with OpenMP, and CMake 3.18 or newer.

```bash
cmake -S . -B build
cmake --build build -j 4
cmake --install build --prefix /your/install/path
```

This builds and installs `libprokyon_omp` (shared and static), the header `pk_interface.h`, a CMake package, and the Fortran module
`prokyon` if a Fortran compiler is found. The most common options:

| Option | Default | Effect |
|---|---|---|
| `-DBUILD_EXECUTABLES=ON` | OFF | Builds the stand-alone executable `prokyon.omp`. |
| `-DBUILD_TESTS=ON` | OFF | Builds the unit tests; run them with `ctest --test-dir build`. |
| `-DUSE_MARCH_NATIVE=OFF` | ON | Builds for generic CPUs, not only the build machine's type. |

The [installation guide](https://brehm-group.github.io/prokyon/installation.html) describes all options and how to link Prokyon into a host program.

## Usage

### Inside a host program

The host links the Prokyon library and calls its C interface in every simulation step. The
[host interface guide](https://brehm-group.github.io/prokyon/interface/index.html) describes the call sequence, conventions, parameters and every
interface function, and has complete example drivers in C++ and Fortran.

### Stand-alone executable

`prokyon.omp` replays existing position and force trajectories through the same learning loop. Use it to test settings,
or to select a diverse subset of frames from a trajectory. It takes no command-line arguments and reads `input.inp` from
the current directory:

```bash
/path/to/prokyon.omp
```

[`docs/configs/input.inp`](docs/configs/input.inp) lists every setting with its default value and meaning.

## Documentation

The [documentation](https://brehm-group.github.io/prokyon/) covers installation, the input file, the host interface with a full API
reference, and an interactive radial basis visualizer.

## Citation

If you use Prokyon in your research, please cite:

```bibtex
@software{prokyon2026,
  author = {Shayestehpour, Omid
    and Elgabarty, Hossam
    and Schade, Robert
    and Dressler, Christian
    and Brehm, Martin},
  title = {Prokyon: on-the-fly machine learning of interatomic potentials},
  year = {2026},
  url = {https://github.com/brehm-group/prokyon}
}
```

## License

It is released under the [MIT license](LICENSE). Bundled libraries keep their own licenses: Eigen (MPL 2.0) and
L-BFGS-B-C (BSD 3-clause).
