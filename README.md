Prokyon is a free and open-source library for on-the-fly machine learning of interatomic potentials from ab initio simulations.
It currently includes our xFLARE model (a highly optimized and extended implementation of the [FLARE](https://github.com/mir-group/flare) model),
based on atomic cluster expansion (ACE) descriptors and sparse Gaussian process regression.

## Installation

### CMake

Configure (Release build of the libraries `libprokyon_omp.so` and `libprokyon_omp.a`)
```bash
cmake -S . -B build
```

Configure with the stand-alone executable `prokyon.omp` (see below)
```bash
cmake -S . -B build -DBUILD_EXECUTABLES=ON
```

Configure with tests
```bash
cmake -S . -B build -DBUILD_TESTS=ON
```

Build
```bash
cmake --build build -j 4
```

Install to a custom location (default = the source tree: the libraries to `lib/`, the executables to `bin/`,
and with a library build the interface header `pk_interface.h` to `include/`)
```bash
cmake --install build --prefix /your-custom-path/
```

Options (`-D<option>=ON` or `OFF`)

| Option | Default | Builds |
|---|---|---|
| `BUILD_OMP` | ON | the OpenMP variant: `prokyon.omp`, `libprokyon_omp` |
| `BUILD_SERIAL` | OFF | the serial variant, without OpenMP and BLAS: `prokyon`, `libprokyon` |
| `BUILD_EXECUTABLES` | OFF | the executables of the chosen variants |
| `BUILD_SHARED_LIB` | ON | the shared libraries (`.so`) of the chosen variants |
| `BUILD_STATIC_LIB` | ON | the static libraries (`.a`) of the chosen variants |
| `BUILD_TESTS` | OFF | the unit tests |
| `USE_MARCH_NATIVE` | ON | the OpenMP variant and the tests with `-march=native` |

`-DCMAKE_BUILD_TYPE=Debug` gives a debug build (still optimized, with `-g` and assertions).

A host program includes `pk_interface.h` with `-I<prefix>/include`; the header is C++ only, so C and Fortran
hosts declare the interface functions themselves.

A program that links `libprokyon_omp.a` also needs `-fopenmp`, the BLAS/LAPACK libraries CMake found, and `-ldl`
(`libprokyon.a` needs only `-ldl`). If it is linked with a C or Fortran compiler, it also needs `-lstdc++`.

Run the tests
```bash
ctest --test-dir build [--output-on-failure]
```

### make

```bash
make release
```

## Running the stand-alone executable

Besides the library, Prokyon can build a stand-alone executable (CMake option `-DBUILD_EXECUTABLES=ON`) that replays
existing trajectories through the on-the-fly learning loop. It can be used for:

- testing Prokyon by building a model from existing position and force trajectories;
- selecting a diverse subset of all the frames from the provided trajectories: the frames that become reference steps
  are written to `structures.xyz` when `write_archive = true`.

The executable takes no command line arguments. It reads its settings from `input.inp` in the current working directory,
so run it from the directory that holds `input.inp`:

```bash
/path/to/prokyon.omp
```

An example input file, with each setting and its default value explained, is given in
[`docs/configs/input.inp`](docs/configs/input.inp).