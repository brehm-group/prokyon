Prokyon is a free and open-source library for on-the-fly machine learning of interatomic potentials from ab initio simulations.
It currently includes an optimized implementation of the [FLARE](https://github.com/mir-group/flare) model based on atomic
cluster expansion (ACE) and sparse Gaussian process regression.

## Installation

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

## Running the stand-alone executable

Besides the library, Prokyon builds a stand-alone executable that replays existing trajectories through the on-the-fly
learning loop. It can be used for:

- testing Prokyon by building a model from existing position and force trajectories;
- selecting a diverse subset of all the frames from the provided trajectories: the frames that become reference steps
  are written to `structures.xyz` when `write_archive = true`.

The executable takes no command line arguments. It reads its settings from `input.inp` in the current working directory,
so run it from the directory that holds `input.inp`:

```bash
cd my_run/            # contains input.inp and the trajectory files
/path/to/prokyon.omp
```

An example input file, with each setting and its default value explained, is given in
[`docs/configs/input.inp`](docs/configs/input.inp).