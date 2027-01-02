# operantkit-contingency-core

The [contingency-rs](https://github.com/OperantKit/contingency-rs) reinforcement schedule engine as a Python extension module, `contingency_core`.

This package is the engine of [contingency-py](https://github.com/OperantKit/contingency-py), which depends on it. Install that package instead, and use its schedule classes:

```bash
pip install operantkit-contingency-py
```

There are wheels for Linux x86_64 and aarch64 (manylinux2014), macOS x86_64 and arm64, and Windows x86_64, for Python 3.11 and newer. On another platform pip builds the source distribution, which needs a Rust toolchain and access to GitHub.

The package has a type stub, so editors and type checkers know the names, parameters and types of `contingency_core`. The docstrings in it link to the lines of contingency-rs that the wheel is built from: "Go to Definition" on `contingency_core.from_spec` opens a list of the functions that decide each type of schedule.
