# operantkit-contingency-core

The [contingency-rs](https://github.com/OperantKit/contingency-rs) reinforcement schedule engine as a Python extension module, `contingency_core`.

This package is the engine of [contingency-py](https://github.com/OperantKit/contingency-py), which depends on it. Install that package instead, and use its schedule classes:

```bash
pip install operantkit-contingency-py
```

There are wheels for Linux x86_64 and aarch64 (manylinux2014), macOS x86_64 and arm64, and Windows x86_64, for Python 3.11 and newer. On another platform pip builds the source distribution, which needs a Rust toolchain and access to GitHub.
