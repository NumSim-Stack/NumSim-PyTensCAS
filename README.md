# NumSim-PyTensCAS

Python bindings (`numsim_tenscas`) for the
[TensCAS](https://github.com/NumSim-Stack/NumSim-TensCAS) symbolic algebra library.

## Build from source

Needs Python 3.10 or newer, CMake 3.25 or newer and a C++23 compiler.

TensCAS is a git submodule in `extern/tenscas`, so clone with submodules:

```sh
git clone --recurse-submodules https://github.com/NumSim-Stack/NumSim-PyTensCAS.git
cd NumSim-PyTensCAS
pip install -e ".[test]"
pytest
```

In an existing checkout, fetch the submodule with `git submodule update --init`.
Run it again after a pull or branch switch that moves the TensCAS pin.

## Moving the TensCAS pin

The submodule commit is the only place that records the TensCAS version.

```sh
git -C extern/tenscas fetch --tags origin
git -C extern/tenscas checkout <commit or tag>
git add extern/tenscas
git commit
```

## Building against a local TensCAS checkout

To use another source tree instead of the submodule, give its absolute path:

```sh
NUMSIM_TENSCAS_SOURCE_DIR="$PWD/../NumSim-TensCAS" pip install -e ".[test]"
```
