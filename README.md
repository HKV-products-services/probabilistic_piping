# Probabilistic piping

Probabilistic piping calculations for a fixed water level or a water level series (timedep), built on [OpenTURNS](http://openturns.github.io) and [Numba](https://numba.pydata.org). Developed by HKV, licensed GPL-3.0-or-later.

## Installation

Requires Python 3.12 or newer:

```bash
pip install probabilistic_piping
```

The first timedep calculation takes a few seconds longer while Numba compiles. See the [documentation](https://hkv-products-services.github.io/probabilistic_piping) for examples and the API reference.

## Development

Install [Pixi](https://pixi.sh/latest/), then run from the repository root:

```bash
pixi install                # set up the environment
pixi run install            # install the pre-commit hook
pixi run pytest             # run the tests
pixi run -e py312 pytest    # run the tests on one Python version (py312 to py315)
```

Dependabot only updates the GitHub Actions, because it does not support Pixi. Update the Python packages with `pixi update` and commit `pixi.lock`. To raise a version limit in `pyproject.toml`, change it, run `pixi update <package>`, and check the tests and the docs build (`pixi run quarto-render`).
