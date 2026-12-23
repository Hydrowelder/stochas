---
hide:
  - navigation
#   - toc
---

<style>
  .md-typeset h1,
  .md-content__button {
    display: none;
  }
  a.badge-link::after {
    content: none !important;
  }
</style>

<p align="center" class="splash">
    <img alt="Stochas" src="assets/read_me_banner.svg" style="width: 100%">
</p>

# stochas: Smart Data Orchestration

<p align="center">
  <a href="https://pypi.org/project/stochas" class="badge-link" style="text-decoration:none;">
    <img class="off-glb" src="https://img.shields.io/pypi/v/stochas.svg?cacheSeconds=300" alt="PyPI version">
  </a>
  <a href="https://pypi.org/project/stochas" class="badge-link" style="text-decoration:none;">
    <img class="off-glb" src="https://img.shields.io/pypi/pyversions/stochas.svg?cacheSeconds=86400" alt="Python versions">
  </a>
  <a href="https://github.com/Hydrowelder/stochas/actions/workflows/workflow.yml" class="badge-link" style="text-decoration:none;">
    <img class="off-glb" src="https://github.com/Hydrowelder/stochas/actions/workflows/workflow.yml/badge.svg?branch=main" alt="Tests & Release Status">
  </a>
  <a href="https://github.com/Hydrowelder/stochas/actions/workflows/workflow.yml" class="badge-link" style="text-decoration:none;">
    <img class="off-glb" src="assets/coverage-badge.svg" alt="Coverage">
  </a>
  <a href="https://github.com/astral-sh/uv" class="badge-link" style="text-decoration:none;">
    <img class="off-glb" src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json" alt="uv">
  </a>
  <a href="https://github.com/astral-sh/ruff" class="badge-link" style="text-decoration:none;">
    <img class="off-glb" src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json" alt="Ruff">
  </a>
  <a href="https://github.com/astral-sh/ty" class="badge-link" style="text-decoration:none;">
    <img class="off-glb" src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ty/main/assets/badge/v0.json" alt="ty">
  </a>
  <a href="https://docs.pydantic.dev/latest" class="badge-link" style="text-decoration:none;">
    <img class="off-glb" src="https://img.shields.io/badge/Pydantic-v2-FF43A1?logo=pydantic&logoColor=white" alt="Pydantic v2">
  </a>
  <a href="https://opensource.org/licenses/Apache-2.0" class="badge-link" style="text-decoration:none;">
    <img class="off-glb" src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License">
  </a>
  <a href="https://hydrowelder.github.io/stochas" class="badge-link" style="text-decoration:none;">
    <img class="off-glb" src="https://img.shields.io/badge/docs-GitHub_Pages-blue.svg" alt="Documentation">
  </a>
  <a href="https://github.com/Hydrowelder/stochas/discussions" class="badge-link" style="text-decoration:none;">
    <img class="off-glb" src="https://img.shields.io/badge/discussions-GitHub-blue?logo=github&logoColor=white" alt="GitHub Discussions">
  </a>
  <a href="https://pepy.tech/projects/stochas" class="badge-link" style="text-decoration:none;">
    <img class="off-glb" src="https://static.pepy.tech/personalized-badge/stochas?period=monthly&units=INTERNATIONAL_SYSTEM&left_color=GREY&right_color=BLUE&left_text=downloads%2Fmonth" alt="PyPI Downloads">
  </a>
</p>

`stochas` is a Python framework built to handle the complexity of **Monte Carlo simulations**, **parametric studies**, and **probabilistic modeling**.

It provides a robust bridge between abstract statistical rules and concrete simulation data, ensuring your experiments are repeatable, traceable, and easy to manage.

---

## Installation

Install the package via your preferred manager:

=== "`uv`"

    ``` bash linenums="0"
    uv add stochas
    ```

=== "`pip`"

    ``` bash linenums="0"
    pip install stochas
    ```

---

## Core Features

- **Salted Seeding**: Combines Global Seeds, Parameter Names, and Trial Numbers for unique but deterministic draws.
- **Numeric Mixins**: Use your data containers directly in math operations (`container * 5.0`) without manually extracting values.
- **Nominal Support**: Easily toggle between "Perfect World" (Trial 0) and "Probabilistic World" (Monte Carlo) results.
- **Pydantic Foundation**: Every component is a Pydantic model, providing out-of-the-box validation and effortless JSON serialization.
- **Unit System**: Declare SI, IPS, FPS, or a custom unit system once and tag distributions with `unit=u.inch`, sampling paths convert values automatically so your input data stays in familiar units while the simulation receives physically consistent numbers.

---

## Why use `stochas`?

Managing hundreds of simulation trials can quickly become a mess of manual seeds and inconsistent data. `stochas` solves this by providing:

- **Repeatable Randomness**: Our "Salted Seed" logic ensures that any specific trial can be perfectly recreated, even years later, by tying randomness to simple to set and store values.
- **Smart Containers**: `NamedValue` objects behave like numbers or arrays but protect your data from accidental overwrites using a state-machine logic.
- **Physics-Ready Distributions**: A wide range of built-in distributions (Normal, Truncated Normal, Log-Normal, etc.) that handle their own random number generators internally.
- **Automatic Unit Conversion**: Attach a `UnitDescriptor` to any distribution or design variable and let `StochasBase` multiply the conversion factor at sampling time (without manual scaling in generator code).
- **Serialized Registries**: Automatically track exactly which "rules" (`Distributions`) and "results" (`NamedValues`) were used in every trial for easy export to JSON or databases.
