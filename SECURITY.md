# Security Policy

## Reporting a vulnerability

Please do not report a vulnerability in a public issue or discussion. Report it privately through [GitHub's private vulnerability reporting](https://github.com/Hydrowelder/stochas/security/advisories/new) for this repository, with the version of stochas you used, what you found, and the steps to reproduce it.

A fix is released as a new version, and its changelog entry says it is a security fix.

## Supported versions

Only the latest release on [PyPI](https://pypi.org/project/stochas/) receives security fixes.

## What is in scope

stochas is a library with no server of its own, so the areas where a report matters most are the ones that handle input it did not write:

- Building values, distributions and designs from dictionaries or JSON, where a crafted input should never be able to run code. Pickled stochas objects, which are how values are passed between worker processes, should only be loaded from a source you trust, as with any pickle.
- Parsing unit and expression strings, where a crafted string should never be able to run code or read files.
- Writing result tables and files, where a crafted name should never be able to write outside the folder it was given.

A vulnerability in a dependency, such as NumPy, SciPy or Pydantic, is best reported to that project. Please tell us as well if stochas's use of it makes the problem worse.
