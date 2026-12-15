# Contributing to bvar

## 1. Set up your fork

Fork the repository on GitHub, then clone your fork:

```bash
git clone https://github.com/<your-github-user>/bvar.git
cd bvar
```

Git names your fork `origin`; this command names the main repository `upstream`, so you can fetch updates from it:

```bash
git remote add upstream https://github.com/bank-of-england/bvar.git
```

Install the package with development dependencies in editable mode:

```bash
pip install -e ".[dev]"
```

Install the pre-commit hooks:

```bash
pre-commit install
pre-commit install --hook-type commit-msg
```

The hooks run:

- Conventional Commit message checks for Release Please
- Ruff linting, with automatic fixes where possible
- Ruff formatting
- API documentation generation in `docs/api.md`
- Notebook documentation generation
- Repository-wide NumPy docstring checks with `pydoclint --style=numpy .`
- A Zensical documentation build
- The full pytest suite

To run the same checks without making a commit:

```bash
pre-commit run --all-files
```

When the public API changes, update its exports and docstrings; the hooks generate `docs/api.md` from them.

## 2. Code

Start each change on a fresh branch from `upstream/main`.

Use branch names such as `feature/<issue>`, `fix/<issue>`, and `docs/<topic>`. Use [Conventional Commits](https://www.conventionalcommits.org/) for commit subjects; `fix:`, `feat:`, `deps:`, `docs:`, and `chore:` are the usual types.

Fetch the latest `main` and create your branch:

```bash
git fetch upstream
git switch -c fix/123-short-description upstream/main
```

When the change is ready, add or update its tests and run:

```bash
pre-commit run --all-files
```

After committing the changes, push the branch to your fork:

```bash
git push -u origin fix/123-short-description
```

Open a PR to `upstream/main` with a Conventional Commit title. Maintainers squash topic PRs after review.

## 3. Submit a pull request

Opening a pull request to `main` starts two workflows:

- **Package quality** builds the package and checks the code, documentation, and tests; it must pass before the pull request can merge.
- **Ecosystem** checks compatibility with the OPERA ecosystem packages; this check is optional.

## 4. How changes reach a release

After changes merge into `main`, Release Please opens or updates the release PR with the version and `CHANGELOG.md` updates. To override the default patch bump, include `Release-As: x.y.z` in a commit footer that reaches `main`.

Publishing the GitHub Release starts the PyPI and documentation workflows. After PyPI publication succeeds, another workflow updates the `bvar` pin in `opera-eco`.

### The whole workflow

```text
------ Installation
-> fork and clone the repository
-> add the main repository as upstream
-> pip install -e ".[dev]"
-> pre-commit install

------ Development
-> branch from upstream/main
-> develop and test
-> push the branch to your fork
-> open a PR from your fork to main
-> package-quality and ecosystem run
-> review and squash the topic PR into main

------ Release
-> Release Please opens and auto-merges a release PR
-> GitHub creates the version tag and release
-> documentation deploys to GitHub Pages
-> publish-pypi publishes the package
-> update-ecosystem updates the bvar pin in opera-eco
```

### Workflow summaries

- **Package quality** requires a Conventional Commit title for the PR and a Conventional Commit message for each non-merge commit. Editing the PR title reruns the check. It also checks code and documentation and runs tests against the built wheel with branch coverage. Open the run's **Summary** page in GitHub Actions to see coverage by file and the overall percentage.
- **Ecosystem** runs the OPERA ecosystem contract and pipeline tests for pull requests to `main`, except Release Please pull requests.
- **Release Please** runs after changes reach `main`, then opens or updates the release pull request and enables auto-merge when appropriate.
- **Publish to PyPI** builds and publishes the package after a release, then starts the ecosystem pin update.
- **Deploy documentation** builds and deploys the documentation to GitHub Pages after a release.
- **Update opera-eco pin** updates the pinned package version and generated APIs, then opens or updates an auto-merged pull request in `opera-eco`.
