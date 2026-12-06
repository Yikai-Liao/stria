# Contributing to vectab

## Validation

Keep tests focused on public contracts, safety/ownership invariants, and boundary conditions. Run `bun run --silent tools check` alongside the affected language test suite before committing.

## Performance changes

Pull-request performance acceptance is governed by paired A/B benchmarks (`time_ratio = T_current / T_baseline`) outside the 99% exact binomial ±5% deadzone, paired with per-language Core Engine Production SLOC accounting.

## Commit messages

Use [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/) (`feat`, `fix`, `perf`, `refactor`, `docs`, `test`, `ci`, `build`) and sign off every commit (`git commit -s`).
