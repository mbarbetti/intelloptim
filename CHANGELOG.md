# Changelog

All notable changes to this project are documented in this file. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project
uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html); while the
version is below 1.0, minor releases may contain breaking changes.

## [Unreleased]

## [0.3.0] - 2026-12-18

### Added

- `SASamplerSpec.n_perturbed`: how many parameters one simulated-annealing
  proposal changes. The default, `None`, perturbs all of them as before. With a
  number, only that many parameters (chosen at random) change and the rest keep
  the value of the current point; a chosen integer or stepped parameter always
  moves by at least one step, and a chosen categorical always switches. Without
  it, a search space of many parameters is explored by near-random jumps, and an
  integer step below half a cell rounds to no move at all.

### Changed

- `API_VERSION` is `v3`. The new field is part of the SA spec, so a client on
  this release and a server on an older one no longer agree on the wire format;
  `create_study` raises `IncompatibleServerError` with the `pip install` that
  aligns them. The study id and the config digest of **every** SA study change,
  because the defaults of a spec are part of the hash; a study created before
  this release is a different study from the same spec created now.
- `plot_history` draws the rolling mean in black. It was the same grey as the trial
  points, which made it hard to tell from them.

### Fixed

- The quantum samplers shared one cached initial policy between samplers that
  differ only in a setting such as `init_scale` or `theta_init_std`, when they have
  the same seed and search space: whichever was built first in a process decided
  the starting policy of the others, so a change of such a setting had no effect
  until the process restarted. The cache is now keyed by the whole configuration.
- `Client.server_version` no longer fails when `/version` answers with something
  that is not a version report, for example the dashboard page of a reverse proxy
  that does not forward the route. It logs a warning and skips the version check,
  so `create_study` goes on.

## [0.2.0] - 2026-12-09

### Added

- Reading results: `StudyHandle.trials`, `iter_trials`, `to_records` and
  `importance`, and the read-only `StudyResults` view (also the base of
  `StudyHandle`), reached for studies shared with you through
  `Client.shared_studies` and `Client.study_results`. Records carry the latest
  value of each trial only.
- `Client.server_version`, and a protocol check in `create_study` that raises
  `IncompatibleServerError` on a different `API_VERSION`. The error, and the
  warning for a server on an older release, say which `pip install` aligns the
  SDK with the server; a server on a newer release gets an info record.
- Plots of a study (`plot_history`, `plot_importance`, `plot_scatter`,
  `plot_distribution`) behind the new `plot` extra, and `intelloptim.analysis`
  with the calculations behind them. The plots take `color`, `cmap`, `size` and
  `bins`, and `plot_distribution` and `analysis.robust_bins` take the
  `quantile_range` of the robust bin strategy (default `(0.2, 0.8)`, as in the
  dashboard).
- A plotting guide in the documentation, with the figures of every plot and how
  to personalize them (`scripts/generate_plot_images.py` rebuilds the images).
- Errors `ResultsRateLimitError` and `TrialHistoryTooLargeError`.
- `ErrorCode`, the enum of the machine-readable codes an error response can
  carry (`study_limit_exceeded`, `quota_exceeded`). The client ignores a code it
  does not know.
- `AuditEvent` and `AuditOutcome`, enums of the audit event names and outcomes,
  accepted by `audit.emit`.
- Wire models `TrialRecord`, `ImportanceResponse`, `VersionResponse` and
  `SharedStudySummary`.
- Audit events for study sharing: `study.share.added`, `study.share.removed`,
  `study.share.group` and `study.share.refused`. `study.access_denied` now also
  reports the actions `results`, `contribute` and `manage`.

### Changed

- The minimum versions of the dependencies are tested: CI runs the suite with every
  runtime dependency at its lower bound (`nox -s lowest`). The bounds are now
  `numpy>=2.0`, `optuna>=5.0`, `qiskit>=2.0` and `scipy>=1.13` (the first release
  that supports NumPy 2), `torch>=2.3` and `qiskit-ibm-runtime>=0.45`; the new
  `plot` extra needs `matplotlib>=3.9`. The bounds of `torch` and
  `qiskit-ibm-runtime` are derived, not run in CI.
- `API_VERSION` is now `v2`: a client and a server must run releases that
  speak the same protocol. Requests carry `X-Intelloptim-Client-Version`.
- Describe intelloptim consistently as server-orchestrated, data-driven
  optimization with classical and quantum samplers.

### Fixed

- `Client.create_study` no longer refuses to join a study that already exists when
  the caller is at the active-study cap: the server now decides, and only a study
  it would have to create is refused. `StudyLimitExceededError` is raised from the
  server's `403` answer instead of from a check made before the request.
- Map rate-limited ``should_prune`` responses to ``PruneRateLimitError`` and
  surface the server's ``Retry-After`` delay to SDK callers.
- Audit records for token events (`token.issued`, `token.revoked`,
  `token.deleted`) lost their token prefix and name to log redaction, because
  the field names contained `token`. The fields are now `key_prefix` and
  `key_name`.

## [0.1.1] - 2026-11-02

### Added

- Sphinx and Read the Docs configuration for a public guide and API reference,
  built with warnings treated as errors, a package metadata documentation URL,
  and a README build-status badge.
- Documentation guides reorganised and expanded: the origin of the project,
  installation, the Optuna ask/tell model with enqueue, sampling and pruning,
  authentication, running on a SLURM cluster and extending with plugins. The API
  reference now lists only what a user touches and separates the Optuna,
  built-in and quantum samplers.
- Test coverage: the test sessions measure it (`coverage.xml`), CI uploads it to
  Codecov, and the README shows the coverage badge.

### Fixed

- Encode opaque study and trial identifiers as URL path segments, close the
  evaluator HTTP client, avoid collisions when importing same-named objective
  files, and reject invalid `optimize(n_trials=...)` values.

### Security

- Reject unsafe local token files, including symlinks and files accessible by
  group or other users, and redact sensitive fields from structured logging.
- Add CodeQL static analysis and PR dependency review.

## [0.1.0] - 2026-10-30

First public release.

### Added

- Client SDK in `intelloptim.client` (`Client`, `StudyHandle`, `Trial`,
  `TrialState` and the `errors` module) for an intelloptim server: ask/tell,
  enqueue, early stopping with `Trial.report` and `Trial.should_prune`
  (`TrialPruned` ends a pruned trial). `intelloptim.client` and
  `intelloptim.algorithms` are loaded on first access, so `import intelloptim`
  stays light.
- Declarative search spaces (`intelloptim.params`) with float, int and
  categorical parameters.
- Sampler and pruner specifications backed by Optuna (Random, TPE, GP, NSGA-II,
  QMC; Median, Percentile, Threshold, Nop) and the built-in samplers SA and OWG.
- Quantum policy samplers (Gaussian and mixture variants) with a simulated
  version and a hardware version, an executor plugin mechanism
  (`intelloptim.quantum_executors`) and an IBM Runtime executor.
- `intelloptim-worker evaluator` command, which runs an objective registered with
  `@intopt.objective` against a server, for example as a SLURM array job. Each
  worker sends its worker and site ids (`StudyHandle.optimize(...,
  worker_id=...)`), derived from the SLURM environment.
- Optional extras: `gp`, `qmc`, `quantum`, `quantum-ibm`, `samplers`.

[Unreleased]: https://github.com/mbarbetti/intelloptim/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/mbarbetti/intelloptim/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/mbarbetti/intelloptim/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/mbarbetti/intelloptim/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/mbarbetti/intelloptim/releases/tag/v0.1.0
