# Glob audit repair — 2026-12-05

`bun audit` reported one moderate finding in `karma > glob@7.2.3`:
[GHSA-c6wh-w8c3-cv3g](https://github.com/advisories/GHSA-c6wh-w8c3-cv3g).
Absolute ignore patterns could be bypassed when the root/cwd contains braces.
The patched release is glob 14.0.6.

## Changes

Replace the scoped glob override with an exact global override to 14.0.6 and
regenerate the Bun lockfile. Karma 6.4.4 and its rimraf 3.0.2 dependency expect
glob 7 APIs, so an override alone is insufficient. Committed-to-source Bun patch
files adapt Karma's file discovery, initialization and completion, and rimraf's
callback/synchronous wildcard expansion to the current API. Karma retains file
timestamps, exclusions, deduplication and preprocessing behavior.

`patchedDependencies` applies these files during installation; include both
`patches/*.patch` files when committing the manifest and lockfile. The new
`test:tooling` command runs in CI after the audit. No finding is suppressed.

## Local verification

Using Bun 1.4.5:

- `bun audit`: no vulnerabilities found, 850 packages checked.
- `bun audit --prod`: no vulnerabilities found, 122 packages checked.
- `bun install --frozen-lockfile`: passes without lockfile changes.
- A separate fresh directory with the manifest, lockfile and patch files passes
  `bun install --frozen-lockfile --ignore-scripts` and all three tooling tests.
  This verifies patch application independently of the existing node_modules.
- Three tooling tests pass: the advisory's brace-path/absolute-ignore scenario
  (async and sync), Karma discovery/exclusion/deduplication/timestamps, and
  rimraf callback/synchronous wildcard cleanup.
- Ten content tests, five route tests and twenty-three UI tests pass.
  Browser tests use isolated headless Chrome.
- `bun run build --configuration production --base-href /` passes.
- `git diff --check` passes.

The build retains Angular/Webpack and Sass deprecation warnings, a TensorFlow
CommonJS warning, and component/initial-bundle size warnings (initial 915.51 kB).
The UI test run also logs webpack-dev-middleware premature-close messages while
all twenty-three assertions/tests complete successfully and the runner exits 0.

These are local results, not a remote CI result. No commit, push or deployment
was performed. Future Karma/rimraf upgrades should reassess whether the patches
and override are still necessary; the tooling tests guard their current behavior.
