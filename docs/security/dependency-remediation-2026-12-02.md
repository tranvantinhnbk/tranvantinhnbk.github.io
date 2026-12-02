# Dependency audit repair — 2026-12-02

Commit `9866566` failed [GitHub Actions run 46677640447](https://github.com/tranvantinhnbk/tranvantinhnbk.github.io/actions/runs/46677640447) at **Audit locked dependencies**, before content tests, browser tests, and the build. Reproducing with Bun 1.4.5 returned 27 advisory records: 2 critical, 22 high, and 3 moderate. Affected packages were cross-spawn, http-proxy-middleware, tar, terser, and websocket-driver.

## Final changes

- Coordinate Angular framework/compiler/Material/CDK 22.3.2 with CLI/build tooling 22.3.0 and TypeScript 6.0.3. Angular 21's latest CLI still pinned the vulnerable pacote/archive chain; Angular 22 removes it. The final lockfile contains no tar, pacote, node-gyp, or websocket-driver package entry.
- Override the pinned proxy dependency to http-proxy-middleware 4.2.2 and Terser to 5.51.4. Retain existing unrelated overrides. The proxy patch addresses [GHSA-hvp5-3mrg-q5hg](https://github.com/advisories/GHSA-hvp5-3mrg-q5hg); the Terser patch addresses [GHSA-6jpm-p5cq-9q44](https://github.com/advisories/GHSA-6jpm-p5cq-9q44).
- Remove TypeScript's deprecated `baseUrl` option and replace the two affected `src/app/...` imports with equivalent relative imports.
- Explicitly set project components to `ChangeDetectionStrategy.Eager`, preserving their pre-upgrade behavior. Angular 22 defaults to OnPush; regression tests exposed stale fetch/retry views without this migration. Keep the existing zone-based bootstrap.

A tar 8 override was tried and rejected: a targeted pacote extraction smoke check failed because tar 8 uses Web Streams while the old consumer expects Node streams. That override is **not** in the final changes. No audit finding is suppressed and no security check is removed.

## Validation and limits

The final full audit returned no known vulnerabilities across 850 checked packages; production audit returned none across 122. `bun install --frozen-lockfile` passes unchanged. See [audit evidence and lockfile hash](dependency-audit-2026-12-02.json). Counts describe registry data at this audit time, not a guarantee against future advisories.

Nine content tests, five URL compatibility tests, and twenty-one isolated Chrome reader tests pass. The exact CI production build command passes: `bun run build --configuration production --base-href /`. Browser tests cover route preservation, reader retry/stale responses, real generated math, and phone/tablet/laptop frames. Existing framework deprecation, Sass, CommonJS, and style/bundle warnings remain; the initial bundle is approximately 915 KB (previously 875 KB). No budgets were increased. Physical-device and full manual legacy-feature audits were not performed.

The workflow, route definitions, article content, profile facts/assets, and manual-only deployment policy are unchanged. Remote CI has not been rerun: these are local fixes, not a claim that the existing failed GitHub run is green. No commit, push, or deployment is included. The unrelated geometric preview and design-brief changes already in the workspace are preserved separately.

A fresh Angular 22 loopback development server compiled successfully. A browser-style direct request to the Isomorphisms lesson returned HTTP 200, and isolated headless Chrome rendered the heading and codomain explanation. The temporary test server on port 4310 was stopped after verification; the existing preview server was not stopped.
