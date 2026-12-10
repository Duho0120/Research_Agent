# Publication validation (2026-12-10)

This is a publication of the existing development state, not a claim that every test passes.

- Application broad test attempt: 228 passed; stopped after five failures.
  Three mismatches (manual submission status/name and default model expectation) also reproduce in the original development checkout.
  Two CLI start tests pass in the original checkout but fail in the data-free snapshot; they are sensitive to local setup/fixture isolation.
- Latest-feature focused suite: 114 passed after configuring the Knowledge checkout and its local virtual environment; the result-bridge integration test passed on rerun.
- Isolated pipeline/constellation preview: 10 tests passed.
- Knowledge broad suite: 710 passed, 2 skipped, 5 failed; stopped at the configured failure limit.
  Failures concern PDF acquisition/classification handoff and screening-value fixtures.
  They are retained and documented rather than hidden or treated as verified end-to-end paper retrieval.
- No paid live-model evaluation or AWS deployment is part of this publication.

Before upload, public paths were selected explicitly. Credential files, personal datasets, user experiments,
chat/session databases, stored papers, knowledge databases and generated artifacts were excluded.
The selected source was scanned for common API-key/token/private-key/webhook patterns and compared in memory
against locally saved credential values, with no matching local credentials found. Remaining candidates were
reviewed as documentation placeholders, test URLs/addresses, or a numeric constant in vendored D3.
This scan is a source-publication check; it does not rewrite already published historical commits.
