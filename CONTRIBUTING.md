# Contributing

SleepCoT and SleepSQA are a joint project by Mingzhi Chen and Jierui Qu. The two code folders reflect the source handoff: model and rule tools in `sleepcot/`, benchmark and comparison models in `sleepsqa/`.

## Small changes, clear reviews

1. Create a branch for one coherent change.
2. Keep scientific settings and data-split changes explicit in the pull request.
3. Run `python tools/smoke_check.py --rules-only`; use the full check for model changes.
4. Describe the change and what was actually run in a short pull request.
5. Have the other contributor review interface or experimental changes before merging.

Use ordinary descriptive commit messages such as `Add benchmark builders` or `Document training setup`. Repository access is managed by the repository owner; each collaborator submits their own contribution.

## Benchmark integration

- Add benchmark modules under `sleepsqa/` and confirm imports for `score`, `build_sqa`, and `neurolm`.
- Document tokenizer identity and preparation, dataset access, preprocessing, split construction, and required versions.
- Check a small prepared example end to end before launching full training.
- Keep raw recordings, tokenizer files, credentials, and large checkpoints outside Git.
- Agree on a reuse license before adding a license file.

A successful lightweight check covers code behavior on synthetic input. Results reported in the paper are associated with the original full experiments and their evaluation protocol.
