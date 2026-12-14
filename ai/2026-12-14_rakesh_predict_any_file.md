# Rakesh: predict on any file

## Provenance

The handoff says `src/keyword_router.py` and `src/baseline.py` were drafted with Claude Code in Dhairya's session. The exact prompts, response export, and model identifier were not included, so they are not reconstructed here.

## Changes reviewed and used

- `keyword_router.py` accepts optional `--data` and `--out` paths while retaining validation input and output defaults.
- `baseline.py --predict` loads the saved TF-IDF model, logistic regression model, queue matrix, and baseline thresholds, then writes frozen-test and field A/B predictions without training or scoring.
- `ablation.py` contains the T11 to T14 experiments for DEC-003.

## Verification

Ran the keyword router with defaults and on both field files, ran `baseline.py --predict`, and scored field A predictions for both systems with `client/accept.py score`. The keyword router wrote the requested files; the baseline wrote predictions for 3,380 frozen-test rows, 360 field A rows, and 30 field B rows. Field A costs were Rs 151,078 for the keyword router and Rs 36,544 for the baseline, matching the handoff.
