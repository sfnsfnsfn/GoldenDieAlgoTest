# Repository Guidelines

## Project Structure & Module Organization

- Root Python scripts cover Die alignment (`align_all.py`), Golden reference generation (`golden_stack.py`, `golden_neighborhood.py`), bias correction (`golden_bias_corrected.py`), and histogram export (`export_die_histograms.py`).
- `aoi_experiment/` implements V2 defect detection. `aoi_v3/` adds geometric envelopes, background statistics, and synthetic validation while reusing the V2 baseline. Each package README documents its experiment workflow.
- Coordinate folders such as `0_6/` hold raw Die TIFFs. `img_all/` holds aligned TIFFs, and `detect_test/` holds inspection inputs. `results_*` and dated `AOI_*` directories contain experiment outputs.

## Development Commands

Run from the repository root with Python, NumPy, OpenCV (`opencv-python`), and Pillow. On the documented Windows setup, set `$aoiPython` to `D:/ProgramData/miniconda3/python.exe`.

```powershell
& $aoiPython -m unittest discover -v
& $aoiPython golden_neighborhood.py --input img_all --output results_neighborhood_rerun
& $aoiPython -m aoi_experiment.run --strict-v2 --output AOI_V2_Strict_rerun
& $aoiPython -m aoi_experiment.verify AOI_V2_Strict_rerun
```

These commands run the unit suite, build a neighborhood Golden reference, run strict V2 inspection, and verify its output. Use fresh output directories. `align_all.py` writes directly to `img_all/`. For V3, follow `aoi_v3/README.md` to run the baseline check, experiment, and verifier in order.

## Coding Style & Naming

Use four-space indentation, `snake_case` for Python modules and functions, and `UPPER_CASE` for constants. Follow local formatting. V3 experiment names use lowercase underscore-separated words with pixel units such as `3p0px`.

## Testing Guidelines

Use `unittest.TestCase` in `test_*.py` beside the code, at the root or inside the relevant AOI package. Name methods `test_<behavior>` and use small NumPy arrays for numerical regressions. Run discovery from the root. For changes to scoring or output formats, also run the corresponding experiment verifier.

## Commits & Pull Requests

Git history is empty. Use short, imperative subjects such as `Fix V3 envelope tile boundaries`. In pull requests, summarize the behavior change, list verification commands, and link related issues when available. Include a representative overlay or comparison table when detection output changes.
