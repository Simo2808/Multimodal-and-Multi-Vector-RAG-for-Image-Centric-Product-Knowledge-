# Checks on real data

The unit tests in `tests/` run on a small synthetic catalog. At the end of each development
step, the notebook `checks/step_XX.ipynb` compares the package with the thesis notebooks on the
real data (Kaggle, GPU when needed) and prints a pass/fail summary. Its output is recorded in
`docs/DEVLOG.md`.
