# Dataset files

Place these CONDA files in this folder (they are not committed to GitHub; see the main README, "Getting the data"):

| File | Rows | Labelled? | Use |
|---|---|---|---|
| `CONDA_train.csv` | 26,921 | Yes | Train the model |
| `CONDA_valid.csv` | 8,974 | Yes | Evaluate the model |
| `CONDA_test.csv` | 8,974 | No (no `intentClass` column) | Not scored |

The project uses `utterance` as input text and `intentClass` as the source label.

Binary mapping: `O` = `not_toxic`; `A`, `E`, `I` = `toxic`.

Source: https://github.com/usydnlp/CONDA (Weld et al., 2021). Check the original terms before redistributing.
