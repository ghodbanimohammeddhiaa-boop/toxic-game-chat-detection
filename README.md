# Toxic Game Chat Detection and Automated Moderation

A reproducible Python text-mining project that classifies in-game chat messages as **toxic** or **not toxic** using a Multinomial Naive Bayes model.

## Project structure

```text
toxic-game-chat-detection/
├── data/
│   ├── CONDA_train.csv
│   ├── CONDA_valid.csv
│   ├── CONDA_test.csv      (unlabelled, not scored)
│   └── README.md
├── resources/
│   ├── figure1_ingame.png
│   └── lexicon_refined_1209.csv
├── report/
│   └── Python_Project_Report.pdf
├── results/
│   ├── classification_report.txt
│   ├── confusion_matrix.png
│   ├── rule_based_examples.csv
│   ├── validation_predictions.csv
│   └── wordcloud.png
├── src/
│   └── toxic_chat_detection.py
├── requirements.txt
├── run_project.bat
└── README.md
```

## Requirements

- Windows, macOS, or Linux
- Python 3.10 or newer
- Internet access for the first installation of Python packages (not needed for subsequent runs)

## Run on Windows

1. Extract the ZIP file to a folder.
2. Open that folder in File Explorer.
3. Install Python 3.10+ if it is not already installed. During installation on Windows, enable **Add Python to PATH**.
4. Double-click `run_project.bat`. Alternatively, open Command Prompt in the project folder and run:

```bash
py -m venv .venv
.venv\Scripts\activate
py -m pip install --upgrade pip
py -m pip install -r requirements.txt
py src/toxic_chat_detection.py
```

The first installation requires an internet connection. On later runs, activate the environment and run `py src/toxic_chat_detection.py`.

## Run on macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python src/toxic_chat_detection.py
```

## Methodology

1. Read the CONDA training and validation CSV files.
2. Map the CONDA intent label `O` to `not_toxic`; map `A`, `E`, and `I` to `toxic`.
3. Normalize messages: lowercase, remove digits and punctuation, remove English stopwords, and apply Porter stemming.
4. Create word-count features using `CountVectorizer` with `max_df=0.99`.
5. Fit the vectorizer and Multinomial Naive Bayes model on the training split only.
6. Evaluate on the separately labelled validation file.

No hyperparameters were tuned (default smoothing `alpha=1.0`, fixed `max_df=0.99`), so the validation file acts as a clean held-out set and its scores are not inflated by tuning.

### About `CONDA_test.csv`

The official CONDA test file has no `intentClass` column (labels were withheld by the dataset authors), so it cannot be scored. The script loads it only to confirm it is unlabelled. All reported metrics come from the labelled validation file.

## Results

Evaluated on the 8,974 labelled validation messages (full output in `results/classification_report.txt`):

| Metric | Score |
|---|---|
| Accuracy | 91.92% |
| Toxic precision | 90.83% |
| Toxic recall | 76.84% |
| Toxic F1 | 83.25% |

Confusion matrix (rows = actual, columns = predicted):

| | Predicted not_toxic | Predicted toxic |
|---|---|---|
| **Actual not_toxic** | 6,447 | 182 |
| **Actual toxic** | 543 | 1,802 |

Toxic-class metrics are reported separately because catching toxic messages is the main moderation goal. The main weakness is recall: about 1 in 4 toxic messages is missed.

### Repeated messages

Game chat repeats a lot ("gg", "noob", ...). About 35.9% of validation messages also appear word for word in the training data. On the remaining 5,748 messages the model has never seen, toxic precision is 89.3%, recall 74.3% and F1 81.1%. This is the more conservative estimate of how the model handles new text.

## Limitations

- Each message is classified on its own; conversation history, sarcasm and speaker intent are not modelled.
- The train and validation splits come from the original CONDA files and share some matches, so scores may be slightly optimistic.
- Bag-of-words ignores word order, and spelling variants or new slang are missed.
- The three toxic intent classes (A, E, I) are merged into one class.

## Important interpretation

This is a baseline research prototype, not a production-ready moderation service. It classifies individual messages and does not model conversation history, sarcasm, speaker intent, or platform-specific policy. The rule-based word detector is a separate illustrative example and is not part of the Naive Bayes model. A model prediction should support human review rather than automatically trigger a permanent ban.

## Dataset and acknowledgement

Dataset: **CONDA: a CONtextual Dual-Annotated dataset for in-game toxicity understanding and detection**.

Weld, H., Huang, G., Lee, J., Zhang, T., Wang, K., Guo, X., Long, S., Poon, J., & Han, S. (2021). *Findings of the Association for Computational Linguistics: ACL-IJCNLP 2021*, 2406–2416. https://doi.org/10.18653/v1/2021.findings-acl.213

Original dataset repository: https://github.com/usydnlp/CONDA

## Getting the data

The CSV files are listed in `.gitignore` so they are not uploaded to GitHub (the dataset's redistribution terms were not verified). To run the project, download `CONDA_train.csv`, `CONDA_valid.csv` and `CONDA_test.csv` from the original repository above and place them in `data/`.

## Reproducibility note

The reported metrics were generated by running `src/toxic_chat_detection.py` against `CONDA_train.csv` and `CONDA_valid.csv`. Results can vary if the data, dependency versions, or code are changed.
