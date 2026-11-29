# Resume ↔ Job Description Suitability (CampusPe AI/ML Internship Assignment)

Given a resume and a job description (plain text), the system returns a matching score (0–100), a suitability label
(Suitable / Partially Suitable / Unsuitable), matched skills, missing mandatory requirements, experience and
qualification assessments, and an explanation. It uses a trained scikit-learn model (RandomForest on engineered
resume–JD pair features). No paid APIs and no LLM calls are needed.

Author: Harshith A N · Contact: harshithan1501@gmail.com

## Quick start

```bash
pip install -r requirements.txt
python -m streamlit run app.py      # opens the UI at http://localhost:8501
```

The UI accepts a PDF resume upload or pasted text, plus a job description, and shows every output field.
If a PDF is scanned (no extractable text) the UI asks you to paste the text instead.

### Callable function

```python
from predict import predict

out = predict(resume_text, job_description_text)   # JSON-serializable dict
print(out["score"], out["suitability"])
```

`predict.py` loads `final_model.joblib` once and reuses it. No retraining or manual changes are needed per input.

### Output fields

| Field | Meaning |
|---|---|
| `status` | `ok`, `insufficient_information` (input too short, the model abstains) or `error` (empty/invalid input) |
| `score` | 0–100, see "Score meaning" |
| `suitability` | `Suitable`, `Partially Suitable`, `Unsuitable` |
| `class_probabilities` | model probabilities for unsuitable / partial / suitable |
| `confidence` | `low` or `normal` plus the top class probability |
| `matched_skills` | skills from the learned vocabulary found in both documents |
| `missing_mandatory_requirements` | JD skills not found in the resume, plus confirmed experience/education shortfalls |
| `missing_information` | things that could not be verified (not counted as mismatches) |
| `optional_skills_not_found` | skills in "preferred / nice to have" sentences that the resume lacks |
| `experience_assessment`, `qualification_assessment` | status: `meets`, `confirmed_shortfall`, `unknown_missing_info` or `not_specified_in_jd`, with detail |
| `explanation`, `warnings`, `score_meaning` | human-readable text |

### Score meaning

`score = 100 × (0.5 × P(partial) + P(suitable))` using the model's class probabilities.
About 0 means almost surely unsuitable, about 50 partial, about 100 almost surely suitable.
It is **not** a percentage of requirements met. The label is derived from the score with two cut-offs (42 and 56)
tuned on out-of-fold predictions, so score and label are always consistent. A side effect: the label can differ
from the single most probable class (for example probabilities 0.16 / 0.53 / 0.31 give a score of 57.6 → Suitable).

### Missing information vs confirmed mismatch

- Years of experience or education not found in the resume → `unknown_missing_info` (listed under
  `missing_information`, not under missing requirements).
- Resume shows fewer years or a lower degree than the JD asks → `confirmed_shortfall`.
- A JD skill absent from the resume is reported as `not_found_in_resume`. If the resume contains fewer than
  5 recognizable skills it is reported as `unverifiable_resume_lists_few_skills` instead.
- Very short inputs make the model abstain (`insufficient_information`) instead of guessing.

## Repository layout

```
app.py                 Streamlit UI
predict.py             predict(resume, job_description)
features.py            cleaning, skill/experience/education extraction, pair features
final_model.joblib     trained model + skill vocabulary + TF-IDF + thresholds
requirements.txt
REPORT.md              dataset, EDA, preprocessing, experiments, error analysis, critical-thinking answers
notebooks/             training / experiment notebook (Colab)
results/               experiment logs (CSV), error cases, per-category performance
figures/               EDA and evaluation figures
```

## Reproducing the training

1. Open `notebooks/campuspe_experiments.ipynb` in Google Colab (or locally with the requirements installed).
2. Run all cells (about 15 minutes; the optional sentence-embedding experiment accounts for about 10 of them).
   The dataset is downloaded automatically from Hugging Face.
3. The notebook writes `features.py`, `predict.py`, `final_model.joblib` and the `experiments*.csv` files.

Random seeds are fixed (`random_state=42`). Library versions: see `requirements.txt` (scikit-learn 1.6.1 is
required to load the saved model).

## Results (summary; details in REPORT.md)

Dataset: `cnamuangtoun/resume-job-description-fit` (Hugging Face), 3 classes mapped to the 3 required labels.

| Setting | Macro-F1 |
|---|---|
| Random guess (3 classes) | about 0.33 |
| Baseline: TF-IDF cosine + logistic regression (official test) | 0.361 |
| Final model, unseen resume **and** unseen JD (double-grouped 5-fold CV, 3 seeds) | 0.464 ± 0.030 |
| Final model, official test split, argmax class | 0.487 |
| Final model as deployed (score + thresholds), official test split | 0.454 |

The official test set shares 476 of 642 resumes with the training set, so it is optimistic for unseen candidates.
The double-grouped CV is the more honest estimate. Per-class F1 on the test set (deployed system):
Unsuitable 0.64, Partially Suitable 0.34, Suitable 0.39. The middle class is the weak point.

## Assumptions

- Input is English plain text (PDF text is extracted with `pypdf`).
- Dataset labels (No Fit / Potential Fit / Good Fit) are treated as ground truth and mapped to
  Unsuitable / Partially Suitable / Suitable.
- Resume dates are written like `MM/YYYY – MM/YYYY` or `YYYY – YYYY`, or the resume states "N years of experience".
- A JD sentence containing words like "preferred" or "nice to have" marks its skills as optional, and all other
  recognized JD skills are treated as mandatory.

## Known limitations

1. Modest accuracy, especially separating Partially Suitable from Suitable (F1 about 0.34 and 0.39).
2. Skills are matched against a vocabulary of about 900 phrases learned from training resumes. Unseen skills are not
   detected, some vocabulary entries are noisy, and JDs with few recognized skills can be wrongly scored low.
3. Experience and education extraction is regex-based. Education is missing for about 55% of resumes, and the
   experience extractor can overestimate years.
4. No detection of keyword stuffing, and no role/title matching (for example QA tester vs software engineer).
5. Training data has only 642 distinct resumes and 280 distinct JDs, mostly US tech/finance/accounting roles.
6. The label provenance of the dataset could not be verified and the Potential Fit class appears noisy.

## AI usage disclosure

I used Claude (Anthropic) as an AI assistant during this project. It helped me plan the approach, draft code for feature extraction, the experiments, predict() and the Streamlit UI, and draft this documentation. I ran every experiment myself in Google Colab, and the numbers in this repository come from those runs. I tested the application on hand-written examples (empty and very short input, a cross-domain pair, a keyword-stuffed resume) and reviewed the code.

## Dataset attribution

Hugging Face dataset `cnamuangtoun/resume-job-description-fit`. License: not specified on the dataset card.
