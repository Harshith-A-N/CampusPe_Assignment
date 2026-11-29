# Technical Report: Resume ↔ Job Description Suitability

All numbers below come from my own runs (see `results/` and the notebook). Macro-F1 is used as the main metric
because the classes are imbalanced (about 50% No Fit, 25% Potential Fit, 25% Good Fit).

## 1. Dataset (Requirement A)

**Source.** Hugging Face `cnamuangtoun/resume-job-description-fit`. Columns: `resume_text`, `job_description_text`,
`label` ∈ {No Fit, Potential Fit, Good Fit}. Train: 6,241 pairs. Test: 1,759 pairs. License and how the labels were
produced: not specified on the dataset card (checked on 29 Nov 2026), so I treat the labels as given and list this as a limitation.

**Label mapping.** No Fit → Unsuitable, Potential Fit → Partially Suitable, Good Fit → Suitable.
Label counts (train): No Fit 3,143 (50.4%), Potential Fit 1,556 (24.9%), Good Fit 1,542 (24.7%).

**Structure of the data (important).** The 6,241 train rows contain only **642 unique resumes and 280 unique JDs**
(about 9.7 pairs per resume, about 22 per JD). Train and test share **0 JDs** but **476 of the 642 resumes**; only
1 of 1,759 test rows has an unseen resume. Rows are therefore not independent. A random split would leak, so all
validation is grouped (see section 4).

**Data-quality issues found and how they were handled**

| Issue | Handling |
|---|---|
| 1 duplicate pair in train | kept (negligible) |
| JDs contain boilerplate (EEO statements, awards, recruiter signatures, emails, phone numbers, URLs) | `clean_jd` cuts at known boilerplate markers and strips contact details |
| Resumes contain template/placeholder contact data (e.g. "(555) …", "City, STATE") and scraping artefacts ("Expected in-", "GPA:Status-") | emails, phones and URLs removed; artefacts left (documented) |
| Noisy "Skills" sections ("Million", "Basis", "Entrees", "The Accounting") | vocabulary filtered by document frequency, numbers and very short tokens; a small display deny-list in `predict.py` |
| Very short JDs (as short as 11 words) | `predict` warns on short inputs and abstains on very short ones |
| Missing information: education not found in about 55% of resumes and 52% of JDs, years missing for 17% of resumes and 25% of JDs | explicit `*_missing` flags; values left as NaN and median-imputed inside the model pipeline |

**Assumptions.** Labels are ground truth. English text. Dates in resumes follow common formats.

**Limitations and potential biases.** Mostly US-based tech, finance and accounting roles. Only 642 distinct resumes.
Label subjectivity, especially for Potential Fit (see error analysis). I strip emails, phones and URLs, but names and
locations remain in the text used for the TF-IDF similarity feature, so possible demographic or geographic bias
was **not audited**.

**Own data.** I wrote four small hand-made resume/JD pairs for sanity tests only (matching pair, cross-domain pair,
keyword-stuffed resume, tiny input). They are not used for training or metrics.

## 2. Exploratory and statistical findings (Requirement B)

| # | Finding | Evidence | Figure |
|---|---|---|---|
| 1 | Rows are not independent: 6,241 pairs come from 642 resumes and 280 JDs | counts above | n/a |
| 2 | **Resume-identity shortcut:** 139 resumes are always No Fit and only 13 never are | per-resume No-Fit rate, mean 0.60, std 0.28 | `f4_resume_shortcut.png` |
| 3 | Text length does not predict the label | median resume length about 620 words in all three classes | n/a |
| 4 | Skill overlap separates classes: matched JD skills 8.2 (Good) vs 7.0 (Potential) vs 5.7 (No Fit) | feature means by label | `f1_matched_skills.png` |
| 5 | TF-IDF cosine is a weak, heavily overlapping signal (cleaned text: 0.052 / 0.047 / 0.038 for Good / Potential / No Fit) | feature means, boxplot | `f2_tfidf_cosine.png` |
| 6 | **Misleading relationship:** No Fit resumes have *more* years of experience on average (11.4 vs 10.3 for Good Fit) | feature means | `f3_experience_misleading.png` |
| 7 | **Missingness correlates with label:** JD-years missing in 16.8% of Good Fit rows vs 27.4% No Fit and 30.2% Potential Fit | feature means | `f6_missing_rates.png` |
| 8 | JD difficulty varies: the median JD has 0% Good Fit pairs, some have up to 84% | per-JD label mix | n/a |
| 9 | Hidden shortcuts in both directions: resume-only features score 0.414 macro-F1 when JDs are grouped, but 0.361 when resumes are grouped. JD-only features score 0.372 vs 0.545 | grouped-CV comparison (section 4) | `f5_double_cv.png` |

Label distribution: `f7_label_distribution.png`.

Statistical tests (Kruskal-Wallis across the three labels): matched skills H=331.0 (p=1.3e-72), skill coverage H=357.6 (p=2.2e-78), TF-IDF cosine H=452.5 (p=5.4e-99), resume years H=36.9 (p=9.7e-09), experience gap H=2.8 (p=0.24, not significant). Chi-square tests of missingness vs label: JD years missing chi2=85.8 (p=2.4e-19), resume education missing chi2=13.4 (p=0.001), resume years missing chi2=6.8 (p=0.034), JD education missing chi2=5.4 (p=0.068, not significant). Because resumes and JDs repeat across rows, p-values are too small and should be read as descriptive, not as proof.

## 3. Preprocessing and feature engineering (Requirement C)

All logic is in `features.py`.

- **Cleaning:** JD boilerplate and contact details removed (section 1).
- **Skill vocabulary:** phrases from the "Skills" section of *training* resumes that occur in at least 5 distinct
  resumes, minus numbers and tokens shorter than 3 characters. About 900 phrases remain. Skills are then
  found in the full text of any resume or JD via 1–3-gram lookup.
- **Experience:** union of date intervals (`MM/YYYY – MM/YYYY|present`), a year-only fallback, and explicit
  "N years of experience" statements (the larger value is used, capped at 45). JD requirement = largest
  "N years" mention.
- **Education:** regex levels (1 = associate/diploma, 2 = bachelor, 3 = master, 4 = PhD) for both documents.
- **Missing and unfamiliar information:** never converted to a mismatch. Each has a missing flag. Gaps (`exp_gap`,
  `edu_gap`) are NaN when either side is unknown. NaN values are median-imputed inside the sklearn pipeline.
- **Text similarity:** TF-IDF (1–2-grams, sublinear TF) cosine between cleaned resume and cleaned JD.
- **17 features:** `n_jd_skills, n_res_skills, n_matched, skill_coverage, skill_jaccard, res_years, jd_years,
  exp_gap, res_edu, jd_edu, edu_gap, jd_skills_missing, res_years_missing, jd_years_missing, res_edu_missing,
  jd_edu_missing, tfidf_cos`.
- **Leakage control:** the vocabulary and TF-IDF are fitted on training texts only and never on test data. No
  labels are used in preprocessing. Models are validated with grouped splits. One minor caveat: the vocabulary and
  TF-IDF were fitted once on all (unlabelled) training texts before cross-validation, so validation-fold texts
  influence them slightly.
- **Why these features:** each maps to a requirement in the problem statement (skills, experience,
  qualifications, contextual relevance via text similarity) and can be explained to the user in the output.

## 4. Modelling and experiments (Requirement D)

Validation: 5-fold `GroupKFold` grouped by JD (the official test split is also JD-disjoint). Experiment log files:
`results/experiments*.csv`.

| # | Model | Features | CV macro-F1 (by JD) | Train | Test |
|---|---|---|---|---|---|
| 0 | **Baseline** LogReg | TF-IDF cosine only | 0.398 ± 0.027 | 0.405 | 0.361 |
| 1 | Logistic regression | 17 | 0.425 ± 0.033 | 0.462 | 0.407 |
| 2 | **Random forest (final)** | 17 | **0.469 ± 0.014** | 0.870 | 0.487 |
| 3 | HistGradientBoosting | 17 | 0.457 ± 0.028 | 0.718 | 0.478 |
| 4 | LogReg on embedding cosine only | 1 | 0.391 ± 0.032 | 0.397 | 0.362 |
| 5 | LogReg | 17 + 5 embedding | 0.420 ± 0.046 | 0.474 | 0.421 |
| 6 | Regularized RF | 17 + 5 embedding | 0.452 ± 0.025 | 0.645 | 0.441 |
| 7 | Regularized HistGB | 17 + 5 embedding | 0.451 ± 0.018 | 0.652 | 0.448 |
| 8 | Regularized RF | 17 | 0.455 ± 0.020 | 0.621 | 0.466 |
| 10 | Regularized HistGB | 17 | 0.452 ± 0.020 | 0.632 | 0.467 |

Embedding features use `all-MiniLM-L6-v2` (free, local). **They did not help** (negative result), added a 90 MB
model and about 10 minutes of encoding, and were dropped.

**Feature-group ablation (random forest)**

| Features | CV by JD | CV by resume | Double-grouped CV | Test |
|---|---|---|---|---|
| JD-only (6) | 0.372 | 0.545 | 0.370 ± 0.052 | 0.354 |
| Resume-only (5) | 0.414 | 0.361 | 0.344 ± 0.032 | 0.436 |
| Pair-only (6) | 0.448 | 0.484 | 0.432 ± 0.034 | 0.419 |
| **All 17** | 0.469 | 0.571 | **0.464 ± 0.030** | 0.487 |

Reading: grouping only by JD lets resume identity leak, and grouping only by resume lets JD identity leak. The
**double-grouped CV** (both the resume and the JD are unseen in every validation fold, 3 seeds × 5 folds) removes both
shortcuts: resume-only drops to chance (0.344) and the full feature set still reaches 0.464. A regularized RF on
pair features alone gets 0.439 ± 0.035 and logistic regression 0.433 ± 0.040.

**Final model selection.** Random forest (300 trees, `min_samples_leaf=5`, balanced class weights, seed 42) on 17
features, chosen by grouped CV, not by test score. Its train/CV gap (0.87 vs 0.47) shows overfitting, but
regularized variants scored lower on grouped CV, so I kept the best-validated one and rely on grouped CV for the
reliability claim.

**Score and thresholds.** `score = 100 × (0.5·P(partial) + P(suitable))`. Cut-offs (42, 56) were tuned on
out-of-fold predictions. Out-of-fold macro-F1: argmax 0.473 vs thresholds 0.457. Test macro-F1: argmax 0.487 vs
thresholds 0.454. I accepted this loss of about 0.03 to guarantee that score and label are always consistent.

## 5. Evaluation and error analysis (Requirement E)

**Metrics beyond accuracy.** Deployed system on the official test split: accuracy 0.49, macro-F1 0.45.

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Unsuitable (No Fit) | 0.67 | 0.60 | 0.64 | 857 |
| Partially Suitable | 0.31 | 0.37 | 0.34 | 444 |
| Suitable (Good Fit) | 0.40 | 0.38 | 0.39 | 458 |

Confusion matrix (rows = true, columns = predicted; order No Fit, Potential, Good):
`[[518, 227, 112], [124, 166, 154], [132, 151, 175]]`.
Most errors are between neighbouring classes. 112 No Fit pairs are called Suitable and 132 Good Fit pairs are called
Unsuitable.

**Over/underfitting and generalization.** The random forest overfits (train 0.87 vs CV 0.47). Logistic regression
shows mild underfitting (train 0.46, CV 0.425): the features limit what a linear model can use. CV and test
agree (0.469 vs 0.487), but the test split reuses 476 training resumes, so the double-grouped 0.464 is the honest
estimate for new candidates and new JDs.

**Performance by job category** (unsupervised clusters of test JDs, for reporting only; clusters 0 and 5 are small):

| Cluster (top terms) | n | Macro-F1 | Accuracy |
|---|---|---|---|
| accounting, financial, reconciliations | 177 | **0.591** | 0.701 |
| data, business, sql | 330 | 0.502 | 0.515 |
| business, requirements, analyst | 313 | 0.437 | 0.537 |
| sap, tax, business | 74 | 0.407 | 0.473 |
| software, design, development | 759 | 0.399 | 0.426 |
| gatik, software, autonomous | 106 | **0.354** | 0.368 |

Distinctive vocabulary (accounting) works best. Generic software roles are hardest, because most engineers list
overlapping skills, so keyword overlap says little about fit.

**Profile slices:** resumes under 450 words F1 0.436 (n=381) vs 0.459 for longer ones (n=1,378). Resumes where years of
experience could not be found F1 0.400 (n=289) vs 0.463 when found (n=1,470). Missing information measurably hurts.

**Six analysed errors** (`results/error_cases.csv`)

| # | True → Predicted (score) | What the data shows | Likely root cause | Recommended fix and measurable target |
|---|---|---|---|---|
| 1 | No Fit → Good Fit (80.7) | QA professional vs "Application Software Engineering V" (15+ years, CS degree): 17 matched skills, resume 16.8 years | Generic software terms overlap and the years requirement is met, but the role (QA vs engineering) differs. No title/role feature. | Add job-title similarity; target: from a baseline of 15 of 857 (1.8%) No Fit pairs scored ≥ 70 to at most 10, with macro-F1 not dropping |
| 2 | No Fit → Good Fit (78.4) | Same JD, senior QA tester, 13 matched skills, 16.9 years | Same as #1 | Same as #1 |
| 3 | No Fit → Good Fit (78.3) | Data analyst whose resume states 3.5 years, extracted as 5.0, JD asks 5, so "meets" | **Extraction bug:** the larger of date-based and stated years is used, inflating experience | Prefer the stated value when estimates disagree by more than 1 year; check on 50 hand-annotated resumes, target mean absolute error under 1 year |
| 4 | Good Fit → No Fit (12.5) | Front-end UI developer (3 years) vs Sr C++ trading JD; only 2 matched skills | Probably **label noise**: the pair looks like a poor fit | Audit labels for low-evidence pairs; report metrics on the audited subset |
| 5 | Good Fit → No Fit (15.5) | Java/C/C++ engineer vs a culture-heavy AppFolio JD; 0 matched skills, JD years missing | JD text yields almost no vocabulary skills, so the model reads absence of evidence as mismatch | If the JD has fewer than 3 recognized skills, output low confidence instead of Unsuitable; target: no confident Unsuitable on such pairs |
| 6 | Good Fit → No Fit (15.6) | Software developer with 5+ years vs the same AppFolio JD; 3 matched skills | Same as #5 | Same as #5 |

Common failure themes: (a) no role/title understanding, (b) JD text with few recognized skills, (c) regex
experience extraction errors, (d) suspected label noise in the middle class.

## 6. Critical-thinking answers

**1. How would you verify that a model reporting 98% accuracy is reliable?**
First compare with trivial baselines: here a majority-class predictor already gets about 50% accuracy, so accuracy alone
says little. Then check for leakage and shortcuts: duplicates, repeated entities across train and test, and features that
identify the row rather than the match. I did this and found that resume-only features reached 0.414 macro-F1
when JDs were grouped but dropped to 0.361 (chance level) when resumes were grouped, and JD-only features
jumped from 0.372 to 0.545 when JDs were shared across folds. Those are shortcut signatures, so I report the
double-grouped CV (0.464). Also check per-class precision/recall and confusion matrices, results on slices, calibration of
the probabilities, and a held-out set from a different source. A shuffled-label control would be the next check (not run here).

**2. How would you identify the root cause of incorrect predictions?**
Slice errors by category, resume profile and missing information, then read the most confident wrong
cases and trace each feature value. This found a concrete extraction bug (3.5 stated years reported as 5.0),
JDs with few recognized skills causing false No Fit predictions, role-family confusion (QA vs engineering), and likely label noise. Ablations
(JD-only, resume-only, pair-only) separated "model weakness" from "dataset shortcuts".

**3. How would you improve performance without additional data?**
Fix extraction bugs, add features that exist in the text already (job-title similarity, section-aware skill
matching, mandatory vs optional skills), tune and regularize models, calibrate probabilities and thresholds, and
abstain on low-evidence inputs. Evidence from this work: engineered pair features lifted test macro-F1 from 0.361 (cosine baseline)
to 0.487, whereas generic sentence-embedding features added nothing (CV 0.452 vs 0.469) and were dropped. Thresholding made score and label
consistent at a cost of about 0.03 F1.

**4. How would the solution handle unseen skills, roles and candidates?**
Currently: a skill outside the roughly 900-phrase vocabulary is not detected. The TF-IDF cosine feature still
gives a vocabulary-independent signal, and `predict()` warns when few skills are recognized and abstains on very short
inputs. Spot checks: a chef resume vs a machine-learning-engineer JD correctly scored Unsuitable (39.7) but close
to the 42 cut-off, and a keyword-stuffed resume scored 55.3 without being flagged. Improvements: open-vocabulary skill
extraction from the JD (noun phrases), skill taxonomies such as ESCO/O*NET, skill-level embeddings for synonyms, and an
out-of-vocabulary rate that lowers confidence.

**5. How would you monitor performance and detect degradation after deployment?**
Log (anonymised) feature vectors, scores and labels. Track drift in input features (share of recognized skills,
missing-information rates, score distribution) with PSI or KS tests, plus the share of low-confidence and abstained
predictions. Collect recruiter feedback on a sample for a rolling macro-F1 and per-category metrics, alert on drops,
and retrain on a schedule or when drift triggers. Not implemented in this prototype.

**6. Three most significant limitations**
1. *Modest accuracy in the middle class* (Potential Fit F1 0.34, Suitable 0.39; macro-F1 about 0.46 for unseen pairs).
   Cause: overlapping skill evidence and likely label noise. Fix: audit labels, add role/title features, treat the
   problem as ordinal, and report confidence.
2. *Brittle extraction*: a vocabulary of about 900 phrases with some noise, education missing in about 55% of resumes, and years
   overestimated in some cases. Evidence: errors #3, #5 and #6 and the drop to F1 0.400 when years are missing.
   Fix: stronger parsers, a skill taxonomy, and "unknown" handling in the model.
3. *Small and narrow data*: 642 resumes and 280 JDs, mostly US tech/finance, with strong shortcuts (resume and JD
   identity). Evidence: the grouped-CV gaps above. Fix: more diverse data, hard negatives from cross-domain pairs, and
   adversarial tests such as keyword stuffing.

## 7. Reproducibility

See the README. Dataset: Hugging Face, fixed seeds, `requirements.txt`, notebook in `notebooks/`.
Experiment logs: `results/experiments.csv`, `experiments_v2.csv`, `experiments_v3.csv`, `experiments_ablation.csv`,
`experiments_double_cv.csv`.
