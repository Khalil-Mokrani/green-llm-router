# 🌱 Green LLM Router

Hackathon MindShift 3.0 (Data Science & AI), theme: more sustainable use of LLMs.

**🎥 Demo video:** [Watch the demo](https://drive.google.com/file/d/1IPhc7Ax9jqWeyU4Hefb8vlXbjH94kFK-/view?usp=drive_link)

## What it does
You type a prompt. The app decides how hard it is (**easy, medium or hard**) and what kind of task it is (**general, code, math or writing**). Then it picks an LLM that is strong enough but uses little energy.

For each difficulty and task there is a shortlist of 10 models. Each list is built from the models that are good enough for that level on that task's benchmark score, keeping the 10 best trade-offs between score and energy. The app draws one of the 10 at random. The baseline model (the top-strength one) is never in the list, because picking it saves nothing.

- **Easy:** models in the top 75% on the task score.
- **Medium:** models above the median.
- **Hard:** models in the top 25%.

Scores used for each task: general = Artificial Analysis Intelligence Index, code = average of LiveCodeBench and SciCode, math = AIME 2025, writing = IFBench. Answer length (Short, Medium, Long, Extra Long) can be left on Auto or chosen by hand, because the energy per query depends on it.

The app shows energy, carbon and water per query, and the **savings versus the baseline "always use the top-strength model"** (absolute and in %), for any number of queries. A table shows the 10 candidates and which one was drawn.

Prompt difficulty is predicted by a small text classifier (TF-IDF + logistic regression) trained on example prompts we labelled ourselves. The task is found with simple keyword rules.

A small machine learning part learns the link between strength and consumption in both directions (strength → energy/carbon/water, and energy → best achievable strength). It is shown in the **Predictor** tab and used in the explanation of each recommendation. It does not choose the model.

## How to run
```
pip install -r requirements.txt
python -m streamlit run app.py
```
Run it from inside the project folder, because the data files are read with relative paths. (`streamlit run app.py` also works if `streamlit` is on your PATH.) The app opens at `http://localhost:8501`.

To reproduce the results:
```
python eval_difficulty.py    # difficulty classifier scores -> difficulty_metrics.json
python train_models.py       # trains the ML models -> *.joblib, metrics.json
```
`clean_data.py` and `make_task_scores.py` rebuild `clean_models.csv` and `task_scores.csv` from the organisers' dataset (see below).

## Dataset
`master_environmental_dataset.csv` provided by the organisers (59,926 rows x 109 columns). We keep the latest snapshot per model and length, and drop models with missing strength (not imputed). Result: 46 models x 4 lengths = 184 rows (`clean_models.csv`, see `data_report.md`). The benchmark scores per task (`task_scores.csv`) come from the same file, built by `make_task_scores.py`. Three models have no AIME 2025 score, so they are left out of the math lists.

The dataset file is not included in this repo (75 MB). Put it next to `clean_data.py` and `make_task_scores.py` to re-run them. `clean_models.csv` and `task_scores.csv` are included, so the app runs without it.

### Data disclosure (external data)
No external data is used. The only added data is `prompts_train.csv` (about 420 example prompts, English and French) and `prompts_test.csv` (27 prompts). We wrote and labelled them easy, medium or hard ourselves, to train and test the difficulty classifier.

## Files
| File | Role |
|---|---|
| `app.py` | Streamlit app (Router tab + Predictor tab) |
| `config.py` | Shared column names and constants |
| `clean_data.py`, `clean_models.csv`, `data_report.md` | Data cleaning and result |
| `make_task_scores.py`, `task_scores.csv` | Benchmark scores per task, taken from the organisers' dataset |
| `difficulty.py`, `prompts_train.csv`, `prompts_test.csv`, `eval_difficulty.py`, `difficulty_metrics.json` | Prompt difficulty classifier (TF-IDF + logistic regression), its training prompts, test prompts and scores |
| `task_router.py` | Task detection, 10-model shortlists and the random draw |
| `train_models.py`, `ml_model.py`, `*.joblib`, `metrics.json` | ML training, prediction, saved models, scores |
| `router.py` | Baseline model and the first, single-pick rules |
| `requirements.txt`, `LICENSE` | Dependencies and MIT licence |

## Results
On our 417 example prompts, the expected energy saved against the baseline is about 77% on average (about 89% for easy, 82% for medium and 61% for hard prompts). This is the average over the 10 models of each list. A single draw can be better or worse: the most energy-hungry model of a list saves much less than the greenest one.

## Honest limits
- The ML models capture the trend but are not precise (low R2 with cross-validation grouped by model, see `metrics.json`).
- The difficulty classifier is trained on about 420 prompts we labelled ourselves: about 89% accuracy in cross-validation and 27 out of 27 on separate test prompts (see `difficulty_metrics.json`). The labels are our own judgement.
- The task is found with keyword rules, so an unusual prompt can be put in the wrong task. The Task selector in the app lets you set it by hand.
- The pick is random inside a list of 10 good trade-offs. It is not always the greenest model of the list.
- Consumption values and benchmark scores come from the organisers' dataset, not from our own measurements.

## Team
- Razi Daoudi: data and prompt difficulty
- Mahdi Njeh: ML and model selection
- Khalil Mokrani: app and delivery

License: MIT
