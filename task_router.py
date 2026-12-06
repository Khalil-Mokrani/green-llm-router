# Owner: Person 3
# Task-aware routing with a shortlist of 10 models per (difficulty, task).
#
# 1. Task: general, code, math or writing (keyword rules). Each task has its own score:
#      general -> Intelligence Index, code -> Coding (LiveCodeBench + SciCode average),
#      math -> Math (AIME 2025), writing -> Instructions (IFBench).
# 2. Shortlist: among the models that clear the bar of the difficulty (easy: top 75% on the task score,
#      medium: above the median, hard: top 25%), the 10 best trade-offs between score and energy.
#      A model is dropped first if another one has a better score AND uses less energy.
# 3. Pick: one of the 10 shortlisted models, chosen at random (the baseline model, which saves nothing,
#      is never in the list).
# task_scores.csv comes from the organisers' dataset (make_task_scores.py), no outside data.
import os
import random
import re

import pandas as pd

import config as C
import ml_model
import router

_DIR = os.path.dirname(os.path.abspath(__file__))
_SCORES = pd.read_csv(os.path.join(_DIR, "task_scores.csv")).set_index(C.MODEL)
_TABLE = pd.read_csv(os.path.join(_DIR, C.CLEAN_CSV))

TASK_COLUMN = {"code": "Coding", "math": "Math", "writing": "Instructions"}
TASKS = ["general", "code", "math", "writing"]
QUERY_TOKENS = {"Short": 300, "Medium": 1000, "Long": 1500, "Extra Long": 2000}
BAR = {"easy": 0.25, "medium": 0.50, "hard": 0.75}   # score percentile a model must reach
SHORTLIST_SIZE = 10

_CODE = (r"```|\bpython\b|\bjava\b|\bjavascript\b|\bc\+\+|\bsql\b|\bhtml\b|\bcss\b|\bcode\b|\bscript\b|\bfunction\b|"
         r"\bbug\b|\bdebug|\balgorithm|\bregex\b|\bapi\b|\brefactor|\bunit test|\bdijkstra\b|\bbinary tree\b|"
         r"\btime complexity\b|\bdef \w+\(|\bfonction\b|\bprogramme\b|\balgorithme\b|\bcompiler\b|"
         r"\bredis\b|\bdocker\b|\bkubernetes\b|\bdatabase\b|\bthread|\bbackend\b|\bfrontend\b|\bjson\b|\bgithub\b")
_MATH = (r"\bintegral|\bderivative|\bequation|\bsolve for\b|\bprove\b|\bproof\b|\btheorem\b|\bmatrix\b|\bmatrices\b|"
         r"\bprobability\b|\beigenvalue|\bcalculus\b|\bgeometry\b|\btrigonometr|\bpolynomial|\blogarithm|"
         r"\d\s*[\^*/=]\s*\d|\bx\^2|\bint\b|\bintégrale|\bdérivée|\béquation|\brésoudre\b|\bdémontrer\b|"
         r"\bprobabilité\b|\bmatrice\b|\bthéorème\b")
_WRITING = (r"\bemail\b|\be-mail\b|\bcover letter\b|\bsummar|\brewrite\b|\bparaphrase\b|\bbullet points?\b|"
            r"\bblog post\b|\bessay\b|\btone\b|\bmeeting notes\b|\bproofread\b|\bcourriel\b|\blettre\b|"
            r"\brésumer\b|\brésumé\b|\brédiger\b|\breformuler\b")


def detect_task(prompt: str) -> str:
    """Simple keyword rules. Code is checked first, then math, then writing, else general."""
    if not prompt or not prompt.strip():
        return "general"
    t = prompt.lower()
    if re.search(_CODE, t):
        return "code"
    if re.search(_MATH, t):
        return "math"
    if re.search(_WRITING, t):
        return "writing"
    return "general"


def _scored_table(task: str, length: str) -> pd.DataFrame:
    d = _TABLE[_TABLE[C.LENGTH] == length].copy()
    if task in TASK_COLUMN:
        d["score"] = d[C.MODEL].map(_SCORES[TASK_COLUMN[task]])
    else:
        d["score"] = d[C.STRENGTH]
    return d.dropna(subset=["score"]).reset_index(drop=True)


def _best_tradeoffs(pool: pd.DataFrame, n: int) -> pd.DataFrame:
    """Take models layer by layer: first the ones nobody beats on both score and energy, then the next layer, ..."""
    rest = pool.copy()
    chosen = []
    while len(rest) and sum(len(c) for c in chosen) < n:
        better = lambda r: ((rest[C.ENERGY] <= r[C.ENERGY]) & (rest["score"] >= r["score"]) &
                            ((rest[C.ENERGY] < r[C.ENERGY]) | (rest["score"] > r["score"]))).any()
        front = rest[[not better(r) for _, r in rest.iterrows()]]
        chosen.append(front.sort_values([C.ENERGY, "score"], ascending=[True, False]))
        rest = rest.drop(front.index)
    return pd.concat(chosen).head(n)


def shortlist(difficulty: str, task: str = "general", length: str | None = None) -> pd.DataFrame:
    """The (up to) 10 candidate models, greenest first. The baseline model (top strength) is left out."""
    difficulty = str(difficulty).lower().strip()
    if difficulty not in C.LENGTH_BY_DIFFICULTY:
        difficulty = "medium"
    task = task if task in TASKS else "general"
    if length is None or length not in set(_TABLE[C.LENGTH]):
        length = C.LENGTH_BY_DIFFICULTY[difficulty]
    d = _scored_table(task, length)
    top = d.sort_values([C.STRENGTH, C.ENERGY], ascending=[False, True]).iloc[0][C.MODEL]   # same baseline as router.py
    pool = d[d["score"] >= d["score"].quantile(BAR[difficulty])]
    pool = pool[pool[C.MODEL] != top]
    short = _best_tradeoffs(pool, SHORTLIST_SIZE)
    return short.sort_values([C.ENERGY, "score"], ascending=[True, False]).reset_index(drop=True)


def recommend_task(difficulty: str, task: str = "general", length: str | None = None,
                   prompt: str | None = None, seed: int | None = None) -> dict:
    """Same output keys as router.recommend, plus task, task_score, task_column, shortlist.
    The model is drawn at random from the shortlist (seed makes the draw repeatable). prompt is not used."""
    difficulty = str(difficulty).lower().strip()
    if difficulty not in C.LENGTH_BY_DIFFICULTY:
        difficulty = "medium"
    task = str(task).lower().strip()
    if task not in TASKS:
        task = "general"
    base = router.recommend(difficulty, length)       # baseline, lightest, final length
    col = TASK_COLUMN.get(task, "Intelligence Index")
    short = shortlist(difficulty, task, base["length"])
    rng = random.Random(seed) if seed is not None else random
    pick = short.iloc[rng.randrange(len(short))]

    ql = QUERY_TOKENS.get(base["length"], 1000)
    ml = ml_model.predict_consumption(pick[C.STRENGTH], ql)["energy_wh"]
    bar_txt = {"easy": "in the top 75%", "medium": "above the median", "hard": "in the top 25%"}[difficulty]
    why = (f"{difficulty.capitalize()} {task} prompt: the shortlist holds the {len(short)} best score-versus-energy "
           f"models {bar_txt} on {col}. One of them was drawn at random: {pick[C.MODEL]} "
           f"(score {pick['score']:.0f}, {pick[C.ENERGY]:.2f} Wh; the ML model expected about {ml:.2f} Wh "
           f"for its overall strength).")

    base.update({
        "model": pick[C.MODEL], "strength": float(pick[C.STRENGTH]), "energy_wh": float(pick[C.ENERGY]),
        "carbon_g": float(pick[C.CARBON]), "water_ml": float(pick[C.WATER]),
        "reason": why, "task": task, "task_score": float(pick["score"]), "task_column": col,
        "shortlist": [{"Model": r[C.MODEL], col: float(r["score"]), "Energy (Wh)": float(r[C.ENERGY])}
                      for _, r in short.iterrows()],
    })
    return base
