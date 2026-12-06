# Owner: Person 2
# Picks the greenest model that is strong enough for the difficulty.
import pandas as pd
import config as C
import ml_model

# Safety net: Person 1's file must contain "Query Length"; if it is missing, rebuild it from the length category.
def _load_table():
    d = pd.read_csv(C.CLEAN_CSV)
    if C.QUERY_LENGTH not in d.columns:
        d[C.QUERY_LENGTH] = d[C.LENGTH].map({"Short": 300, "Medium": 1000, "Long": 1500, "Extra Long": 2000})
    return d

_DF = _load_table()  # loaded once

def _row(r):
    return r[C.MODEL], float(r[C.STRENGTH]), float(r[C.ENERGY]), float(r[C.CARBON]), float(r[C.WATER])

def recommend(difficulty: str, length: str | None = None) -> dict:
    difficulty = str(difficulty).lower().strip()
    if difficulty not in C.LENGTH_BY_DIFFICULTY:
        difficulty = "medium"                                  # unknown label -> safe default
    if length is None:
        length = C.LENGTH_BY_DIFFICULTY[difficulty]
    d = _DF[_DF[C.LENGTH] == length]
    if d.empty:                                                # unknown length -> default length
        length = C.LENGTH_BY_DIFFICULTY[difficulty]
        d = _DF[_DF[C.LENGTH] == length]
    d = d.reset_index(drop=True)
    ql = int(d[C.QUERY_LENGTH].iloc[0])

    # Baseline = top strength (ties: lowest energy). Lightest = lowest energy (ties: highest strength).
    base = d.sort_values([C.STRENGTH, C.ENERGY], ascending=[False, True]).iloc[0]
    light = d.sort_values([C.ENERGY, C.STRENGTH], ascending=[True, False]).iloc[0]

    if difficulty == "easy":
        budget = d[C.ENERGY].quantile(0.25)
        g = d[d[C.ENERGY] <= budget]
        pick = g.sort_values([C.STRENGTH, C.ENERGY], ascending=[False, True]).iloc[0]
        ml = ml_model.predict_strength(budget, ql)
        why = (f"Easy prompt: among the lightest models (under {budget:.2f} Wh) {pick[C.MODEL]} is the strongest "
               f"({pick[C.STRENGTH]:.0f}); the ML model predicted ~{ml:.0f} for that budget.")
    elif difficulty == "medium":
        med = d[C.STRENGTH].median()
        g = d[d[C.STRENGTH] > med]
        if g.empty:
            g = d[d[C.STRENGTH] >= med]
        pick = g.sort_values([C.ENERGY, C.STRENGTH], ascending=[True, False]).iloc[0]
        ml = ml_model.predict_consumption(pick[C.STRENGTH], ql)["energy_wh"]
        why = (f"Medium prompt: {pick[C.MODEL]} is the lowest-energy model above median strength ({med:.0f}); "
               f"it uses {pick[C.ENERGY]:.2f} Wh, the ML model expected ~{ml:.2f} Wh for its strength.")
    else:  # hard
        target = d[C.STRENGTH].quantile(0.9)
        ml = ml_model.predict_consumption(target, ql)["energy_wh"]
        g = d[d[C.STRENGTH] >= target - 2]
        pick = g.sort_values([C.ENERGY, C.STRENGTH], ascending=[True, False]).iloc[0]
        why = (f"Hard prompt: target strength {target:.0f}; {pick[C.MODEL]} (strength {pick[C.STRENGTH]:.0f}) is the "
               f"lowest-energy model within 2 points, using {pick[C.ENERGY]:.2f} Wh versus ~{ml:.2f} Wh predicted by ML.")

    m, s, e, c, w = _row(pick)
    bm, bs, be, bc, bw = _row(base)
    lm, ls, le, _, _ = _row(light)
    return {
        "length": length, "model": m, "strength": s, "energy_wh": e, "carbon_g": c, "water_ml": w,
        "baseline_model": bm, "baseline_strength": bs, "baseline_energy_wh": be,
        "baseline_carbon_g": bc, "baseline_water_ml": bw,
        "lightest_model": lm, "lightest_strength": ls, "lightest_energy_wh": le,
        "reason": why,
    }
