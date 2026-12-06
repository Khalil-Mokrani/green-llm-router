# Owner: Person 3
# Streamlit app. Run with:  python -m streamlit run app.py
import pandas as pd
import streamlit as st

import config
import difficulty
import ml_model
import router
import task_router

st.set_page_config(page_title="Green LLM Router", page_icon="🌱")
st.title("🌱 Green LLM Router")
st.caption("Pick the LLM with the lowest footprint that is still strong enough.")

tab_router, tab_pred = st.tabs(["Router", "Predictor"])


def pct_saved(base, chosen):
    """Percent saved versus the baseline (0 if baseline is 0)."""
    return 100 * (base - chosen) / base if base else 0.0


# ---------------- Tab 1: Router ----------------
with tab_router:
    prompt = st.text_area("Your prompt", placeholder="Type a prompt here...")
    mode = st.radio("Difficulty", ["Auto", "Easy", "Medium", "Hard"], horizontal=True)
    task_mode = st.radio("Task", ["Auto", "General", "Code", "Math", "Writing"], horizontal=True)
    length_mode = st.selectbox("Answer length", ["Auto", "Short", "Medium", "Long", "Extra Long"])
    n_queries = st.number_input("Number of similar queries", min_value=1, value=10000, step=1000)

    if st.button("Choose a model"):
        # Auto = classifier; otherwise the label is forced (demo never fails)
        if mode == "Auto":
            level = difficulty.classify(prompt)
        else:
            level = mode.lower()
        # Task: Auto = keyword rules; otherwise forced. Length: Auto = default for the difficulty.
        task = task_router.detect_task(prompt) if task_mode == "Auto" else task_mode.lower()
        length = None if length_mode == "Auto" else length_mode
        r = task_router.recommend_task(level, task, length)

        st.subheader(f"Difficulty: {level} | Task: {r['task']}")
        st.success(f"Recommended model: **{r['model']}** (strength {r['strength']:.0f})")
        st.write(r["reason"])
        if r["task"] != "general":
            st.caption(f"Ranked by its {r['task_column']} benchmark score ({r['task_score']:.0f}) "
                       f"instead of the overall Intelligence Index.")

        # The 10 candidates for this difficulty and task; one is drawn at random
        with st.expander(f"The {len(r['shortlist'])} candidate models"):
            cand = pd.DataFrame(r["shortlist"])
            cand["Chosen"] = ["<<<" if m == r["model"] else "" for m in cand["Model"]]
            st.dataframe(cand, hide_index=True)
            st.caption("One of these 10 models is drawn at random each time you click.")

        # Footprint per query
        c1, c2, c3 = st.columns(3)
        c1.metric("Energy / query", f"{r['energy_wh']:.3f} Wh")
        c2.metric("Carbon / query", f"{r['carbon_g']:.3f} gCO2e")
        c3.metric("Water / query", f"{r['water_ml']:.3f} mL")

        # Savings versus the baseline (always the top-strength model)
        st.subheader(f"Savings for {n_queries:,} queries vs {r['baseline_model']}")
        s1, s2, s3 = st.columns(3)
        for col, label, key, unit in [
            (s1, "Energy saved", "energy_wh", "Wh"),
            (s2, "Carbon saved", "carbon_g", "gCO2e"),
            (s3, "Water saved", "water_ml", "mL"),
        ]:
            saved = (r["baseline_" + key] - r[key]) * n_queries
            pct = pct_saved(r["baseline_" + key], r[key])
            col.metric(label, f"{saved:,.0f} {unit}", f"{pct:.0f}%")

        # Extra comparison for easy prompts
        if level == "easy":
            st.info(
                f"Lightest model: {r['lightest_model']} (strength {r['lightest_strength']:.0f}, "
                f"{r['lightest_energy_wh']:.3f} Wh). The pick uses "
                f"{r['energy_wh']:.3f} Wh per query."
            )

        # Scatter chart: energy vs strength for all models at this length
        df = pd.read_csv(config.CLEAN_CSV)
        df = df[df[config.LENGTH] == r["length"]]
        plot = pd.DataFrame({
            "Energy (Wh)": df[config.ENERGY],
            "Strength": df[config.STRENGTH],
            "Group": "Other models",
        })
        # Highlight the baseline and the recommended model (46 colours would be unreadable)
        plot.loc[df[config.MODEL] == r["baseline_model"], "Group"] = "Baseline (top strength)"
        plot.loc[df[config.MODEL] == r["model"], "Group"] = "Recommended"
        st.subheader(f"All models at length: {r['length']}")
        st.scatter_chart(plot, x="Energy (Wh)", y="Strength", color="Group")

# ---------------- Tab 2: Predictor ----------------
with tab_pred:
    st.write("The ML part: strength to consumption, and consumption to strength.")

    st.subheader("Strength → consumption")
    s = st.number_input("Strength (Intelligence Index)", min_value=0.0, value=40.0, key="s")
    q1 = st.number_input("Query length (tokens)", min_value=1, value=1000, key="q1")
    if st.button("Predict consumption"):
        p = ml_model.predict_consumption(s, q1)
        st.write(f"Energy: **{p['energy_wh']:.3f} Wh** | Carbon: **{p['carbon_g']:.3f} gCO2e** "
                 f"| Water: **{p['water_ml']:.3f} mL**")

    st.subheader("Energy → best strength")
    e = st.number_input("Energy per query (Wh)", min_value=0.0, value=0.5, key="e")
    q2 = st.number_input("Query length (tokens)", min_value=1, value=1000, key="q2")
    if st.button("Predict strength"):
        st.write(f"Best strength at that energy: **{ml_model.predict_strength(e, q2):.1f}**")
