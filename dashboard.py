import pandas as pd
import streamlit as st

from src.agent import WaterIntakeAgent
from src.database import get_intake_history, get_today_intake_summary, log_intake

st.set_page_config(page_title="AI Water Tracker", page_icon="💧", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 2rem;}
    .hero {
        padding: 1.5rem 1.75rem;
        border-radius: 20px;
        background: linear-gradient(135deg, #0f766e 0%, #14b8a6 45%, #99f6e4 100%);
        color: white;
        box-shadow: 0 16px 40px rgba(15, 118, 110, 0.18);
        margin-bottom: 1rem;
    }
    .card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 18px;
        padding: 1rem 1.1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if "tracker_started" not in st.session_state:
    st.session_state.tracker_started = False
if "last_feedback" not in st.session_state:
    st.session_state.last_feedback = ""

if not st.session_state.tracker_started:
    st.markdown(
        """
        <div class="hero">
            <h1 style="margin-bottom:0.4rem;">💧 AI Water Tracker</h1>
            <p style="font-size:1.1rem; margin-bottom:0.4rem;">
                Suivez votre hydratation avec un tableau de bord plus lisible et une analyse IA plus fiable.
            </p>
            <p style="margin:0;">
                Le coach IA passe maintenant par LangChain et l'API Chat Completions de Hugging Face.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.info("Modele par defaut: `openai/gpt-oss-120b:cerebras` via `https://router.huggingface.co/v1`.")
    if st.button("Commencer le suivi", type="primary", width="stretch"):
        st.session_state.tracker_started = True
        st.rerun()
else:
    st.sidebar.header("💧 Saisie des donnees")
    user_id = st.sidebar.text_input("ID utilisateur", value="user_1")
    daily_goal = st.sidebar.slider("Objectif journalier (ml)", min_value=1000, max_value=4000, step=100, value=2000)
    intake = st.sidebar.number_input("Eau consommee (ml)", min_value=0, step=100, value=250)

    if st.sidebar.button("Enregistrer", type="primary", width="stretch"):
        with st.spinner("Analyse IA en cours..."):
            log_intake(user_id, intake)
            today_summary = get_today_intake_summary(user_id)
            agent = WaterIntakeAgent()
            st.session_state.last_feedback = agent.analyze_intake(
                latest_intake_ml=intake,
                total_today_ml=today_summary["total_ml"],
                goal_ml=daily_goal,
                entry_count=today_summary["entry_count"],
                last_logged_at=today_summary["last_logged_at"],
            )
        st.success("Donnees enregistrees avec succes.")

    if st.sidebar.button("Retour a l'accueil", width="stretch"):
        st.session_state.tracker_started = False
        st.rerun()

    st.markdown(
        f"""
        <div class="hero" style="margin-top:0.5rem;">
            <h2 style="margin-bottom:0.25rem;">Tableau de bord de {user_id}</h2>
            <p style="margin:0;">Visualisez votre progression, vos tendances journalieres et le dernier conseil du coach IA.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    history = get_intake_history(user_id)
    if history:
        df = pd.DataFrame(history, columns=["Consommation (ml)", "Date", "Horodatage"])
        df["Date"] = pd.to_datetime(df["Date"])
        df["Horodatage"] = pd.to_datetime(df["Horodatage"])
        df_chart = (
            df.groupby("Date", as_index=False)["Consommation (ml)"]
            .sum()
            .sort_values("Date")
        )

        today_summary = get_today_intake_summary(user_id)
        today_total = int(today_summary["total_ml"])
        avg_daily = float(df_chart["Consommation (ml)"].mean())
        best_day = int(df_chart["Consommation (ml)"].max())
        progress = min(today_total / daily_goal, 1.0) if daily_goal else 0.0

        col1, col2, col3 = st.columns(3)
        col1.metric("Total aujourd'hui", f"{today_total} ml", f"{today_total - daily_goal} vs objectif")
        col2.metric("Moyenne journaliere", f"{avg_daily:.0f} ml")
        col3.metric("Meilleure journee", f"{best_day} ml")

        st.markdown("### Progression du jour")
        st.progress(progress, text=f"{today_total} ml sur {daily_goal} ml")

        if st.session_state.last_feedback:
            st.markdown("### Analyse IA")
            st.markdown(f'<div class="card">{st.session_state.last_feedback}</div>', unsafe_allow_html=True)

        chart_col, summary_col = st.columns([1.6, 1])
        with chart_col:
            st.markdown("### Evolution journaliere")
            chart_data = df_chart.copy()
            chart_data["Date"] = chart_data["Date"].dt.strftime("%Y-%m-%d")
            st.area_chart(chart_data.set_index("Date"))

        with summary_col:
            remaining = max(daily_goal - today_total, 0)
            status = "Objectif atteint" if today_total >= daily_goal else "Encore un effort"
            st.markdown("### Resume")
            st.markdown(
                f"""
                <div class="card">
                    <strong>Statut du jour:</strong> {status}<br/>
                    <strong>Reste a boire:</strong> {remaining} ml<br/>
                    <strong>Nombre d'entrees aujourd'hui:</strong> {today_summary["entry_count"]}<br/>
                    <strong>Jours suivis:</strong> {len(df_chart)}
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("### Detail des entrees")
        df_display = df.sort_values("Horodatage", ascending=False).copy()
        df_display["Date"] = df_display["Date"].dt.strftime("%Y-%m-%d")
        df_display["Heure"] = df_display["Horodatage"].dt.strftime("%H:%M")
        df_display = df_display[["Consommation (ml)", "Date", "Heure"]]
        st.dataframe(df_display, width="stretch", hide_index=True)
    else:
        st.info("Aucune donnee enregistree pour cet utilisateur. Commencez par saisir votre consommation.")
