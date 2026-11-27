import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="IDS — Intrusion Detection System",
    page_icon="🛡️",
    layout="wide",
)

MODEL_DIR = "saved_models"

@st.cache_resource
def load_artifacts():
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    models = {
        "KNN":                   joblib.load(os.path.join(MODEL_DIR, "knn.pkl")),
        "Logistic Regression":   joblib.load(os.path.join(MODEL_DIR, "logistic_regression.pkl")),
        "Bernoulli Naive Bayes": joblib.load(os.path.join(MODEL_DIR, "bernoulli_nb.pkl")),
        "Decision Tree":         joblib.load(os.path.join(MODEL_DIR, "decision_tree.pkl")),
    }
    return scaler, models

try:
    scaler, models = load_artifacts()
    models_loaded = True
except Exception as e:
    models_loaded = False
    load_error = str(e)

st.title("🛡️ Intrusion Detection System")
st.markdown("Powered by **KNN · Logistic Regression · Bernoulli NB · Decision Tree**")
st.divider()

if not models_loaded:
    st.error(f"⚠️ Could not load models from `{MODEL_DIR}/`. Make sure saved_models/ is present.\n\n`{load_error}`")
    st.stop()

FEATURE_NAMES = [
    "duration","protocol_type","service","flag","src_bytes","dst_bytes",
    "land","wrong_fragment","urgent","hot","num_failed_logins","logged_in",
    "num_compromised","root_shell","su_attempted","num_root","num_file_creations",
    "num_shells","num_access_files","num_outbound_cmds","is_host_login",
    "is_guest_login","count","srv_count","serror_rate","srv_serror_rate",
    "rerror_rate","srv_rerror_rate","same_srv_rate","diff_srv_rate",
    "srv_diff_host_rate","dst_host_count","dst_host_srv_count",
    "dst_host_same_srv_rate","dst_host_diff_srv_rate","dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate","dst_host_serror_rate","dst_host_srv_serror_rate",
    "dst_host_rerror_rate","dst_host_srv_rerror_rate",
]

PROTOCOL_MAP = {"tcp": 2, "udp": 1, "icmp": 0}
SERVICE_MAP   = {"http": 20, "ftp": 14, "smtp": 47, "ssh": 51, "dns": 8,
                 "ftp_data": 15, "other": 34, "private": 38}
FLAG_MAP      = {"SF": 9, "S0": 5, "REJ": 4, "RSTO": 6, "S1": 6, "S2": 7, "S3": 8, "OTH": 3}

st.sidebar.header("⚙️ Settings")
selected_models = st.sidebar.multiselect(
    "Choose model(s) to run", list(models.keys()), default=list(models.keys())
)
show_raw = st.sidebar.checkbox("Show raw feature vector", value=False)

def predict(feature_vector: np.ndarray):
    X_sc  = scaler.transform([feature_vector])
    X_bin = (X_sc > 0).astype(int)
    out   = {}
    for name in selected_models:
        model = models[name]
        X_in  = X_bin if name == "Bernoulli Naive Bayes" else X_sc
        pred  = model.predict(X_in)[0]
        prob  = model.predict_proba(X_in)[0] if hasattr(model, "predict_proba") else None
        out[name] = {"pred": pred, "prob": prob}
    return out

def render_results(results: dict):
    cols = st.columns(len(results))
    for col, (name, res) in zip(cols, results.items()):
        pred  = res["pred"]
        label = "🚨 ATTACK" if pred == 1 else "✅ NORMAL"
        color = "red" if pred == 1 else "green"
        with col:
            st.markdown(f"**{name}**")
            st.markdown(f"<h3 style='color:{color}'>{label}</h3>", unsafe_allow_html=True)
            if res["prob"] is not None:
                conf = res["prob"][pred] * 100
                st.progress(int(conf), text=f"Confidence: {conf:.1f}%")

def predict_batch(df: pd.DataFrame):
    X     = df[FEATURE_NAMES].values.astype(float)
    X_sc  = scaler.transform(X)
    X_bin = (X_sc > 0).astype(int)
    result_df = df.copy()
    for name in selected_models:
        model = models[name]
        X_in  = X_bin if name == "Bernoulli Naive Bayes" else X_sc
        preds = model.predict(X_in)
        result_df[f"{name}_pred"] = ["ATTACK" if p == 1 else "NORMAL" for p in preds]
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_in)
            result_df[f"{name}_conf%"] = (probs[np.arange(len(preds)), preds] * 100).round(1)
    return result_df

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔍 Single Prediction", "📋 Preset Scenarios", "📂 CSV Batch Analysis"])

# ── Tab 1 ─────────────────────────────────────────────────────────────────────
with tab1:
    st.subheader("Enter Network Connection Features")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Connection basics**")
        duration       = st.number_input("duration (s)",         min_value=0, value=0)
        protocol_type  = st.selectbox("protocol_type",           list(PROTOCOL_MAP.keys()))
        service        = st.selectbox("service",                 list(SERVICE_MAP.keys()))
        flag           = st.selectbox("flag",                    list(FLAG_MAP.keys()))
        src_bytes      = st.number_input("src_bytes",            min_value=0, value=215)
        dst_bytes      = st.number_input("dst_bytes",            min_value=0, value=45076)
    with c2:
        st.markdown("**Content features**")
        land              = st.selectbox("land",                 [0, 1])
        wrong_fragment    = st.number_input("wrong_fragment",    min_value=0, value=0)
        urgent            = st.number_input("urgent",            min_value=0, value=0)
        hot               = st.number_input("hot",               min_value=0, value=0)
        num_failed_logins = st.number_input("num_failed_logins", min_value=0, value=0)
        logged_in         = st.selectbox("logged_in",            [0, 1], index=1)
        num_compromised   = st.number_input("num_compromised",   min_value=0, value=0)
        root_shell        = st.selectbox("root_shell",           [0, 1])
        su_attempted      = st.selectbox("su_attempted",         [0, 1])
        num_root          = st.number_input("num_root",          min_value=0, value=0)
    with c3:
        st.markdown("**Traffic stats**")
        count              = st.number_input("count",            min_value=0, value=2)
        srv_count          = st.number_input("srv_count",        min_value=0, value=2)
        serror_rate        = st.slider("serror_rate",            0.0, 1.0, 0.0)
        rerror_rate        = st.slider("rerror_rate",            0.0, 1.0, 0.0)
        same_srv_rate      = st.slider("same_srv_rate",          0.0, 1.0, 1.0)
        diff_srv_rate      = st.slider("diff_srv_rate",          0.0, 1.0, 0.0)
        dst_host_count     = st.number_input("dst_host_count",   min_value=0, max_value=255, value=255)
        dst_host_srv_count = st.number_input("dst_host_srv_count", min_value=0, max_value=255, value=255)

    fv = np.array([
        duration, PROTOCOL_MAP[protocol_type], SERVICE_MAP[service], FLAG_MAP[flag],
        src_bytes, dst_bytes, land, wrong_fragment, urgent, hot,
        num_failed_logins, logged_in, num_compromised, root_shell, su_attempted,
        num_root, 0, 0, 0, 0, 0, 0,
        count, srv_count, serror_rate, serror_rate, rerror_rate, rerror_rate,
        same_srv_rate, diff_srv_rate, 0.0,
        dst_host_count, dst_host_srv_count,
        same_srv_rate, diff_srv_rate, 0.0, 0.0,
        serror_rate, serror_rate, rerror_rate, rerror_rate,
    ], dtype=float)

    if show_raw:
        with st.expander("Raw feature vector"):
            st.write(dict(zip(FEATURE_NAMES, fv)))

    if st.button("🔍 Run Detection", type="primary", use_container_width=True):
        if not selected_models:
            st.warning("Select at least one model in the sidebar.")
        else:
            render_results(predict(fv))

# ── Tab 2 ─────────────────────────────────────────────────────────────────────
with tab2:
    st.subheader("Quick Scenario Tests")
    SCENARIOS = {
        "Normal HTTP":    np.array([0,2,20,9,215,45076,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,2,2,0,0,0,0,1,0,0,255,255,1,0,0,0,0,0,0,0], dtype=float),
        "DoS SYN Flood":  np.array([0,2,20,5,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,511,511,1,1,0,0,1,0,0,255,255,1,0,0,0,1,1,0,0], dtype=float),
        "Port Scan":      np.array([0,2,34,9,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,0,0,0,0,0,1,1,1,1,0,1,0,0,0,0,0,0], dtype=float),
        "R2L Brute Force":np.array([0,2,14,9,105,146,0,0,0,0,5,0,0,0,0,0,0,0,0,0,0,0,1,1,0,0,0,0,1,0,0,1,1,1,0,0,0,0,0,0,0], dtype=float),
    }
    s_cols = st.columns(len(SCENARIOS))
    for col, (name, fv) in zip(s_cols, SCENARIOS.items()):
        with col:
            if st.button(f"▶ {name}", use_container_width=True):
                st.session_state["active_scenario"] = name
                st.session_state["scenario_fv"]     = fv

    if "active_scenario" in st.session_state:
        st.markdown(f"#### Results for: **{st.session_state['active_scenario']}**")
        if not selected_models:
            st.warning("Select at least one model in the sidebar.")
        else:
            render_results(predict(st.session_state["scenario_fv"]))

# ── Tab 3 — CSV Batch ─────────────────────────────────────────────────────────
with tab3:
    st.subheader("📂 CSV Batch Analysis")
    st.markdown(
        "Upload a CSV with the **41 NSL-KDD feature columns**. "
        "Every selected model runs on each row — get a summary + full colour-coded results table."
    )

    with st.expander("📋 Required column names"):
        st.code(", ".join(FEATURE_NAMES))

    uploaded = st.file_uploader("Upload CSV file", type=["csv"])

    if uploaded:
        try:
            df = pd.read_csv(uploaded)
            missing = [c for c in FEATURE_NAMES if c not in df.columns]
            if missing:
                st.error(f"❌ Missing columns: {missing}")
            else:
                st.success(f"Loaded **{len(df)} rows** ✅")

                with st.expander("Preview raw data"):
                    st.dataframe(df.head(10), use_container_width=True)

                if not selected_models:
                    st.warning("Select at least one model in the sidebar.")
                else:
                    with st.spinner("Running detection on all rows..."):
                        result_df = predict_batch(df)

                    st.divider()
                    st.markdown("### 📊 Summary")

                    sum_cols = st.columns(len(selected_models))
                    for col, name in zip(sum_cols, selected_models):
                        total   = len(result_df)
                        attacks = (result_df[f"{name}_pred"] == "ATTACK").sum()
                        normal  = total - attacks
                        with col:
                            st.markdown(f"**{name}**")
                            st.metric("🚨 Attacks detected", attacks)
                            st.metric("✅ Normal traffic",   normal)
                            conf_col = f"{name}_conf%"
                            if conf_col in result_df.columns:
                                st.metric("Avg Confidence", f"{result_df[conf_col].mean():.1f}%")

                    st.divider()
                    st.markdown("### 📋 Full Results Table")
                    st.caption("Rows flagged as ATTACK by the first model are highlighted in red.")

                    first_pred = f"{selected_models[0]}_pred"

                    def highlight_row(row):
                        color = "background-color:#ffe5e5" if row[first_pred] == "ATTACK" else ""
                        return [color] * len(row)

                    st.dataframe(
                        result_df.style.apply(highlight_row, axis=1),
                        use_container_width=True,
                        height=420,
                    )

                    st.download_button(
                        label="⬇️ Download Results CSV",
                        data=result_df.to_csv(index=False).encode("utf-8"),
                        file_name="ids_results.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )

        except Exception as e:
            st.error(f"Error processing file: {e}")

st.divider()
st.caption("IDS Demo — NSL-KDD dataset · Models trained in Colab")
