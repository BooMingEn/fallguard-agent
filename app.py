import json
from pathlib import Path

import pandas as pd
import streamlit as st

# -----------------------------
# Page configuration
# -----------------------------
st.set_page_config(
    page_title="FallGuard Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------
# Demo data
# -----------------------------
# These values come from the current Colab screenshots.
# They are temporary and should be replaced by the final team results.
DEMO = {
    "dataset": {
        "total_rows": 209526,
        "train": 126975,
        "validation": 45193,
        "test": 37358,
        "features": 32,
        "classes": ["NORMAL", "FALL", "STATIONARY", "LYING"],
    },
    "model": {
        "name": "PyTorch ANN / MLP",
        "architecture": "32 → 64 → 32 → 4",
        "dropout": 0.2,
        "best_epoch": 16,
        "best_val_macro_f1": 0.6640,
        "fall_recall_validation": 0.7750,
    },
    # Test confusion matrix as shown in the current Colab output.
    "confusion_matrix": [
        [20000, 3057, 1, 6],
        [3595, 9905, 0, 0],
        [0, 0, 713, 71],
        [1, 0, 301, 123],
    ],
}


def load_metrics():
    """Load future team results if data/metrics.json exists."""
    path = Path(__file__).parent / "data" / "metrics.json"
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f), False
        except Exception as exc:
            st.warning(f"Could not read metrics.json: {exc}")
    return DEMO, True


metrics, using_demo = load_metrics()

labels = metrics["dataset"]["classes"]
cm = pd.DataFrame(
    metrics["confusion_matrix"],
    index=labels,
    columns=labels,
)

total_test = int(cm.to_numpy().sum())
accuracy = float(cm.to_numpy().trace() / total_test) if total_test else 0.0

# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:
    st.title("🛡️ FallGuard")
    st.caption("AI-Based Fall Detection & Intelligent Emergency Monitoring")

    st.divider()
    st.subheader("System")
    st.success("Model loaded" if not using_demo else "Demo results active")

    if using_demo:
        st.info(
            "The dashboard is currently using temporary results from the "
            "Colab training screenshots. Replace data/metrics.json when the "
            "team has finalized the model."
        )

    st.divider()
    st.caption("Current model")
    st.write(metrics["model"]["name"])
    st.write(f"Architecture: `{metrics['model']['architecture']}`")

# -----------------------------
# Header
# -----------------------------
st.title("FallGuard Dashboard")
st.caption(
    "Intelligent monitoring interface for IMU-based activity and fall classification"
)

if using_demo:
    st.warning(
        "DEMO MODE — current metrics are temporary. "
        "They will be replaced by the final team training results."
    )

# -----------------------------
# KPI cards
# -----------------------------
c1, c2, c3, c4 = st.columns(4)

c1.metric("Test Samples", f"{metrics['dataset']['test']:,}")
c2.metric("Test Accuracy", f"{accuracy * 100:.1f}%")
c3.metric(
    "Validation Macro-F1",
    f"{metrics['model']['best_val_macro_f1']:.3f}",
)
c4.metric(
    "Validation FALL Recall",
    f"{metrics['model']['fall_recall_validation'] * 100:.1f}%",
)

# -----------------------------
# Tabs
# -----------------------------
tab_monitor, tab_model, tab_data, tab_agent = st.tabs(
    ["📊 Monitoring", "🧠 Model Performance", "📁 Dataset", "🤖 Agentic AI"]
)

# -----------------------------
# Monitoring
# -----------------------------
with tab_monitor:
    st.subheader("Current Detection Status")

    left, right = st.columns([1, 2])

    with left:
        st.markdown("### 🟢 NORMAL")
        st.caption("Demo status — real-time inference will be connected later.")

        if st.button("Simulate FALL event", type="primary"):
            st.session_state["demo_status"] = "FALL"

        if st.button("Reset status"):
            st.session_state["demo_status"] = "NORMAL"

    with right:
        status = st.session_state.get("demo_status", "NORMAL")

        if status == "FALL":
            st.error("🔴 FALL DETECTED")
            st.warning("This is a dashboard simulation. No emergency action is triggered.")
        else:
            st.success("🟢 NO FALL DETECTED")

        st.markdown("#### Recent Detection Events")

        events = pd.DataFrame(
            [
                ["09:02", "NORMAL", "91.2%", "Demo"],
                ["09:03", "NORMAL", "88.7%", "Demo"],
                ["09:04", "STATIONARY", "79.5%", "Demo"],
                ["09:05", status, "—", "Simulation" if status == "FALL" else "Demo"],
            ],
            columns=["Time", "Prediction", "Probability", "Source"],
        )
        st.dataframe(events, use_container_width=True, hide_index=True)

# -----------------------------
# Model Performance
# -----------------------------
with tab_model:
    st.subheader("ANN / MLP Performance")

    a, b = st.columns(2)

    with a:
        st.markdown("#### Model Configuration")
        st.write(f"**Model:** {metrics['model']['name']}")
        st.write(f"**Architecture:** {metrics['model']['architecture']}")
        st.write(f"**Dropout:** {metrics['model']['dropout']}")
        st.write(f"**Best epoch:** {metrics['model']['best_epoch']}")

    with b:
        st.markdown("#### Validation Result")
        st.metric(
            "Best Validation Macro-F1",
            f"{metrics['model']['best_val_macro_f1']:.4f}",
        )
        st.metric(
            "Validation FALL Recall",
            f"{metrics['model']['fall_recall_validation'] * 100:.1f}%",
        )

    st.divider()

    st.markdown("#### Test Confusion Matrix")
    st.dataframe(cm, use_container_width=True)

    st.caption(
        "Rows = true labels; columns = predicted labels. "
        "The matrix will be replaced automatically when final results are supplied."
    )

    st.markdown("#### Test Class Totals")
    test_totals = pd.DataFrame(
        {
            "Class": labels,
            "Actual samples": cm.sum(axis=1).astype(int).values,
            "Correct predictions": pd.Series(
                [cm.loc[x, x] for x in labels], index=labels
            ).astype(int).values,
        }
    )
    st.dataframe(test_totals, use_container_width=True, hide_index=True)

# -----------------------------
# Dataset
# -----------------------------
with tab_data:
    st.subheader("Dataset Overview")

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Total rows", f"{metrics['dataset']['total_rows']:,}")
    d2.metric("Training", f"{metrics['dataset']['train']:,}")
    d3.metric("Validation", f"{metrics['dataset']['validation']:,}")
    d4.metric("Test", f"{metrics['dataset']['test']:,}")

    st.markdown("#### Input / Output")
    st.write(f"**Input features:** {metrics['dataset']['features']}")
    st.write(f"**Classes:** {', '.join(labels)}")

    st.markdown("#### Split")
    split_df = pd.DataFrame(
        {
            "Split": ["Train", "Validation", "Test"],
            "Samples": [
                metrics["dataset"]["train"],
                metrics["dataset"]["validation"],
                metrics["dataset"]["test"],
            ],
        }
    )
    st.bar_chart(split_df.set_index("Split"))

# -----------------------------
# Agentic AI placeholder
# -----------------------------
with tab_agent:
    st.subheader("Agentic AI — Integration Stage")

    st.info(
        "This section is intentionally a placeholder. The ANN should be "
        "connected first; the goal-directed agent will be added after the "
        "prediction pipeline is stable."
    )

    st.markdown(
        """
        **Planned workflow**

        1. ANN detects an activity.
        2. Agent analyses the detected event.
        3. Agent retrieves relevant event/context information.
        4. Agent decides the appropriate response.
        5. Agent generates an alert or incident report.
        """
    )

    st.warning("Agentic AI is not connected yet.")
