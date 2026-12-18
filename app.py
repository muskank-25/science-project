"""Streamlit viewer.  Run:  streamlit run app.py
(flags.csv and anomaly_catalogue.csv must be in the same folder as app.py)"""
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(layout="wide", page_title="Solar wind anomalies")

BASE = Path(__file__).parent


@st.cache_data
def load():
    r = pd.read_csv(BASE / "flags.csv", index_col=0, parse_dates=True)
    c = pd.read_csv(BASE / "anomaly_catalogue.csv", parse_dates=["start", "end"])
    return r, c


res, cat = load()

METHODS = {
    "Statistical": "stat_flag",
    "Isolation Forest": "if_flag",
    "LOF": "lof_flag",
    "Consensus (Stat & IF)": "consensus",
}
PREFIX = {
    "Statistical": "Statistical",
    "Isolation Forest": "IsolationForest",
    "LOF": "LOF",
    "Consensus (Stat & IF)": "Consensus",
}

st.title("Solar wind anomaly detection (OMNI2 hourly)")

m = st.sidebar.selectbox("Method", list(METHODS))
only_geo = st.sidebar.checkbox("Only geoeffective intervals (Dst <= -50 nT)")

cm = cat[cat.method.str.startswith(PREFIX[m])]
if only_geo:
    cm = cm[cm.geoeffective]
st.sidebar.write(f"{len(cm)} intervals")

lo, hi = res.index.min().date(), res.index.max().date()
dates = st.sidebar.date_input(
    "Date range",
    (pd.Timestamp("2024-05-01").date(), pd.Timestamp("2024-05-20").date()),
    min_value=lo,
    max_value=hi,
)

if not isinstance(dates, (tuple, list)) or len(dates) != 2:
    st.info("Select both a start and an end date in the sidebar.")
    st.stop()
d0, d1 = dates

w = res.loc[str(d0):str(d1)]
flag = w[METHODS[m]].fillna(False).astype(bool)

fig = make_subplots(
    rows=5, cols=1, shared_xaxes=True, vertical_spacing=0.02,
    subplot_titles=("V [km/s]", "Np [cm-3]", "|B| & Bz [nT]", "Tp [K]", "Dst [nT]"),
)
for i, c in enumerate(["V", "Np", "B", "Tp", "Dst"], 1):
    fig.add_trace(
        go.Scatter(x=w.index, y=w[c], mode="lines", line=dict(width=1), name=c),
        row=i, col=1,
    )
    fig.add_trace(
        go.Scatter(x=w.index[flag], y=w[c][flag], mode="markers",
                   marker=dict(color="red", size=4),
                   name=f"{c} anomalous", showlegend=False),
        row=i, col=1,
    )
fig.add_trace(
    go.Scatter(x=w.index, y=w["Bz"], mode="lines",
               line=dict(width=1, color="firebrick"), name="Bz"),
    row=3, col=1,
)
fig.update_yaxes(type="log", row=4, col=1)
fig.update_layout(height=900, margin=dict(t=30))
st.plotly_chart(fig, width="stretch")

st.subheader("Interval summary")
inwin = cm[(cm.end >= pd.Timestamp(d0)) & (cm.start <= pd.Timestamp(d1))]
st.dataframe(
    inwin[["start", "end", "duration_h", "Vmax", "Npmax", "Tpmax", "Bmax",
           "Bz_min", "Dst_min", "storm_class", "type_guess"]],
    width="stretch",
)

st.subheader("Method comparison (flagged hours in range)")
st.table(
    pd.DataFrame(
        {k: [int(w[v].fillna(False).astype(bool).sum())] for k, v in METHODS.items()},
        index=["flagged hours"],
    )
)
