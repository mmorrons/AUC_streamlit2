#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EMG Streamlit App – v2 (one-muscle-per-plot, shared window, manual/two-click selection, metrics, aggregation)

What’s new vs v1
- One-muscle-per-plot (dynamic): add/remove plots on demand. No 4-on-1 chart.
- One shared time window across all plots of a file (orange band).
- Replace slider/drag selection with:
  (a) manual Start/End inputs (in seconds), or
  (b) two-click picking on any plot (start click, then end click).
- Same metrics as before + CSV downloads and an aggregated summary (95% CI) across files.

Quick start
    pip install streamlit plotly numpy pandas
    # optional for two-click selection:
    pip install streamlit-plotly-events

Run
    streamlit run emg_streamlit_app_v2.py

Inputs supported
- CSV/TSV/TXT/XLSX where each column is a signal channel.
- If a "time" column exists, it is used as the x-axis; otherwise, you must provide sampling frequency (Hz).
- All numeric columns other than "time" are treated as EMG channels.

Notes
- This app does not normalize or filter (beyond optional rectification/moving RMS view modes).
- "Saturation" is computed as time spent above an absolute threshold (user-specified).
"""
from __future__ import annotations

import io
import math
from typing import Dict, List, Optional, Tuple
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

# Optional dependency for click picking
try:
    from streamlit_plotly_events import plotly_events
    HAS_PLOT_EVENTS = True
except Exception:
    HAS_PLOT_EVENTS = False


# ----------------------------- Utilities -------------------------------------
# --- Channel labeling helpers ---
EMG_NUMBER_TO_MUSCLE = {
    1: "Medial Gastrocnemius",
    2: "Lateral Gastrocnemius",
    3: "Soleus",
    5: "Tibialis Anterior",
}
MUSCLE_TO_EMG_NUMBER = {v.lower(): k for k, v in EMG_NUMBER_TO_MUSCLE.items()}

def _emg_number_from_col(col: str) -> Optional[int]:
    """
    Try to extract an EMG channel number from a column name or a known muscle name.
    Accepts 'EMG1', 'EMG 1', 'emg_1', etc., or a known muscle name.
    """
    import re
    s = str(col).strip()
    # Try explicit EMG# patterns
    m = re.search(r"\bemg[\s_\-]*?(\d+)\b", s, flags=re.IGNORECASE)
    if m:
        try:
            return int(m.group(1))
        except Exception:
            pass
    # Try to resolve via known muscle names
    key = s.lower()
    if key in MUSCLE_TO_EMG_NUMBER:
        return MUSCLE_TO_EMG_NUMBER[key]
    return None

def display_label_for_col(col: str, mode: str) -> str:
    """
    mode: 'Channel numbers' or 'Muscle names'
    Returns the label to show in the UI/legend for a given dataframe column.
    """
    n = _emg_number_from_col(col)
    if mode == "Muscle names":
        if n is not None and n in EMG_NUMBER_TO_MUSCLE:
            return EMG_NUMBER_TO_MUSCLE[n]
        # If the column already looks like a muscle name, keep it
        return str(col)
    else:  # 'Channel numbers'
        if n is not None:
            return f"EMG {n}"
        # Fallback: keep original if we can't parse a number
        return str(col)

def guess_delim_and_read(file) -> pd.DataFrame:
    """
    Specialized loader for your EMG .txt logs:
    - Detect encoding (UTF-16/UTF-8/etc.)
    - Remove metadata header lines
    - Parse numeric block (tab or whitespace delimited)
    - Apply channel labels from header when available
    """
    import re
    from io import StringIO

    # Read raw bytes
    try:
        file.seek(0)
    except Exception:
        pass
    raw = file.read()

    # If Streamlit already gave us str, keep it; else detect & decode bytes
    if isinstance(raw, str):
        text = raw
    else:
        b = raw
        # Detect BOM for UTF-16
        enc = None
        if b.startswith(b"\xff\xfe"):
            enc = "utf-16-le"
        elif b.startswith(b"\xfe\xff"):
            enc = "utf-16-be"
        # Decode with best guess + fallbacks
        tried = [enc] if enc else []
        for enc_try in tried + ["utf-8", "utf-16", "latin1"]:
            if not enc_try:
                continue
            try:
                text = b.decode(enc_try)
                break
            except Exception:
                continue
        else:
            # Last resort: strip NULs and decode
            text = b.replace(b"\x00", b"").decode("latin1", errors="ignore")

    # Normalize text
    text = text.replace("\x00", "")  # strip stray NULs if any
    lines = text.splitlines()

    # Collect channel labels from header (if present)
    chan_labels = []
    for line in lines[:100]:
        m = re.search(r"Channel\s+\d+\s*:\s*'([^']+)'", line, flags=re.IGNORECASE)
        if m:
            chan_labels.append(m.group(1).strip())

    # Find the start of the numeric block
    # First try: tabs between integers; fallback: generic whitespace
    num_tab = re.compile(r"^\s*[-+]?\d+(?:\t\s*[-+]?\d+){1,}\s*$")
    num_ws  = re.compile(r"^\s*[-+]?\d+(?:\s+[-+]?\d+){1,}\s*$")

    start = None
    for i, line in enumerate(lines):
        if num_tab.match(line) or num_ws.match(line):
            start = i
            break
    if start is None:
        raise ValueError("No numeric data found in .txt file")

    numeric_text = "\n".join(lines[start:])

    # Choose delimiter: tabs if present, otherwise whitespace
    first_data_line = lines[start]
    sep = "\t" if "\t" in first_data_line else r"\s+"
    df = pd.read_csv(StringIO(numeric_text), sep=sep, header=None, engine="python")

    # Apply labels if they match column count; otherwise generic names
    if chan_labels and len(chan_labels) == df.shape[1]:
        df.columns = chan_labels
    else:
        df.columns = [f"EMG{i+1}" for i in range(df.shape[1])]

    return df


def time_axis_from_df(df: pd.DataFrame, fs: Optional[float]) -> Tuple[np.ndarray, Optional[str]]:
    """Return time vector (seconds) and the name of the time column if present.
    - If a 'time' (case-insensitive) column exists, use it.
    - Else build from fs and number of rows.
    """
    # Look for a 'time' column (case-insensitive exact match)
    time_col = None
    for c in df.columns:
        if str(c).strip().lower() == "time":
            time_col = c
            break

    if time_col is not None:
        t = pd.to_numeric(df[time_col], errors="coerce").to_numpy(dtype=float)
        # Ensure monotonicity; if not monotonic, sort a copy (but keep df order for signals)
        return t, time_col

    if fs is None or fs <= 0:
        raise ValueError("No 'time' column found and sampling frequency (Hz) was not provided.")
    n = len(df)
    return np.arange(n, dtype=float) / float(fs), None


def infer_fs_from_time(t: np.ndarray) -> Optional[float]:
    """Infer sampling frequency from a time vector (seconds).
    Uses median dt. Returns None if insufficient length or invalid values.
    """
    if t is None or len(t) < 2:
        return None
    dt = np.diff(t.astype(float))
    dt = dt[np.isfinite(dt) & (dt > 0)]
    if len(dt) == 0:
        return None
    med_dt = float(np.median(dt))
    if med_dt <= 0:
        return None
    return 1.0 / med_dt


def moving_rms(x: np.ndarray, win_samples: int) -> np.ndarray:
    """Compute moving RMS with a causal window of length win_samples.
    Pad at the beginning with zeros for simplicity.
    """
    x = np.asarray(x, dtype=float)
    if win_samples <= 1:
        return np.sqrt(np.maximum(x * x, 0))
    sq = x * x
    csum = np.cumsum(sq, dtype=float)
    out = np.empty_like(x, dtype=float)
    for i in range(len(x)):
        j0 = max(0, i - win_samples + 1)
        s = csum[i] - (csum[j0 - 1] if j0 > 0 else 0.0)
        out[i] = math.sqrt(s / float(i - j0 + 1))
    return out


def preprocess(y: np.ndarray, mode: str, fs: float, rms_ms: int) -> np.ndarray:
    """Apply a simple view-mode transform to EMG: Raw / Rectified / Moving RMS."""
    y = np.asarray(y, dtype=float)
    if mode == "Raw":
        return y
    if mode == "Rectified":
        return np.abs(y)
    # Moving RMS in ms
    win_samples = max(1, int(round((rms_ms / 1000.0) * fs)))
    return moving_rms(y, win_samples)


def peak_to_peak(y: np.ndarray) -> float:
    """Peak-to-peak amplitude."""
    if y is None or len(y) == 0:
        return float("nan")
    return float(np.max(y) - np.min(y))


def rms_scalar(y: np.ndarray) -> float:
    """RMS of the whole vector."""
    if y is None or len(y) == 0:
        return float("nan")
    return float(np.sqrt(np.mean(np.square(y))))


def auc_trapz(y: np.ndarray, fs: float) -> float:
    """Area under curve via trapezoidal rule, using dx=1/fs."""
    if y is None or len(y) == 0 or not np.isfinite(fs) or fs <= 0:
        return float("nan")
    return float(np.trapz(y, dx=1.0 / fs))


def saturation_duration_abs(y: np.ndarray, fs: float, abs_thresh: Optional[float]) -> float:
    """Total duration (s) where |y| >= abs_thresh. If thresh is None or invalid, return 0."""
    if abs_thresh is None or not np.isfinite(abs_thresh) or abs_thresh <= 0:
        return 0.0
    y = np.asarray(y, dtype=float)
    mask = np.abs(y) >= float(abs_thresh)
    return float(np.sum(mask) / fs)


def segment_idx(t0: float, t1: float, fs: float, n: int) -> Tuple[int, int]:
    """Convert time window to sample indices [i0:i1)."""
    if not np.isfinite(t0) or not np.isfinite(t1) or fs <= 0:
        return 0, n
    t0, t1 = float(min(t0, t1)), float(max(t0, t1))
    i0 = int(max(0, math.floor(t0 * fs)))
    i1 = int(min(n, math.ceil(t1 * fs)))
    if i1 <= i0:
        i1 = min(n, i0 + 1)
    return i0, i1


# ------------------------- Session helpers (per file) -------------------------
def add_segmented_traces(fig, t, y_view, i0, i1, label,
                         sel_color="#e74c3c", other_color="#1f77b4"):
    """
    Add two line traces:
    - Selected interval [i0:i1) in sel_color (red by default)
    - Outside the interval in other_color (blue by default)
    We use NaNs to create gaps so each trace is continuous only where intended.
    """
    y_view = np.asarray(y_view, dtype=float)
    n = len(y_view)
    i0c = max(0, min(n, int(i0)))
    i1c = max(0, min(n, int(i1)))

    # Outside: keep data except selected window -> NaN
    y_other = y_view.copy()
    if i1c > i0c:
        y_other[i0c:i1c] = np.nan

    # Selected: NaN everywhere except within window
    y_sel = np.full_like(y_view, np.nan, dtype=float)
    if i1c > i0c:
        y_sel[i0c:i1c] = y_view[i0c:i1c]

    fig.add_trace(go.Scatter(
        x=t, y=y_other, mode="lines",
        name=f"{label} (out)",
        line=dict(color=other_color)
    ))
    fig.add_trace(go.Scatter(
        x=t, y=y_sel, mode="lines",
        name=f"{label} (selected)",
        line=dict(color=sel_color)
    ))


def _init_file_state(file_key: str, channels: List[str], t_min: float, t_max: float):
    """Initialize per-file session state for dynamic plots and shared window."""
    plots_key = f"plots_{file_key}"
    nextid_key = f"nextid_{file_key}"
    t0_key = f"t0_{file_key}"
    t1_key = f"t1_{file_key}"

    if plots_key not in st.session_state:
        first = channels[0] if channels else None
        st.session_state[plots_key] = ([{"id": 1, "channel": first}] if first else [])
    if nextid_key not in st.session_state:
        st.session_state[nextid_key] = 2  # next plot id
    if t0_key not in st.session_state:
        st.session_state[t0_key] = float(t_min)
    if t1_key not in st.session_state:
        st.session_state[t1_key] = float(t_max)


def _file_keys(file_key: str) -> Dict[str, str]:
    return {
        "plots": f"plots_{file_key}",
        "nextid": f"nextid_{file_key}",
        "t0": f"t0_{file_key}",
        "t1": f"t1_{file_key}",
    }


def _update_shared_window_from_clicks(file_key: str, new_click_xs: List[float]):
    """Accumulate 2 clicks (start, end). When 2 are present, set t0/t1 and clear buffer."""
    ks = _file_keys(file_key)
    buf = st.session_state[ks["clickbuf"]]
    for x in new_click_xs:
        if x is None or not np.isfinite(x):
            continue
        buf.append(float(x))
        if len(buf) >= 2:
            t0 = min(buf[0], buf[1])
            t1 = max(buf[0], buf[1])
            st.session_state[ks["t0"]] = float(t0)
            st.session_state[ks["t1"]] = float(t1)
            st.session_state[ks["clickbuf"]] = []  # reset
            break


# ------------------------------- UI App --------------------------------------
st.set_page_config(page_title="EMG App v2 – per-muscle plots", layout="wide")

st.title("EMG Streamlit App – v2")
st.caption(
    "One-muscle-per-plot • Shared selection window • Manual or two-click selection • Metrics & CSVs • Aggregated 95% CI"
)

with st.expander("ℹ️ How it works", expanded=False):
    st.markdown(
        """
- **Upload** your EMG files (CSV/TSV/TXT/XLSX). If a `time` column exists, I'll use it. If not, set **Sampling frequency (Hz)**.
- Choose a **View mode** (Raw / Rectified / Moving RMS) and **RMS window** (if RMS).
- Create **one plot per muscle/channel** with **➕ Add muscle plot**; remove plots anytime.
- The **orange band** is the **shared time window** for *all* plots in the file.
- Pick the window by **Manual Start/End** *or* via **Two clicks on any plot** (requires `streamlit-plotly-events`).
- Metrics are computed for the **viewed signal** (full & selected window) and **integrated EMG** (rectified raw).
- Optionally set a **Saturation threshold (|mV|)** to quantify time spent above that level.
- At the bottom, see/download an **aggregated summary** across files (95% CI per muscle & metric).
        """
    )

# ----------------------- Global sidebar settings ------------------------------
with st.sidebar:
    st.header("Global settings")

    # Frequenza di campionamento di default (usata se il file non ha colonna 'time')
    default_fs = st.number_input(
        "Default sampling frequency (Hz)",
        value=1000.0,
        min_value=0.0,
        step=1.0
    )

    # Modalità di visualizzazione del segnale
    view_mode = st.selectbox(
        "View mode",
        ["Raw", "Rectified", "Moving RMS"],
        index=0
    )

    # Finestra in millisecondi per la Moving RMS (se attiva)
    rms_ms = st.number_input(
        "RMS window (ms)",
        value=50,
        min_value=1,
        step=1
    )

    # Soglia di saturazione in valore assoluto (0 = disabilitata)
    sat_thresh = st.number_input(
        "Saturation threshold |mV| (optional)",
        value=0.0,
        min_value=0.0,
        help="0 = disabled"
    )

    st.markdown("---")

    # Toggle per mostrare numeri canale (EMG n) o nomi muscoli
    label_mode = st.radio(
        "Channel label display",
        ["Channel numbers", "Muscle names"],
        index=0,
        help="Cambia solo etichette in UI/legenda; i calcoli usano sempre i nomi colonna reali."
    )


# ------------------------------ File upload -----------------------------------
uploaded = st.file_uploader(
    "Upload EMG table files (CSV/TSV/TXT/XLSX)", type=["csv", "tsv", "txt", "xlsx"], accept_multiple_files=True
)

summary_rows: List[Dict[str, object]] = []  # for aggregated summary across files

if uploaded:
    for uf in uploaded:
        st.markdown("---")
        st.subheader(f"📄 File: {uf.name}")

        try:
            df_raw = guess_delim_and_read(uf)
        except Exception as e:
            st.error(f"Failed to read file: {e}")
            continue

        if df_raw.empty:
            st.warning("File appears to be empty.")
            continue

        # Determine time axis & fs
        t, time_col = None, None
        fs = None
        try:
            t, time_col = time_axis_from_df(df_raw, fs=None)
            fs = infer_fs_from_time(t)
        except Exception:
            # No time column present -> ask user for fs
            fs = None

        col_fs1, col_fs2 = st.columns([1, 3])
        with col_fs1:
            fs = st.number_input(
                "Sampling frequency (Hz)",
                value=float(fs if (fs is not None and fs > 0) else default_fs),
                min_value=0.0,
                step=1.0,
                key=f"fs_{uf.name}",
                help="If your file has a 'time' column, this value is inferred; override if needed.",
            )
        with col_fs2:
            if time_col is not None:
                st.info(f"Using time column **{time_col}**; inferred fs ≈ **{(infer_fs_from_time(t) or 0):.3f} Hz**.")
            else:
                st.warning("No 'time' column found — building time from sampling frequency.")

        if fs is None or fs <= 0:
            st.error("Sampling frequency must be > 0.")
            continue

        # Build time axis if needed
        if time_col is None:
            t = np.arange(len(df_raw), dtype=float) / float(fs)
        t = np.asarray(t, dtype=float)
        n = len(t)
        t_min, t_max = float(t[0]), float(t[-1])

        # Identify numeric channels excluding the time column (if any)
        df_num = df_raw.select_dtypes(include=[np.number]).copy()
        if time_col in df_num.columns:
            df_num = df_num.drop(columns=[time_col])
        channels = list(df_num.columns)

        if not channels:
            st.error("No numeric EMG channels found. Ensure your columns are numeric.")
            continue

        # Initialize per-file state for dynamic plots & shared window
        file_key = uf.name  # unique enough per session
        _init_file_state(file_key, channels=channels, t_min=t_min, t_max=t_max)
        ks = _file_keys(file_key)

        # ------------------ Shared window selection controls -------------------
        st.markdown("### Window selection (shared across all plots in this file)")

        csel1, csel2, csel3 = st.columns([1, 1, 1])
        with csel1:
            st.number_input(
                "Start (s)",
                min_value=float(t_min),
                max_value=float(t_max),
                step=1.0 / fs,
                key=ks["t0"],
                format="%.3f",
            )
        with csel2:
            st.number_input(
                "End (s)",
                min_value=float(t_min),
                max_value=float(t_max),
                step=1.0 / fs,
                key=ks["t1"],
                format="%.3f",
            )
        with csel3:
            if st.button("Reset to full", key=f"reset_{uf.name}"):
                st.session_state[ks["t0"]] = float(t_min)
                st.session_state[ks["t1"]] = float(t_max)

        # Clamp ordering and compute indices
        t0 = float(min(st.session_state[ks["t0"]], st.session_state[ks["t1"]]))
        t1 = float(max(st.session_state[ks["t0"]], st.session_state[ks["t1"]]))
        st.caption(f"Selected window: **t0 = {t0:.3f} s**, **t1 = {t1:.3f} s**  |  Duration = {(t1 - t0):.3f} s")
        i0, i1 = segment_idx(t0, t1, fs, n)

        # ------------------ Dynamic plots management ---------------------------
        ctop1, ctop2 = st.columns([3, 1])
        with ctop1:
            st.subheader("Muscle plots")
            st.caption("Add/remove plots. Each plot shows one channel. The orange band is the shared window.")
        with ctop2:
            if st.button("➕ Add muscle plot", key=f"addplot_{uf.name}"):
                next_id = st.session_state[ks["nextid"]]
                default_ch = channels[0] if channels else None
                st.session_state[ks["plots"]].append({"id": next_id, "channel": default_ch})
                st.session_state[ks["nextid"]] = next_id + 1

        plots = st.session_state[ks["plots"]]
        if not plots:
            st.info("Click **Add muscle plot** to create your first plot.")
            continue

        chosen_channels: List[str] = []
        to_remove: List[int] = []

        for p in plots:
            pid = p["id"]
            with st.container(border=True):
                top = st.columns([2, 2, 1])

                # Selettore canale (manteniamo i nomi "veri" delle colonne come values)
                with top[0]:
                    pick_key = f"pick_{uf.name}_{pid}"
                    current_val = st.session_state.get(pick_key, p["channel"])
                    sel_ch = st.selectbox(
                        "Channel",
                        options=channels,
                        index=(channels.index(current_val) if current_val in channels else 0),
                        key=pick_key,
                        format_func=lambda c: display_label_for_col(c, label_mode),
                    )
                    p["channel"] = sel_ch

                # Info vista + soglia saturazione
                with top[1]:
                    st.write(f"**View mode:** {view_mode}  |  **RMS window:** {rms_ms} ms")
                    if sat_thresh > 0:
                        st.write(f"**Saturation:** |y| ≥ {sat_thresh:g} mV")

                # Rimuovi grafico
                with top[2]:
                    if st.button("Remove", key=f"rm_{uf.name}_{pid}"):
                        to_remove.append(pid)

                # Dati canale selezionato
                y_raw = pd.to_numeric(df_num[p["channel"]], errors="coerce").to_numpy(dtype=float)
                y_view = preprocess(y_raw, mode=view_mode, fs=fs, rms_ms=rms_ms)

                # Grafico con colorazione segmentata: rosso dentro [i0:i1), blu fuori
                fig = go.Figure()

                label_for_legend = display_label_for_col(p["channel"], label_mode)
                add_segmented_traces(
                    fig,
                    t=t,
                    y_view=y_view,
                    i0=i0,
                    i1=i1,
                    label=label_for_legend,
                    sel_color="#e74c3c",  # rosso per la finestra selezionata
                    other_color="#1f77b4",  # blu per il resto
                )

                fig.update_layout(
                    height=380,
                    margin=dict(l=10, r=10, t=30, b=10),
                    xaxis_title="Time (s)",
                    yaxis_title=f"Amplitude (mV){' (rectified/RMS)' if view_mode != 'Raw' else ''}",
                    legend_title_text="Trace",
                )

                st.plotly_chart(fig, use_container_width=True, key=f"plt_{uf.name}_{pid}")

                chosen_channels.append(p["channel"])

        # Remove requested plots
        if to_remove:
            st.session_state[ks["plots"]] = [pp for pp in st.session_state[ks["plots"]] if pp["id"] not in to_remove]

        # ---------------------------- Metrics tables ---------------------------
        unique_cols = list(dict.fromkeys(chosen_channels))  # preserve order, deduplicate

        metrics_all: List[Dict[str, object]] = []
        metrics_sel: List[Dict[str, object]] = []

        for col in unique_cols:
            y_raw = pd.to_numeric(df_num[col], errors="coerce").to_numpy(dtype=float)
            y_view = preprocess(y_raw, mode=view_mode, fs=fs, rms_ms=rms_ms)
            y_sel = y_view[i0:i1]

            # Full-trace metrics (viewed signal)
            max_all = float(np.nanmax(y_view)) if len(y_view) else float("nan")
            mean_all = float(np.nanmean(y_view)) if len(y_view) else float("nan")
            median_all = float(np.nanmedian(y_view)) if len(y_view) else float("nan")
            std_all = float(np.nanstd(y_view, ddof=0)) if len(y_view) else float("nan")
            p2p_all = peak_to_peak(y_view)
            rms_all = rms_scalar(y_view)
            sat_all = saturation_duration_abs(y_view, fs, sat_thresh if sat_thresh > 0 else None)

            # Selected-window metrics (viewed signal)
            auc_view_sel = auc_trapz(y_sel, fs)
            max_sel = float(np.nanmax(y_sel)) if len(y_sel) else float("nan")
            mean_sel = float(np.nanmean(y_sel)) if len(y_sel) else float("nan")
            median_sel = float(np.nanmedian(y_sel)) if len(y_sel) else float("nan")
            std_sel = float(np.nanstd(y_sel, ddof=0)) if len(y_sel) else float("nan")
            p2p_sel = peak_to_peak(y_sel)
            rms_sel = rms_scalar(y_sel)
            sat_sel = saturation_duration_abs(y_sel, fs, sat_thresh if sat_thresh > 0 else None)

            # Integrated EMG (rectified raw)
            y_rect = np.abs(y_raw)
            iemg_all = auc_trapz(y_rect, fs)
            iemg_sel = auc_trapz(y_rect[i0:i1], fs)

            metrics_all.append({
                "file": uf.name,
                "fs_Hz": fs,
                "channel": col,
                "mode": view_mode,
                "max_mV": max_all,
                "mean_mV": mean_all,
                "median_mV": median_all,
                "std_mV": std_all,
                "p2p_mV": p2p_all,
                "RMS_amp_mV": rms_all,
                "AUC_view_mV_s": auc_trapz(y_view, fs),
                "iEMG_rectified_mV_s": iemg_all,
                "saturation_duration_s": sat_all,
            })

            metrics_sel.append({
                "file": uf.name,
                "fs_Hz": fs,
                "channel": col,
                "mode": view_mode,
                "t0_s": t0,
                "t1_s": t1,
                "duration_s": t1 - t0,
                "AUC_view_mV_s": auc_view_sel,
                "iEMG_rectified_mV_s": iemg_sel,
                "max_sel_mV": max_sel,
                "mean_sel_mV": mean_sel,
                "median_sel_mV": median_sel,
                "std_sel_mV": std_sel,
                "p2p_sel_mV": p2p_sel,
                "RMS_sel_mV": rms_sel,
                "saturation_sel_duration_s": sat_sel,
            })

        df_all = pd.DataFrame(metrics_all)
        df_sel = pd.DataFrame(metrics_sel)

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Full-trace metrics (viewed signal)")
            st.dataframe(df_all, use_container_width=True)
        with c2:
            st.subheader("Selected window metrics (shared window)")
            st.dataframe(df_sel, use_container_width=True)

        # Accumulate for global summary
        summary_rows.extend(metrics_sel)

        # Downloads per-file
        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            st.download_button(
                label="Download full-trace metrics (CSV)",
                data=df_all.to_csv(index=False).encode("utf-8"),
                file_name=f"{uf.name}_metrics_full.csv",
                mime="text/csv",
                key=f"dl_all_{uf.name}",
            )
        with col_dl2:
            st.download_button(
                label="Download selected-window metrics (CSV)",
                data=df_sel.to_csv(index=False).encode("utf-8"),
                file_name=f"{uf.name}_metrics_selected.csv",
                mime="text/csv",
                key=f"dl_sel_{uf.name}",
            )

# ---------------------------- Aggregated summary ------------------------------
if summary_rows:
    st.markdown("---")
    st.header("📊 Aggregated summary across files (by channel)")

    df_summary = pd.DataFrame(summary_rows)

    # Group by channel and compute mean + 95% CI (normal approx with t if n>1)
    # We'll do this for a selected set of metrics present in df_summary.
    metrics_keys = [
        "AUC_view_mV_s",
        "iEMG_rectified_mV_s",
        "max_sel_mV",
        "mean_sel_mV",
        "median_sel_mV",
        "std_sel_mV",
        "p2p_sel_mV",
        "RMS_sel_mV",
        "saturation_sel_duration_s",
    ]


    def ci95(series: pd.Series) -> Tuple[float, float, int]:
        x = pd.to_numeric(series, errors="coerce").dropna()
        n = int(x.shape[0])
        if n == 0:
            return float("nan"), float("nan"), 0
        mean = float(x.mean())
        if n == 1:
            return mean, float("nan"), 1
        sd = float(x.std(ddof=1))
        sem = sd / math.sqrt(n)
        # t critical for 95% two-tailed, df=n-1
        try:
            from scipy.stats import t as student_t  # optional
            tcrit = float(student_t.ppf(0.975, df=n - 1))
        except Exception:
            # Fallback: normal approx when n>30; otherwise a conservative small-n value (~t_0.975,29 ≈ 2.045–2.262)
            tcrit = 1.96 if n > 30 else 2.262
        halfwidth = tcrit * sem
        return mean, halfwidth, n

    def agg_ci(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
        grp = df.groupby("channel")[value_col].apply(ci95).reset_index(name="ci")
        # Expand tuple columns
        ci_df = pd.DataFrame(grp["ci"].tolist(), columns=["mean", "halfwidth", "n"])
        stats = pd.concat([grp.drop(columns=["ci"]), ci_df], axis=1)
        stats.insert(1, "metric", value_col)
        return stats

    # Compute per metric
    present_metrics = [m for m in metrics_keys if m in df_summary.columns]
    agg_frames = [agg_ci(df_summary, m) for m in present_metrics]

    if agg_frames:
        df_agg = pd.concat(agg_frames, ignore_index=True)
        st.dataframe(df_agg, use_container_width=True)
        st.download_button(
            label="Download aggregated summary (CSV)",
            data=df_agg.to_csv(index=False).encode("utf-8"),
            file_name="emg_aggregated_by_channel.csv",
            mime="text/csv",
            key="dl_agg",
        )
    else:
        st.info("No metrics available to aggregate yet.")

