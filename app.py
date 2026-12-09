import html
import math
import time
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import pdist, squareform
import streamlit as st

from baselines_and_presets import DEFAULT_PHYLOGENY_FASTA, PRESETS, dft_period_spectrum
from bio_encodings import (
    clean_sequence,
    encode_dna_voss,
    encode_protein_20ch,
    encode_protein_kd,
    mutate_sequence,
    parse_multi_fasta,
)
from ramanujan_math import (
    euler_phi,
    extract_repeat_regions,
    global_ramanujan_spectrum,
    orthogonality_matrix,
    ramanujan_filter_bank,
    ramanujan_sum_period,
    rft_fingerprint,
)

# ==============================================================================
# Page Configuration & Scientific Palette Constants
# ==============================================================================
SURFACE_BG = "#F4F8FA"
CHART_PAPER_BG = "#FFFFFF"
CHART_PLOT_BG = "#F8FAFC"
BORDER_COLOR = "#E2E8F0"
TEXT_PRIMARY = "#0F172A"
TEXT_MUTED = "#475569"

VIBRANT_TEAL = "#0D9488"
ROYAL_BLUE = "#2563EB"
OCEAN_BLUE = "#0284C7"
INDIGO_ACCENT = "#4F46E5"
EMERALD_ACCENT = "#059669"
CORAL_ROSE = "#F43F5E"

PLOTLY_CONFIG = {
    "displayModeBar": True,
    "displaylogo": False,
    "responsive": True,
    "scrollZoom": False,
    "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d", "toImage"],
}

st.set_page_config(
    page_title="Ramanujan Bio-Scanner",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# Responsive Scientific Dashboard CSS
# ==============================================================================
DASHBOARD_CSS = """
<style>
/* Global Surface */
.stApp, [data-testid="stAppViewContainer"] {
    background-color: #F4F8FA;
    color: #0F172A;
}

.block-container {
    padding: 4.25rem 1.25rem 3rem 1.25rem !important;
    max-width: 100%;
}

/* Sidebar Styling */
[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E2E8F0;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3 {
    color: #0F172A;
}

.sidebar-section-title {
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #0D9488;
    border-bottom: 1px solid #E2E8F0;
    padding-bottom: 6px;
    margin: 16px 0 10px 0;
}

/* Top Hero Banner */
.hero-banner {
    background: linear-gradient(135deg, #0F766E 0%, #0284C7 55%, #4338CA 100%);
    color: #FFFFFF;
    border-radius: 14px;
    padding: 22px 28px;
    margin-bottom: 18px;
    box-shadow: 0 6px 18px rgba(15, 118, 110, 0.16);
}

.hero-title {
    margin: 0;
    font-size: 1.9rem;
    font-weight: 800;
    color: #FFFFFF;
    letter-spacing: -0.02em;
    line-height: 1.2;
}

.hero-subtitle {
    margin: 8px 0 0 0;
    font-size: 1rem;
    color: rgba(255, 255, 255, 0.92);
    font-weight: 500;
    line-height: 1.45;
}

/* Tab Bar Styling */
[data-baseweb="tab-list"] {
    display: flex;
    flex-wrap: nowrap;
    overflow-x: auto;
    -webkit-overflow-scrolling: touch;
    scrollbar-width: thin;
    gap: 0.5rem;
    background-color: transparent;
    border-bottom: 2px solid #E2E8F0;
    padding-bottom: 0.25rem;
    margin-bottom: 16px;
}

[data-baseweb="tab"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.5rem 0.85rem;
    font-weight: 600;
    color: #475569;
    white-space: nowrap;
    flex-shrink: 0;
    transition: color 0.15s ease, background-color 0.15s ease, border-color 0.15s ease;
}

[data-baseweb="tab"]:hover {
    color: #0D9488;
    border-color: #99F6E4;
    background-color: #F0FDFA;
}

[data-baseweb="tab"][aria-selected="true"] {
    color: #0F766E;
    background-color: #F0FDFA;
    border-color: #0D9488;
    box-shadow: inset 0 -3px 0 #0D9488;
}

[data-baseweb="tab-highlight"] {
    display: none;
}

/* Color-Coded KPI Metric Cards */
[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-left: 5px solid #0D9488;
    border-top: 3px solid #0D9488;
    border-radius: 12px;
    padding: 14px 18px;
    overflow: visible;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05);
}

[data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(1) [data-testid="stMetric"],
[data-testid="stHorizontalBlock"] > [data-testid="column"]:nth-child(1) [data-testid="stMetric"] {
    background-color: #F0FDFA;
    border-color: #99F6E4;
    border-left: 5px solid #0D9488;
    border-top: 3px solid #0D9488;
}

[data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(2) [data-testid="stMetric"],
[data-testid="stHorizontalBlock"] > [data-testid="column"]:nth-child(2) [data-testid="stMetric"] {
    background-color: #F0F9FF;
    border-color: #BAE6FD;
    border-left: 5px solid #0284C7;
    border-top: 3px solid #0284C7;
}

[data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(3) [data-testid="stMetric"],
[data-testid="stHorizontalBlock"] > [data-testid="column"]:nth-child(3) [data-testid="stMetric"] {
    background-color: #EEF2FF;
    border-color: #C7D2FE;
    border-left: 5px solid #4F46E5;
    border-top: 3px solid #4F46E5;
}

[data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(4) [data-testid="stMetric"],
[data-testid="stHorizontalBlock"] > [data-testid="column"]:nth-child(4) [data-testid="stMetric"] {
    background-color: #ECFDF5;
    border-color: #A7F3D0;
    border-left: 5px solid #059669;
    border-top: 3px solid #059669;
}

[data-testid="stMetricLabel"] {
    color: #334155;
    font-size: 0.84rem;
    font-weight: 600;
}

[data-testid="stMetricValue"],
[data-testid="stMetricValue"] > div {
    color: #0F172A;
    font-weight: 700;
    font-size: 1.45rem;
    line-height: 1.3;
    overflow: visible;
}

/* Native Container Cards & Plotly Modebar Styling */
[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF;
    border-radius: 12px;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
}

[data-testid="stDataFrame"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 8px 10px;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
}

.js-plotly-plot .plotly .modebar {
    top: 4px !important;
    right: 6px !important;
    background: rgba(241, 245, 249, 0.95) !important;
    border-radius: 8px !important;
    padding: 2px 4px !important;
}

.js-plotly-plot .plotly .modebar-btn {
    padding: 4px 6px !important;
}

/* External Chart Headings */
.chart-heading {
    font-size: 0.98rem;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.35;
    margin: 0.15rem 0 0.35rem 0;
    word-wrap: break-word;
    overflow-wrap: break-word;
}

/* Elevated Containers for Dataframes (Plotly charts use native st.container(border=True)) */

/* Scientific Callout Banners */
.callout-teal {
    background-color: #F0FDFA;
    border: 1px solid #99F6E4;
    border-left: 4px solid #0D9488;
    border-radius: 12px;
    padding: 12px 16px;
    margin: 8px 0 14px 0;
    color: #0F172A;
    font-size: 0.92rem;
}

.callout-rose {
    background-color: #FFF1F2;
    border: 1px solid #FECDD3;
    border-left: 4px solid #F43F5E;
    border-radius: 12px;
    padding: 12px 16px;
    margin: 8px 0 14px 0;
    color: #881337;
    font-size: 0.92rem;
}

/* Text Areas & File Uploader */
.stTextArea textarea {
    background-color: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 10px;
    color: #0F172A;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}

[data-testid="stFileUploader"] section {
    background-color: #F8FAFC;
    border: 1px dashed #94A3B8;
    border-radius: 12px;
}

/* Primary & Download Buttons */
.stButton,
.stDownloadButton {
    position: static;
    width: 100%;
}

.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(90deg, #0D9488, #0284C7);
    color: #FFFFFF;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    width: 100%;
    min-height: 44px;
    margin: 0.5rem 0;
    position: static;
    padding: 0.55rem 1.2rem;
    box-shadow: 0 2px 6px rgba(13, 148, 136, 0.22);
    transition: filter 0.15s ease, transform 0.1s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    filter: brightness(0.94);
    color: #FFFFFF;
}

/* Mobile-First Responsive Rules */
@media (max-width: 768px) {
    .block-container {
        padding: 4.25rem 1.25rem 3rem 1.25rem !important;
    }

    .hero-banner {
        padding: 18px 18px;
        border-radius: 14px;
    }

    .hero-title {
        font-size: 1.45rem;
    }

    .hero-subtitle {
        font-size: 0.9rem;
    }

    [data-testid="stHorizontalBlock"] {
        flex-direction: column !important;
        gap: 0.75rem !important;
    }

    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
    [data-testid="stHorizontalBlock"] > [data-testid="column"] {
        width: 100% !important;
        flex: 1 1 100% !important;
        min-width: 0 !important;
    }

    [data-baseweb="tab-list"] {
        flex-wrap: nowrap;
        overflow-x: auto;
        gap: 0.5rem;
        padding-bottom: 0.25rem;
    }

    [data-baseweb="tab"] {
        white-space: nowrap;
        flex-shrink: 0;
        padding: 0.5rem 0.85rem;
        font-size: 0.86rem;
    }

    .stButton > button,
    .stDownloadButton > button {
        width: 100%;
        min-height: 44px;
        margin: 0.5rem 0;
        position: static;
    }
}
</style>
"""
st.markdown(DASHBOARD_CSS, unsafe_allow_html=True)

st.markdown(
    """
<div class="hero-banner">
<h1 class="hero-title">Ramanujan Bio-Scanner</h1>
<p class="hero-subtitle">Alignment-Free DNA &amp; Protein Repeat Detection via Exact Integer Ramanujan Filter Banks</p>
</div>
""",
    unsafe_allow_html=True,
)


def encode_sequence(seq: str, mode: str) -> np.ndarray:
    """Encode a cleaned biological sequence into numeric channel(s)."""
    if mode == "DNA (Voss 4-Channel)":
        return encode_dna_voss(seq)
    if mode == "Protein (Kyte-Doolittle Hydrophobicity)":
        return encode_protein_kd(seq)
    return encode_protein_20ch(seq)


def style_scientific_plotly(fig: go.Figure) -> go.Figure:
    """Apply stable white/slate styling, pan dragmode, dedicated modebar margin, and fixed height."""
    fig.update_layout(
        template="plotly_white",
        title=None,
        paper_bgcolor=CHART_PAPER_BG,
        plot_bgcolor=CHART_PLOT_BG,
        autosize=True,
        height=390,
        dragmode="pan",
        font=dict(
            family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif",
            color=TEXT_PRIMARY,
            size=12,
        ),
        margin=dict(l=68, r=20, t=48, b=55),
    )
    fig.update_xaxes(
        fixedrange=False,
        automargin=True,
        gridcolor=BORDER_COLOR,
        linecolor="#CBD5E1",
        zerolinecolor="#CBD5E1",
        tickfont=dict(color=TEXT_MUTED),
        title_font=dict(color=TEXT_PRIMARY),
    )
    fig.update_yaxes(
        fixedrange=False,
        automargin=True,
        gridcolor=BORDER_COLOR,
        linecolor="#CBD5E1",
        zerolinecolor="#CBD5E1",
        tickfont=dict(color=TEXT_MUTED),
        title_font=dict(color=TEXT_PRIMARY),
    )
    return fig


def parse_uploaded_sequence(uploaded_file) -> str:
    """Decode an uploaded FASTA/TXT file and strip FASTA headers and whitespace."""
    raw_text = uploaded_file.getvalue().decode("utf-8", errors="replace")
    return "".join(clean_sequence(raw_text).split())


# ==============================================================================
# Sidebar Controls (Grouped Sections)
# ==============================================================================
st.sidebar.markdown("## Sequence & Filter Controls")

st.sidebar.markdown('<div class="sidebar-section-title">1. Input Sequence</div>', unsafe_allow_html=True)
preset_choice = st.sidebar.selectbox(
    "Load Biological Preset",
    list(PRESETS.keys()) + ["Custom FASTA Input"],
    help="Select a curated genomic or protein benchmark preset, or switch to Custom FASTA Input.",
)

if preset_choice != "Custom FASTA Input":
    default_seq = PRESETS[preset_choice]["seq"]
    default_mode = PRESETS[preset_choice]["mode"]
    st.sidebar.info(PRESETS[preset_choice]["expected"])
else:
    default_seq = "TTAGGG" * 12
    default_mode = "DNA (Voss 4-Channel)"

uploaded_fasta = st.sidebar.file_uploader(
    "Upload FASTA / Sequence File (Optional)",
    type=["fasta", "fa", "txt"],
    help="Optional .fasta, .fa, or .txt file. Overrides the preset/text area automatically when uploaded.",
)

modes = [
    "DNA (Voss 4-Channel)",
    "Protein (Kyte-Doolittle Hydrophobicity)",
    "Protein (20-Channel Exact)",
]
encoding_mode = st.sidebar.selectbox(
    "Encoding Mode",
    modes,
    index=modes.index(default_mode),
    help="Numeric signal representation: 4-channel Voss indicators for DNA, or Kyte-Doolittle / 20-channel indicators for proteins.",
)

st.sidebar.markdown('<div class="sidebar-section-title">2. Filter Bank Parameters</div>', unsafe_allow_html=True)
q_max = st.sidebar.slider(
    "Max Candidate Period (Q_max)",
    6,
    30,
    18,
    help="Maximum integer repeat period q evaluated by the Ramanujan Subspace Spectrum and FIR Filter Bank.",
)
L_val = st.sidebar.slider(
    "RFB Filter Length (L periods)",
    1,
    6,
    3,
    help="Number of repeated c_q(n) periods tiled inside each FIR filter impulse response. Higher L sharpens period selectivity.",
)
S_val = st.sidebar.slider(
    "RFB Smoothing Window (S periods)",
    1,
    6,
    2,
    help="Local moving-average smoothing span (in units of period q) applied to localized filter bank energy.",
)

st.sidebar.markdown('<div class="sidebar-section-title">3. Noise & Sensitivity</div>', unsafe_allow_html=True)
z_thresh = st.sidebar.slider(
    "Detection Sensitivity (Z-score)",
    1.0,
    4.0,
    2.0,
    0.25,
    help="Z-score threshold above global RFB energy mean required to call a tandem repeat coordinate interval.",
)
mut_rate = (
    st.sidebar.slider(
        "Inject Point Mutation / Noise (%)",
        0,
        30,
        0,
        2,
        help="Simulate biological substitutions or sequencing noise across the sequence to test filter robustness.",
    )
    / 100.0
)

# ==============================================================================
# Tabs
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "1. Repeat Scanner (RFB)",
    "2. Ramanujan vs. DFT",
    "3. Alignment-Free Phylogeny",
    "4. Math Under the Hood",
])

# Resolve active sequence across Tab 1 and Tab 2
uploaded_seq = parse_uploaded_sequence(uploaded_fasta) if uploaded_fasta is not None else None

# ==============================================================================
# TAB 1: Repeat Scanner
# ==============================================================================
with tab1:
    if uploaded_seq is not None:
        safe_name = html.escape(uploaded_fasta.name)
        st.markdown(
            f'<div class="callout-teal"><strong>FASTA File Active:</strong> '
            f'<code>{safe_name}</code> ({len(uploaded_seq)} residues parsed; FASTA headers and whitespace stripped). '
            f'Clear the uploader in the sidebar to edit manually or use presets.</div>',
            unsafe_allow_html=True,
        )
        raw_input = st.text_area(
            "Parsed Sequence (from uploaded file)",
            value=uploaded_seq,
            height=90,
            disabled=True,
            key=f"uploaded_{uploaded_fasta.name}_{len(uploaded_seq)}",
        )
        seq_clean = uploaded_seq
    else:
        raw_input = st.text_area("Sequence (FASTA or raw string)", value=default_seq, height=90)
        seq_clean = clean_sequence(raw_input)

    is_prot = "Protein" in encoding_mode
    seq_active = mutate_sequence(seq_clean, mut_rate, is_protein=is_prot, seed=42)

    if len(seq_active) < 10:
        st.warning("Please enter or upload at least 10 bases or amino acids.")
    else:
        t0 = time.perf_counter()
        channels = encode_sequence(seq_active, encoding_mode)
        periods, strengths = global_ramanujan_spectrum(channels, q_max=q_max)
        _, energy_map = ramanujan_filter_bank(channels, q_max=q_max, num_periods_L=L_val, smooth_S=S_val)
        detections = extract_repeat_regions(periods, energy_map, q_min=2, z_threshold=z_thresh, min_length=12)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        top_idx = int(np.argmax(strengths[1:])) + 1
        top_q = int(periods[top_idx])
        top_divisors = [int(p) for p in periods[1:] if strengths[p - 1] > 0.45 * strengths[top_idx]]
        lcm_period = math.lcm(*top_divisors) if top_divisors else top_q

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Sequence Length (N)", f"{len(seq_active)}")
        c2.metric("Dominant Integer Period", f"q = {top_q}")
        c3.metric("LCM Active Divisors", f"{lcm_period}")
        c4.metric("Compute Time", f"{elapsed_ms:.1f} ms")

        col_left, col_right = st.columns([3, 2])
        with col_left:
            with st.container(border=True):
                fig_heat = px.imshow(
                    energy_map[1:],
                    x=np.arange(len(seq_active)),
                    y=periods[1:],
                    aspect="auto",
                    origin="lower",
                    color_continuous_scale="Viridis",
                    labels={"x": "Sequence Position (Index)", "y": "Integer Period (q)", "color": "RFB Energy"},
                )
                style_scientific_plotly(fig_heat)
                st.markdown(
                    "<div class='chart-heading'>Localized Time-Period Map (L2-Normalized FIR Ramanujan Filter Bank)</div>",
                    unsafe_allow_html=True,
                )
                st.plotly_chart(fig_heat, use_container_width=True, config=PLOTLY_CONFIG)

        with col_right:
            with st.container(border=True):
                bar_colors = [ROYAL_BLUE if int(p) == top_q else VIBRANT_TEAL for p in periods[1:]]
                fig_spec = px.bar(
                    x=periods[1:],
                    y=strengths[1:],
                    labels={"x": "Integer Period (q)", "y": "DOF-Normalized Subspace Strength"},
                )
                fig_spec.update_traces(marker_color=bar_colors, marker_line_width=0)
                fig_spec.update_xaxes(dtick=1)
                style_scientific_plotly(fig_spec)
                st.markdown(
                    "<div class='chart-heading'>Global Ramanujan Strength-vs-Period Spectrum</div>",
                    unsafe_allow_html=True,
                )
                st.plotly_chart(fig_spec, use_container_width=True, config=PLOTLY_CONFIG)

        st.subheader("Detected Tandem Repeat Regions")
        if detections:
            df_det = pd.DataFrame(detections)
            df_det["Snippet"] = [seq_active[r["Start"]:min(r["End"], r["Start"] + 24)] + "..." for r in detections]
            st.dataframe(df_det, use_container_width=True)

            csv_report = df_det.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Repeat Report (CSV)",
                data=csv_report,
                file_name="ramanujan_repeat_report.csv",
                mime="text/csv",
                help="Export detected tandem repeat coordinates and peak RFB energies as a CSV report.",
            )
        else:
            st.info("No localized regions exceeded the Z-score threshold. Try lowering Detection Sensitivity.")

# ==============================================================================
# TAB 2: Ramanujan vs. DFT Benchmark
# ==============================================================================
with tab2:
    st.markdown(
        '<div class="callout-teal">'
        "Compare <strong>Ramanujan Subspace Projection</strong> (exact integer periods) against a "
        "<strong>Standard DFT</strong> (bins locked to <em>N/k</em>, which smear spectral energy whenever "
        "the repeat period does not divide <em>N</em>)."
        "</div>",
        unsafe_allow_html=True,
    )
    if len(seq_active) >= 10:
        t_r0 = time.perf_counter()
        p_ram, s_ram = global_ramanujan_spectrum(channels, q_max=q_max)
        t_ram = (time.perf_counter() - t_r0) * 1000

        t_d0 = time.perf_counter()
        p_dft, s_dft = dft_period_spectrum(channels, q_max=q_max)
        t_dft = (time.perf_counter() - t_d0) * 1000

        top_ram_q = int(p_ram[1:][np.argmax(s_ram[1:])])
        top_dft_p = float(p_dft[np.argmax(s_dft)]) if len(p_dft) else 0.0
        has_dft_leakage = abs(top_dft_p - round(top_dft_p)) > 0.02

        m1, m2, m3 = st.columns(3)
        m1.metric("Ramanujan Peak Period", f"Exact Integer q = {top_ram_q}")
        m2.metric(
            "DFT Peak Period (N / k)",
            f"{top_dft_p:.2f} (Non-Integer Leakage)" if has_dft_leakage else f"{top_dft_p:.2f}",
        )
        m3.metric("Runtimes (Ramanujan vs DFT)", f"{t_ram:.1f} ms vs {t_dft:.2f} ms")

        if has_dft_leakage:
            st.markdown(
                f'<div class="callout-rose">'
                f"<strong>DFT Spectral Leakage Detected:</strong> Because sequence length "
                f"<code>N = {len(seq_active)}</code> is not divisible by the true period, the DFT peak shifts "
                f"to non-integer period <code>{top_dft_p:.2f}</code> and disperses power across adjacent bins, "
                f"whereas the Ramanujan Filter Bank locks cleanly onto integer <code>q = {top_ram_q}</code>."
                f"</div>",
                unsafe_allow_html=True,
            )

        b1, b2 = st.columns(2)
        with b1:
            with st.container(border=True):
                ram_colors = [ROYAL_BLUE if int(p) == top_ram_q else VIBRANT_TEAL for p in p_ram[1:]]
                fig_r = px.bar(
                    x=p_ram[1:],
                    y=s_ram[1:],
                    labels={"x": "Integer Period q", "y": "Normalized Strength"},
                )
                fig_r.update_traces(marker_color=ram_colors, marker_line_width=0)
                fig_r.update_xaxes(dtick=1)
                style_scientific_plotly(fig_r)
                st.markdown(
                    "<div class='chart-heading'>Ramanujan Subspace Spectrum (Sharp Integer Peaks)</div>",
                    unsafe_allow_html=True,
                )
                st.plotly_chart(fig_r, use_container_width=True, config=PLOTLY_CONFIG)
        with b2:
            with st.container(border=True):
                fig_d = go.Figure()
                fig_d.add_trace(
                    go.Scatter(
                        x=p_dft,
                        y=s_dft,
                        mode="lines+markers",
                        name="DFT Power",
                        line=dict(color=CORAL_ROSE, width=2.5),
                        marker=dict(color=CORAL_ROSE, size=7),
                        fill="tozeroy",
                        fillcolor="#FFE4E6",
                    )
                )
                fig_d.update_layout(
                    xaxis_title="Period (N / k)",
                    yaxis_title="DFT Power",
                )
                style_scientific_plotly(fig_d)
                st.markdown(
                    "<div class='chart-heading'>Standard DFT Power Spectrum Mapped to Period = N / k</div>",
                    unsafe_allow_html=True,
                )
                st.plotly_chart(fig_d, use_container_width=True, config=PLOTLY_CONFIG)
    else:
        st.warning("Provide at least 10 bases or amino acids in Tab 1 to run the Ramanujan vs. DFT benchmark.")

# ==============================================================================
# TAB 3: Alignment-Free Phylogeny
# ==============================================================================
with tab3:
    st.markdown(
        '<div class="callout-teal">'
        "Paste multiple sequences—even with <strong>different lengths, circular shifts, or point mutations</strong>—"
        "to cluster them purely from their fixed-length Ramanujan Periodicity Fingerprints."
        "</div>",
        unsafe_allow_html=True,
    )
    fasta_text = st.text_area("Multi-FASTA Input", value=DEFAULT_PHYLOGENY_FASTA, height=180)
    records = parse_multi_fasta(fasta_text)

    if len(records) < 3:
        st.warning("Provide at least 3 FASTA sequences to generate a similarity matrix and dendrogram.")
    else:
        names = list(records.keys())
        fps = np.vstack([
            rft_fingerprint(encode_dna_voss(seq), q_max=q_max)
            for seq in records.values()
        ])
        cos_sim = 1.0 - squareform(pdist(fps, metric="cosine"))

        p1, p2 = st.columns(2)
        with p1:
            with st.container(border=True):
                fig_sim = px.imshow(
                    np.round(cos_sim, 3),
                    x=names,
                    y=names,
                    text_auto=True,
                    color_continuous_scale="Tealgrn",
                    zmin=0,
                    zmax=1,
                )
                style_scientific_plotly(fig_sim)
                st.markdown(
                    "<div class='chart-heading'>Alignment-Free Cosine Similarity Matrix</div>",
                    unsafe_allow_html=True,
                )
                st.plotly_chart(fig_sim, use_container_width=True, config=PLOTLY_CONFIG)

        with p2:
            with st.container(border=True):
                fig_dend = ff.create_dendrogram(
                    fps,
                    orientation="left",
                    labels=names,
                    distfun=lambda x: pdist(x, metric="cosine"),
                    linkagefun=lambda d: linkage(d, method="average"),
                )
                fig_dend.update_traces(line=dict(color=ROYAL_BLUE, width=2.2))
                fig_dend.update_layout(
                    xaxis_title="Cosine Distance",
                )
                style_scientific_plotly(fig_dend)
                st.markdown(
                    "<div class='chart-heading'>Hierarchical Phylogeny Tree (Zero Sequence Alignment)</div>",
                    unsafe_allow_html=True,
                )
                st.plotly_chart(fig_dend, use_container_width=True, config=PLOTLY_CONFIG)

# ==============================================================================
# TAB 4: Math Under the Hood
# ==============================================================================
with tab4:
    st.markdown(
        "Inspect the exact integer values of Ramanujan's 1918 exponential sum $c_q(n)$ and verify "
        "that distinct periods $q_1 \\neq q_2$ are strictly orthogonal."
    )
    q_inspect = st.slider(
        "Inspect Period q",
        1,
        20,
        10,
        help="Choose integer period q to inspect its exact integer Ramanujan sum sequence c_q(n) and subspace dimension phi(q).",
    )
    cq_vec = ramanujan_sum_period(q_inspect)
    phi_val = euler_phi(q_inspect)

    k1, k2, k3 = st.columns(3)
    k1.metric("Period q", q_inspect)
    k2.metric("Subspace Dimension phi(q)", phi_val)
    k3.metric("Period Energy q * phi(q)", int(np.sum(cq_vec ** 2)))

    st.code(f"c_{q_inspect}(n) for n=0..{q_inspect - 1} = {cq_vec.tolist()}", language="python")

    m_left, m_right = st.columns(2)
    with m_left:
        with st.container(border=True):
            cq_colors = [VIBRANT_TEAL if val >= 0 else ROYAL_BLUE for val in cq_vec]
            fig_cq = px.bar(
                x=np.arange(q_inspect),
                y=cq_vec,
                labels={"x": "Index n", "y": f"c_{q_inspect}(n)"},
            )
            fig_cq.update_traces(marker_color=cq_colors, marker_line_width=0)
            fig_cq.add_hline(y=0, line_color="#94A3B8", line_width=1)
            fig_cq.update_xaxes(dtick=1)
            style_scientific_plotly(fig_cq)
            st.markdown(
                f"<div class='chart-heading'>Exact Integer Ramanujan Sum Sequence c_{q_inspect}(n)</div>",
                unsafe_allow_html=True,
            )
            st.plotly_chart(fig_cq, use_container_width=True, config=PLOTLY_CONFIG)

    with m_right:
        with st.container(border=True):
            orth = np.round(orthogonality_matrix(8), 3)
            fig_orth = px.imshow(
                orth,
                x=[f"c_{i}" for i in range(1, 9)],
                y=[f"c_{i}" for i in range(1, 9)],
                text_auto=True,
                color_continuous_scale="Tealgrn",
                zmin=0,
                zmax=1,
            )
            style_scientific_plotly(fig_orth)
            st.markdown(
                "<div class='chart-heading'>Exact Orthogonality Matrix (q = 1..8 over lcm = 840)</div>",
                unsafe_allow_html=True,
            )
            st.plotly_chart(fig_orth, use_container_width=True, config=PLOTLY_CONFIG)
