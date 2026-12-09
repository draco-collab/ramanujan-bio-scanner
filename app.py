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
# Page Configuration & Clinical Palette Constants
# ==============================================================================
CLINICAL_BG = "#F4F8FA"
CLINICAL_CARD = "#FFFFFF"
CLINICAL_BORDER = "#E2E8F0"
CLINICAL_TEXT = "#0F172A"
CLINICAL_MUTED = "#475569"
MEDICAL_TEAL = "#0F766E"
CLINICAL_CORAL = "#E11D48"

st.set_page_config(
    page_title="Ramanujan Bio-Scanner | Team Nexora",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# Clinical Medical Aesthetic (Custom CSS)
# ==============================================================================
CLINICAL_CSS = """
<style>
/* Global Clinical Surface */
.stApp, [data-testid="stAppViewContainer"] {
    background-color: #F4F8FA;
    color: #0F172A;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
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
    color: #0F766E;
    border-bottom: 1px solid #E2E8F0;
    padding-bottom: 6px;
    margin: 16px 0 10px 0;
}

/* Top Clinical Header Banner */
.clinical-header {
    background: linear-gradient(135deg, #FFFFFF 0%, #F0FDFA 100%);
    border: 1px solid #E2E8F0;
    border-left: 5px solid #0F766E;
    border-radius: 12px;
    padding: 20px 26px;
    margin-bottom: 18px;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
}

.clinical-header-row {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    flex-wrap: wrap;
    gap: 12px;
}

.clinical-badge {
    display: inline-block;
    background-color: #CCFBF1;
    color: #0F766E;
    border: 1px solid #99F6E4;
    border-radius: 999px;
    padding: 3px 12px;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    margin-bottom: 8px;
}

.clinical-title {
    margin: 0;
    font-size: 1.85rem;
    font-weight: 800;
    color: #0F172A;
    letter-spacing: -0.02em;
    line-height: 1.2;
}

.clinical-subtitle {
    margin: 6px 0 0 0;
    font-size: 0.98rem;
    color: #475569;
    font-weight: 500;
}

.clinical-status-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 999px;
    padding: 6px 14px;
    font-size: 0.8rem;
    font-weight: 600;
    color: #0F172A;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}

.clinical-status-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background-color: #0F766E;
    display: inline-block;
}

/* Tab Bar Styling */
[data-baseweb="tab-list"] {
    gap: 8px;
    background-color: transparent;
    border-bottom: 2px solid #E2E8F0;
    margin-bottom: 16px;
}

[data-baseweb="tab"] {
    background-color: transparent;
    border-radius: 8px 8px 0 0;
    padding: 10px 18px;
    font-weight: 600;
    color: #475569;
    transition: color 0.15s ease, background-color 0.15s ease;
}

[data-baseweb="tab"]:hover {
    color: #0F766E;
    background-color: rgba(15, 118, 110, 0.05);
}

[data-baseweb="tab"][aria-selected="true"] {
    color: #0F766E;
    background-color: #FFFFFF;
    border-bottom: 3px solid #0F766E;
}

[data-baseweb="tab-highlight"] {
    background-color: #0F766E;
}

/* Clinical KPI Metric Cards */
[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-left: 4px solid #0F766E;
    border-radius: 12px;
    padding: 14px 18px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}

[data-testid="stMetricLabel"] {
    color: #475569;
    font-size: 0.84rem;
    font-weight: 600;
}

[data-testid="stMetricValue"] {
    color: #0F172A;
    font-weight: 700;
}

/* Elevated Cards for Charts & Tables */
[data-testid="stPlotlyChart"],
[data-testid="stDataFrame"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 10px 12px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}

/* Clinical Callout Banners */
.clinical-callout-teal {
    background-color: #F0FDFA;
    border: 1px solid #99F6E4;
    border-left: 4px solid #0F766E;
    border-radius: 12px;
    padding: 12px 16px;
    margin: 8px 0 14px 0;
    color: #0F172A;
    font-size: 0.92rem;
}

.clinical-callout-coral {
    background-color: #FFF1F2;
    border: 1px solid #FECDD3;
    border-left: 4px solid #E11D48;
    border-radius: 12px;
    padding: 12px 16px;
    margin: 8px 0 14px 0;
    color: #881337;
    font-size: 0.92rem;
}

/* Inputs, Text Areas & Uploader */
.stTextArea textarea {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    color: #0F172A;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}

[data-testid="stFileUploader"] section {
    background-color: #F8FAFC;
    border: 1px dashed #94A3B8;
    border-radius: 12px;
}

/* Download Button */
.stDownloadButton > button {
    background-color: #0F766E;
    color: #FFFFFF;
    border: 1px solid #0F766E;
    border-radius: 10px;
    font-weight: 600;
    padding: 0.5rem 1.1rem;
    transition: background-color 0.15s ease;
}

.stDownloadButton > button:hover {
    background-color: #115E59;
    border-color: #115E59;
    color: #FFFFFF;
}
</style>
"""
st.markdown(CLINICAL_CSS, unsafe_allow_html=True)

st.markdown(
    """
<div class="clinical-header">
<div class="clinical-header-row">
<div>
<div class="clinical-badge">Team Nexora &nbsp;|&nbsp; RAMANUJAN REIMAGINED 2026</div>
<h1 class="clinical-title">Ramanujan Bio-Scanner</h1>
<p class="clinical-subtitle">Alignment-Free DNA &amp; Protein Repeat Detection via Exact Integer Ramanujan Filter Banks</p>
</div>
<div class="clinical-status-pill">
<span class="clinical-status-dot"></span>
<span>Clinical Bioinformatics Dashboard</span>
</div>
</div>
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


def style_clinical_plotly(fig: go.Figure, height: int | None = None) -> go.Figure:
    """Apply a uniform white clinical theme to every Plotly figure."""
    layout_kwargs = dict(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(
            family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif",
            color=CLINICAL_TEXT,
            size=12,
        ),
        title=dict(font=dict(size=15, color=CLINICAL_TEXT), x=0.01, xanchor="left"),
        margin=dict(l=52, r=24, t=54, b=46),
    )
    if height is not None:
        layout_kwargs["height"] = height
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        gridcolor=CLINICAL_BORDER,
        linecolor="#CBD5E1",
        zerolinecolor="#CBD5E1",
        tickfont=dict(color=CLINICAL_MUTED),
        title_font=dict(color=CLINICAL_TEXT),
    )
    fig.update_yaxes(
        gridcolor=CLINICAL_BORDER,
        linecolor="#CBD5E1",
        zerolinecolor="#CBD5E1",
        tickfont=dict(color=CLINICAL_MUTED),
        title_font=dict(color=CLINICAL_TEXT),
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
            f'<div class="clinical-callout-teal"><strong>FASTA File Active:</strong> '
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
            fig_heat = px.imshow(
                energy_map[1:],
                x=np.arange(len(seq_active)),
                y=periods[1:],
                aspect="auto",
                origin="lower",
                color_continuous_scale="YlGnBu",
                labels={"x": "Sequence Position (Index)", "y": "Integer Period (q)", "color": "RFB Energy"},
                title="Localized Time-Period Map (L2-Normalized FIR Ramanujan Filter Bank)",
            )
            style_clinical_plotly(fig_heat)
            st.plotly_chart(fig_heat, use_container_width=True)

        with col_right:
            fig_spec = px.bar(
                x=periods[1:],
                y=strengths[1:],
                labels={"x": "Integer Period (q)", "y": "DOF-Normalized Subspace Strength"},
                title="Global Ramanujan Strength-vs-Period Spectrum",
            )
            fig_spec.update_traces(marker_color=MEDICAL_TEAL, marker_line_width=0)
            fig_spec.update_xaxes(dtick=1)
            style_clinical_plotly(fig_spec)
            st.plotly_chart(fig_spec, use_container_width=True)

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
                help="Export detected tandem repeat coordinates and peak RFB energies as a CSV clinical report.",
            )
        else:
            st.info("No localized regions exceeded the Z-score threshold. Try lowering Detection Sensitivity.")

# ==============================================================================
# TAB 2: Ramanujan vs. DFT Benchmark
# ==============================================================================
with tab2:
    st.markdown(
        '<div class="clinical-callout-teal">'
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
                f'<div class="clinical-callout-coral">'
                f"<strong>DFT Baseline Spectral Leakage Detected:</strong> Because sequence length "
                f"<code>N = {len(seq_active)}</code> is not divisible by the true period, the DFT peak shifts "
                f"to non-integer period <code>{top_dft_p:.2f}</code> and disperses power across adjacent bins, "
                f"whereas the Ramanujan Filter Bank locks cleanly onto integer <code>q = {top_ram_q}</code>."
                f"</div>",
                unsafe_allow_html=True,
            )

        b1, b2 = st.columns(2)
        with b1:
            fig_r = px.bar(
                x=p_ram[1:],
                y=s_ram[1:],
                labels={"x": "Integer Period q", "y": "Normalized Strength"},
                title="Ramanujan Subspace Spectrum (Sharp Integer Peaks)",
            )
            fig_r.update_traces(marker_color=MEDICAL_TEAL, marker_line_width=0)
            fig_r.update_xaxes(dtick=1)
            style_clinical_plotly(fig_r)
            st.plotly_chart(fig_r, use_container_width=True)
        with b2:
            fig_d = go.Figure()
            fig_d.add_trace(
                go.Scatter(
                    x=p_dft,
                    y=s_dft,
                    mode="lines+markers",
                    name="DFT Power",
                    line=dict(color=CLINICAL_CORAL, width=2.5),
                    marker=dict(color=CLINICAL_CORAL, size=7),
                    fill="tozeroy",
                    fillcolor="rgba(225, 29, 72, 0.08)",
                )
            )
            fig_d.update_layout(
                title="Standard DFT Power Spectrum Mapped to Period = N / k",
                xaxis_title="Period (N / k)",
                yaxis_title="DFT Power",
            )
            style_clinical_plotly(fig_d)
            st.plotly_chart(fig_d, use_container_width=True)
    else:
        st.warning("Provide at least 10 bases or amino acids in Tab 1 to run the Ramanujan vs. DFT benchmark.")

# ==============================================================================
# TAB 3: Alignment-Free Phylogeny
# ==============================================================================
with tab3:
    st.markdown(
        '<div class="clinical-callout-teal">'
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
            fig_sim = px.imshow(
                np.round(cos_sim, 3),
                x=names,
                y=names,
                text_auto=True,
                color_continuous_scale="Teal",
                zmin=0,
                zmax=1,
                title="Alignment-Free Cosine Similarity Matrix",
            )
            style_clinical_plotly(fig_sim, height=440)
            st.plotly_chart(fig_sim, use_container_width=True)

        with p2:
            fig_dend = ff.create_dendrogram(
                fps,
                orientation="left",
                labels=names,
                distfun=lambda x: pdist(x, metric="cosine"),
                linkagefun=lambda d: linkage(d, method="average"),
            )
            fig_dend.update_traces(line=dict(color=MEDICAL_TEAL, width=2))
            fig_dend.update_layout(
                title="Hierarchical Phylogeny Tree (Zero Sequence Alignment)",
                xaxis_title="Cosine Distance",
            )
            style_clinical_plotly(fig_dend, height=440)
            st.plotly_chart(fig_dend, use_container_width=True)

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
        fig_cq = px.bar(
            x=np.arange(q_inspect),
            y=cq_vec,
            labels={"x": "Index n", "y": f"c_{q_inspect}(n)"},
            title=f"Exact Integer Ramanujan Sum Sequence c_{q_inspect}(n)",
        )
        fig_cq.update_traces(marker_color=MEDICAL_TEAL, marker_line_width=0)
        fig_cq.add_hline(y=0, line_color="#94A3B8", line_width=1)
        fig_cq.update_xaxes(dtick=1)
        style_clinical_plotly(fig_cq)
        st.plotly_chart(fig_cq, use_container_width=True)

    with m_right:
        orth = np.round(orthogonality_matrix(8), 3)
        fig_orth = px.imshow(
            orth,
            x=[f"c_{i}" for i in range(1, 9)],
            y=[f"c_{i}" for i in range(1, 9)],
            text_auto=True,
            color_continuous_scale="Teal",
            zmin=0,
            zmax=1,
            title="Exact Orthogonality Matrix (q = 1..8 over lcm = 840)",
        )
        style_clinical_plotly(fig_orth)
        st.plotly_chart(fig_orth, use_container_width=True)
