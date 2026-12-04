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

st.set_page_config(page_title="Ramanujan Bio-Periodicity Scanner", layout="wide")
st.title("Alignment-Free DNA & Protein Repeat Scanner")
st.caption("Powered by Ramanujan Sums, Ramanujan Subspaces, and FIR Ramanujan Filter Banks")


def encode_sequence(seq: str, mode: str) -> np.ndarray:
    if mode == "DNA (Voss 4-Channel)":
        return encode_dna_voss(seq)
    if mode == "Protein (Kyte-Doolittle Hydrophobicity)":
        return encode_protein_kd(seq)
    return encode_protein_20ch(seq)


# --- Sidebar Controls ---
st.sidebar.header("Sequence & Filter Controls")
preset_choice = st.sidebar.selectbox(
    "Load Biological Preset",
    list(PRESETS.keys()) + ["Custom FASTA Input"],
)

if preset_choice != "Custom FASTA Input":
    default_seq = PRESETS[preset_choice]["seq"]
    default_mode = PRESETS[preset_choice]["mode"]
    st.sidebar.info(PRESETS[preset_choice]["expected"])
else:
    default_seq = "TTAGGG" * 12
    default_mode = "DNA (Voss 4-Channel)"

modes = [
    "DNA (Voss 4-Channel)",
    "Protein (Kyte-Doolittle Hydrophobicity)",
    "Protein (20-Channel Exact)",
]
encoding_mode = st.sidebar.selectbox("Encoding Mode", modes, index=modes.index(default_mode))
q_max = st.sidebar.slider("Max Candidate Period (Q_max)", 6, 30, 18)
L_val = st.sidebar.slider("RFB Filter Length (L periods)", 1, 6, 3)
S_val = st.sidebar.slider("RFB Smoothing Window (S periods)", 1, 6, 2)
z_thresh = st.sidebar.slider("Detection Sensitivity (Z-score)", 1.0, 4.0, 2.0, 0.25)
mut_rate = st.sidebar.slider("Inject Point Mutation / Noise (%)", 0, 30, 0, 2) / 100.0

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Repeat Scanner (RFB)",
    "2. Ramanujan vs. DFT",
    "3. Alignment-Free Phylogeny",
    "4. Math Under the Hood",
])

# ==============================================================================
# TAB 1: Repeat Scanner
# ==============================================================================
with tab1:
    raw_input = st.text_area("Sequence (FASTA or raw string)", value=default_seq, height=90)
    seq_clean = clean_sequence(raw_input)
    is_prot = "Protein" in encoding_mode
    seq_active = mutate_sequence(seq_clean, mut_rate, is_protein=is_prot, seed=42)

    if len(seq_active) < 10:
        st.warning("Please enter at least 10 bases or amino acids.")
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
                color_continuous_scale="Viridis",
                labels={"x": "Sequence Position (Index)", "y": "Integer Period (q)", "color": "RFB Energy"},
                title="Localized Time-Period Map (L2-Normalized FIR Ramanujan Filter Bank)",
            )
            st.plotly_chart(fig_heat, use_container_width=True)

        with col_right:
            fig_spec = px.bar(
                x=periods[1:],
                y=strengths[1:],
                labels={"x": "Integer Period (q)", "y": "DOF-Normalized Subspace Strength"},
                title="Global Ramanujan Strength-vs-Period Spectrum",
            )
            fig_spec.update_xaxes(dtick=1)
            st.plotly_chart(fig_spec, use_container_width=True)

        st.subheader("Detected Tandem Repeat Regions")
        if detections:
            df_det = pd.DataFrame(detections)
            df_det["Snippet"] = [seq_active[r["Start"]:min(r["End"], r["Start"] + 24)] + "..." for r in detections]
            st.dataframe(df_det, use_container_width=True)
        else:
            st.info("No localized regions exceeded the Z-score threshold. Try lowering Detection Sensitivity.")

# ==============================================================================
# TAB 2: Ramanujan vs. DFT Benchmark
# ==============================================================================
with tab2:
    st.markdown(
        "Compare **Ramanujan Subspace Projection** (exact integer periods) against a **Standard DFT** "
        "(bins locked to $N/k$, which smear spectral energy whenever the repeat period does not divide $N$)."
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

        m1, m2, m3 = st.columns(3)
        m1.metric("Ramanujan Peak Period", f"Exact Integer q = {top_ram_q}")
        m2.metric("DFT Peak Period (N / k)", f"{top_dft_p:.2f} (Non-Integer Leakage)" if abs(top_dft_p - round(top_dft_p)) > 0.02 else f"{top_dft_p:.2f}")
        m3.metric("Runtimes (Ramanujan vs DFT)", f"{t_ram:.1f} ms vs {t_dft:.2f} ms")

        b1, b2 = st.columns(2)
        with b1:
            fig_r = px.bar(
                x=p_ram[1:], y=s_ram[1:],
                labels={"x": "Integer Period q", "y": "Normalized Strength"},
                title="Ramanujan Subspace Spectrum (Sharp Integer Peaks)",
            )
            fig_r.update_xaxes(dtick=1)
            st.plotly_chart(fig_r, use_container_width=True)
        with b2:
            fig_d = go.Figure()
            fig_d.add_trace(go.Scatter(x=p_dft, y=s_dft, mode="lines+markers", name="DFT Power"))
            fig_d.update_layout(
                title="Standard DFT Power Spectrum Mapped to Period = N / k",
                xaxis_title="Period (N / k)",
                yaxis_title="DFT Power",
            )
            st.plotly_chart(fig_d, use_container_width=True)

# ==============================================================================
# TAB 3: Alignment-Free Phylogeny
# ==============================================================================
with tab3:
    st.markdown(
        "Paste multiple sequences—even with **different lengths, circular shifts, or point mutations**—"
        "to cluster them purely from their fixed-length Ramanujan Periodicity Fingerprints."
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
                x=names, y=names,
                text_auto=True,
                color_continuous_scale="Blues",
                zmin=0, zmax=1,
                title="Alignment-Free Cosine Similarity Matrix",
            )
            st.plotly_chart(fig_sim, use_container_width=True)

        with p2:
            fig_dend = ff.create_dendrogram(
                fps,
                orientation="left",
                labels=names,
                distfun=lambda x: pdist(x, metric="cosine"),
                linkagefun=lambda d: linkage(d, method="average"),
            )
            fig_dend.update_layout(
                title="Hierarchical Phylogeny Tree (Zero Sequence Alignment)",
                xaxis_title="Cosine Distance",
                height=420,
            )
            st.plotly_chart(fig_dend, use_container_width=True)

# ==============================================================================
# TAB 4: Math Under the Hood
# ==============================================================================
with tab4:
    st.markdown(
        "Inspect the exact integer values of Ramanujan's 1918 exponential sum $c_q(n)$ and verify "
        "that distinct periods $q_1 \\neq q_2$ are strictly orthogonal."
    )
    q_inspect = st.slider("Inspect Period q", 1, 20, 10)
    cq_vec = ramanujan_sum_period(q_inspect)
    phi_val = euler_phi(q_inspect)

    k1, k2, k3 = st.columns(3)
    k1.metric("Period q", q_inspect)
    k2.metric("Subspace Dimension phi(q)", phi_val)
    k3.metric("Period Energy q * phi(q)", int(np.sum(cq_vec ** 2)))

    st.code(f"c_{q_inspect}(n) for n=0..{q_inspect-1} = {cq_vec.tolist()}", language="python")

    m_left, m_right = st.columns(2)
    with m_left:
        fig_cq = px.bar(
            x=np.arange(q_inspect), y=cq_vec,
            labels={"x": "Index n", "y": f"c_{q_inspect}(n)"},
            title=f"Exact Integer Ramanujan Sum Sequence c_{q_inspect}(n)",
        )
        fig_cq.update_xaxes(dtick=1)
        st.plotly_chart(fig_cq, use_container_width=True)

    with m_right:
        orth = np.round(orthogonality_matrix(8), 3)
        fig_orth = px.imshow(
            orth,
            x=[f"c_{i}" for i in range(1, 9)],
            y=[f"c_{i}" for i in range(1, 9)],
            text_auto=True,
            color_continuous_scale="RdBu",
            zmin=-1, zmax=1,
            title="Exact Orthogonality Matrix (q = 1..8 over lcm = 840)",
        )
        st.plotly_chart(fig_orth, use_container_width=True)