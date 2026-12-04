import numpy as np


def dft_period_spectrum(channels: np.ndarray, q_max: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Compute standard DFT power spectrum mapped to non-integer period = N / k."""
    _, n = channels.shape
    fft_vals = np.fft.rfft(channels, axis=1)
    power = np.sum(np.abs(fft_vals) ** 2, axis=0) / (n ** 2)
    freqs = np.arange(1, len(power))  # skip k=0 DC
    periods = n / freqs
    mask = (periods >= 1.5) & (periods <= q_max + 0.5)
    return periods[mask], power[1:][mask]


PRESETS = {
    "1. Human Telomere (N=73 Prime Length, Period 6)": {
        "mode": "DNA (Voss 4-Channel)",
        "seq": "TGGTGTTAACCTTACTATACTTAGGGTTAGGGTTAGTGTTAGGGTTAGGGTCCCGCTCCGGGGTTTGGCTCAT",
        "expected": "Period 6 (TTAGGG x 5 with 1 mutation at bases 20-50). Prime N=73 causes DFT spectral leakage (6.08), while Ramanujan locks cleanly onto q=6.",
    },
    "2. Huntington's HTT Exon 1 (CAG Repeat, Period 3)": {
        "mode": "DNA (Voss 4-Channel)",
        "seq": (
            "ATGGCGACCCTGGAAAAGCTGATGAAGGCCTTCGAGTCCCTCAAGTCCTTC"
            + "CAG" * 18
            + "CAACAG"
            + "CCGCCACCGCCGCCGCCGCCGCCGCCTCCTCAGCTTCCTCAGCCGCCGCC"
        ),
        "expected": "Period 3 trinucleotide repeat expansion with realistic CAA interruption, used in genetic disorder screening.",
    },
    "3. Eukaryotic Exon vs. Introns (Coding Period 3)": {
        "mode": "DNA (Voss 4-Channel)",
        "seq": (
            "AGGATACACACTCTCCTTTTAGCAATTACGAGCTGATTAGTAAAACAGCACAACAGCTAGGTGTCAATAGGCCTCTTCGGGACGTAGTTA"
            "GTCGAGGGTGCTGCGGCTGAGGGTGTCGGTGATGCCGACGACGAGGCTGGTGAGGGCGGCGACGGTGGCGATGCTGTCGCTGACGGTGATGAGGGTGGCGCGGAGGGCGATGGTGCAGAG"
            "CAGCCGGTCCTCCGGCGGTATCCGAGACACCATTTAACTCCTATACCTTCCTCTTGGAGAACCAGTAATAGGCCATAATCCGGTTCTGAA"
        ),
        "expected": "Intron [0:90], Coding Exon [90:210] with period-3 codon bias, Intron [210:300]. RFB heatmap highlights the exon automatically.",
    },
    "4. Pentapeptide Repeat Protein (HetL-inspired, Period 5)": {
        "mode": "Protein (Kyte-Doolittle Hydrophobicity)",
        "seq": (
            "MKTQEPWKRNGSTQDEKRAVYH"
            "ADLSGANLTGADLRGASLVGANLSGADLTGANLRGADLIGASLTGANLVGADLSGANLTGADLVGASLRGANLIGADLTG"
            "PQGKRDTESNYHQKMLWPRSTV"
        ),
        "expected": "Period-5 structural repeat (residues 22-102). Amino acid letters vary across copies, so Kyte-Doolittle hydrophobicity reveals the hidden fold periodicity.",
    },
}

DEFAULT_PHYLOGENY_FASTA = """>FamilyA_Reference
TTAGGGTTAGGGTTAGGGTTAGGGTTAGGGTTAGGGTTAGGGTTAGGGTTAGGGTTAGGGTTAGGGTTAGGGTTAGGGTTAGGGTTAGGGTTAGGGCATGCATGCATGCATGCATGCATG
>FamilyA_Shifted_Mutated10pct
AGGGTTGGGGTTAGGGCTAGGGTTAGGGTTAGGGTTAGGGTTAGGGTTAGGGTTAGGGTCCGGCATGCATGCTTGCATGCATGCATGTTAGGGTTAGGGATAGGGTTAGGGTTAGGGTTG
>FamilyB_Reference
CAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGTTACGTATTACGTATTACGTATTACGTATTACGTATTACGTATTACGTA
>FamilyB_Shifted_Mutated10pct
GCAGCAGCAGCCGCAGCAGCAGAAGCAGCAGCATCAGCAGCAGCAGTAGCAGCTTTACGTATTACGTATTAGGTATTACGTATTACGTTTTACGTATTACGTACAGCAGCATCAGCAGCA
>Control_Random_DNA
GCTAGTCAGCTGATCGTAGCTACGATCGATGCTAGCATCGATGCTAGTCGATCGTAGCTAGCTAGTCAGCTGATCGTAGCTAGTCAGCTGATCGATGCTAGTCAGCTGATCGTAGCTAGC
"""