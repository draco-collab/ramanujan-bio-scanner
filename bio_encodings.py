import numpy as np

KYTE_DOOLITTLE = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
AMINO_ACIDS = list(KYTE_DOOLITTLE.keys())


def clean_sequence(raw: str) -> str:
    """Strip FASTA headers and whitespace, returning an uppercase sequence string."""
    lines = [
        ln.strip()
        for ln in raw.strip().splitlines()
        if ln.strip() and not ln.strip().startswith(">")
    ]
    return "".join(lines).upper().replace(" ", "")


def parse_multi_fasta(raw: str) -> dict[str, str]:
    """Parse multiple FASTA records into {name: sequence}."""
    records = {}
    current_name = None
    chunks = []
    for line in raw.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if current_name is not None:
                records[current_name] = "".join(chunks).upper().replace(" ", "")
            current_name = line[1:].strip() or f"Seq_{len(records) + 1}"
            chunks = []
        else:
            if current_name is None:
                current_name = "Seq_1"
            chunks.append(line)
    if current_name is not None:
        records[current_name] = "".join(chunks).upper().replace(" ", "")
    return records


def encode_dna_voss(seq: str) -> np.ndarray:
    """4-channel mean-centered binary Voss indicator encoding for DNA."""
    n = len(seq)
    mat = np.zeros((4, n), dtype=np.float64)
    for i, base in enumerate("ACGT"):
        mat[i] = np.fromiter((1.0 if ch == base else 0.0 for ch in seq), dtype=np.float64, count=n)
    mat -= mat.mean(axis=1, keepdims=True)
    return mat


def encode_protein_kd(seq: str) -> np.ndarray:
    """1-channel mean-centered Kyte-Doolittle hydrophobicity encoding for proteins."""
    n = len(seq)
    arr = np.fromiter((KYTE_DOOLITTLE.get(ch, 0.0) for ch in seq), dtype=np.float64, count=n)
    arr -= arr.mean()
    return arr.reshape(1, n)


def encode_protein_20ch(seq: str) -> np.ndarray:
    """20-channel mean-centered exact amino-acid indicator encoding."""
    n = len(seq)
    mat = np.zeros((20, n), dtype=np.float64)
    for i, aa in enumerate(AMINO_ACIDS):
        mat[i] = np.fromiter((1.0 if ch == aa else 0.0 for ch in seq), dtype=np.float64, count=n)
    mat -= mat.mean(axis=1, keepdims=True)
    return mat


def mutate_sequence(seq: str, rate: float, is_protein: bool = False, seed: int = 42) -> str:
    """Randomly substitute a fraction of characters to simulate biological mutations/noise."""
    if rate <= 0.0:
        return seq
    alphabet = "".join(AMINO_ACIDS) if is_protein else "ACGT"
    rng = np.random.default_rng(seed)
    chars = list(seq)
    for i in range(len(chars)):
        if rng.random() < rate:
            choices = [c for c in alphabet if c != chars[i]]
            chars[i] = str(rng.choice(choices))
    return "".join(chars)