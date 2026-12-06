import math
import numpy as np


def euler_phi(n: int) -> int:
    """Compute Euler's totient function phi(n)."""
    result = n
    p = 2
    temp = n
    while p * p <= temp:
        if temp % p == 0:
            while temp % p == 0:
                temp //= p
            result -= result // p
        p += 1
    if temp > 1:
        result -= result // temp
    return result


def mobius(n: int) -> int:
    """Compute the Mobius function mu(n)."""
    if n == 1:
        return 1
    p = 2
    temp = n
    factors = 0
    while p * p <= temp:
        if temp % p == 0:
            temp //= p
            if temp % p == 0:
                return 0  # Divisible by a squared prime
            factors += 1
        p += 1
    if temp > 1:
        factors += 1
    return -1 if (factors % 2 == 1) else 1


def ramanujan_sum_period(q: int) -> np.ndarray:
    """Return exact integer Ramanujan sum c_q(n) for n = 0, 1, ..., q-1."""
    phi_q = euler_phi(q)
    out = np.empty(q, dtype=np.int64)
    for n in range(q):
        g = math.gcd(q, n)
        k = q // g
        out[n] = mobius(k) * (phi_q // euler_phi(k))
    return out


def ramanujan_subspace_basis(q: int, length: int) -> np.ndarray:
    """Construct length x phi(q) basis matrix spanning Ramanujan subspace S_q."""
    cq = ramanujan_sum_period(q).astype(np.float64)
    phi_q = euler_phi(q)
    idx = np.arange(length)
    basis = np.empty((length, phi_q), dtype=np.float64)
    for shift in range(phi_q):
        basis[:, shift] = cq[(idx - shift) % q]
    return basis


def _convolve_same(sig: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Convolve sig with kernel and always return an array of exact length len(sig)."""
    full = np.convolve(sig, kernel, mode="full")
    start = (len(kernel) - 1) // 2
    return full[start : start + len(sig)]


def global_ramanujan_spectrum(
    channels: np.ndarray, q_max: int = 20
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute DOF-normalized strength-vs-period spectrum across q = 1..q_max.
    channels: shape (C, N), mean-centered per channel.
    """
    _, length = channels.shape
    max_q = min(q_max, length)
    periods = np.arange(1, max_q + 1)
    strengths = np.zeros(max_q, dtype=np.float64)

    for i, q in enumerate(periods):
        basis = ramanujan_subspace_basis(int(q), length)
        q_mat, r_mat = np.linalg.qr(basis, mode="reduced")
        rank = min(q_mat.shape[1], int(np.sum(np.abs(np.diag(r_mat)) > 1e-10)))
        if rank == 0:
            continue
        q_eff = q_mat[:, :rank]
        proj = channels @ q_eff
        energy = float(np.sum(proj ** 2))
        strengths[i] = energy / (length * rank)

    return periods, strengths


def ramanujan_filter_bank(
    channels: np.ndarray,
    q_max: int = 20,
    num_periods_L: int = 3,
    smooth_S: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute localized time-period energy map using L2-normalized FIR Ramanujan Filter Bank.
    Returns (periods, energy_map) with energy_map shape (max_q, N).
    """
    num_ch, length = channels.shape
    max_q = min(q_max, length)
    periods = np.arange(1, max_q + 1)
    energy_map = np.zeros((max_q, length), dtype=np.float64)

    for i, q in enumerate(periods):
        q_int = int(q)
        phi_q = euler_phi(q_int)
        cq = ramanujan_sum_period(q_int).astype(np.float64)
        # L2 normalization: sum of c_q(n)^2 over one period is q * phi(q)
        h = np.tile(cq, num_periods_L) / math.sqrt(num_periods_L * q_int * phi_q)

        local_energy = np.zeros(length, dtype=np.float64)
        for c in range(num_ch):
            y = _convolve_same(channels[c], h)
            local_energy += y ** 2

        win_len = max(1, min(smooth_S * q_int, length))
        smoother = np.ones(win_len, dtype=np.float64) / win_len
        energy_map[i] = _convolve_same(local_energy, smoother)

    return periods, energy_map


def extract_repeat_regions(
    periods: np.ndarray,
    energy_map: np.ndarray,
    q_min: int = 2,
    z_threshold: float = 2.0,
    min_length: int = 12,
) -> list[dict]:
    """Extract [start, end] repeat coordinates where RFB energy exceeds z-score cutoff."""
    mask_q = periods >= q_min
    sub_periods = periods[mask_q]
    sub_map = energy_map[mask_q]
    mean_val = float(np.mean(sub_map))
    std_val = float(np.std(sub_map)) + 1e-12
    cutoff = mean_val + z_threshold * std_val

    detections = []
    for idx, q in enumerate(sub_periods):
        trace = sub_map[idx]
        active = trace > cutoff
        in_seg = False
        start = 0
        for pos, flag in enumerate(active):
            if flag and not in_seg:
                start = pos
                in_seg = True
            elif not flag and in_seg:
                if pos - start >= min_length:
                    detections.append({
                        "Period (q)": int(q),
                        "Start": int(start),
                        "End": int(pos),
                        "Length": int(pos - start),
                        "Peak Energy": round(float(np.max(trace[start:pos])), 4),
                    })
                in_seg = False
        if in_seg and (len(trace) - start >= min_length):
            detections.append({
                "Period (q)": int(q),
                "Start": int(start),
                "End": int(len(trace)),
                "Length": int(len(trace) - start),
                "Peak Energy": round(float(np.max(trace[start:])), 4),
            })

    detections.sort(key=lambda d: d["Peak Energy"], reverse=True)
    return detections


def rft_fingerprint(channels: np.ndarray, q_max: int = 20) -> np.ndarray:
    """Fixed-length alignment-free periodicity signature (excluding q=1 DC)."""
    periods, strengths = global_ramanujan_spectrum(channels, q_max=q_max)
    vec = strengths[periods >= 2]
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 1e-12 else vec


def orthogonality_matrix(max_q: int = 8) -> np.ndarray:
    """Compute normalized inner-product matrix of c_1..c_max_q over lcm(1..max_q)."""
    lcm_len = 1
    for q in range(1, max_q + 1):
        lcm_len = math.lcm(lcm_len, q)
    idx = np.arange(lcm_len)
    vecs = [ramanujan_sum_period(q)[idx % q].astype(np.float64) for q in range(1, max_q + 1)]
    mat = np.zeros((max_q, max_q), dtype=np.float64)
    for i in range(max_q):
        for j in range(max_q):
            mat[i, j] = np.dot(vecs[i], vecs[j]) / (np.linalg.norm(vecs[i]) * np.linalg.norm(vecs[j]))
    return mat


if __name__ == "__main__":
    assert ramanujan_sum_period(10).tolist() == [4, 1, -1, 1, -1, -4, -1, 1, -1, 1]
    assert np.allclose(orthogonality_matrix(8), np.eye(8), atol=1e-12)
    print("All Ramanujan math unit tests passed!")
