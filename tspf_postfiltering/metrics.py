import numpy as np
from pystoi import stoi
from pesq import pesq

def compute_snr(clean: np.ndarray, enhanced: np.ndarray):
    """
    clean, enhanced: 1D numpy arrays, same length
    """
    L = min(len(clean), len(enhanced))
    clean    = clean[:L]
    enhanced = enhanced[:L]
    noise = clean - enhanced
    ps = np.sum(clean**2)
    pn = np.sum(noise**2) + 1e-12
    return 10.0 * np.log10(ps / pn)

def compute_metrics(clean: np.ndarray, enhanced: np.ndarray, sr: int):
    """
    Returns (snr, stoi_val, pesq_wb)
    """
    L = min(len(clean), len(enhanced))
    clean    = clean[:L]
    enhanced = enhanced[:L]

    snr_val  = compute_snr(clean, enhanced)
    stoi_val = stoi(clean, enhanced, sr, extended=False)
    pesq_val = pesq(sr, clean, enhanced, 'wb')  # wideband PESQ

    return snr_val, stoi_val, pesq_val
