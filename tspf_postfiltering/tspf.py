#two step post filter

import torch
from config import (
    DEVICE, N_FFT, HOP_LENGTH, WIN_LENGTH, WINDOW,
    ALPHA_NOISE, ALPHA_DD_1, ALPHA_DD_2, EPS
)

WINDOW = WINDOW.to(DEVICE)


def stft_torch(x: torch.Tensor):
    """
    x: (T,) on any device; returns complex STFT (F, L) on DEVICE.
    """
    x = x.to(DEVICE)
    return torch.stft(
        x,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        window=WINDOW,
        return_complex=True
    )


def istft_torch(X: torch.Tensor, length: int):
    """
    X: (F, L) complex on DEVICE; returns (T,) on DEVICE.
    """
    return torch.istft(
        X,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        window=WINDOW,
        length=length
    )


def estimate_noise_psd_dd(Z_mag2: torch.Tensor, speech_mask: torch.Tensor = None):
    """
    Decision-directed style noise PSD estimator at beamformer (SSF) output. [file:3]
    Z_mag2: (F, L) on DEVICE
    speech_mask: (L,) 0/1 or bool, optional (1 = speech, 0 = noise-only)
    Returns: Phi_o: (F, L)
    """
    F, L = Z_mag2.shape
    Phi_o = torch.zeros(F, L, device=Z_mag2.device)

    # Initialize from first frame
    Phi_o[:, 0] = Z_mag2[:, 0]

    for l in range(1, L):
        if speech_mask is not None and speech_mask[l] == 1:
            # speech present: hold/decay
            Phi_o[:, l] = ALPHA_NOISE * Phi_o[:, l-1]
        else:
            # noise-only or unknown: recursive update
            Phi_o[:, l] = ALPHA_NOISE * Phi_o[:, l-1] + (1.0 - ALPHA_NOISE) * Z_mag2[:, l]

    return Phi_o + EPS


def mmse_stsa_gain(xi: torch.Tensor, gamma: torch.Tensor):
    """
    Simplified MMSE-STSA gain (Wiener-like); xi, gamma: (F,) or (F, L). [file:3]
    """
    return (xi / (1.0 + xi + EPS)).sqrt()
##new tspf with gain floor and blending
# def tspf_postfilter(z: torch.Tensor, speech_mask: torch.Tensor = None,
#                     gain_floor_db=5.0,
#                     blend_alpha=2):
#     """
#     Two-Step Post-Filter (TSPF) applied on SSF output. [file:3]
#     z: (T,) float32
#     speech_mask: (L,), optional frame-level mask
#     Returns: enhanced (T,) on CPU
#     """
#     z = z.to(DEVICE)
#     T = z.shape[0]

#     Z = stft_torch(z)              # (F, L)
#     F, L = Z.shape
#     Z_mag2 = (Z.real**2 + Z.imag**2)

#     # 1) Noise PSD at beamformer/SSF output
#     Phi_o = estimate_noise_psd_dd(Z_mag2, speech_mask)  # (F, L)

#     # 2) A-posteriori SNR
#     gamma = Z_mag2 / Phi_o

#     # --- STEP 1: DD a-priori SNR and gain ---
#     xi1 = torch.zeros_like(Z_mag2)
#     S1  = torch.zeros_like(Z)

#     # init first frame
#     xi1[:, 0] = torch.clamp(gamma[:, 0] - 1.0, min=0.0)

#     for l in range(L):
#         if l > 0:
#             prev_S1_mag2 = (S1[:, l-1].real**2 + S1[:, l-1].imag**2)
#             xi_dd = prev_S1_mag2 / (Phi_o[:, l] + EPS)
#             xi1[:, l] = ALPHA_DD_1 * xi_dd + (1.0 - ALPHA_DD_1) * torch.clamp(gamma[:, l] - 1.0, min=0.0)

#         G1 = mmse_stsa_gain(xi1[:, l], gamma[:, l])
#         S1[:, l] = G1 * Z[:, l]          # STAGE 1 OUTPUT

#     # --- STEP 2: TSPF refinement (SOFTENED) ---
#     xi2   = torch.zeros_like(Z_mag2)
#     S2    = torch.zeros_like(Z)

#     xi2[:, 0] = xi1[:, 0]

#     # precompute gain floor (same for all bins)
#     G_min = 10.0 ** (gain_floor_db / 20.0)

#     for l in range(L):
#         if l > 0:
#             prev_S1_mag2 = (S1[:, l-1].real**2 + S1[:, l-1].imag**2)
#             xi_dd2 = prev_S1_mag2 / (Phi_o[:, l] + EPS)
#             xi2[:, l] = ALPHA_DD_2 * xi_dd2 + (1.0 - ALPHA_DD_2) * torch.clamp(gamma[:, l] - 1.0, min=0.0)

#         # original MMSE-STSA gain
#         G2 = mmse_stsa_gain(xi2[:, l], gamma[:, l])

#         # ---- NEW: gain floor ----
#         G2 = torch.clamp(G2, min=G_min, max=1.0)

#         # ---- NEW: apply to S1 (refinement of stage-1 output) ----
#         S2[:, l] = G2 * S1[:, l]

#     # ---- NEW: blend stage-1 and stage-2 outputs ----
#     S_hat = blend_alpha * S1 + (1.0 - blend_alpha) * S2

#     s_hat = istft_torch(S_hat, length=T)
#     return s_hat.detach().cpu()

def tspf_postfilter(z: torch.Tensor, speech_mask: torch.Tensor = None):
    """
    Two-Step Post-Filter (TSPF) applied on SSF output. [file:3]
    z: (T,) float32
    speech_mask: (L,), optional frame-level mask
    Returns: enhanced (T,) on CPU
    """
    z = z.to(DEVICE)
    T = z.shape[0]

    Z = stft_torch(z)              # (F, L)
    F, L = Z.shape
    Z_mag2 = (Z.real**2 + Z.imag**2)

    # 1) Noise PSD at beamformer/SSF output
    Phi_o = estimate_noise_psd_dd(Z_mag2, speech_mask)  # (F, L)

    # 2) A-posteriori SNR
    gamma = Z_mag2 / Phi_o

    # --- STEP 1: DD a-priori SNR and gain ---
    xi1 = torch.zeros_like(Z_mag2)
    S1  = torch.zeros_like(Z)

    # init first frame
    xi1[:, 0] = torch.clamp(gamma[:, 0] - 1.0, min=0.0)

    for l in range(L):
        if l > 0:
            prev_S1_mag2 = (S1[:, l-1].real**2 + S1[:, l-1].imag**2)
            xi_dd = prev_S1_mag2 / (Phi_o[:, l] + EPS)
            xi1[:, l] = ALPHA_DD_1 * xi_dd + (1.0 - ALPHA_DD_1) * torch.clamp(gamma[:, l] - 1.0, min=0.0)

        G1 = mmse_stsa_gain(xi1[:, l], gamma[:, l])
        S1[:, l] = G1 * Z[:, l]

    # --- STEP 2: TSPF refinement ---
    xi2   = torch.zeros_like(Z_mag2)
    S_hat = torch.zeros_like(Z)

    xi2[:, 0] = xi1[:, 0]

    for l in range(L):
        if l > 0:
            prev_S1_mag2 = (S1[:, l-1].real**2 + S1[:, l-1].imag**2)
            xi_dd2 = prev_S1_mag2 / (Phi_o[:, l] + EPS)
            xi2[:, l] = ALPHA_DD_2 * xi_dd2 + (1.0 - ALPHA_DD_2) * torch.clamp(gamma[:, l] - 1.0, min=0.0)

        G2 = mmse_stsa_gain(xi2[:, l], gamma[:, l])
        S_hat[:, l] = G2 * Z[:, l]

    s_hat = istft_torch(S_hat, length=T)
    return s_hat.detach().cpu()
