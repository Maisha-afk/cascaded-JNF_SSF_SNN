# omlsa_pf.py
import torch
from config import DEVICE, N_FFT, HOP_LENGTH, WIN_LENGTH, WINDOW

WINDOW = WINDOW.to(DEVICE)
EPS = 1e-12

def stft_torch(x: torch.Tensor):
    x = x.to(DEVICE)
    return torch.stft(
        x,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        window=WINDOW,
        return_complex=True,
    )

def istft_torch(X: torch.Tensor, length: int):
    return torch.istft(
        X,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        window=WINDOW,
        length=length,
    )

def mcra_noise_psd(Z_mag2, alpha=0.8, beta=0.8):
    """
    Simplified MCRA noise PSD estimator. [web:156][web:172]
    Z_mag2: (F, L)
    """
    F, L = Z_mag2.shape
    phi_o = torch.zeros(F, L, device=Z_mag2.device)
    lambda_d = torch.zeros(F, L, device=Z_mag2.device)  # smoothed periodogram
    phi_o[:, 0] = Z_mag2[:, 0]
    lambda_d[:, 0] = Z_mag2[:, 0]

    for l in range(1, L):
        lambda_d[:, l] = alpha * lambda_d[:, l-1] + (1-alpha) * Z_mag2[:, l]
        phi_o[:, l] = torch.min(phi_o[:, l-1], lambda_d[:, l]) * beta + \
                      (1-beta) * lambda_d[:, l]
    return phi_o + EPS

def omlsa_gain(xi, gamma, p_speech, G_min=0.1):
    """
    OM-LSA gain approximation. [web:117][web:172]
    xi, gamma, p_speech: (F,) or (F,L)
    """
    # LSA gain for speech-present hypothesis (approximate)
    v = (xi / (1.0 + xi + EPS)) * gamma
    v = torch.clamp(v, 1e-6, 50.0)
    G_H1 = xi / (1.0 + xi + EPS)    # Wiener-like proxy
    G_H1 = torch.sqrt(G_H1)

    # gain for speech-absent hypothesis
    G_H0 = torch.ones_like(G_H1)  # no enhancement when no speech

    # OM-LSA mixing
    G = (G_H1 ** p_speech) * (G_H0 ** (1.0 - p_speech))
    return torch.clamp(G, min=G_min, max=1.0)

def speech_presence_probability(gamma, xi_prior, xi_min_db=-10.0):
    """
    Simple SPP estimate based on local SNR. [web:172]
    gamma, xi_prior: (F,L)
    """
    xi_min = 10.0 ** (xi_min_db / 10.0)
    snr_post = torch.clamp(gamma - 1.0, min=0.0)
    snr_comb = snr_post + xi_prior
    p = snr_comb / (snr_comb + xi_min)
    return torch.clamp(p, 0.0, 1.0)

def omlsa_postfilter(z: torch.Tensor,
                     alpha_noise=0.8,
                     alpha_dd=0.98,
                     G_min_db=-15.0):
    """
    z: (T,) – time-domain SSF/beamformer output
    returns: (T,) – OM-LSA postfiltered signal
    """
    z = z.to(DEVICE)
    T = z.shape[0]

    Z = stft_torch(z)              # (F, L)
    Z_mag2 = (Z.real**2 + Z.imag**2)

    # 1) noise PSD via MCRA
    phi_o = mcra_noise_psd(Z_mag2, alpha=alpha_noise)

    # 2) a-posteriori SNR
    gamma = Z_mag2 / (phi_o + EPS)

    F, L = Z.shape
    xi = torch.zeros_like(Z_mag2)
    S_hat = torch.zeros_like(Z)

    xi[:, 0] = torch.clamp(gamma[:, 0] - 1.0, min=0.0)
    G_min = 10.0 ** (G_min_db / 20.0)

    for l in range(L):
        if l > 0:
            prev_S_mag2 = (S_hat[:, l-1].real**2 + S_hat[:, l-1].imag**2)
            xi_dd = prev_S_mag2 / (phi_o[:, l] + EPS)
            xi[:, l] = alpha_dd * xi_dd + (1.0 - alpha_dd) * torch.clamp(gamma[:, l] - 1.0, min=0.0)

        # 3) SPP
        p_speech = speech_presence_probability(gamma[:, l], xi[:, l])

        # 4) OM-LSA gain
        G = omlsa_gain(xi[:, l], gamma[:, l], p_speech, G_min=G_min)
        S_hat[:, l] = G * Z[:, l]

    s_hat = istft_torch(S_hat, length=T)
    return s_hat.detach().cpu()
