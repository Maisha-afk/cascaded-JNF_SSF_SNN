import os
import torch
import soundfile as sf
import torchaudio

import numpy as np
from config import SAMPLE_RATE, OUTPUT_DIR
from tspf import tspf_postfilter
from metrics import compute_metrics

# def postfilter_one_file(clean_path: str, ssf_path: str, out_path: str):
#     # load SSF-enhanced and clean signals
#     ssf_wav, sr_s = sf.read(ssf_path, dtype="float32", always_2d=True)   # (T, C)
#     clean_wav, sr_c = sf.read(clean_path, dtype="float32", always_2d=True)

#     assert sr_s == sr_c, "Clean and SSF-enhanced must have same sample rate"
#     sr = sr_s

#     # optional resample if needed
#     ssf_wav = torch.from_numpy(ssf_wav).T  # (C, T)
#     clean_wav = torch.from_numpy(clean_wav).T

#     if sr != SAMPLE_RATE:
#         ssf_wav = torchaudio.functional.resample(ssf_wav, sr, SAMPLE_RATE)
#         clean_wav = torchaudio.functional.resample(clean_wav, sr, SAMPLE_RATE)
#         sr = SAMPLE_RATE

#     if ssf_wav.shape[0] > 1:
#         ssf_wav = ssf_wav.mean(dim=0)
#     else:
#         ssf_wav = ssf_wav.squeeze(0)

#     if clean_wav.shape[0] > 1:
#         clean_wav = clean_wav.mean(dim=0)
#     else:
#         clean_wav = clean_wav.squeeze(0)

#     # apply TSPF on SSF output
#     enhanced_tspf = tspf_postfilter(ssf_wav, speech_mask=None)  # (T,)

#     # save TSPF-enhanced waveform
#     out_dir = os.path.dirname(out_path)
#     os.makedirs(out_dir, exist_ok=True)
#     sf.write(out_path, enhanced_tspf.cpu().numpy(), sr)
#     print(f"Saved TSPF-enhanced: {out_path}")

#     # compute metrics vs clean
#     clean_np    = clean_wav.numpy()
#     enhanced_np = enhanced_tspf.numpy()
#     snr_val, stoi_val, pesq_val = compute_metrics(clean_np, enhanced_np, sr)

#     print(f"SNR: {snr_val:.2f} dB, STOI: {stoi_val:.3f}, PESQ-wb: {pesq_val:.3f}")
#     return snr_val, stoi_val, pesq_val

from omlsa_pf import omlsa_postfilter

def postfilter_one_file(clean_path: str, ssf_path: str, out_path: str):
    # ... load ssf_wav as before (mono, torch.Tensor (T,))
    ssf_wav, sr_s = sf.read(ssf_path, dtype="float32", always_2d=True)   # (T, C)
    clean_wav, sr_c = sf.read(clean_path, dtype="float32", always_2d=True)

    assert sr_s == sr_c, "Clean and SSF-enhanced must have same sample rate"
    sr = sr_s

    # optional resample if needed
    ssf_wav = torch.from_numpy(ssf_wav).T  # (C, T)
    clean_wav = torch.from_numpy(clean_wav).T

    if sr != SAMPLE_RATE:
        ssf_wav = torchaudio.functional.resample(ssf_wav, sr, SAMPLE_RATE)
        clean_wav = torchaudio.functional.resample(clean_wav, sr, SAMPLE_RATE)
        sr = SAMPLE_RATE

    if ssf_wav.shape[0] > 1:
        ssf_wav = ssf_wav.mean(dim=0)
    else:
        ssf_wav = ssf_wav.squeeze(0)

    if clean_wav.shape[0] > 1:
        clean_wav = clean_wav.mean(dim=0)
    else:
        clean_wav = clean_wav.squeeze(0)
    enhanced_pf = omlsa_postfilter(
        ssf_wav,
        alpha_noise=0.75,    # noise PSD smoothing
        alpha_dd=0.97,      # DD smoothing for xi
        G_min_db=-15.0      # gain floor
    )
    # save and run compute_metrics(clean, enhanced_pf, sr)
    # compute metrics vs clean
    clean_np    = clean_wav.numpy()
    enhanced_np = enhanced_pf.numpy()
    snr_val, stoi_val, pesq_val = compute_metrics(clean_np, enhanced_np, sr)

    print(f"SNR: {snr_val:.2f} dB, STOI: {stoi_val:.3f}, PESQ-wb: {pesq_val:.3f}")
    return snr_val, stoi_val, pesq_val


if __name__ == "__main__":
    clean_dir = r"C:\Users\mahfu\OneDrive\Desktop\SP CUP 2026\Postfiltering code\clean audio"
    enhanced_dir = r"C:\Users\mahfu\OneDrive\Desktop\SP CUP 2026\Postfiltering code\enhanced_SSF_output_audio_for_postfiltering"

    pairs = [
        (
            "target_8297-275154-0002_vs_7976-105575-0006.flac",
            "target_8297-275154-0002_vs_7976-105575-0006_enhanced.wav",
        ),
        #(
        #     "target_speech-librivox-0011_chunk021_vs_speech-librivox-0155_chunk003.flac",
        #     "target_speech-librivox-0011_chunk021_vs_speech-librivox-0155_chunk003_enhanced.wav",
        # ),
    ]

    for clean_name, enhanced_name in pairs:
        clean_path = os.path.join(clean_dir, clean_name)
        ssf_path = os.path.join(enhanced_dir, enhanced_name)
        base = os.path.splitext(enhanced_name)[0]
        out_path = os.path.join(OUTPUT_DIR, base + "_tspf.wav")
        postfilter_one_file(clean_path, ssf_path, out_path)
