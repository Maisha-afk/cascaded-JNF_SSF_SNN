#load best.ckpt, run SSF + TSPF on one file
import os
import torch
import torchaudio
import numpy as np

from config import DEVICE, SAMPLE_RATE, CHECKPOINT_PATH
from tspf import tspf_postfilter
from metrics import compute_metrics

# import your SSF model definition
from models import JNF_SSF  # change to your actual class name


def load_ssf_model():
    """
    Load SSF model from best.ckpt.
    Adapt to how you saved the checkpoint.
    """
    ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE)

    # Example cases:
    # 1) Plain state dict: torch.save(model.state_dict(), ...)
    # 2) Lightning: ckpt["state_dict"]
    if "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    else:
        state_dict = ckpt

    # TODO: instantiate with your real hyperparameters
    model = JNF_SSF(
        # e.g. channels=..., n_layers=..., etc.
    )

    model.load_state_dict(state_dict)
    model.to(DEVICE).eval()
    return model


def run_ssf(model, mixture_waveform: torch.Tensor, sr: int):
    """
    mixture_waveform: (C, T) or (T,)
    returns: enhanced_ssf (T,), sr
    """
    if sr != SAMPLE_RATE:
        mixture_waveform = torchaudio.functional.resample(mixture_waveform, sr, SAMPLE_RATE)
        sr = SAMPLE_RATE

    if mixture_waveform.dim() == 1:
        mixture_waveform = mixture_waveform.unsqueeze(0)  # (1, T)
    # (C, T) -> (1, C, T) if your model expects batch dim and multi-channel
    if mixture_waveform.dim() == 2:
        mixture_waveform = mixture_waveform.unsqueeze(0)  # (1, C, T)

    mixture_waveform = mixture_waveform.to(DEVICE)

    with torch.no_grad():
        enhanced = model(mixture_waveform)  # adapt to your model
        enhanced = enhanced.squeeze()       # -> (T,)

    return enhanced.cpu(), sr


def enhance_one_file(model, clean_path: str, mix_path: str, out_path: str):
    """
    Runs SSF + TSPF on one mixture and computes SNR/STOI/PESQ
    relative to a clean reference.
    """
    # load mixture and clean
    mix, sr_m = torchaudio.load(mix_path)
    clean, sr_c = torchaudio.load(clean_path)
    assert sr_m == sr_c, "Clean and mixture must have same sr"
    sr = sr_m

    enhanced_ssf, sr = run_ssf(model, mix, sr)

    # no oracle speech_mask for now
    enhanced_final = tspf_postfilter(enhanced_ssf, speech_mask=None)

    # save enhanced waveform
    torchaudio.save(out_path, enhanced_final.unsqueeze(0), sr)
    print(f"Saved enhanced: {out_path}")

    # compute metrics
    clean_np    = clean.squeeze().numpy()
    enhanced_np = enhanced_final.numpy()
    snr_val, stoi_val, pesq_val = compute_metrics(clean_np, enhanced_np, sr)

    print(f"SNR: {snr_val:.2f} dB, STOI: {stoi_val:.3f}, PESQ-wb: {pesq_val:.3f}")
    return snr_val, stoi_val, pesq_val


if __name__ == "__main__":
    # example usage
    model = load_ssf_model()
    clean_path = os.path.join("test_data", "clean.wav")    # put 1 clean file here
    mix_path   = os.path.join("test_data", "mixture.wav")  # corresponding mixture
    out_path   = os.path.join("outputs", "mixture_enhanced.wav")
    enhance_one_file(model, clean_path, mix_path, out_path)
