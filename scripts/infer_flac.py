import os
import sys
import argparse
import yaml
import torch
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from models.exp_jnf import JNFExp
from models.exp_ssf import SSFExp
from models.models import JNF_SSF


def load_experiment(config, ckpt_path, model_type, device):
    if model_type == "jnf":
        init_params = JNFExp.get_init_params(config)
        exp = JNFExp.load_from_checkpoint(ckpt_path, **init_params)
    elif model_type == "ssf":
        stft_length = config["data"]["stft_length_samples"]
        stft_shift = config["data"]["stft_shift_samples"]
        model = JNF_SSF(**config["network"])
        init_params = {
            "model": model,
            "stft_length": stft_length,
            "stft_shift": stft_shift,
            **config["experiment"],
        }
        exp = SSFExp.load_from_checkpoint(ckpt_path, **init_params)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    exp.eval()
    exp.to(device)
    return exp


def load_audio(path, fs, n_channels):
    audio, sr = sf.read(path, always_2d=True)
    if sr != fs:
        raise ValueError(f"Expected {fs} Hz, got {sr} Hz for {path}")
    audio = audio.T

    if audio.shape[0] < n_channels:
        pad = n_channels - audio.shape[0]
        audio = torch.from_numpy(audio)
        audio = torch.cat([audio, audio[-1:, :].repeat(pad, 1)], dim=0)
    elif audio.shape[0] > n_channels:
        audio = torch.from_numpy(audio[:n_channels, :])
    else:
        audio = torch.from_numpy(audio)

    audio = audio.float().unsqueeze(0)
    return audio


def infer_file(exp, audio_td, model_type, target_dir=None):
    device = exp.device
    audio_td = audio_td.to(device)

    noisy_stft = exp.get_stft_rep(audio_td)[0]
    stacked_noisy_stft = torch.concat(
        (torch.real(noisy_stft), torch.imag(noisy_stft)), dim=1
    )

    with torch.no_grad():
        if model_type == "ssf":
            if target_dir is None:
                raise ValueError("target_dir is required for SSF inference")
            target_dir = torch.tensor([target_dir], device=device, dtype=torch.long)
            mask_out = exp(stacked_noisy_stft, target_dir)
        else:
            mask_out = exp(stacked_noisy_stft)

        if exp.model.output_type == "IRM":
            speech_mask = mask_out
        elif exp.model.output_type == "CRM":
            speech_mask, _ = exp.get_complex_masks_from_stacked(mask_out)
        else:
            raise ValueError(f"Unsupported output_type: {exp.model.output_type}")

        if speech_mask.dim() == 4 and speech_mask.shape[1] == 1:
            speech_mask = speech_mask[:, 0, ...]

        est_clean_stft = noisy_stft[:, exp.reference_channel, ...] * speech_mask
        est_clean_td = exp.get_td_rep(est_clean_stft)[0]

    return est_clean_td.cpu().squeeze(0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/jnf_config.yaml")
    parser.add_argument("--ckpt", default="../logs/ckpts/best.ckpt")
    parser.add_argument("--input", required=True, help="C:\\Users\\User\\Downloads\\target_8297-275154-0000_vs_7976-105575-0000.flac")
    parser.add_argument("--output", default="enhanced.wav")
    parser.add_argument("--model", choices=["jnf", "ssf"], default="jnf")
    parser.add_argument("--target-dir", type=int, default=None, help="Required for SSF")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    fs = config["data"].get("fs", 16000)
    n_channels = config["data"]["n_channels"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    exp = load_experiment(config, args.ckpt, args.model, device)
    audio_td = load_audio(args.input, fs, n_channels)
    enhanced = infer_file(exp, audio_td, args.model, args.target_dir)

    sf.write(args.output, enhanced.numpy(), fs)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
