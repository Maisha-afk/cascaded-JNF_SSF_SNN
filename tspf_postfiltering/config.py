import torch
import os

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# paths
CHECKPOINT_PATH = os.path.join("checkpoints", "best.ckpt")
MIXTURE_DIR = "mixtures"
OUTPUT_DIR = "outputs"

# audio / STFT
SAMPLE_RATE = 16000
N_FFT = 512
HOP_LENGTH = 256
WIN_LENGTH = 512
WINDOW = torch.hann_window(WIN_LENGTH)

# TSPF hyperparameters
ALPHA_NOISE = 0.95    # noise PSD smoothing, 0.98
ALPHA_DD_1 = 0.98     # first-step DD,0.98
ALPHA_DD_2 = 0.98      # second-step DD,0.9

EPS = 1e-12
