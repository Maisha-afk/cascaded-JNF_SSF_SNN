import os
import glob
from config import MIXTURE_DIR, OUTPUT_DIR
from inference import load_ssf_model, enhance_one_file

def main():
    model = load_ssf_model()

    # Assume you have parallel clean/mixture files with similar names
    # e.g., mixtures/foo_mix.wav, cleans/foo_clean.wav
    mixture_files = sorted(glob.glob(os.path.join(MIXTURE_DIR, "*_mix.wav")))
    clean_dir = "cleans"  # folder where corresponding clean files are

    for mix_path in mixture_files:
        base = os.path.basename(mix_path).replace("_mix.wav", "")
        clean_path = os.path.join(clean_dir, base + "_clean.wav")
        out_path   = os.path.join(OUTPUT_DIR, base + "_enhanced.wav")

        if not os.path.exists(clean_path):
            print("Missing clean for:", mix_path)
            continue

        enhance_one_file(model, clean_path, mix_path, out_path)

if __name__ == "__main__":
    main()
