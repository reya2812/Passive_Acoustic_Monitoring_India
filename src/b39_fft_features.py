"""Doc 25: linear-frequency FFT summary features for every 5 s window (same windows/audio as the Perch features).

64 bands x 250 Hz (0-16 kHz) log energy per STFT frame (n_fft 1024, hop 512, Hann), minus the window's mean log
energy (gain-invariant); per band over frames: mean, std, p95 -> 192 features. Saved as float32 in window order.

Usage: python b39_fft_features.py <repo_preprocessing_dir> <out_npz>
"""
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import stft

sys.path.insert(0, str(Path(__file__).parent))
import b12_team_baselines as b12  # noqa: E402

SR, WIN, NFFT, HOP, NB = 32000, 5.0, 1024, 512, 64


def feats(w):
    f, _, Z = stft(w, fs=SR, window="hann", nperseg=NFFT, noverlap=NFFT - HOP, boundary=None, padded=False)
    P = np.abs(Z[:-1]) ** 2                      # 512 bins of 31.25 Hz = 0..16 kHz
    E = np.log10(P.reshape(NB, -1, P.shape[1]).sum(1) + 1e-10)
    E = E - E.mean()
    return np.concatenate([E.mean(1), E.std(1), np.percentile(E, 95, axis=1)]).astype(np.float32)


def main(repo, out):
    sys.path.insert(0, str(repo))
    from pam.common import load_mono_32k, cut_window
    W, _, _ = b12.load_windows(repo)
    F = np.zeros((len(W), 3 * NB), np.float32)
    t0 = time.time()
    for i, (cp, g) in enumerate(W.groupby("cache_path")):
        x, _ = load_mono_32k(Path(cp))
        for r, s in zip(g.index, g.start_s):
            F[r] = feats(cut_window(x, SR, s, WIN))
        if i % 200 == 0:
            print(f"{i} files, {(time.time() - t0) / 60:.1f} min", flush=True)
    assert np.isfinite(F).all()
    np.savez_compressed(out, F=F, window_id=W["window_id"].to_numpy().astype(str))
    print("DONE", F.shape)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
