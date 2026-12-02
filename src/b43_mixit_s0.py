"""Doc 27: bird MixIT (8 sources) wrapper + S0 feasibility check.

The checkpoint expects 22.05 kHz audio: 32 kHz window -> 22.05 kHz -> separate -> each channel back to 32 kHz.
S0 pass (doc 27): loads and runs; channel sum vs 22.05 kHz input has signal-to-error >= 20 dB; <= 2 s per window.

Usage (in .venv_tf): python b43_mixit_s0.py <repo> <mixit_dir> <out_dir>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

N32 = 160000


class MixIT:
    def __init__(self, mixit_dir, threads=2):
        import setuptools  # noqa: F401  (provides distutils for TF on Python 3.12)
        import tensorflow as tf
        tf.compat.v1.disable_eager_execution()
        d = Path(mixit_dir)
        ckpt = sorted(d.glob("model.ckpt-*.index"))[0].with_suffix("")
        self.g = tf.Graph()
        cfg = tf.compat.v1.ConfigProto(intra_op_parallelism_threads=threads, inter_op_parallelism_threads=1)
        with self.g.as_default():
            self.sess = tf.compat.v1.Session(config=cfg)
            saver = tf.compat.v1.train.import_meta_graph(str(d / "inference.meta"))
            saver.restore(self.sess, str(ckpt))
            self.x = self.g.get_tensor_by_name("input_audio/receiver_audio:0")
            self.y = self.g.get_tensor_by_name("denoised_waveforms:0")

    def separate_22k(self, w22):
        return self.sess.run(self.y, {self.x: w22[None, None, :].astype(np.float32)})[0]

    def separate(self, w32):
        w22 = resample_poly(w32, 441, 640).astype(np.float32)
        ch = self.separate_22k(w22)
        out = []
        for c in ch:
            u = resample_poly(c, 640, 441).astype(np.float32)[:N32]
            out.append(np.pad(u, (0, N32 - len(u))))
        return out


def main(repo, mixit_dir, out):
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(repo)); sys.path.insert(0, str(Path(__file__).parent))
    from pam.common import load_mono_32k, cut_window
    import b12_team_baselines as b12
    W, Y, _ = b12.load_windows(repo)
    t = W[(W.split == "test") & (Y.sum(1) >= 2)].sample(10, random_state=1404)
    m = MixIT(mixit_dir)
    res, times = [], []
    for r in t.itertuples():
        x, _ = load_mono_32k(Path(r.cache_path)); w = cut_window(x, 32000, r.start_s, 5.0)
        w22 = resample_poly(w, 441, 640).astype(np.float32)
        t0 = time.time(); ch = m.separate_22k(w22); times.append(time.time() - t0)
        err = w22[:ch.shape[1]] - ch.sum(0)[:len(w22)]
        snr = 10 * np.log10((w22 ** 2).sum() / max((err ** 2).sum(), 1e-20))
        e = (ch ** 2).sum(1); share = (e / e.sum()).round(3).tolist()
        res.append({"window": r.window_id, "consistency_snr_db": float(snr), "channel_energy_share": share})
        if len(res) <= 2:
            import soundfile as sf
            for k, c in enumerate(ch):
                sf.write(out / f"s0_{len(res)}_ch{k}.wav", c, 22050)
            sf.write(out / f"s0_{len(res)}_input.wav", w22, 22050)
    s = {"windows": res, "median_sec_per_window": float(np.median(times)),
         "min_consistency_snr_db": float(min(r["consistency_snr_db"] for r in res))}
    s["PASS"] = bool(s["min_consistency_snr_db"] >= 20 and s["median_sec_per_window"] <= 2.0)
    (out / "s0.json").write_text(json.dumps(s, indent=2))
    print(json.dumps({k: s[k] for k in ["median_sec_per_window", "min_consistency_snr_db", "PASS"]}))
    for r in res:
        print(r["window"][-30:], round(r["consistency_snr_db"], 1), r["channel_energy_share"])


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
