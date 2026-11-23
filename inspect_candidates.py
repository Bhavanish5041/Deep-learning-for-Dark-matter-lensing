import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from astropy.io import fits

def load_image(path):
    with fits.open(path) as hdul:
        for hdu in hdul:
            if hdu.data is not None and hdu.data.ndim == 2:
                return np.asarray(hdu.data, dtype=float)
    raise ValueError(f"No image data in {path}")

def main():
    parser = argparse.ArgumentParser(description="Quick inspection of candidate cutouts")
    parser.add_argument("--count", type=int, default=3, help="Number of candidates to inspect")
    parser.add_argument("--show", action="store_true", help="Display interactive plot window")
    args = parser.parse_args()

    folder = Path("data/images/positive")
    manifest_path = Path("data/positive_metadata.csv")
    manifest_df = pd.read_csv(manifest_path).set_index("prefix") if manifest_path.exists() else None

    g_files = sorted(folder.glob("*HSC-G.fits"))[:args.count]
    if not g_files:
        print("No HSC-G files found.")
        return

    n = len(g_files)
    fig, axes = plt.subplots(n, 3, figsize=(12, 4 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, g_path in enumerate(g_files):
        prefix = g_path.name.replace("HSC-G.fits", "")
        cand_name = prefix
        grade_str = ""
        if manifest_df is not None and prefix in manifest_df.index:
            cand_name = manifest_df.loc[prefix, "candidate_name"]
            grade_str = f"({manifest_df.loc[prefix, 'grade']}) "

        for col, band in enumerate(["G", "R", "I"]):
            path = folder / f"{prefix}HSC-{band}.fits"
            ax = axes[row, col]

            if not path.exists():
                ax.set_title(f"Missing {band}")
                ax.axis("off")
                continue

            data = load_image(path)
            finite = data[np.isfinite(data)]

            lo, hi = np.percentile(finite, [5, 99.5])
            ax.imshow(data, origin="lower", cmap="gray", vmin=lo, vmax=hi)
            title = f"{cand_name} {grade_str}| HSC-{band}" if col == 0 else f"HSC-{band}"
            ax.set_title(title, fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])

    plt.tight_layout()
    out = folder / f"inspect_first{n}.png"
    plt.savefig(out, dpi=160)
    print(f"Saved inspection plot to {out}")

    if args.show:
        plt.show()

if __name__ == "__main__":
    main()
