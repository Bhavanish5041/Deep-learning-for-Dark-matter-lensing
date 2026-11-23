import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.visualization import make_lupton_rgb

def load_fits(path):
    with fits.open(path) as hdul:
        for hdu in hdul:
            if hdu.data is not None and hdu.data.ndim == 2:
                return np.array(hdu.data, dtype=float)
    raise ValueError(f"No 2D image found in {path}")

def display_image(ax, image, title):
    valid = image[np.isfinite(image)]
    if valid.size == 0:
        ax.set_title(title + "\nNo valid pixels", fontsize=8)
        ax.axis("off")
        return

    lo, hi = np.percentile(valid, [5, 99.5])
    if hi <= lo:
        hi = lo + 1e-6

    stretched = np.arcsinh(np.clip((image - lo) / (hi - lo), 0, None) * 10)
    ax.imshow(stretched, origin="lower", cmap="gray")
    ax.set_title(title, fontsize=8)
    ax.axis("off")

def display_rgb(ax, r_img, g_img, b_img, title):
    # Normalize and create Lupton RGB composite
    try:
        rgb = make_lupton_rgb(r_img, g_img, b_img, stretch=0.5, Q=8)
        ax.imshow(rgb, origin="lower")
    except Exception as e:
        # Fallback to simple percentile scaling if Lupton fails
        def scale(img):
            v = img[np.isfinite(img)]
            lo, hi = np.percentile(v, [5, 99.5]) if v.size > 0 else (0, 1)
            return np.clip((img - lo) / (hi - lo if hi > lo else 1.0), 0, 1)
        rgb = np.stack([scale(r_img), scale(g_img), scale(b_img)], axis=-1)
        ax.imshow(rgb, origin="lower")
    ax.set_title(title, fontsize=8)
    ax.axis("off")

def main():
    parser = argparse.ArgumentParser(description="Visualize lens candidates with catalogue annotations")
    parser.add_argument("--folder", type=str, default="data/images/positive", help="Directory containing cutout FITS files")
    parser.add_argument("--manifest", type=str, default="data/positive_metadata.csv", help="Path to manifest CSV")
    parser.add_argument("--output", type=str, default="data/images/positive/pilot_grid.png", help="Path to save output grid image")
    parser.add_argument("--max-lenses", type=int, default=10, help="Maximum number of lenses to visualize")
    parser.add_argument("--show", action="store_true", help="Display interactive plot window with plt.show()")
    args = parser.parse_args()

    folder = Path(args.folder)
    out_path = Path(args.output)

    # Load manifest if available
    manifest_df = None
    manifest_file = Path(args.manifest)
    if not manifest_file.exists():
        manifest_file = folder / "manifest.csv"
    if manifest_file.exists():
        manifest_df = pd.read_csv(manifest_file)
        manifest_df = manifest_df.set_index("prefix")

    g_files = sorted(folder.glob("*HSC-G.fits"))[:args.max_lenses]
    if not g_files:
        print(f"No *HSC-G.fits files found in {folder}")
        return

    num_lenses = len(g_files)
    # 4 columns: G, R, I, and RGB Composite
    fig, axes = plt.subplots(num_lenses, 4, figsize=(12, 3.2 * num_lenses))
    if num_lenses == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, g_path in enumerate(g_files):
        prefix = g_path.name.replace("HSC-G.fits", "")

        # Retrieve catalogue metadata if present
        meta_str = ""
        cand_name = prefix
        grade = ""
        if manifest_df is not None and prefix in manifest_df.index:
            entry = manifest_df.loc[prefix]
            cand_name = entry["candidate_name"]
            grade = f"Grade {entry['grade']}"

            # Format physical properties (z, Einstein radius)
            props = []
            if pd.notna(entry.get("Rein_arcsec")) and entry["Rein_arcsec"] > 0:
                props.append(f"θ_E={entry['Rein_arcsec']:.2f}\"")
            if pd.notna(entry.get("zl_phot")) and entry["zl_phot"] > 0:
                props.append(f"z_phot={entry['zl_phot']:.2f}")
            elif pd.notna(entry.get("z_lens")) and entry["z_lens"] > 0:
                props.append(f"z_spec={entry['z_lens']:.2f}")

            if props:
                meta_str = " | ".join(props)

        # Load bands
        band_imgs = {}
        for band in ["G", "R", "I"]:
            path = folder / f"{prefix}HSC-{band}.fits"
            if path.exists():
                band_imgs[band] = load_fits(path)

        # Plot individual bands
        for col, band in enumerate(["G", "R", "I"]):
            ax = axes[row, col]
            if band in band_imgs:
                title = f"{cand_name} ({grade})\nHSC-{band}" if col == 0 else f"HSC-{band}"
                display_image(ax, band_imgs[band], title)
            else:
                ax.set_title(f"Missing HSC-{band}", fontsize=8)
                ax.axis("off")

        # Plot RGB composite
        ax_rgb = axes[row, 3]
        if "I" in band_imgs and "R" in band_imgs and "G" in band_imgs:
            title_rgb = f"RGB (i-r-g)\n{meta_str}" if meta_str else "RGB (i-r-g)"
            display_rgb(ax_rgb, band_imgs["I"], band_imgs["R"], band_imgs["G"], title_rgb)
        else:
            ax_rgb.set_title("Missing bands for RGB", fontsize=8)
            ax_rgb.axis("off")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    print(f"Saved visualization with catalogue annotations to {out_path}")

    if args.show:
        plt.show()

if __name__ == "__main__":
    main()
