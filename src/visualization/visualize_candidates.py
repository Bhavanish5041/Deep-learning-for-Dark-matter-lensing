"""Multi-band FITS inspection and visualization tools for strong gravitational lensing.

Generates:
1. Five-band G/R/I/Z/Y + Lupton RGB multi-panel view for positive candidates.
2. Five-band G/R/I/Z/Y + Lupton RGB multi-panel view for negative candidates.
3. Pixel-value distributions and invalid-pixel fraction comparison.
4. Class comparison montage between positive lens candidates and candidate negatives.

All outputs are saved to reports/figures/ without modifying original FITS files.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits

from src.data.fits_loader import CANONICAL_FILTERS, load_science_image_from_fits
from src.data.preprocessing import create_lupton_rgb

logger = logging.getLogger(__name__)


def stretch_display_image(image: np.ndarray, p_lo: float = 1.0, p_hi: float = 99.5) -> np.ndarray:
    """Stretches a 2D astronomical image using asinh scaling for visual inspection."""
    finite = image[np.isfinite(image)]
    if finite.size == 0:
        return np.zeros_like(image)
    lo, hi = np.percentile(finite, [p_lo, p_hi])
    if hi <= lo:
        hi = lo + 1e-5
    clipped = np.clip((image - lo) / (hi - lo), 0.0, None)
    return np.arcsinh(clipped * 10.0) / np.arcsinh(10.0)


def plot_candidate_five_band_panels(
    manifest_df: pd.DataFrame,
    label_filter: int,
    output_path: Union[str, Path],
    title: str,
    subtitle: str,
    max_candidates: int = 10,
    base_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """Generate a multi-row, 6-column panel figure (G, R, I, Z, Y + RGB composite).

    Args:
        manifest_df: Dataset manifest DataFrame.
        label_filter: 1 for positives, 0 for negatives.
        output_path: Destination image path.
        title: Main figure title.
        subtitle: Explanatory subtitle or caveat.
        max_candidates: Number of candidate rows to plot.
        base_dir: Base directory for image path resolution.

    Returns:
        Path to saved figure.
    """
    sub_df = manifest_df[manifest_df["label"] == label_filter].copy()
    cands = sorted(sub_df["candidate_id"].unique())[:max_candidates]
    n_cands = len(cands)

    if n_cands == 0:
        raise ValueError(f"No candidates found for label={label_filter}")

    fig, axes = plt.subplots(n_cands, 6, figsize=(18, 3.2 * n_cands), facecolor="#0e1117")
    if n_cands == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, cid in enumerate(cands):
        c_rows = sub_df[sub_df["candidate_id"] == cid]
        band_paths = dict(zip(c_rows["filter"], c_rows["image_path"]))
        first_row = c_rows.iloc[0]

        channel_images = {}
        for b in CANONICAL_FILTERS:
            if b in band_paths:
                p = (Path(base_dir) / band_paths[b]) if base_dir else Path(band_paths[b])
                data, _, _ = load_science_image_from_fits(p, target_shape=None)
                channel_images[b] = data
            else:
                channel_images[b] = np.zeros((120, 120), dtype=np.float32)

        # Plot 5 grayscale bands
        for col_idx, b in enumerate(CANONICAL_FILTERS):
            ax = axes[row_idx, col_idx]
            img = channel_images[b]
            stretched = stretch_display_image(img)
            ax.imshow(stretched, origin="lower", cmap="magma")
            ax.set_xticks([])
            ax.set_yticks([])

            if row_idx == 0:
                ax.set_title(b, fontsize=12, fontweight="bold", color="white", pad=8)

            if col_idx == 0:
                # Add candidate label on left
                info_lines = [f"{cid}"]
                if "tract" in first_row and pd.notna(first_row["tract"]):
                    info_lines.append(f"Tract: {int(first_row['tract'])}")
                if label_filter == 1:
                    if "grade" in first_row and pd.notna(first_row["grade"]):
                        info_lines.append(f"Grade: {first_row['grade']}")
                    if "Rein_arcsec" in first_row and pd.notna(first_row["Rein_arcsec"]):
                        info_lines.append(f"R_Ein: {first_row['Rein_arcsec']}\"")
                else:
                    if "min_sep_sugohi_arcsec" in first_row and pd.notna(first_row["min_sep_sugohi_arcsec"]):
                        info_lines.append(f"Sep: {first_row['min_sep_sugohi_arcsec']:.0f}\"")
                ax.set_ylabel("\n".join(info_lines), fontsize=9, color="#9cdcfe", labelpad=8)

        # Plot Lupton RGB composite (I/R/G)
        ax_rgb = axes[row_idx, 5]
        rgb = create_lupton_rgb(
            r_img=channel_images.get("HSC-I", np.zeros((120, 120))),
            g_img=channel_images.get("HSC-R", np.zeros((120, 120))),
            b_img=channel_images.get("HSC-G", np.zeros((120, 120))),
            stretch=0.5,
            q=8.0,
        )
        ax_rgb.imshow(rgb, origin="lower")
        ax_rgb.set_xticks([])
        ax_rgb.set_yticks([])

        if row_idx == 0:
            ax_rgb.set_title("RGB (I/R/G)", fontsize=12, fontweight="bold", color="#ffcc00", pad=8)

    plt.suptitle(
        f"{title}\n{subtitle}",
        fontsize=14,
        fontweight="bold",
        color="white",
        y=0.995 if n_cands > 5 else 1.02,
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.98])

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_p, dpi=200, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved candidate panels figure to {out_p}")
    return out_p


def plot_pixel_distributions_comparison(
    manifest_df: pd.DataFrame,
    output_path: Union[str, Path] = "reports/figures/pixel_distributions_comparison.png",
    base_dir: Optional[Union[str, Path]] = None,
    max_samples_per_filter: int = 50,
) -> Path:
    """Plot detailed pixel value distributions, dynamic ranges, and invalid pixel fractions."""
    fig = plt.figure(figsize=(16, 12), facecolor="#0e1117")
    fig.patch.set_facecolor("#0e1117")

    colors = {
        "HSC-G": "#2196F3",
        "HSC-R": "#4CAF50",
        "HSC-I": "#FF9800",
        "HSC-Z": "#E91E63",
        "HSC-Y": "#9C27B0",
    }

    # Collect pixel samples
    channel_raw_pixels: Dict[str, List[np.ndarray]] = {b: [] for b in CANONICAL_FILTERS}
    channel_pos_pixels: Dict[str, List[np.ndarray]] = {b: [] for b in CANONICAL_FILTERS}
    channel_neg_pixels: Dict[str, List[np.ndarray]] = {b: [] for b in CANONICAL_FILTERS}

    for b in CANONICAL_FILTERS:
        b_df = manifest_df[manifest_df["filter"] == b]
        for _, row in b_df.head(max_samples_per_filter).iterrows():
            p = (Path(base_dir) / row["image_path"]) if base_dir else Path(row["image_path"])
            data, _, _ = load_science_image_from_fits(p, target_shape=None)
            finite = data[np.isfinite(data)]
            channel_raw_pixels[b].append(finite)
            if row["label"] == 1:
                channel_pos_pixels[b].append(finite)
            else:
                channel_neg_pixels[b].append(finite)

    # 1. Raw flux distribution per channel (histogram in linear noise regime)
    ax1 = fig.add_subplot(2, 2, 1, facecolor="#161b22")
    for b in CANONICAL_FILTERS:
        pix = np.concatenate(channel_raw_pixels[b])
        # Focus on background noise regime [-1.5, 3.0]
        subset = pix[(pix >= -1.5) & (pix <= 3.0)]
        ax1.hist(subset, bins=100, histtype="step", linewidth=1.8, label=b, color=colors[b], density=True)
    ax1.set_title("Background Noise Regime Flux Distribution by Filter", color="white", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Pixel Value (Flux [counts])", color="white")
    ax1.set_ylabel("Probability Density", color="white")
    ax1.tick_params(colors="white")
    ax1.grid(True, color="#30363d", linestyle="--", alpha=0.5)
    ax1.legend(facecolor="#21262d", edgecolor="#30363d", labelcolor="white")

    # 2. Asinh-transformed distribution comparison (Positives vs Negatives in I-band)
    ax2 = fig.add_subplot(2, 2, 2, facecolor="#161b22")
    i_pos = np.concatenate(channel_pos_pixels["HSC-I"])
    i_neg = np.concatenate(channel_neg_pixels["HSC-I"])

    # Lupton asinh stretch
    asinh_pos = np.arcsinh((i_pos - np.median(i_pos)) / (2.0 * (1.4826 * np.median(np.abs(i_pos - np.median(i_pos))))))
    asinh_neg = np.arcsinh((i_neg - np.median(i_neg)) / (2.0 * (1.4826 * np.median(np.abs(i_neg - np.median(i_neg))))))

    ax2.hist(asinh_pos, bins=80, histtype="step", linewidth=2.0, color="#00e676", label="Positive Lens Candidates", density=True)
    ax2.hist(asinh_neg, bins=80, histtype="step", linewidth=2.0, color="#29b6f6", label="Candidate Negatives", density=True)
    ax2.set_title("HSC-I Asinh-Normalized Distribution (Pos vs Neg)", color="white", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Asinh Normalized Flux", color="white")
    ax2.set_ylabel("Probability Density", color="white")
    ax2.tick_params(colors="white")
    ax2.grid(True, color="#30363d", linestyle="--", alpha=0.5)
    ax2.legend(facecolor="#21262d", edgecolor="#30363d", labelcolor="white")

    # 3. Channel noise scale (MAD sigma)
    ax3 = fig.add_subplot(2, 2, 3, facecolor="#161b22")
    bands = CANONICAL_FILTERS
    sigmas = []
    medians = []
    for b in bands:
        pix = np.concatenate(channel_raw_pixels[b])
        med = float(np.median(pix))
        mad_sig = float(1.4826 * np.median(np.abs(pix - med)))
        sigmas.append(mad_sig)
        medians.append(med)

    x_pos = np.arange(len(bands))
    ax3.bar(x_pos - 0.15, sigmas, width=0.3, label="Noise Scale (MAD $\\sigma$)", color="#ff7043")
    ax3.bar(x_pos + 0.15, medians, width=0.3, label="Median Background ($\\mu$)", color="#ab47bc")
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(bands, color="white", fontweight="bold")
    ax3.set_title("Wavelength-Dependent Sky Noise Scale across HSC Filters", color="white", fontsize=11, fontweight="bold")
    ax3.set_ylabel("Counts", color="white")
    ax3.tick_params(colors="white")
    ax3.grid(True, color="#30363d", linestyle="--", alpha=0.5)
    ax3.legend(facecolor="#21262d", edgecolor="#30363d", labelcolor="white")

    # 4. Pixel validity & negative flux fraction summary
    ax4 = fig.add_subplot(2, 2, 4, facecolor="#161b22")
    categories = ["Finite Pixels", "Sky-Subtracted (<0)", "Positive Flux (>0)", "Non-Finite (NaN/Inf)"]
    all_all = np.concatenate([np.concatenate(channel_raw_pixels[b]) for b in CANONICAL_FILTERS])
    n_tot = all_all.size
    n_finite = np.sum(np.isfinite(all_all))
    n_neg_flux = np.sum(all_all < 0)
    n_pos_flux = np.sum(all_all > 0)
    n_nan = n_tot - n_finite

    percentages = [
        (n_finite / n_tot) * 100.0,
        (n_neg_flux / n_tot) * 100.0,
        (n_pos_flux / n_tot) * 100.0,
        (n_nan / n_tot) * 100.0,
    ]
    bar_colors = ["#4caf50", "#26c6da", "#ffa726", "#ef5350"]
    bars = ax4.bar(categories, percentages, color=bar_colors, width=0.45)
    ax4.set_title("Dataset Pixel Validity & Sky Fluctuation Fractions", color="white", fontsize=11, fontweight="bold")
    ax4.set_ylabel("Percentage (%)", color="white")
    ax4.tick_params(colors="white")
    ax4.set_ylim(0, 115)
    for bar in bars:
        h = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width() / 2.0, h + 2.0, f"{h:.2f}%", ha="center", va="bottom", color="white", fontsize=9)
    ax4.grid(True, color="#30363d", linestyle="--", alpha=0.5)

    plt.suptitle(
        "FITS Image Pixel Value Distributions, Noise Scaling, and Data Quality Analysis\n"
        "(Pilot Dataset: 10 Positive SuGOHI Candidates & 250 HSC-SSP Candidate Negatives)",
        fontsize=14,
        fontweight="bold",
        color="white",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0.02, 1, 0.95])

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_p, dpi=200, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved pixel distributions figure to {out_p}")
    return out_p


def plot_class_montage(
    manifest_df: pd.DataFrame,
    output_path: Union[str, Path] = "reports/figures/class_montage.png",
    n_per_class: int = 10,
    random_state: int = 42,
    base_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """Generate a high-contrast side-by-side or stacked montage of positive vs negative candidates."""
    pos_df = manifest_df[manifest_df["label"] == 1]
    neg_df = manifest_df[manifest_df["label"] == 0]

    pos_cands = sorted(pos_df["candidate_id"].unique())[:n_per_class]

    rng = np.random.RandomState(random_state)
    all_neg_cands = sorted(neg_df["candidate_id"].unique())
    neg_cands = rng.choice(all_neg_cands, size=min(n_per_class, len(all_neg_cands)), replace=False).tolist()

    # 4 rows of 5 columns (Rows 0-1: Positives, Rows 2-3: Negatives)
    fig, axes = plt.subplots(4, 5, figsize=(15, 12), facecolor="#0e1117")

    def plot_subset(cands_list, df, row_offset, class_title, border_color):
        for idx, cid in enumerate(cands_list):
            r = row_offset + (idx // 5)
            c = idx % 5
            ax = axes[r, c]

            c_rows = df[df["candidate_id"] == cid]
            band_paths = dict(zip(c_rows["filter"], c_rows["image_path"]))

            # Load I, R, G for Lupton RGB
            def load_band(b):
                p = (Path(base_dir) / band_paths[b]) if base_dir else Path(band_paths[b])
                d, _, _ = load_science_image_from_fits(p, target_shape=None)
                return d

            r_img = load_band("HSC-I")
            g_img = load_band("HSC-R")
            b_img = load_band("HSC-G")
            rgb = create_lupton_rgb(r_img, g_img, b_img, stretch=0.5, q=8.0)

            ax.imshow(rgb, origin="lower")
            ax.set_xticks([])
            ax.set_yticks([])

            # Highlight border
            for spine in ax.spines.values():
                spine.set_edgecolor(border_color)
                spine.set_linewidth(2.5)

            first_r = c_rows.iloc[0]
            if first_r["label"] == 1:
                lbl_text = f"{cid}\n(SuGOHI Grade {first_r.get('grade', 'B')})"
            else:
                sep = first_r.get("min_sep_sugohi_arcsec", np.nan)
                lbl_text = f"{cid}\n(Sep: {sep:.0f}\")" if pd.notna(sep) else f"{cid}"
            ax.set_title(lbl_text, fontsize=8.5, color=border_color, pad=4)

    # Plot 10 positives (rows 0, 1)
    plot_subset(pos_cands, pos_df, 0, "Positive Lens Candidates", "#00e676")
    # Plot 10 negatives (rows 2, 3)
    plot_subset(neg_cands, neg_df, 2, "Candidate Negatives", "#40c4ff")

    # Add section headers
    fig.text(0.5, 0.94, "Positive Lens Candidates (SuGOHI Grade B — All 10 Objects in Dataset)", ha="center", fontsize=13, fontweight="bold", color="#00e676")
    fig.text(0.5, 0.485, "Candidate Negatives (HSC-SSP Field Galaxies — SuGOHI Excluded Candidate Negatives)", ha="center", fontsize=13, fontweight="bold", color="#40c4ff")

    plt.suptitle(
        "Strong Gravitational Lensing Montage: Positive Candidates vs Candidate Negatives\n"
        "(Lupton False-Color RGB: Red=HSC-I, Green=HSC-R, Blue=HSC-G)",
        fontsize=15,
        fontweight="bold",
        color="white",
        y=0.99,
    )

    # Caveat footnote
    fig.text(
        0.5,
        0.01,
        "Methodological Note: Catalogue-selected negatives are candidate negatives selected by cross-matching and separation criteria; "
        "they are unconfirmed non-lenses. Positive sample is strictly limited (N=10).",
        ha="center",
        fontsize=9,
        color="#8b949e",
        style="italic",
    )

    plt.subplots_adjust(top=0.91, bottom=0.04, hspace=0.35, wspace=0.15)

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_p, dpi=200, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved class montage figure to {out_p}")
    return out_p


def generate_all_visualizations(
    manifest_path: Union[str, Path] = "data/manifests/dataset_manifest.csv",
    output_dir: Union[str, Path] = "reports/figures",
    base_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Path]:
    """Generate and save all 4 required visualization figures under reports/figures/."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(manifest_path)
    generated: Dict[str, Path] = {}

    print("Generating positive candidates 5-band panels figure...")
    p1 = plot_candidate_five_band_panels(
        manifest_df=df,
        label_filter=1,
        output_path=out_dir / "positive_candidates_panels.png",
        title="SuGOHI Grade B Positive Lens Candidates (All N=10 Pilot Objects)",
        subtitle="Five HSC Filter Bands (G, R, I, Z, Y) + Lupton False-Color RGB Composite (I/R/G)",
        max_candidates=10,
        base_dir=base_dir,
    )
    generated["positive_panels"] = p1

    print("Generating negative candidates 5-band panels figure...")
    p2 = plot_candidate_five_band_panels(
        manifest_df=df,
        label_filter=0,
        output_path=out_dir / "negative_candidates_panels.png",
        title="HSC-SSP Candidate Negatives (Representative Sample)",
        subtitle="Catalogue-selected candidate negatives (SuGOHI excluded & separation criteria enforced; unconfirmed non-lenses)",
        max_candidates=10,
        base_dir=base_dir,
    )
    generated["negative_panels"] = p2

    print("Generating pixel distributions comparison figure...")
    p3 = plot_pixel_distributions_comparison(
        manifest_df=df,
        output_path=out_dir / "pixel_distributions_comparison.png",
        base_dir=base_dir,
    )
    generated["pixel_distributions"] = p3

    print("Generating class montage figure...")
    p4 = plot_class_montage(
        manifest_df=df,
        output_path=out_dir / "class_montage.png",
        n_per_class=10,
        base_dir=base_dir,
    )
    generated["class_montage"] = p4

    print(f"\nAll 4 visualization figures successfully generated under {out_dir}:")
    for name, path in generated.items():
        print(f"  - {name}: {path}")

    return generated


def main():
    parser = argparse.ArgumentParser(description="Generate multi-band FITS inspection and visualization figures")
    parser.add_argument("--manifest", type=str, default="data/manifests/dataset_manifest.csv", help="Path to manifest CSV")
    parser.add_argument("--output-dir", type=str, default="reports/figures", help="Directory to save figures")
    args = parser.parse_args()

    generate_all_visualizations(
        manifest_path=args.manifest,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
