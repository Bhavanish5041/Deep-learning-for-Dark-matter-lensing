"""Compatibility wrapper for src/data/build_manifest.py.

Generates the enriched positive lens manifest and synchronizes
data/positive_metadata.csv and data/manifests/positive_manifest.csv.
"""

from pathlib import Path
import sys

# Ensure project root is in sys.path
root_dir = Path(__file__).resolve().parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.data.build_manifest import build_positive_manifest

def generate_positive_manifest(
    images_dir: Path = Path("data/images/positive"),
    catalog_path: Path = Path("data/raw/sugohi_grade_A_B_candidates.csv"),
    out_csv: Path = Path("data/positive_metadata.csv")
):
    secondary = [
        out_csv,
        images_dir / "manifest.csv"
    ]
    primary = Path("data/manifests/positive_manifest.csv")
    return build_positive_manifest(
        images_dir=images_dir,
        catalog_path=catalog_path,
        output_manifest_path=primary,
        secondary_outputs=secondary,
    )

if __name__ == "__main__":
    df = generate_positive_manifest()
    print("\nManifest summary:")
    print(df[["prefix", "candidate_name", "grade", "available_bands", "Rein_arcsec", "zl_phot"]].to_string())
