# Data processing, validation, and manifest generation modules
from src.data.validate_fits import validate_single_fits, validate_fits_directory
from src.data.build_manifest import (
    parse_cutout_filename,
    compute_angular_separation_arcsec,
    match_coordinate_to_catalogue,
    build_positive_manifest,
)
from src.data.crossmatch_negatives import (
    validate_negative_raw_data,
    crossmatch_and_filter_negatives,
)
from src.data.sample_negatives import (
    assign_sky_field,
    filter_candidate_negatives,
    assign_spatial_splits,
    get_pilot_negative_sql_query,
)
from src.data.download_negative_cutouts import (
    download_negative_cutouts,
    validate_downloaded_fits,
    get_negative_fits_filename,
    normalize_filter_name,
    resolve_credentials,
    MIN_CUTOUT_DIM,
    MAX_CUTOUT_DIM,
)
from src.data.build_dataset_manifest import (
    build_dataset_manifest,
    generate_candidate_splits,
    verify_manifest_integrity,
    compute_split_summary,
    load_positive_records,
    load_negative_records,
    CANONICAL_FILTERS,
)

from src.data.fits_loader import (
    load_science_image_from_fits,
    pad_to_target_shape,
    load_multiband_cutout,
)
from src.data.preprocessing import (
    AstronomicalNormalizer,
    create_lupton_rgb,
    create_multiband_rgb,
)
from src.data.dataset import (
    StrongLensDataset,
    get_lens_dataloaders,
)
from src.data.augmentation import (
    D4Transform,
    apply_d4_transform,
    get_all_d4_transforms,
    D4_TRANSFORM_NAMES,
)

__all__ = [
    "validate_single_fits",
    "validate_fits_directory",
    "parse_cutout_filename",
    "compute_angular_separation_arcsec",
    "match_coordinate_to_catalogue",
    "build_positive_manifest",
    "validate_negative_raw_data",
    "crossmatch_and_filter_negatives",
    "assign_sky_field",
    "filter_candidate_negatives",
    "assign_spatial_splits",
    "get_pilot_negative_sql_query",
    "download_negative_cutouts",
    "validate_downloaded_fits",
    "get_negative_fits_filename",
    "normalize_filter_name",
    "resolve_credentials",
    "MIN_CUTOUT_DIM",
    "MAX_CUTOUT_DIM",
    "build_dataset_manifest",
    "generate_candidate_splits",
    "verify_manifest_integrity",
    "compute_split_summary",
    "load_positive_records",
    "load_negative_records",
    "CANONICAL_FILTERS",
    "load_science_image_from_fits",
    "pad_to_target_shape",
    "load_multiband_cutout",
    "AstronomicalNormalizer",
    "create_lupton_rgb",
    "create_multiband_rgb",
    "StrongLensDataset",
    "get_lens_dataloaders",
    "D4Transform",
    "apply_d4_transform",
    "get_all_d4_transforms",
    "D4_TRANSFORM_NAMES",
]


