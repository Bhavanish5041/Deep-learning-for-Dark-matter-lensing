-- ==============================================================================
-- HSC PDR3 CAS Catalog Query: Balanced Co-Located Negative Candidates
-- ==============================================================================
-- Target: 50 candidate galaxies per tract across the 5 pilot positive tracts:
--         9226, 9227, 9469, 9470, 9713 (250 raw total -> post-crossmatch target ~150)
-- Footprint: Equatorial SXDS / Stripe 82
-- Table: pdr3_wide.forced (forced multi-band cmodel photometry in Wide layer)
--
-- Per-tract balanced UNION query avoids ORDER BY random() overhead and
-- ensures equal raw candidate retrieval across all 5 tracts.
--
-- Quality Criteria per sub-query:
--   1. Primary Source: isprimary = True (inner tract/patch, no duplicate edge children)
--   2. Galaxy Morphology: i_extendedness_value = 1 (extended galaxy, excludes stars)
--   3. Magnitude Range: 18.0 <= i_cmodel_mag <= 21.0 (matching SuGOHI deflector core)
--   4. Quality Flags: Clean cmodel photometry in G, R, I without saturation/edge/CR flags
-- ==============================================================================

(
  SELECT object_id, ra, dec, tract, patch, g_cmodel_mag, r_cmodel_mag, i_cmodel_mag, z_cmodel_mag, y_cmodel_mag, g_cmodel_flag, r_cmodel_flag, i_cmodel_flag, i_extendedness_value
  FROM pdr3_wide.forced
  WHERE isprimary = True
    AND tract = 9226
    AND i_extendedness_value = 1
    AND g_cmodel_flag = False
    AND r_cmodel_flag = False
    AND i_cmodel_flag = False
    AND i_pixelflags_edge = False
    AND i_pixelflags_saturatedcenter = False
    AND i_pixelflags_crcenter = False
    AND i_cmodel_mag BETWEEN 18.0 AND 21.0
  LIMIT 50
)
UNION ALL
(
  SELECT object_id, ra, dec, tract, patch, g_cmodel_mag, r_cmodel_mag, i_cmodel_mag, z_cmodel_mag, y_cmodel_mag, g_cmodel_flag, r_cmodel_flag, i_cmodel_flag, i_extendedness_value
  FROM pdr3_wide.forced
  WHERE isprimary = True
    AND tract = 9227
    AND i_extendedness_value = 1
    AND g_cmodel_flag = False
    AND r_cmodel_flag = False
    AND i_cmodel_flag = False
    AND i_pixelflags_edge = False
    AND i_pixelflags_saturatedcenter = False
    AND i_pixelflags_crcenter = False
    AND i_cmodel_mag BETWEEN 18.0 AND 21.0
  LIMIT 50
)
UNION ALL
(
  SELECT object_id, ra, dec, tract, patch, g_cmodel_mag, r_cmodel_mag, i_cmodel_mag, z_cmodel_mag, y_cmodel_mag, g_cmodel_flag, r_cmodel_flag, i_cmodel_flag, i_extendedness_value
  FROM pdr3_wide.forced
  WHERE isprimary = True
    AND tract = 9469
    AND i_extendedness_value = 1
    AND g_cmodel_flag = False
    AND r_cmodel_flag = False
    AND i_cmodel_flag = False
    AND i_pixelflags_edge = False
    AND i_pixelflags_saturatedcenter = False
    AND i_pixelflags_crcenter = False
    AND i_cmodel_mag BETWEEN 18.0 AND 21.0
  LIMIT 50
)
UNION ALL
(
  SELECT object_id, ra, dec, tract, patch, g_cmodel_mag, r_cmodel_mag, i_cmodel_mag, z_cmodel_mag, y_cmodel_mag, g_cmodel_flag, r_cmodel_flag, i_cmodel_flag, i_extendedness_value
  FROM pdr3_wide.forced
  WHERE isprimary = True
    AND tract = 9470
    AND i_extendedness_value = 1
    AND g_cmodel_flag = False
    AND r_cmodel_flag = False
    AND i_cmodel_flag = False
    AND i_pixelflags_edge = False
    AND i_pixelflags_saturatedcenter = False
    AND i_pixelflags_crcenter = False
    AND i_cmodel_mag BETWEEN 18.0 AND 21.0
  LIMIT 50
)
UNION ALL
(
  SELECT object_id, ra, dec, tract, patch, g_cmodel_mag, r_cmodel_mag, i_cmodel_mag, z_cmodel_mag, y_cmodel_mag, g_cmodel_flag, r_cmodel_flag, i_cmodel_flag, i_extendedness_value
  FROM pdr3_wide.forced
  WHERE isprimary = True
    AND tract = 9713
    AND i_extendedness_value = 1
    AND g_cmodel_flag = False
    AND r_cmodel_flag = False
    AND i_cmodel_flag = False
    AND i_pixelflags_edge = False
    AND i_pixelflags_saturatedcenter = False
    AND i_pixelflags_crcenter = False
    AND i_cmodel_mag BETWEEN 18.0 AND 21.0
  LIMIT 50
);
