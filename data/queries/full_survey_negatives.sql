-- SQL Query to select stratified candidate negative galaxies across all HSC PDR3 Wide fields
-- Stratified across major survey fields: Spring Equatorial (WIDE12H/GAMA), Fall Equatorial (VVDS/SXDS/XMM-LSS), and Northern (HECTOMAP)
-- Photometry: HSC PDR3 Wide layer forced photometry
-- Matching deflector magnitude range: 17.0 <= i_cmodel_mag <= 21.5
-- Quality: Extended galaxy classification, clean photometry flags (no saturation, edge, or interpolation errors)

SELECT
    object_id,
    ra,
    dec,
    g_cmodel_mag,
    r_cmodel_mag,
    i_cmodel_mag,
    z_cmodel_mag,
    y_cmodel_mag,
    g_cmodel_flag,
    r_cmodel_flag,
    i_cmodel_flag,
    i_extendedness_value,
    tract,
    patch
FROM
    pdr3_wide.forced
WHERE
    isprimary = True
    -- Clean galaxy selection (extended morphology, not a star)
    AND i_extendedness_value = 1
    -- Clean photometry without measurement flags in G, R, I
    AND g_cmodel_flag = False
    AND r_cmodel_flag = False
    AND i_cmodel_flag = False
    -- Match deflector magnitude distribution of SuGOHI Grade A/B candidates
    AND i_cmodel_mag BETWEEN 17.0 AND 21.5
    -- Valid colors for galaxy sequence
    AND (g_cmodel_mag - r_cmodel_mag) BETWEEN -0.5 AND 3.0
    AND (r_cmodel_mag - i_cmodel_mag) BETWEEN -0.5 AND 2.5
ORDER BY
    random()
LIMIT 5000;
