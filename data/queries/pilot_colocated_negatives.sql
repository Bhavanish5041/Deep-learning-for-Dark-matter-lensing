-- SQL Query to select co-located candidate negative galaxies for the 10 pilot positive lenses
-- Target region: Fall Equatorial / SXDS / Strip 82 (RA: 0.0 to 2.5 deg, Dec: -0.6 to +2.5 deg)
-- Target tracts: 9226, 9227, 9469, 9470, 9713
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
    -- Target spatial footprint matching positive pilot candidates
    AND boxSearch(coord, 0.0, 2.5, -0.6, 2.5)
    -- Target same tracts as positive candidates
    AND tract IN (9226, 9227, 9469, 9470, 9713)
    -- Clean galaxy selection (extended morphology, not a star)
    AND i_extendedness_value = 1
    -- Clean photometry without deblending/measurement flags in G, R, I
    AND g_cmodel_flag = False
    AND r_cmodel_flag = False
    AND i_cmodel_flag = False
    -- Match deflector magnitude distribution of SuGOHI Grade A/B candidates
    AND i_cmodel_mag BETWEEN 17.0 AND 21.5
ORDER BY
    random()
LIMIT 500;
