import unittest
from src.data.build_manifest import parse_cutout_filename


class TestCoordinateParsing(unittest.TestCase):
    """Test suite for cutout filename coordinate and band parsing."""

    def test_parse_positive_coordinates(self):
        fname = "lens_9469_0.078839_0.271578_HSC-G.fits"
        parsed = parse_cutout_filename(fname)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["tract"], 9469)
        self.assertAlmostEqual(parsed["file_ra"], 0.078839, places=6)
        self.assertAlmostEqual(parsed["file_dec"], 0.271578, places=6)
        self.assertEqual(parsed["band"], "G")
        self.assertEqual(parsed["prefix"], "lens_9469_0.078839_0.271578_")

    def test_parse_negative_declination(self):
        fname = "lens_9226_0.08681_-0.347502_HSC-I.fits"
        parsed = parse_cutout_filename(fname)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["tract"], 9226)
        self.assertAlmostEqual(parsed["file_ra"], 0.08681, places=5)
        self.assertAlmostEqual(parsed["file_dec"], -0.347502, places=6)
        self.assertEqual(parsed["band"], "I")
        self.assertEqual(parsed["prefix"], "lens_9226_0.08681_-0.347502_")

    def test_parse_all_bands(self):
        for b in ["G", "R", "I", "Z", "Y"]:
            fname = f"lens_9713_1.6858_1.6899_HSC-{b}.fits"
            parsed = parse_cutout_filename(fname)
            self.assertIsNotNone(parsed)
            self.assertEqual(parsed["band"], b)

    def test_invalid_filenames_return_none(self):
        invalid_names = [
            "random_photo.png",
            "lens_notanumber_0.1_0.2_HSC-G.fits",
            "lens_9469_badra_0.2_HSC-G.fits",
            "pilot_grid.png",
            "fits_validation.csv",
        ]
        for name in invalid_names:
            self.assertIsNone(parse_cutout_filename(name), f"Expected None for {name}")


if __name__ == "__main__":
    unittest.main()
