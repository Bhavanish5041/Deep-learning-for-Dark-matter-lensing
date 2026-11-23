"""Unit tests for HSC CAS query authentication and pre-flight validation."""

import os
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.data.query_hsc_cas import (
    get_configured_credentials,
    test_hsc_cas_query,
    validate_credentials,
)


class TestQueryHscCas(unittest.TestCase):
    """Test suite for query_hsc_cas authentication routines."""

    def test_get_configured_credentials_cli_priority(self):
        """CLI username takes priority over environment variable."""
        with patch.dict(os.environ, {"HSC_USER": "env_user", "HSC_SSP_CAS_PASSWORD": "secret_password"}):
            user, pw = get_configured_credentials(username="cli_user")
            self.assertEqual(user, "cli_user")
            self.assertEqual(pw, "secret_password")

    def test_get_configured_credentials_env_fallback(self):
        """Falls back to HSC_USER and then HSC_SSP_CAS_USER if CLI is empty."""
        with patch.dict(os.environ, {"HSC_USER": "my_env_user", "HSC_SSP_CAS_PASSWORD": "secret_password"}):
            user, pw = get_configured_credentials(username="")
            self.assertEqual(user, "my_env_user")
            self.assertEqual(pw, "secret_password")

        with patch.dict(os.environ, {"HSC_SSP_CAS_USER": "cas_user", "HSC_SSP_CAS_PASSWORD": "secret_password"}, clear=True):
            user, pw = get_configured_credentials(username="")
            self.assertEqual(user, "cas_user")
            self.assertEqual(pw, "secret_password")

    def test_validate_credentials_missing_user(self):
        """Raises ValueError if username is missing."""
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError) as ctx:
                validate_credentials(username="")
            self.assertIn("username is not provided", str(ctx.exception))

    def test_validate_credentials_missing_password(self):
        """Raises ValueError if password is missing."""
        with patch.dict(os.environ, {"HSC_USER": "testuser"}, clear=True):
            with self.assertRaises(ValueError) as ctx:
                validate_credentials()
            self.assertIn("HSC password environment variable", str(ctx.exception))

    def test_test_hsc_cas_query_missing_credentials(self):
        """test_hsc_cas_query returns failure without network call when credentials missing."""
        with patch.dict(os.environ, {}, clear=True):
            res = test_hsc_cas_query()
            self.assertFalse(res["success"])
            self.assertIsNone(res["status_code"])
            self.assertIn("Credentials not configured", res["error"])

    @patch("urllib.request.urlopen")
    def test_test_hsc_cas_query_success_mock(self, mock_urlopen):
        """test_hsc_cas_query parses JSON rows and fields on success."""
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.read.return_value = b'{"result": {"fields": ["test_col"], "rows": [[1]], "count": 1}}'
        mock_urlopen.return_value.__enter__.return_value = mock_resp

        with patch.dict(os.environ, {"HSC_USER": "testuser", "HSC_SSP_CAS_PASSWORD": "dummy_pass"}):
            res = test_hsc_cas_query()
            self.assertTrue(res["success"])
            self.assertEqual(res["status_code"], 200)
            self.assertEqual(res["fields"], ["test_col"])
            self.assertEqual(res["rows"], [[1]])

    @patch("urllib.request.urlopen")
    def test_test_hsc_cas_query_http_401_mock(self, mock_urlopen):
        """test_hsc_cas_query handles 401 error safely and sanitizes output."""
        import urllib.error
        import io

        fp = io.BytesIO(b'{"error": "invalid credentials"}')
        err = urllib.error.HTTPError(
            url="http://test.url",
            code=401,
            msg="Unauthorized",
            hdrs={},
            fp=fp,
        )
        mock_urlopen.side_effect = err

        with patch.dict(os.environ, {"HSC_USER": "testuser", "HSC_SSP_CAS_PASSWORD": "wrong_password"}):
            res = test_hsc_cas_query()
            self.assertFalse(res["success"])
            self.assertEqual(res["status_code"], 401)
            self.assertIn("HTTP 401", res["error"])
            self.assertIn("invalid credentials", res["error"])
            # Ensure password is never in error
            self.assertNotIn("wrong_password", res["error"])


class TestLoadNegativeCatalog(unittest.TestCase):
    """Regression tests for catalogue CSV parsing with preamble and 14-field validation."""

    def setUp(self):
        self.sample_14_row = (
            "40576377111447944,0.700895,-1.479830,9226,0,"
            "23.27,21.84,20.99,20.52,20.18,False,False,False,1.0\n"
        )

    def test_load_hsc_preamble_headerless_14_columns(self):
        """Preamble starting with # is skipped, and headerless 14 columns are assigned."""
        from src.data.query_hsc_cas import PILOT_5TRACTS_COLUMNS, load_negative_catalog
        import tempfile

        content = (
            "# name,# catalog-job 2026-10-29\n"
            "# SQL,\"SELECT ...\"\n"
            "#\n"
            "# object_id,ra,dec,tract,patch,g_cmodel_mag,r_cmodel_mag,i_cmodel_mag,"
            "z_cmodel_mag,y_cmodel_mag,g_cmodel_flag,r_cmodel_flag,i_cmodel_flag,i_extendedness_value\n"
            + self.sample_14_row
        )
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
            f.write(content)
            temp_path = f.name

        try:
            df = load_negative_catalog(temp_path)
            self.assertEqual(len(df), 1)
            self.assertEqual(list(df.columns), PILOT_5TRACTS_COLUMNS)
            self.assertEqual(df["object_id"].iloc[0], 40576377111447944)
            self.assertEqual(df["tract"].iloc[0], 9226)
            self.assertAlmostEqual(df["i_cmodel_mag"].iloc[0], 20.99)
        finally:
            os.remove(temp_path)

    def test_validate_14_fields_fewer_fails(self):
        """Row with fewer than 14 fields raises ValueError."""
        from src.data.query_hsc_cas import load_negative_catalog
        import tempfile

        content = "# preamble\n1,2,3,4,5,6,7,8,9,10,11,12,13\n"
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
            f.write(content)
            temp_path = f.name

        try:
            with self.assertRaises(ValueError) as ctx:
                load_negative_catalog(temp_path)
            self.assertIn("expected exactly 14 fields", str(ctx.exception))
            self.assertIn("found 13", str(ctx.exception))
        finally:
            os.remove(temp_path)

    def test_validate_14_fields_more_fails(self):
        """Row with more than 14 fields raises ValueError."""
        from src.data.query_hsc_cas import load_negative_catalog
        import tempfile

        content = "# preamble\n1,2,3,4,5,6,7,8,9,10,11,12,13,14,15\n"
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
            f.write(content)
            temp_path = f.name

        try:
            with self.assertRaises(ValueError) as ctx:
                load_negative_catalog(temp_path)
            self.assertIn("expected exactly 14 fields", str(ctx.exception))
            self.assertIn("found 15", str(ctx.exception))
        finally:
            os.remove(temp_path)

    def test_empty_file_fails(self):
        """Zero-byte file raises ValueError."""
        from src.data.query_hsc_cas import load_negative_catalog
        import tempfile

        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
            temp_path = f.name

        try:
            with self.assertRaises(ValueError) as ctx:
                load_negative_catalog(temp_path)
            self.assertIn("empty (0 bytes)", str(ctx.exception))
        finally:
            os.remove(temp_path)

    def test_only_comments_no_data_fails(self):
        """File with only comments and no data rows raises ValueError."""
        from src.data.query_hsc_cas import load_negative_catalog
        import tempfile

        content = "# comment line 1\n# comment line 2\n"
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
            f.write(content)
            temp_path = f.name

        try:
            with self.assertRaises(ValueError) as ctx:
                load_negative_catalog(temp_path)
            self.assertIn("no data rows (empty result set)", str(ctx.exception))
        finally:
            os.remove(temp_path)

    def test_ordinary_csv_with_header_preserved(self):
        """Ordinary CSV with column headers preserves its own columns."""
        from src.data.query_hsc_cas import load_negative_catalog
        import tempfile

        content = "object_id,ra,dec,tract,arbitrary_col\n1001,1.5,2.5,9226,foo\n"
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
            f.write(content)
            temp_path = f.name

        try:
            df = load_negative_catalog(temp_path)
            self.assertEqual(len(df), 1)
            self.assertEqual(list(df.columns), ["object_id", "ra", "dec", "tract", "arbitrary_col"])
            self.assertEqual(df["arbitrary_col"].iloc[0], "foo")
        finally:
            os.remove(temp_path)

    def test_ordinary_csv_with_hash_header_preserved(self):
        """Ordinary CSV with '# ' prefix on line 1 header preserves its columns."""
        from src.data.query_hsc_cas import load_negative_catalog
        import tempfile

        content = "# object_id,ra,dec,g_cmodel_mag\n2001,10.0,20.0,21.5\n"
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
            f.write(content)
            temp_path = f.name

        try:
            df = load_negative_catalog(temp_path)
            self.assertEqual(len(df), 1)
            self.assertEqual(list(df.columns), ["object_id", "ra", "dec", "g_cmodel_mag"])
            self.assertAlmostEqual(df["g_cmodel_mag"].iloc[0], 21.5)
        finally:
            os.remove(temp_path)

    def test_nonexistent_file_raises(self):
        """Non-existent file raises FileNotFoundError."""
        from src.data.query_hsc_cas import load_negative_catalog
        with self.assertRaises(FileNotFoundError):
            load_negative_catalog("nonexistent_path_to_catalog.csv")

    def test_real_pilot_colocated_file(self):
        """Validate parsing of the real data/raw/pilot_colocated_negatives_raw.csv."""
        from src.data.query_hsc_cas import PILOT_5TRACTS_COLUMNS, load_negative_catalog

        real_file = Path("data/raw/pilot_colocated_negatives_raw.csv")
        if real_file.exists():
            df = load_negative_catalog(real_file)
            self.assertEqual(len(df), 250)
            self.assertEqual(list(df.columns), PILOT_5TRACTS_COLUMNS)
            self.assertEqual(df["object_id"].duplicated().sum(), 0)
            tract_counts = df["tract"].value_counts().to_dict()
            for t in [9226, 9227, 9469, 9470, 9713]:
                self.assertEqual(tract_counts.get(t), 50)


if __name__ == "__main__":
    unittest.main()
