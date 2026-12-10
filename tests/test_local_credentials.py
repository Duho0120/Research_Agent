import os
import unittest
from unittest.mock import patch

from research_agent.local_credentials import apply_credentials_to_environ, set_credentials_environ


class KaggleCredentialTest(unittest.TestCase):
    def test_saved_modern_token_uses_token_auth(self):
        with patch.dict(os.environ, {}, clear=True), patch(
            "research_agent.local_credentials.load_credentials", return_value={"kaggle_key": "KGAT_example"}
        ):
            apply_credentials_to_environ()
            self.assertEqual("KGAT_example", os.environ["KAGGLE_API_TOKEN"])
            self.assertNotIn("KAGGLE_KEY", os.environ)

    def test_legacy_key_and_explicit_environment_are_preserved(self):
        with patch.dict(os.environ, {"KAGGLE_KEY": "explicit"}, clear=True):
            set_credentials_environ({"kaggle_key": "saved"})
            self.assertEqual("explicit", os.environ["KAGGLE_KEY"])

    def test_web_updates_replace_other_auth_type_without_restart(self):
        with patch.dict(os.environ, {"KAGGLE_KEY": "old"}, clear=True):
            set_credentials_environ({"kaggle_key": "KGAT_new"}, overwrite=True)
            self.assertNotIn("KAGGLE_KEY", os.environ)
            self.assertEqual("KGAT_new", os.environ["KAGGLE_API_TOKEN"])
            set_credentials_environ({"kaggle_key": "legacy-new"}, overwrite=True)
            self.assertNotIn("KAGGLE_API_TOKEN", os.environ)
            self.assertEqual("legacy-new", os.environ["KAGGLE_KEY"])

    def test_old_environment_with_token_in_key_is_migrated(self):
        with patch.dict(os.environ, {"KAGGLE_KEY": "KGAT_old"}, clear=True), patch(
            "research_agent.local_credentials.load_credentials", return_value={}
        ):
            apply_credentials_to_environ()
            self.assertEqual("KGAT_old", os.environ["KAGGLE_API_TOKEN"])
            self.assertNotIn("KAGGLE_KEY", os.environ)
