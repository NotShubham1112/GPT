"""Smoke tests for the installable project package."""

import tomllib
import unittest
from pathlib import Path

from gpt import __version__


class PackageMetadataTests(unittest.TestCase):
    """Verify that package metadata and the importable package stay aligned."""

    def test_runtime_version_matches_project_metadata(self) -> None:
        project_file = Path(__file__).parents[1] / "pyproject.toml"
        project_data = tomllib.loads(project_file.read_text(encoding="utf-8"))
        self.assertEqual(__version__, project_data["project"]["version"])


if __name__ == "__main__":
    unittest.main()
