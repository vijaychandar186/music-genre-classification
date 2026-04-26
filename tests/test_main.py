import pytest
from unittest.mock import patch
import sys


def test_extract_gtzan_called(tmp_path: pytest.FixtureRequest) -> None:
    with patch("sys.argv", ["main", "extract", "--dataset", "gtzan"]):
        with patch("src.extract_features.extract_gtzan") as mock:
            from main import main
            main()
            mock.assert_called_once()


def test_preprocess_called() -> None:
    with patch("sys.argv", ["main", "preprocess", "--dataset", "gtzan"]):
        with patch("src.preprocess.preprocess") as mock:
            from main import main
            main()
            mock.assert_called_once_with(
                "data/gtzan_features.csv", "data/gtzan_processed"
            )
