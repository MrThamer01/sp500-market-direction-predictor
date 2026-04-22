import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.news_loader import load_news_data


class TestNewsLoader(unittest.TestCase):
    def _write_csv(self, csv_content: str) -> Path:
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        csv_path = Path(tmp_dir.name) / "news.csv"
        csv_path.write_text(csv_content, encoding="utf-8")
        return csv_path

    def test_valid_csv_loads_with_expected_columns(self) -> None:
        csv_path = self._write_csv(
            "date,headline,source,ticker\n"
            "2024-01-03,Markets rally on earnings,Reuters,SPY\n"
            "2024-01-02,Fed signals caution,Bloomberg,SPY\n"
        )

        df = load_news_data(csv_path)

        self.assertEqual(list(df.columns), ["date", "headline", "source", "ticker"])
        self.assertEqual(len(df), 2)

    def test_missing_required_columns_raises_clear_error(self) -> None:
        csv_path = self._write_csv(
            "date,source\n"
            "2024-01-03,Reuters\n"
        )

        with self.assertRaises(ValueError) as context:
            load_news_data(csv_path)

        message = str(context.exception)
        self.assertIn("Missing required news columns", message)
        self.assertIn("headline", message)

    def test_dates_are_parsed_normalized_and_rows_sorted(self) -> None:
        csv_path = self._write_csv(
            "date,headline\n"
            "2024-01-03 15:45:00,Later headline\n"
            "2024-01-02 08:10:00,Earlier headline\n"
        )

        df = load_news_data(csv_path)

        expected_dates = [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]
        self.assertEqual(df["date"].tolist(), expected_dates)
        self.assertTrue(df["date"].dt.hour.eq(0).all(), "Dates should be normalized to midnight")
        self.assertEqual(df["headline"].tolist(), ["Earlier headline", "Later headline"])

    def test_optional_columns_do_not_break_loading(self) -> None:
        csv_path = self._write_csv(
            "date,headline,asset,source,extra_col\n"
            "2024-01-03,Policy update,SPX,CNBC,ignore-me\n"
        )

        df = load_news_data(csv_path)

        self.assertEqual(list(df.columns), ["date", "headline", "source", "asset"])
        self.assertEqual(df.loc[0, "asset"], "SPX")
        self.assertNotIn("extra_col", df.columns)


if __name__ == "__main__":
    unittest.main()
