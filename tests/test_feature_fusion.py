import unittest

import pandas as pd

from src.feature_fusion import merge_market_and_knowledge_features


class TestFeatureFusion(unittest.TestCase):
    def test_merge_by_date_and_same_day_alignment(self) -> None:
        market_df = pd.DataFrame(
            {
                "Date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
                "Close": [100.0, 101.0],
                "Target": [1, 0],
            }
        )
        knowledge_df = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-02"]),
                "news_count": [2],
                "positive_headline_count": [1],
                "negative_headline_count": [0],
                "neutral_headline_count": [1],
                "avg_sentiment_score": [0.5],
                "high_impact_event_count": [0],
                "earnings_event_count": [1],
                "macro_event_count": [0],
                "policy_event_count": [0],
            }
        )

        merged = merge_market_and_knowledge_features(market_df, knowledge_df)

        self.assertEqual(merged.loc[0, "Date"], pd.Timestamp("2024-01-02"))
        self.assertEqual(int(merged.loc[0, "news_count"]), 2)
        self.assertEqual(int(merged.loc[0, "earnings_event_count"]), 1)

    def test_missing_knowledge_dates_fill_with_defaults(self) -> None:
        market_df = pd.DataFrame(
            {
                "Date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
                "Close": [100.0, 101.0],
                "Target": [1, 0],
            }
        )
        knowledge_df = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-02"]),
                "news_count": [1],
                "positive_headline_count": [1],
                "negative_headline_count": [0],
                "neutral_headline_count": [0],
                "avg_sentiment_score": [1.0],
                "high_impact_event_count": [0],
                "earnings_event_count": [0],
                "macro_event_count": [0],
                "policy_event_count": [0],
            }
        )

        merged = merge_market_and_knowledge_features(market_df, knowledge_df)
        missing_day = merged.loc[merged["Date"] == pd.Timestamp("2024-01-03")].iloc[0]

        self.assertEqual(int(missing_day["news_count"]), 0)
        self.assertEqual(float(missing_day["avg_sentiment_score"]), 0.0)
        self.assertEqual(int(missing_day["high_impact_event_count"]), 0)

    def test_output_remains_chronologically_sorted(self) -> None:
        market_df = pd.DataFrame(
            {
                "Date": pd.to_datetime(["2024-01-03", "2024-01-02"]),
                "Close": [101.0, 100.0],
                "Target": [0, 1],
            }
        )
        knowledge_df = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-03", "2024-01-02"]),
                "news_count": [0, 1],
                "positive_headline_count": [0, 1],
                "negative_headline_count": [0, 0],
                "neutral_headline_count": [0, 0],
                "avg_sentiment_score": [0.0, 1.0],
                "high_impact_event_count": [0, 0],
                "earnings_event_count": [0, 0],
                "macro_event_count": [0, 0],
                "policy_event_count": [0, 0],
            }
        )

        merged = merge_market_and_knowledge_features(market_df, knowledge_df)
        self.assertEqual(merged["Date"].tolist(), [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")])

    def test_no_future_date_leakage_in_merge(self) -> None:
        market_df = pd.DataFrame(
            {
                "Date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
                "Close": [100.0, 101.0],
                "Target": [1, 0],
            }
        )
        knowledge_df = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-03"]),
                "news_count": [9],
                "positive_headline_count": [3],
                "negative_headline_count": [1],
                "neutral_headline_count": [5],
                "avg_sentiment_score": [0.2],
                "high_impact_event_count": [2],
                "earnings_event_count": [1],
                "macro_event_count": [1],
                "policy_event_count": [1],
            }
        )

        merged = merge_market_and_knowledge_features(market_df, knowledge_df)
        day1 = merged.loc[merged["Date"] == pd.Timestamp("2024-01-02")].iloc[0]
        day2 = merged.loc[merged["Date"] == pd.Timestamp("2024-01-03")].iloc[0]

        self.assertEqual(int(day1["news_count"]), 0, "D should not receive D+1 knowledge")
        self.assertEqual(int(day2["news_count"]), 9, "Date D should receive knowledge from date D")


if __name__ == "__main__":
    unittest.main()
