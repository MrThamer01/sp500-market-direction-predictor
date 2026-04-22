import unittest

import pandas as pd

from src.knowledge_extractor import extract_knowledge_features, get_knowledge_extractor
from src.knowledge_schema import KNOWLEDGE_OUTPUT_COLUMNS


class TestKnowledgeExtractorContract(unittest.TestCase):
    def test_rule_based_counts_sentiment_daily_and_event_categories(self) -> None:
        news_df = pd.DataFrame(
            {
                "date": [
                    "2024-01-02 09:00:00",
                    "2024-01-02 10:00:00",
                    "2024-01-02 11:00:00",
                    "2024-01-03 08:00:00",
                ],
                "headline": [
                    "Company beats earnings estimates and posts strong growth",
                    "Stock drops after lawsuit warning",
                    "Market update with no major signal",
                    "Fed signals rate decision after CPI inflation release",
                ],
            }
        )

        output = extract_knowledge_features(news_df, mode="rule_based")

        self.assertEqual(list(output.columns), list(KNOWLEDGE_OUTPUT_COLUMNS))
        self.assertEqual(output["date"].tolist(), [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")])

        day1 = output.loc[output["date"] == pd.Timestamp("2024-01-02")].iloc[0]
        self.assertEqual(int(day1["news_count"]), 3)
        self.assertEqual(int(day1["positive_headline_count"]), 1)
        self.assertEqual(int(day1["negative_headline_count"]), 1)
        self.assertEqual(int(day1["neutral_headline_count"]), 1)
        self.assertEqual(int(day1["earnings_event_count"]), 1)
        self.assertEqual(int(day1["high_impact_event_count"]), 1)
        self.assertEqual(int(day1["macro_event_count"]), 0)
        self.assertEqual(int(day1["policy_event_count"]), 0)

        day2 = output.loc[output["date"] == pd.Timestamp("2024-01-03")].iloc[0]
        self.assertEqual(int(day2["news_count"]), 1)
        self.assertEqual(int(day2["positive_headline_count"]), 0)
        self.assertEqual(int(day2["negative_headline_count"]), 0)
        self.assertEqual(int(day2["neutral_headline_count"]), 1)
        self.assertEqual(int(day2["high_impact_event_count"]), 1)
        self.assertEqual(int(day2["macro_event_count"]), 1)
        self.assertEqual(int(day2["policy_event_count"]), 1)

    def test_unsupported_mode_fails_clearly(self) -> None:
        with self.assertRaises(ValueError) as context:
            get_knowledge_extractor(mode="does_not_exist")

        message = str(context.exception)
        self.assertIn("Unsupported KNOWLEDGE_MODE", message)
        self.assertIn("rule_based", message)
        self.assertIn("llm_stub", message)

    def test_llm_stub_mode_fails_explicitly(self) -> None:
        news_df = pd.DataFrame({"date": ["2024-01-02"], "headline": ["Test headline"]})

        with self.assertRaises(NotImplementedError) as context:
            extract_knowledge_features(news_df, mode="llm_stub")

        message = str(context.exception)
        self.assertIn("not implemented yet", message.lower())
        self.assertIn("rule_based", message)


if __name__ == "__main__":
    unittest.main()
