# ── Data ──
TICKER = "^GSPC"
START_DATE = "2010-01-01"
END_DATE = None  # None = fetch up to today

# ── Feature Engineering ──
SHORT_WINDOW = 5
MEDIUM_WINDOW = 20
LONG_WINDOW = 50
RSI_WINDOW = 14
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9
BOLLINGER_WINDOW = 20
BOLLINGER_STD = 2

# ── Target ──
PREDICTION_HORIZON = 1  # predict 1 day ahead

# ── Knowledge Features (V2 scaffold) ──
# Default remains False so V1 behavior is unchanged unless explicitly enabled.
USE_KNOWLEDGE_FEATURES = False
NEWS_DATA_PATH = "data/sample_news.csv"
NEWS_DATA_PATH_OPTIONS = {
    "Tiny sample": "data/sample_news.csv",
    "Expanded scaffold": "data/sample_news_expanded.csv",
}
KNOWLEDGE_MODE = "rule_based"

# ── Model ──
MAX_ITER = 500
MAX_DEPTH = 4            # was 3 (too restrictive), originally 5 (too deep)
LEARNING_RATE = 0.03     # was 0.01 (too slow), originally 0.05 (too fast)
MIN_SAMPLES_LEAF = 30    # was 50 (too aggressive), originally 20 (too small)
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Early stopping
EARLY_STOPPING = True
VALIDATION_FRACTION = 0.15
N_ITER_NO_CHANGE = 40
