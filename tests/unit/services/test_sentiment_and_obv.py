"""Tests for the transparent overall rating and the honest OBV block.

Both replace behaviors flagged in the 2026-07 cross-model audit:
- overall_rating used to be Bollinger-band position alone, presented as an
  overall score ("black-box rating").
- the "obv" block used to label the current bar's close-vs-open direction as
  OBV, which is a cumulative series statistic it never computed ("fake OBV").
"""
from __future__ import annotations

from tradingview_mcp.core.services.indicators import (
    compute_overall_sentiment,
    extract_extended_indicators,
)


def _bullish_snapshot() -> dict:
    return {
        "close": 110.0,
        "open": 100.0,
        "high": 112.0,
        "low": 99.0,
        "volume": 1000.0,
        "EMA20": 105.0,
        "EMA50": 100.0,
        "RSI": 65.0,
        "MACD.macd": 2.0,
        "MACD.signal": 1.0,
        "SMA20": 104.0,
    }


def _bearish_snapshot() -> dict:
    return {
        "close": 90.0,
        "open": 100.0,
        "volume": 1000.0,
        "EMA20": 95.0,
        "EMA50": 100.0,
        "RSI": 30.0,
        "MACD.macd": -2.0,
        "MACD.signal": -1.0,
        "SMA20": 96.0,
    }


class TestComputeOverallSentiment:
    def test_all_bullish_clamps_to_strong_buy(self):
        # 4 aligned +1 votes sum to 4, clamped to the documented [-3, 3] scale.
        result = compute_overall_sentiment(_bullish_snapshot())
        assert result["overall_rating"] == 3
        assert result["buy_sell_signal"] == "STRONG_BUY"
        votes = {k: v["vote"] for k, v in result["rating_breakdown"].items()}
        assert votes == {"trend": 1, "momentum": 1, "macd": 1, "bb_position": 1}

    def test_all_bearish_clamps_to_strong_sell(self):
        result = compute_overall_sentiment(_bearish_snapshot())
        assert result["overall_rating"] == -3
        assert result["buy_sell_signal"] == "STRONG_SELL"

    def test_two_votes_map_to_buy(self):
        snapshot = _bullish_snapshot()
        snapshot["RSI"] = 50.0  # momentum neutral
        snapshot["MACD.macd"] = snapshot["MACD.signal"] = 1.0  # macd neutral
        result = compute_overall_sentiment(snapshot)
        assert result["overall_rating"] == 2
        assert result["buy_sell_signal"] == "BUY"

    def test_opposing_votes_map_to_sell(self):
        snapshot = _bullish_snapshot()
        snapshot["RSI"] = 30.0  # -1 against trend's +1
        snapshot["MACD.macd"] = 0.5
        snapshot["MACD.signal"] = 1.0  # -1
        snapshot["SMA20"] = 120.0  # close below middle: -1
        result = compute_overall_sentiment(snapshot)
        assert result["overall_rating"] == -2
        assert result["buy_sell_signal"] == "SELL"

    def test_missing_inputs_vote_zero_with_reason(self):
        result = compute_overall_sentiment({})
        assert result["overall_rating"] == 0
        assert result["buy_sell_signal"] == "NEUTRAL"
        for component in result["rating_breakdown"].values():
            assert component["vote"] == 0
            assert "unavailable" in component["reason"]

    def test_every_vote_carries_an_auditable_reason(self):
        result = compute_overall_sentiment(_bullish_snapshot())
        assert set(result["rating_breakdown"]) == {"trend", "momentum", "macd", "bb_position"}
        for component in result["rating_breakdown"].values():
            assert component["reason"]
        assert "transparent votes" in result["method"]

    def test_entangled_emas_vote_zero(self):
        snapshot = _bullish_snapshot()
        snapshot["EMA20"] = 111.0  # close < EMA20 but EMA20 > EMA50: no stack
        result = compute_overall_sentiment(snapshot)
        assert result["rating_breakdown"]["trend"]["vote"] == 0


class TestHonestObv:
    def test_obv_declares_itself_unavailable(self):
        obv = extract_extended_indicators(_bullish_snapshot())["obv"]
        assert obv["value"] is None
        assert obv["available"] is False
        assert "NOT an OBV reading" in obv["note"]

    def test_candle_flow_reflects_current_bar_only(self):
        obv_up = extract_extended_indicators(_bullish_snapshot())["obv"]
        assert obv_up["candle_flow"] == "accumulation"
        obv_down = extract_extended_indicators(_bearish_snapshot())["obv"]
        assert obv_down["candle_flow"] == "distribution"

    def test_misleading_direction_key_is_gone(self):
        obv = extract_extended_indicators(_bullish_snapshot())["obv"]
        assert "direction" not in obv
