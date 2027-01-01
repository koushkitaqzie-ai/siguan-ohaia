from datetime import UTC, datetime, timedelta
from decimal import Decimal

from app.services.backtest_engine import Bar, BarWindow
from app.services.strategies import (
    RegimeGated,
    RsiPullback,
    Signal,
    build,
)

D = Decimal


def _bars(prices: list[Decimal]) -> list[Bar]:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    return [
        Bar(
            ts=start + timedelta(hours=i),
            open=price,
            high=price + D(1),
            low=price - D(1),
            close=price,
            volume=D(100),
        )
        for i, price in enumerate(prices)
    ]


class _Stub:
    """Always-ENTER (or EXIT when in position) strategy for gate tests."""

    code = "trend_sma_cross"
    version = "1.0.0"
    horizon = "mid"

    def warmup(self) -> int:
        return 1

    def decide(self, window: BarWindow, in_position: bool) -> Signal:
        return Signal.EXIT if in_position else Signal.ENTER_LONG


def test_gate_blocks_trend_family_in_downtrend() -> None:
    decline = _bars([D(100) - D(i) * D("0.5") for i in range(300)])
    gated = RegimeGated(_Stub(), "trend")
    # hostile regime (trend_down): flat position cannot enter
    assert gated.decide(BarWindow.at_end(decline), False) is Signal.HOLD
    # exits always pass through
    assert gated.decide(BarWindow.at_end(decline), True) is Signal.EXIT


def test_gate_allows_trend_family_in_uptrend() -> None:
    rally = _bars([D(100) + D(i) * D("1.5") for i in range(300)])
    gated = RegimeGated(_Stub(), "trend")
    assert gated.decide(BarWindow.at_end(rally), False) is Signal.ENTER_LONG


def test_gate_mean_reversion_policy_differs_from_trend() -> None:
    # sawtooth around 100 -> RANGE regime
    range_prices = [D(100) + D(i % 10) * D("0.2") - D(1) for i in range(300)]
    window = BarWindow.at_end(_bars(range_prices))
    # mean_reversion may open in RANGE; trend may not
    assert RegimeGated(_Stub(), "mean_reversion").decide(window, False) is Signal.ENTER_LONG
    assert RegimeGated(_Stub(), "trend").decide(window, False) is Signal.HOLD


def test_gate_activation_via_params() -> None:
    gated = build("trend_sma_cross", "1.0.0", {"fast": 10, "slow": 30, "regime_gate": True})
    assert isinstance(gated, RegimeGated)
    plain = build("trend_sma_cross", "1.0.0", {"fast": 10, "slow": 30})
    assert not isinstance(plain, RegimeGated)
    flagged = build("trend_sma_cross", "1.0.0", {"fast": 10, "slow": 30, "regime_gate": "yes"})
    assert isinstance(flagged, RegimeGated)


def test_rsi_pullback_basics() -> None:
    strategy = RsiPullback()
    assert strategy.warmup() == 29
    assert strategy.code == "rsi_pullback"
    # constant prices -> undefined RSI -> never trade
    constant = _bars([D(100)] * 60)
    assert strategy.decide(BarWindow.at_end(constant), False) is Signal.HOLD


def test_rsi_pullback_blocks_downtrend_via_di() -> None:
    strategy = RsiPullback(buy_level=D("40"))
    decline = _bars([D(100) - D(i) for i in range(60)])
    # RSI is low but -DI dominates: the directional filter must block
    assert strategy.decide(BarWindow.at_end(decline), False) is Signal.HOLD


def test_rsi_pullback_enters_after_uptrend_pullback() -> None:
    # steady rise, then a sharp two-bar dip: RSI(7) drops <= 35 while the
    # 14-bar DI window still says +DI > -DI and ADX stays strong
    # (the shorter RSI lookback vs DI is what makes the condition reachable)
    prices = [D(100) + D(i) for i in range(30)]
    prices.append(prices[-1] - D(5))
    prices.append(prices[-1] - D(5))
    strategy = RsiPullback(buy_level=D("40"))
    assert strategy.decide(BarWindow.at_end(_bars(prices)), False) is Signal.ENTER_LONG
    # same window in position: trend intact, RSI not stretched -> hold
    assert strategy.decide(BarWindow.at_end(_bars(prices)), True) is Signal.HOLD


def test_mid_probe_is_regime_gated() -> None:
    """z25-mid entries must ride the regime gate: the mid horizon probe
    (single source for provision legs, scans and significance) carries
    regime_gate=True, so a build from probe params is RegimeGated and a
    confirmed downtrend blocks the entry while exits still pass."""
    from app.bot.reporter import HORIZON_PROBES

    code, params = HORIZON_PROBES["mid"]
    assert code == "trend_sma_cross"
    assert params.get("regime_gate") is True
    gated = build(code, "1.0.0", dict(params))
    assert isinstance(gated, RegimeGated)
    decline = _bars([D(100) - D(i) * D("0.5") for i in range(300)])
    assert gated.decide(BarWindow.at_end(decline), False) is Signal.HOLD


def test_rsi_pullback_rejects_bad_params() -> None:
    import pytest

    with pytest.raises(ValueError):
        RsiPullback(buy_level=D("70"), sell_level=D("65"))
