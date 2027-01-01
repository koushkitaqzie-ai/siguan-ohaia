"""Backtest every RUNNING plan leg with its LIVE parameters over the
dataset it trades, and upsert the StrategyCalibration row the live scorer
requires.

Why this exists: the scorer rejects an entry with NO_CALIBRATION unless a
row matches (user, symbol, strategy, version, params) — and nothing else
in this repository writes those rows. Every entry signal since launch was
rejected on that gate (746 cycles never even got this far because of the
separate bar-ingest race; see engine_worker._wait_for_fresh_bars).

The report also previews the two policy gates the scorer applies AFTER
calibration (min_trade_count, min_net_edge_bps) so it is visible which
strategies the robot is currently ALLOWED to trade.

Writes only to `strategy_calibrations`. Requires CTS_DATABASE_URL.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import traceback
import uuid
from decimal import Decimal
from pathlib import Path

from sqlalchemy import select

from app.db.session import SessionFactory
from app.models.live import PaperPlan, PaperPlanLeg
from app.models.market import MarketDataset
from app.models.portfolio import PortfolioPolicy, StrategyCalibration
from app.models.simulation import SimulationAccount
from app.services import backtest_engine, backtest_service, strategies
from app.services.live_loop import STOP_REENTRY_COOLDOWN_BARS


def _as_decimal(value) -> Decimal | None:
    if value is None or value == "":
        return None
    return Decimal(str(value))


def _checksum(dataset_id: uuid.UUID, bars, params: dict) -> str:
    """Identity of a calibration row: dataset + bars + params.

    The table's unique key is (dataset, strategy, version, checksum); the
    params digest keeps the ultra and short mean_reversion variants from
    colliding, and `latest_calibration` now matches params exactly.
    """
    digest = hashlib.sha256()
    digest.update(str(dataset_id).encode())
    digest.update(json.dumps(params, sort_keys=True).encode())
    for bar in bars:
        digest.update(bar.ts.isoformat().encode())
        digest.update(str(bar.close).encode())
    return digest.hexdigest()[:64]


async def _calibrate(out_path: str | None) -> int:
    lines: list[str] = []
    created = updated = skipped = 0
    gate_pass = 0

    async with SessionFactory() as session:
        plans = list(
            (
                await session.execute(
                    select(PaperPlan).where(PaperPlan.status == "running").order_by(PaperPlan.name)
                )
            )
            .scalars()
            .all()
        )
        if not plans:
            lines.append("no running plans")
        fatal: str | None = None
        try:
            for plan in plans:
                account = await session.get(SimulationAccount, plan.account_id)
                policy = await session.get(PortfolioPolicy, plan.policy_id)
                if account is None or policy is None:
                    lines.append(f"{plan.name}: SKIP (missing account/policy)")
                    skipped += 1
                    continue
                legs = list(
                    (
                        await session.execute(
                            select(PaperPlanLeg)
                            .where(PaperPlanLeg.plan_id == plan.id)
                            .order_by(PaperPlanLeg.symbol, PaperPlanLeg.strategy_code)
                        )
                    )
                    .scalars()
                    .all()
                )
                for leg in legs:
                    where = f"{plan.name} | {leg.symbol} | {leg.strategy_code} {leg.strategy_version}"
                    try:
                        bars = await backtest_service.load_bars(session, leg.dataset_id)
                        dataset = await session.get(MarketDataset, leg.dataset_id)
                        strategy = strategies.build(leg.strategy_code, leg.strategy_version, leg.params)
                    except Exception as exc:
                        lines.append(f"{where}: SKIP (load/build failed: {exc})")
                        skipped += 1
                        continue
                    if dataset is None or not bars:
                        lines.append(f"{where}: SKIP (no dataset/bars)")
                        skipped += 1
                        continue

                    config = backtest_engine.BacktestConfig(
                        initial_cash=Decimal("10000"),
                        fee_bps=Decimal(account.taker_fee_bps),
                        slippage_bps=Decimal(account.slippage_bps),
                        stop_loss_pct=plan.stop_loss_pct,
                        stop_cooldown_bars=STOP_REENTRY_COOLDOWN_BARS,
                        trailing_stop=bool(leg.params.get("trailing_stop", False)),
                        trailing_activation_pct=_as_decimal(leg.params.get("trailing_activation_pct")),
                        take_profit_pct=_as_decimal(leg.params.get("take_profit_pct")),
                    )
                    try:
                        result = backtest_engine.run(bars, strategy, config)
                    except Exception as exc:
                        lines.append(f"{where}: SKIP (backtest failed: {exc})")
                        skipped += 1
                        continue

                    checksum = _checksum(leg.dataset_id, bars, leg.params)
                    calibrated_through = max(b.ts for b in bars)
                    existing = (
                        await session.execute(
                            select(StrategyCalibration).where(
                                StrategyCalibration.dataset_id == leg.dataset_id,
                                StrategyCalibration.strategy_code == leg.strategy_code,
                                StrategyCalibration.strategy_version == leg.strategy_version,
                                StrategyCalibration.data_checksum == checksum,
                            )
                        )
                    ).scalar_one_or_none()
                    if existing is None:
                        session.add(
                            StrategyCalibration(
                                user_id=plan.user_id,
                                dataset_id=leg.dataset_id,
                                symbol=leg.symbol,
                                strategy_code=leg.strategy_code,
                                strategy_version=leg.strategy_version,
                                params=leg.params,
                                calibrated_through=calibrated_through,
                                data_checksum=checksum,
                                trade_count=result.trade_count,
                                avg_trade_return_pct=result.avg_trade_return_pct,
                                avg_bars_held=result.avg_bars_held,
                                win_rate_pct=result.win_rate_pct,
                                max_drawdown_pct=result.max_drawdown_pct,
                                is_stale=False,
                            )
                        )
                        action = "created"
                        created += 1
                    else:
                        existing.params = leg.params
                        existing.calibrated_through = calibrated_through
                        existing.trade_count = result.trade_count
                        existing.avg_trade_return_pct = result.avg_trade_return_pct
                        existing.avg_bars_held = result.avg_bars_held
                        existing.win_rate_pct = result.win_rate_pct
                        existing.max_drawdown_pct = result.max_drawdown_pct
                        existing.is_stale = False
                        action = "updated"
                        updated += 1
                    await session.commit()

                    # Policy-gate preview: exactly what score_candidate checks
                    # after calibration (min_trade_count, min_net_edge_bps).
                    costs = leg.spread_bps + Decimal("2") * (
                        Decimal(account.taker_fee_bps) + Decimal(account.slippage_bps)
                    )
                    net_bps = result.avg_trade_return_pct * Decimal("100") - costs
                    trades_ok = result.trade_count >= policy.min_trade_count
                    edge_ok = net_bps >= policy.min_net_edge_bps
                    verdict = "PASS" if trades_ok and edge_ok else "FAIL"
                    if trades_ok and edge_ok:
                        gate_pass += 1
                    lines.append(
                        f"{where} | bars={len(bars)} warmup={strategy.warmup()} "
                        f"| params#{checksum[:6]} | trades={result.trade_count} "
                        f"(min {policy.min_trade_count}) | win={result.win_rate_pct:.1f}% "
                        f"avg={result.avg_trade_return_pct}% "
                        f"net={net_bps:.1f}bps (min {policy.min_net_edge_bps}) | {verdict} | {action}"
                    )

        except Exception:
            fatal = traceback.format_exc()
            lines.append("FATAL:\n" + fatal)

    lines.append("")
    lines.append(
        f"summary: created={created} updated={updated} skipped={skipped} policy_gate_pass={gate_pass}"
    )
    if gate_pass == 0:
        lines.append(
            "NOTE: no strategy currently clears BOTH policy gates — the scorer "
            "will keep rejecting entries until one does (or the owner lowers "
            "min_net_edge_bps / min_trade_count on the portfolio policy)."
        )

    report = "\n".join(lines) + "\n"
    if out_path:
        Path(out_path).write_text(report, encoding="utf-8")
    sys.stdout.write(report)
    return 1 if fatal else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", help="optional report path")
    args = parser.parse_args()
    if not os.environ.get("CTS_DATABASE_URL"):
        print("CTS_DATABASE_URL is required", file=sys.stderr)
        return 2
    import asyncio

    return asyncio.run(_calibrate(args.out))


if __name__ == "__main__":
    raise SystemExit(main())
