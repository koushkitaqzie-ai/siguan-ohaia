"""Patch the active portfolio policy's scoring gates.

Env: CTS_DATABASE_URL (+ CTS_ENV/CTS_SECRET_KEY like every prod script).
Inputs: --min-trade-count and/or --min-net-edge-bps (at least one).

Owner decision 2026-12-09: relax the paper gates (20 trades / +10 bps)
to 5 trades / 0 bps so the paper robot actually trades, exercising the
full order/fill/trailing path and feeding F1 with live decisions. The
strict gates return before any real-money stage.

Owner decision (later, after sustained PAPER losses): tighten the gates
back to the coded defaults (20 trades / +10 bps net of spread, fees and
slippage). With 5/0, combinations clear the scorer on a handful of
backtest trades and a net edge of ~0 bps — inside the round-trip cost
noise — so entries kept firing on legs whose calibrated edge was
negative-to-marginal (see the calibration refresh report). Failing
closed (no leg clears both gates) is preferable to trading on noise;
exits and the stop-loss guard are unaffected by these entry gates.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from decimal import Decimal

from sqlalchemy import select

from app.db.session import SessionFactory
from app.models.portfolio import PortfolioPolicy


async def _run(min_trades: int | None, min_edge: Decimal | None) -> int:
    async with SessionFactory() as session:
        rows = list(
            (await session.execute(select(PortfolioPolicy).where(PortfolioPolicy.is_active))).scalars()
        )
        if not rows:
            print("no active PortfolioPolicy row found", file=sys.stderr)
            return 1
        for row in rows:
            before = (row.min_trade_count, str(row.min_net_edge_bps))
            if min_trades is not None:
                row.min_trade_count = min_trades
            if min_edge is not None:
                row.min_net_edge_bps = min_edge
            print(
                f"policy {row.name}: min_trade_count {before[0]} -> {row.min_trade_count}, "
                f"min_net_edge_bps {before[1]} -> {row.min_net_edge_bps}"
            )
        await session.commit()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-trade-count", type=int)
    parser.add_argument("--min-net-edge-bps", type=Decimal)
    args = parser.parse_args()
    if args.min_trade_count is None and args.min_net_edge_bps is None:
        print("at least one of --min-trade-count / --min-net-edge-bps required", file=sys.stderr)
        return 2
    if not os.environ.get("CTS_DATABASE_URL"):
        print("CTS_DATABASE_URL is required", file=sys.stderr)
        return 2
    return asyncio.run(_run(args.min_trade_count, args.min_net_edge_bps))


if __name__ == "__main__":
    raise SystemExit(main())
