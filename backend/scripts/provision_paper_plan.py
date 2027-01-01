"""Provision the data-picked paper plans (find-or-create, idempotent).

Creates one RUNNING paper plan per horizon — the schema's unique
(plan, symbol, strategy) constraint cannot hold both mean-reversion
horizons in a single plan — each with one leg per watchlist symbol:

- ``z25-ultra-short``: mean_reversion_zscore, enter_z -2.5 (picked by
  the comparative backtest, Issue #14)
- ``z25-short``:       mean_reversion_zscore, enter_z -3.0 (Issue #14)
- ``z25-mid``:         trend_sma_cross        (report defaults, regime-gated)
- ``z25-long``:        breakout_donchian      (report defaults)

Plan level: stop_loss 3%, risk_per_trade 1%, timeframe 1h, running.
Re-runs enforce the target params on existing legs and fill in any
missing symbol legs; symbols without a linked dataset/instrument are
reported as skipped.

Usage:
    CTS_DATABASE_URL=... python -m scripts.provision_paper_plan [--out PATH]
"""

from __future__ import annotations

import argparse
import asyncio
import os
import traceback
from decimal import Decimal
from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.bot.reporter import HORIZON_PROBES
from app.core.constants import Horizon, PlanStatus
from app.models.account import User
from app.models.bot import WatchlistItem
from app.models.feed import ExchangeInstrument
from app.models.live import PaperPlan, PaperPlanLeg
from app.models.market import MarketDataset
from app.models.portfolio import PortfolioPolicy
from app.models.simulation import Order, SimulationAccount
from app.services import paper_service

PLAN_TIMEFRAME = "1h"
PLAN_STOP_LOSS_PCT = Decimal("3")
PLAN_RISK_PER_TRADE_PCT = Decimal("1")
LEG_SPREAD_BPS = Decimal("5")
LEG_VERSION = "1.0.0"
HYPOTHESIS = "z25 data-picked horizon plan (backtest Issue #14)"


def _spec(horizon: str, name: str, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    code, params = HORIZON_PROBES[horizon]
    return {
        "name": name,
        "horizon": horizon,
        "code": code,
        "params": {**params, **(overrides or {})},
    }


# Data-picked parameters live in the overrides; everything else is
# anchored to the live report's HORIZON_PROBES so the two cannot drift.
PLAN_SPECS: list[dict[str, Any]] = [
    _spec("ultra_short", "z25-ultra-short", {"enter_z": "-2.5"}),
    _spec("short", "z25-short", {"enter_z": "-3.0"}),
    _spec("mid", "z25-mid"),
    _spec("long", "z25-long"),
]

# Momentum lives in the mid horizon (calibration maps momentum -> mid), so it
# has no HORIZON_PROBES entry of its own: the spec carries the sweep-picked
# params (Issue #26) anchored to the strategy's catalogue defaults.
PLAN_SPECS.append(
    {
        "name": "rsi-momentum",
        "horizon": Horizon.MID.value,
        "code": "rsi_pullback",
        "params": {
            "rsi_period": 7,
            "adx_period": 14,
            "buy_level": 35,
            "sell_level": 75,
            "adx_min": 20,
            # mid-horizon entries are regime-gated like z25-mid
            "regime_gate": True,
        },
    }
)


async def provision(session) -> list[str]:
    """Find-or-create accounts/policy/plans/legs; return report lines."""
    lines: list[str] = []

    owner = (
        (
            await session.execute(
                select(User)
                .where(User.role == "owner", User.is_active.is_(True))
                .order_by(User.created_at.asc())
            )
        )
        .scalars()
        .first()
    )
    if owner is None:
        raise RuntimeError("no active owner user found")

    account = (
        (
            await session.execute(
                select(SimulationAccount)
                .where(
                    SimulationAccount.user_id == owner.id,
                    SimulationAccount.environment == "paper",
                    SimulationAccount.is_active.is_(True),
                )
                .order_by(SimulationAccount.created_at.desc())
            )
        )
        .scalars()
        .first()
    )
    if account is None:
        raise RuntimeError("no active paper account found")

    policy = (
        (
            await session.execute(
                select(PortfolioPolicy)
                .where(PortfolioPolicy.user_id == owner.id)
                .order_by(PortfolioPolicy.created_at.asc())
            )
        )
        .scalars()
        .first()
    )
    policy_created = False
    if policy is None:
        policy = PortfolioPolicy(user_id=owner.id, name="default-policy")
        session.add(policy)
        await session.flush()
        policy_created = True

    symbols = sorted((await session.execute(select(WatchlistItem.symbol).distinct())).scalars().all())
    if not symbols:
        raise RuntimeError("watchlist is empty")

    # --- pick the latest dataset per symbol, then align the account --------
    chosen: dict[str, MarketDataset] = {}
    skipped: list[str] = []
    for symbol in symbols:
        dataset = (
            await session.execute(
                select(MarketDataset)
                .where(MarketDataset.symbol == symbol, MarketDataset.timeframe == PLAN_TIMEFRAME)
                .order_by(MarketDataset.last_ts.desc().nullslast(), MarketDataset.updated_at.desc())
                .limit(1)
            )
        ).scalar_one_or_none()
        if dataset is None:
            skipped.append(f"{symbol}: no dataset")
            continue
        chosen[symbol] = dataset
    if not chosen:
        raise RuntimeError("no datasets found for the watchlist")

    # The feed switched to kraken (#8); the paper account may predate it.
    # Relabel a never-traded account to the dataset exchange instead of
    # refusing every symbol — with orders on record, fail loudly instead.
    counts: dict[str, int] = {}
    for dataset in chosen.values():
        counts[dataset.exchange_code] = counts.get(dataset.exchange_code, 0) + 1
    target_exchange = max(counts, key=lambda code: counts[code])
    if account.exchange_code != target_exchange:
        order_count = (
            await session.execute(
                select(func.count()).select_from(Order).where(Order.account_id == account.id)
            )
        ).scalar_one()
        if order_count:
            raise RuntimeError(
                f"account exchange {account.exchange_code!r} != dataset exchange "
                f"{target_exchange!r} and the account already has {order_count} "
                "order(s); refusing to relabel a traded account"
            )
        previous_exchange = account.exchange_code
        account.exchange_code = target_exchange
        await session.flush()
        lines.append(
            f"- Account exchange relabeled `{previous_exchange}` -> `{target_exchange}` "
            f"(0 orders; feed stores {target_exchange} data only)"
        )

    # --- account instruments, one per usable symbol ------------------------
    setups: dict[str, tuple[Any, Any]] = {}
    for symbol, dataset in chosen.items():
        if dataset.exchange_code != target_exchange:
            skipped.append(f"{symbol}: dataset exchange {dataset.exchange_code} != {target_exchange}")
            continue
        if dataset.instrument_id is None:
            skipped.append(f"{symbol}: dataset has no exchange instrument link")
            continue
        exchange_instrument = await session.get(ExchangeInstrument, dataset.instrument_id)
        if exchange_instrument is None:
            skipped.append(f"{symbol}: exchange instrument row missing")
            continue
        instrument = await paper_service.ensure_instrument(session, account, exchange_instrument)
        setups[symbol] = (dataset.id, instrument.id)

    if not setups:
        raise RuntimeError("no symbol has a usable dataset/instrument: " + "; ".join(skipped))

    # --- plans + legs ------------------------------------------------------
    for spec in PLAN_SPECS:
        plan = (
            await session.execute(
                select(PaperPlan).where(
                    PaperPlan.user_id == owner.id,
                    PaperPlan.name == spec["name"],
                )
            )
        ).scalar_one_or_none()
        plan_created = False
        if plan is None:
            plan = PaperPlan(
                user_id=owner.id,
                account_id=account.id,
                policy_id=policy.id,
                name=spec["name"],
                timeframe=PLAN_TIMEFRAME,
                hypothesis=HYPOTHESIS,
                stop_loss_pct=PLAN_STOP_LOSS_PCT,
                risk_per_trade_pct=PLAN_RISK_PER_TRADE_PCT,
                status=PlanStatus.RUNNING.value,
            )
            session.add(plan)
            await session.flush()
            plan_created = True

        legs_created = 0
        legs_updated = 0
        for symbol, (dataset_id, instrument_id) in setups.items():
            leg = (
                await session.execute(
                    select(PaperPlanLeg).where(
                        PaperPlanLeg.plan_id == plan.id,
                        PaperPlanLeg.symbol == symbol,
                        PaperPlanLeg.strategy_code == spec["code"],
                    )
                )
            ).scalar_one_or_none()
            if leg is None:
                session.add(
                    PaperPlanLeg(
                        plan_id=plan.id,
                        dataset_id=dataset_id,
                        instrument_id=instrument_id,
                        symbol=symbol,
                        strategy_code=spec["code"],
                        strategy_version=LEG_VERSION,
                        params=dict(spec["params"]),
                        horizon=spec["horizon"],
                        spread_bps=LEG_SPREAD_BPS,
                    )
                )
                await session.flush()
                legs_created += 1
                continue
            merged = {**leg.params, **spec["params"]}
            if merged != leg.params or leg.horizon != spec["horizon"]:
                leg.params = merged
                leg.horizon = spec["horizon"]
                legs_updated += 1

        await session.flush()
        lines.append(
            f"- **{spec['name']}** ({spec['code']} @ {spec['horizon']}): "
            f"{'created' if plan_created else 'existing'}, "
            f"legs +{legs_created} ~{legs_updated} enforced, status `{plan.status}`"
        )

    await session.commit()

    lines.insert(
        0,
        f"- Account: `{account.name}` (exchange `{account.exchange_code}`), "
        f"policy: `{policy.name}`{' (created)' if policy_created else ''}",
    )
    lines.insert(1, f"- Symbols with legs: **{len(setups)}** / watchlist {len(symbols)}")
    if skipped:
        lines.append(f"- Skipped: {'; '.join(skipped)}")
    return lines


async def _run(out_path: Path) -> int:
    database_url = os.environ.get("CTS_DATABASE_URL", "")
    if not database_url:
        raise RuntimeError("CTS_DATABASE_URL is required")

    engine = create_async_engine(database_url)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    try:
        async with session_factory() as session:
            lines = await provision(session)
    finally:
        await engine.dispose()

    report = "\n".join(
        [
            "# Paper plan provisioning",
            "",
            f"- Plans: {', '.join(spec['name'] for spec in PLAN_SPECS)}",
            f"- stop_loss `{PLAN_STOP_LOSS_PCT}%`, "
            f"risk_per_trade `{PLAN_RISK_PER_TRADE_PCT}%`, timeframe `{PLAN_TIMEFRAME}`",
            "",
            *lines,
            "",
        ]
    )
    out_path.write_text(report, encoding="utf-8")
    print(report)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Provision data-picked paper plans")
    parser.add_argument("--out", default="/tmp/provision_paper_plan.md")
    args = parser.parse_args()
    out_path = Path(args.out)
    try:
        return asyncio.run(_run(out_path))
    except Exception:
        out_path.write_text(
            "# Paper plan provisioning — FAILED\n\n```\n" + traceback.format_exc() + "\n```\n",
            encoding="utf-8",
        )
        raise


if __name__ == "__main__":
    raise SystemExit(main())
