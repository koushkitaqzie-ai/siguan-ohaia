"""Read-only forensic: why did ATOM/USDT sell seconds after its buy?

Reconstructs the 2026-12-10 18:01 UTC quick-exit incident from production
data without mutating anything:

1. The two orders (by client_order_id) with fill timestamps at full
   precision, plus any ATOM/USDT orders in the incident window.
2. Every ATOM/USDT leg: which plan/strategy/horizon/timeframe could have
   evaluated the position.
3. PlanCycle rows for the bars around the incident: which plan ran when
   (started_at/finished_at at full precision) and with what summary.
4. DecisionRecords in the window with full payloads.
5. client_order_id replay: recompute pp-<hash> for every (plan, bar,
   signal) combination near the incident and match the observed ids —
   this names the exact plan/bar/signal behind each order.
6. Current ATOM wallet balance (is the position still open?).

Usage:
    CTS_ENV=production CTS_DATABASE_URL=... \\
        python -m scripts.forensic_quick_exit --out /tmp/forensic.md
"""

from __future__ import annotations

import argparse
import asyncio
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.models.live import PaperPlan, PaperPlanLeg, PlanCycle
from app.models.simulation import DecisionRecord, Fill, Instrument, Order, Wallet
from app.services.live_loop import client_order_id
from app.services.strategies import Signal

BUY_CID = "pp-ab0642b321979db91ecb27e99d944d9e9631ba3c"
SELL_CID = "pp-b4c60e5376b4c19dbe23ffd5b7d19df318c9b0e6"
SYMBOL = "ATOM/USDT"
WINDOW_START = datetime(2026, 12, 10, 18, 0, 0, tzinfo=UTC)
WINDOW_END = datetime(2026, 12, 10, 18, 10, 0, tzinfo=UTC)


async def _collect() -> dict:
    database_url = os.environ.get("CTS_DATABASE_URL", "")
    if not database_url:
        raise RuntimeError("CTS_DATABASE_URL is required")
    engine = create_async_engine(database_url)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    out: dict = {"now": datetime.now(UTC)}

    async with session_factory() as session:
        # 1. The two orders by cid (+ window fallback so nothing is missed).
        # Order.instrument_id FKs `instruments` — joining ExchangeInstrument
        # here matched no rows and emptied this section (same bug as the
        # bot-state report; fixed together). plan_id (no FK) is LEFT-joined
        # so each order shows which plan submitted it.
        orders = list(
            (
                await session.execute(
                    select(Order, Instrument.symbol, PaperPlan.name)
                    .join(Instrument, Instrument.id == Order.instrument_id)
                    .outerjoin(PaperPlan, PaperPlan.id == Order.plan_id)
                    .where(
                        Order.client_order_id.in_([BUY_CID, SELL_CID]),
                    )
                )
            ).all()
        )
        seen = {o.client_order_id for o, _, _ in orders}
        window_orders = list(
            (
                await session.execute(
                    select(Order, Instrument.symbol, PaperPlan.name)
                    .join(Instrument, Instrument.id == Order.instrument_id)
                    .outerjoin(PaperPlan, PaperPlan.id == Order.plan_id)
                    .where(
                        Order.created_at >= WINDOW_START,
                        Order.created_at <= WINDOW_END,
                        Instrument.symbol == SYMBOL,
                    )
                    .order_by(Order.created_at)
                )
            ).all()
        )
        merged: dict[str, tuple[Order, str, str | None]] = {}
        for o, sym, plan_name in [*orders, *window_orders]:
            merged[o.client_order_id] = (o, sym, plan_name)
        out["orders"] = [
            {
                "cid": o.client_order_id,
                "known": o.client_order_id in seen,
                "created_at": o.created_at.isoformat() if o.created_at else None,
                "submitted_at": o.submitted_at.isoformat() if o.submitted_at else None,
                "resolved_at": o.resolved_at.isoformat() if o.resolved_at else None,
                "side": o.side,
                "status": o.status,
                "qty": str(o.quantity),
                "filled_qty": str(o.filled_quantity),
                "avg_price": str(o.avg_fill_price) if o.avg_fill_price else None,
                "reject": o.reject_reason,
                "symbol": sym,
                "plan": plan_name,
                "account_id": str(o.account_id),
            }
            for _, (o, sym, plan_name) in sorted(
                merged.items(), key=lambda kv: kv[1][0].created_at or WINDOW_START
            )
        ]

        # 2. Fills for those orders (full precision).
        order_ids = [o.id for o, _, _ in merged.values()]
        fills = []
        if order_ids:
            fill_rows = (
                await session.execute(
                    select(Fill, Order.client_order_id)
                    .join(Order, Order.id == Fill.order_id)
                    .where(Fill.order_id.in_(order_ids))
                    .order_by(Fill.filled_at)
                )
            ).all()
            fills = [
                {
                    "cid": cid,
                    "filled_at": f.filled_at.isoformat(),
                    "qty": str(f.quantity),
                    "price": str(f.price),
                    "fee": f"{f.fee_quantity} {f.fee_asset}",
                }
                for f, cid in fill_rows
            ]
        out["fills"] = fills

        # 3. Every ATOM/USDT leg + its plan.
        leg_rows = (
            await session.execute(
                select(PaperPlanLeg, PaperPlan)
                .join(PaperPlan, PaperPlan.id == PaperPlanLeg.plan_id)
                .where(PaperPlanLeg.symbol == SYMBOL)
                .order_by(PaperPlan.name)
            )
        ).all()
        out["legs"] = [
            {
                "plan_id": str(plan.id),
                "plan": plan.name,
                "plan_status": plan.status,
                "timeframe": plan.timeframe,
                "stop_loss_pct": str(plan.stop_loss_pct),
                "strategy": leg.strategy_code,
                "horizon": leg.horizon,
                "params": str(leg.params),
            }
            for leg, plan in leg_rows
        ]

        # 4. PlanCycles for the bars around the incident.
        cycles = list(
            (
                await session.execute(
                    select(PlanCycle, PaperPlan.name)
                    .join(PaperPlan, PaperPlan.id == PlanCycle.plan_id)
                    .where(
                        PlanCycle.bar_ts >= WINDOW_START - timedelta(hours=2),
                        PlanCycle.bar_ts <= WINDOW_END,
                    )
                    .order_by(PlanCycle.started_at)
                )
            ).all()
        )
        out["cycles"] = [
            {
                "plan": name,
                "bar_ts": c.bar_ts.isoformat(),
                "status": c.status,
                "note": c.note,
                "started_at": c.started_at.isoformat() if c.started_at else None,
                "finished_at": c.finished_at.isoformat() if c.finished_at else None,
                "summary": str(c.summary),
            }
            for c, name in cycles
        ]

        # 5. DecisionRecords in the window (full payloads).
        decisions = list(
            (
                await session.execute(
                    select(DecisionRecord)
                    .where(
                        DecisionRecord.created_at >= WINDOW_START,
                        DecisionRecord.created_at <= WINDOW_END,
                    )
                    .order_by(DecisionRecord.created_at)
                )
            ).scalars()
        )
        out["decisions"] = [
            {
                "at": d.created_at.isoformat(),
                "kind": d.kind,
                "outcome": d.outcome,
                "reason": d.reason,
                "payload": str(d.payload),
            }
            for d in decisions
        ]

        # 6. client_order_id replay: which (plan, bar, signal) made each cid?
        observed = {BUY_CID: "BUY", SELL_CID: "SELL"}
        matches = []
        plan_ids = {leg.plan_id for leg, _ in leg_rows}
        # Also replay every running plan: any plan could have submitted if it
        # holds an ATOM leg; include all plans for completeness.
        all_plans = list((await session.execute(select(PaperPlan))).scalars())
        for plan in all_plans:
            for bar_hours_ago in (1, 2):
                bar = WINDOW_START - timedelta(hours=bar_hours_ago)
                for signal in (Signal.ENTER_LONG, Signal.EXIT):
                    cid = client_order_id(plan.id, SYMBOL, bar, signal)
                    if cid in observed:
                        matches.append(
                            {
                                "cid": cid,
                                "side": observed[cid],
                                "plan": plan.name,
                                "plan_id": str(plan.id),
                                "timeframe": plan.timeframe,
                                "bar_ts": bar.isoformat(),
                                "signal": signal.value,
                                "has_atom_leg": str(plan.id) in plan_ids,
                            }
                        )
        out["cid_matches"] = matches
        out["cid_unmatched"] = [c for c in observed if c not in {m["cid"] for m in matches}]

        # 7. Current ATOM wallet balance.
        wallets = list(
            (
                await session.execute(
                    select(Wallet).where(Wallet.asset == "ATOM").order_by(Wallet.updated_at.desc())
                )
            ).scalars()
        )
        out["atom_wallets"] = [
            {
                "account_id": str(w.account_id),
                "total": str(w.available + w.locked),
                "available": str(w.available),
                "updated_at": w.updated_at.isoformat() if w.updated_at else None,
            }
            for w in wallets[:5]
        ]

    return out


def _render(data: dict) -> str:
    lines = [
        "# Forensic: ATOM/USDT quick exit (2026-12-10 18:01 UTC)",
        "",
        f"- collected at: `{data['now'].isoformat()}`",
        f"- buy cid: `{BUY_CID}`",
        f"- sell cid: `{SELL_CID}`",
        "",
        "## Orders (incident + window)",
        "",
        "| created_at | side | status | plan | avg price | qty/filled | cid | known |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for o in data["orders"]:
        lines.append(
            f"| {o['created_at']} | {o['side']} | {o['status']} | {o.get('plan') or '-'} "
            f"| {o['avg_price'] or '-'} "
            f"| {o['qty']}/{o['filled_qty']} | `{o['cid'][:18]}…` | {'YES' if o['known'] else '-'} |"
        )
    if not data["orders"]:
        lines.append("| - | - | - | - | - | - | - | - |")

    lines += ["", "## Fills", ""]
    for f in data["fills"]:
        lines.append(
            f"- `{f['cid'][:18]}…` filled_at={f['filled_at']} "
            f"price={f['price']} qty={f['qty']} fee={f['fee']}"
        )
    if not data["fills"]:
        lines.append("- none")

    lines += ["", f"## {SYMBOL} legs (who could evaluate the position)", ""]
    for leg in data["legs"]:
        lines.append(
            f"- plan **{leg['plan']}** ({leg['plan_status']}, {leg['timeframe']}, "
            f"stop={leg['stop_loss_pct']}%) leg={leg['strategy']}/{leg['horizon']} "
            f"params={leg['params']}"
        )
    if not data["legs"]:
        lines.append("- none")

    lines += [
        "",
        "## PlanCycles around the incident",
        "",
        "| plan | bar_ts | status | started_at | finished_at | summary |",
        "|---|---|---|---|---|---|",
    ]
    for c in data["cycles"]:
        lines.append(
            f"| {c['plan']} | {c['bar_ts']} | {c['status']} | {c['started_at']} "
            f"| {c['finished_at'] or '-'} | {c['summary'][:80]} |"
        )
    if not data["cycles"]:
        lines.append("| - | - | - | - | - | - |")

    lines += ["", "## DecisionRecords (18:00-18:10 UTC)", ""]
    for d in data["decisions"]:
        lines.append(
            f"- `{d['at']}` **{d['kind']}/{d['outcome']}** ({d['reason'] or '-'}): {d['payload'][:220]}"
        )
    if not data["decisions"]:
        lines.append("- none")

    lines += ["", "## client_order_id replay (plan|symbol|bar|signal → observed cid)", ""]
    for m in data["cid_matches"]:
        lines.append(
            f"- `{m['cid'][:18]}…` = **{m['side']}** plan={m['plan']} bar={m['bar_ts']} "
            f"signal={m['signal']} timeframe={m['timeframe']} atom_leg={m['has_atom_leg']}"
        )
    if not data["cid_matches"]:
        lines.append("- no replay match")
    for cid in data["cid_unmatched"]:
        lines.append(f"- UNMATCHED: `{cid}`")

    lines += ["", "## Current ATOM wallets", ""]
    for w in data["atom_wallets"]:
        lines.append(
            f"- account `{w['account_id'][:8]}…` total={w['total']} "
            f"available={w['available']} updated={w['updated_at']}"
        )
    if not data["atom_wallets"]:
        lines.append("- none")
    return "\n".join(lines) + "\n"


async def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only forensic for the quick-exit incident")
    parser.add_argument("--out", default="/tmp/forensic.md")
    args = parser.parse_args()
    data = await _collect()
    text = _render(data)
    Path(args.out).write_text(text, encoding="utf-8")
    print(f"wrote {args.out} ({len(text)} bytes)")


if __name__ == "__main__":
    asyncio.run(main())
