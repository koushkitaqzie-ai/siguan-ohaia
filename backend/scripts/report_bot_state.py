"""Read-only bot-state report: why is the menu quiet / are trades flowing?

Answers three questions from production data without touching state:

1. Engine heartbeat - when did each plan last complete a cycle, and with
   what note (skipped legs, errors).
2. Decision flow - counts of DecisionRecord by kind/outcome/reason for
   the last 48h (entries blocked, stops, take-profits, rejections).
3. Menu path probes - every reporter entrypoint a submenu calls is
   executed in try/except so a broken menu shows its traceback here.

Usage:
    CTS_ENV=production CTS_DATABASE_URL=... \\
        python -m scripts.report_bot_state --out /tmp/bot_state.md
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import os
import traceback
from datetime import UTC, datetime, timedelta
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.bot import reporter
from app.models.bot import LiveWindowState
from app.models.live import PaperPlan, PaperPlanLeg, PlanCycle
from app.models.portfolio import PortfolioPolicy, StrategyCalibration
from app.models.simulation import DecisionRecord, Fill, Instrument, Order

WINDOW = timedelta(hours=48)


async def fetch_recent_orders(
    session: AsyncSession, since: datetime, *, limit: int = 8
) -> list[tuple[Order, str, str | None]]:
    """Recent orders with the instrument symbol and the submitting plan's name.

    `Order.instrument_id` is a foreign key to `instruments` (the per-account
    `Instrument` row) — NOT to `exchange_instruments`. The original query
    joined `ExchangeInstrument.id == Order.instrument_id`, which never
    matches, so this section always rendered "- none" and `plan_id` could
    never be displayed. `plan_id` is a plain UUID without a FK (by design),
    so the plan is LEFT-joined and callers fall back to the raw id when the
    plan row no longer exists.
    """
    rows = (
        await session.execute(
            select(Order, Instrument.symbol, PaperPlan.name)
            .join(Instrument, Instrument.id == Order.instrument_id)
            .outerjoin(PaperPlan, PaperPlan.id == Order.plan_id)
            .where(Order.created_at >= since)
            .order_by(Order.created_at.desc())
            .limit(limit)
        )
    ).all()
    return list(rows)


async def _collect() -> dict:
    database_url = os.environ.get("CTS_DATABASE_URL", "")
    if not database_url:
        raise RuntimeError("CTS_DATABASE_URL is required")
    engine = create_async_engine(database_url)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    now = datetime.now(UTC)
    since = now - WINDOW
    out: dict = {"now": now}

    async with session_factory() as session:
        plans = list((await session.execute(select(PaperPlan).order_by(PaperPlan.name))).scalars())
        out["plans"] = []
        for plan in plans:
            legs = list(
                (await session.execute(select(PaperPlanLeg).where(PaperPlanLeg.plan_id == plan.id))).scalars()
            )
            out["plans"].append(
                {
                    "name": plan.name,
                    "status": plan.status,
                    "timeframe": plan.timeframe,
                    "stop": str(plan.stop_loss_pct),
                    "legs": len(legs),
                    "params": str(legs[0].params) if legs else "-",
                }
            )

        # Scoring policy: the two gates score_candidate applies AFTER
        # calibration (why can entries exist yet never place an order).
        policy_row = (
            await session.execute(select(PortfolioPolicy).where(PortfolioPolicy.is_active).limit(1))
        ).scalar_one_or_none()
        out["policy"] = (
            {
                "name": policy_row.name,
                "min_trade_count": policy_row.min_trade_count,
                "min_net_edge_bps": str(policy_row.min_net_edge_bps),
                "max_calibration_age_days": policy_row.max_calibration_age_days,
                "max_positions": policy_row.max_positions,
            }
            if policy_row is not None
            else None
        )

        # Calibration inventory: without rows the scorer rejects with
        # no_calibration (nothing else in the repo writes them).
        out["calibration_total"] = (
            await session.execute(select(func.count(StrategyCalibration.id)))
        ).scalar_one()
        # Chat state: pending input modes + the last handler/transport
        # error the update loop persisted (dead-press diagnostics).
        out["chat_states"] = [
            {
                "chat_id": st.chat_id,
                "awaiting_input": st.awaiting_input,
                "export_format": st.export_format,
                "display_tz": st.display_tz,
                "live_window": st.live_window_active,
                "last_error_at": st.last_error_at,
                "last_error": st.last_error_summary or "",
            }
            for st in ((await session.execute(select(LiveWindowState))).scalars())
        ]

        out["calibrations"] = list(
            (
                await session.execute(
                    select(StrategyCalibration).order_by(StrategyCalibration.created_at.desc()).limit(12)
                )
            ).scalars()
        )

        # Per-plan performance: the plan-detail submenu path.
        out["plan_perf"] = []
        for plan in plans:
            try:
                perf = await reporter.compute_performance(session, plan_id=plan.id)
                out["plan_perf"].append(
                    f"| {plan.name} | OK | equity {perf.current_equity} "
                    f"{perf.quote_asset} | {perf.closed_round_trips} | {perf.net_pnl} |"
                )
            except Exception:
                head = traceback.format_exc().strip().splitlines()
                out["plan_perf"].append(f"| {plan.name} | EXCEPTION | {' / '.join(head[-2:])} | - | - |")

        # Export submenu payload path.
        try:
            trades_rows = await reporter.fetch_trades(session, limit=15)
            export_snap = await reporter.compute_performance(session)
            payload = reporter.build_export_payload(trades_rows, export_snap, "csv", label="probe")
            out["export"] = f"OK — format={payload[0]} bytes={len(payload[1] or b'')} label={payload[2]}"
        except Exception:
            head = traceback.format_exc().strip().splitlines()
            out["export"] = "EXCEPTION: " + " | ".join(head[-3:])

        # Engine heartbeat: latest cycle + 24h cycle count per plan.
        out["cycles"] = []
        for plan in plans:
            latest = (
                await session.execute(
                    select(PlanCycle)
                    .where(PlanCycle.plan_id == plan.id)
                    .order_by(PlanCycle.bar_ts.desc())
                    .limit(1)
                )
            ).scalar_one_or_none()
            day_ago = now - timedelta(hours=24)
            count_24h = (
                await session.execute(
                    select(func.count(PlanCycle.id)).where(
                        PlanCycle.plan_id == plan.id, PlanCycle.started_at >= day_ago
                    )
                )
            ).scalar_one()
            out["cycles"].append(
                {
                    "plan": plan.name,
                    "count_24h": count_24h,
                    "last_bar": latest.bar_ts if latest else None,
                    "last_status": latest.status if latest else "-",
                    "last_note": (latest.note or "") if latest else "",
                    "last_finished": latest.finished_at if latest else None,
                }
            )

        # Decision flow (all accounts) over the window.
        out["decisions"] = list(
            (
                await session.execute(
                    select(
                        DecisionRecord.kind,
                        DecisionRecord.outcome,
                        DecisionRecord.reason,
                        func.count(DecisionRecord.id),
                        func.max(DecisionRecord.created_at),
                    )
                    .where(DecisionRecord.created_at >= since)
                    .group_by(DecisionRecord.kind, DecisionRecord.outcome, DecisionRecord.reason)
                    .order_by(func.count(DecisionRecord.id).desc())
                )
            ).all()
        )
        out["recent_decisions"] = list(
            (
                await session.execute(
                    select(DecisionRecord)
                    .where(DecisionRecord.created_at >= since)
                    .order_by(DecisionRecord.created_at.desc())
                    .limit(12)
                )
            ).scalars()
        )

        # Orders + fills over the window.
        out["orders"] = list(
            (
                await session.execute(
                    select(Order.status, Order.side, func.count(Order.id))
                    .where(Order.created_at >= since)
                    .group_by(Order.status, Order.side)
                )
            ).all()
        )
        out["recent_orders"] = await fetch_recent_orders(session, since)
        out["fills"] = list(
            (
                await session.execute(
                    select(Order.side, func.count(Fill.id))
                    .join(Fill, Fill.order_id == Order.id)
                    .where(Fill.filled_at >= since)
                    .group_by(Order.side)
                )
            ).all()
        )

        # Menu path probes: execute each reporter entrypoint a submenu uses.
        probes: list[tuple[str, str]] = []

        async def _probe(name: str, fn) -> None:
            try:
                result = fn()
                if inspect.isawaitable(result):
                    await result
                probes.append((name, "OK"))
            except Exception:
                head = traceback.format_exc().strip().splitlines()
                probes.append((name, "EXCEPTION: " + " | ".join(head[-3:])))

        await _probe("compute_performance", lambda: reporter.compute_performance(session))
        snap = None
        try:
            snap = await reporter.compute_performance(session)
        except Exception:
            pass
        await _probe("render_live_window", lambda: reporter.render_live_window(session, now=now))
        await _probe("fetch_trades(limit=15)", lambda: reporter.fetch_trades(session, limit=15))
        await _probe("render_plans_status", lambda: reporter.render_plans_status(session))
        await _probe("scan_watchlist", lambda: reporter.scan_watchlist(session))
        await _probe("render_rejections_report", lambda: reporter.render_rejections_report(session))
        if snap is not None:
            await _probe(
                "render_performance_summary",
                lambda: reporter.render_performance_summary(snap),
            )
            await _probe(
                "render_performance_breakdown",
                lambda: reporter.render_performance_breakdown(snap),
            )
        out["probes"] = probes

    await engine.dispose()
    return out


def render(data: dict) -> str:
    now: datetime = data["now"]
    lines = [
        "# Bot state report",
        "",
        f"- Generated: `{now:%Y-%m-%d %H:%M} UTC` (read-only)",
        f"- Window: last {int(WINDOW.total_seconds() // 3600)}h",
        "",
        "## Plans",
        "",
        "| plan | status | tf | stop% | legs | first leg params |",
        "|---|---|---|---:|---:|---|",
    ]
    for p in data["plans"]:
        params = p["params"].replace("|", "/")[:90]
        lines.append(
            f"| {p['name']} | {p['status']} | {p['timeframe']} | {p['stop']} | {p['legs']} | {params} |"
        )

    lines += [
        "",
        "## Engine heartbeat (plan cycles)",
        "",
        "| plan | cycles 24h | last bar | last status | last note | last finished |",
        "|---|---:|---|---|---|---|",
    ]
    for c in data["cycles"]:
        lines.append(
            f"| {c['plan']} | {c['count_24h']} | {c['last_bar'] or '-'} "
            f"| {c['last_status']} | {(c['last_note'] or '')[:40]} | {c['last_finished'] or '-'} |"
        )

    lines += [
        "",
        "## Decisions (48h)",
        "",
        "| kind | outcome | reason | count | latest |",
        "|---|---|---|---:|---|",
    ]
    for kind, outcome, reason, count, latest in data["decisions"]:
        lines.append(f"| {kind} | {outcome} | {reason or '-'} | {count} | {latest} |")
    if not data["decisions"]:
        lines.append("| - | - | - | 0 | no decision records in window |")

    lines += ["", "### Latest decision payloads", ""]
    for rec in data["recent_decisions"]:
        payload = str(rec.payload).replace("|", "/")[:140]
        lines.append(
            f"- `{rec.created_at:%m-%d %H:%M}` **{rec.kind}**/{rec.outcome}"
            f"{f' ({rec.reason})' if rec.reason else ''}: {payload}"
        )
    if not data["recent_decisions"]:
        lines.append("- none")

    lines += [
        "",
        "## Orders (48h)",
        "",
        "| status | side | count |",
        "|---|---|---:|",
    ]
    for status, side, count in data["orders"]:
        lines.append(f"| {status} | {side} | {count} |")
    if not data["orders"]:
        lines.append("| - | - | 0 |")
    lines += ["", "### Latest orders", ""]
    for order, symbol, plan_name in data["recent_orders"]:
        # Readable plan attribution: name + short id when the plan exists,
        # the raw id for dangling plan_ids (no FK by design), "-" for legacy
        # orders submitted before attribution existed.
        if plan_name:
            plan_ref = f"{plan_name} ({str(order.plan_id)[:8]})"
        elif order.plan_id:
            plan_ref = str(order.plan_id)[:8]
        else:
            plan_ref = "-"
        lines.append(
            f"- `{order.created_at:%m-%d %H:%M}` {symbol} {order.side} -> **{order.status}** "
            f"(plan={plan_ref})"
        )
    if not data["recent_orders"]:
        lines.append("- none")

    lines += ["", "### Fills (48h)", ""]
    for side, count in data["fills"]:
        lines.append(f"- {side}: {count}")
    if not data["fills"]:
        lines.append("- none")

    pol = data.get("policy")
    lines += ["", "## Scoring policy (gates entries after calibration)", ""]
    if pol:
        lines += [
            f"- policy: **{pol['name']}** (active)",
            f"- min_trade_count: **{pol['min_trade_count']}**",
            f"- min_net_edge_bps: **{pol['min_net_edge_bps']}**",
            f"- max_calibration_age_days: {pol['max_calibration_age_days']}, "
            f"max_positions: {pol['max_positions']}",
        ]
    else:
        lines.append("- **no active PortfolioPolicy row found**")

    lines += ["", f"## Calibration rows ({data.get('calibration_total', 0)} total)", ""]
    for row in data.get("calibrations", []):
        age_days = (now - row.calibrated_through).days
        lines.append(
            f"- {row.symbol} · {row.strategy_code} · trades={row.trade_count} "
            f"avg={row.avg_trade_return_pct}% win={row.win_rate_pct}% · through "
            f"{row.calibrated_through:%m-%d %H:%M} ({age_days}d ago) · stale={row.is_stale}"
        )
    if not data.get("calibrations"):
        lines.append("- **none — every entry signal is rejected with no_calibration**")

    lines += [
        "",
        "## Per-plan performance probes (plan-detail submenu)",
        "",
        "| plan | result | detail | trades | net |",
        "|---|---|---|---:|---|",
    ]
    lines += data.get("plan_perf", [])
    if not data.get("plan_perf"):
        lines.append("| - | - | no running plans | - | - |")

    lines += ["", "## Export probe (export submenu)", "", f"- {data.get('export', '-')}"]

    lines += ["", "## Chat state (input modes + last handler error)", ""]
    for st in data.get("chat_states", []):
        err = str(st["last_error"] or "-").replace("\n", " ")[:300]
        lines.append(
            f"- chat {st['chat_id']}: awaiting_input=`{st['awaiting_input'] or '-'}` "
            f"format={st['export_format']} display_tz={st.get('display_tz', 'utc')} "
            f"live_window={st['live_window']} | "
            f"last_error_at={st['last_error_at'] or '-'} | {err}"
        )
    if not data.get("chat_states"):
        lines.append("- no chat state rows")

    lines += [
        "",
        "## Menu path probes",
        "",
        "| reporter entrypoint | result |",
        "|---|---|",
    ]
    for name, result in data["probes"]:
        clean = result.replace("|", "/")[:200]
        lines.append(f"| {name} | {clean} |")
    lines.append("")
    return "\n".join(lines)


async def _run(out_path: Path) -> int:
    data = await _collect()
    out_path.write_text(render(data), encoding="utf-8")
    return 0


async def main(out_path: Path) -> int:
    try:
        return await _run(out_path)
    except Exception:
        out_path.write_text(
            "# Bot state report - FAILED\n\n```\n" + traceback.format_exc() + "\n```\n",
            encoding="utf-8",
        )
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Read-only bot state report")
    parser.add_argument("--out", default="bot_state.md")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(main(Path(args.out))))
