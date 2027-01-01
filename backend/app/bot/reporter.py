"""Database-backed financial analytics, watchlist horizon scanner, and exports.

Zero-Coupling & Strict Decimal:
- Reads existing CTS tables (`paper_plans`, `paper_plan_legs`, `plan_cycles`,
  `orders`, `fills`, `decision_records`, `account_equity_marks`, `market_datasets`,
  `market_candles`, `live_quotes`) without modifying financial core logic.
- All monetary arithmetic uses `Decimal` exclusively (never `float`).
"""

import csv
import io
import json
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.bot.formatting import (
    esc,
    fmt_decimal,
    fmt_pct,
    fmt_ts,
    horizon_label,
    plan_status_label,
    reason_label,
)
from app.bot.watchlist import ensure_default_watchlist
from app.core.constants import (
    MAX_QUOTE_AGE_SECONDS,
    DatasetStatus,
    Environment,
    Horizon,
    IngestKind,
    OrderSide,
)
from app.core.decimals import HUNDRED, ZERO
from app.models.account import User
from app.models.bot import WatchlistItem
from app.models.feed import ExchangeInstrument, IngestJob, LiveQuote
from app.models.live import AccountEquityMark, PaperPlan, PaperPlanLeg, PlanCycle
from app.models.market import MarketCandle, MarketDataset
from app.models.simulation import (
    DecisionRecord,
    Fill,
    Instrument,
    Order,
    SimulationAccount,
)
from app.services import equity as equity_service
from app.services import indicators as ind
from app.services import strategies
from app.services.backtest_engine import Bar, BarWindow


@dataclass(frozen=True)
class HorizonEvaluation:
    horizon: str
    signal: str  # "BUY" | "SELL" | "HOLD" | "REJECTED"
    reason: str | None
    strategy_code: str


@dataclass(frozen=True)
class WatchlistScanRow:
    symbol: str
    status: str
    last_price: Decimal | None
    tick_size: Decimal | None
    horizons: list[HorizonEvaluation]
    # Data-pipeline breadcrumb shown next to insufficient_history warnings so
    # the Telegram report itself reveals what is missing (the Actions logs
    # cannot be read from outside).
    pipeline_note: str | None = None


@dataclass(frozen=True)
class TradeEntry:
    fill_id: str
    order_id: str
    client_order_id: str
    account_name: str
    symbol: str
    side: str
    horizon: str
    strategy_code: str
    price: Decimal
    quantity: Decimal
    notional: Decimal
    fee_quantity: Decimal
    fee_asset: str
    realized_pnl: Decimal | None
    filled_at: datetime
    tick_size: Decimal
    qty_step: Decimal


@dataclass(frozen=True)
class PerformanceSnapshot:
    account_count: int
    initial_balance: Decimal
    current_equity: Decimal
    cash_available: Decimal
    net_pnl: Decimal
    net_pnl_pct: Decimal
    total_fees: Decimal
    closed_round_trips: int
    winning_round_trips: int
    win_rate_pct: Decimal
    max_drawdown_pct: Decimal
    quote_asset: str
    by_symbol: dict[str, dict[str, Decimal | int]]
    by_horizon: dict[str, dict[str, Decimal | int]]


HORIZON_PROBES: dict[str, tuple[str, dict[str, Any]]] = {
    Horizon.ULTRA_SHORT.value: (
        "mean_reversion_zscore",
        {"period": 12, "enter_z": "-1.5", "exit_z": "-0.2"},
    ),
    Horizon.SHORT.value: (
        "mean_reversion_zscore",
        {"period": 30, "enter_z": "-2", "exit_z": "-0.25"},
    ),
    Horizon.MID.value: (
        "trend_sma_cross",
        # regime-gated: trend entries only open in a confirmed TREND_UP
        # regime (RegimeGated; exits/stop-loss are never gated). The flag
        # rides in leg params, so provision enforces it on z25-mid legs
        # and calibrations/significance evaluate the gated variant.
        {"fast": 20, "slow": 50, "regime_gate": True},
    ),
    Horizon.LONG.value: (
        "breakout_donchian",
        {"entry_period": 55, "exit_period": 20},
    ),
}


async def _leg_metadata_map(
    session: AsyncSession,
) -> dict[str, tuple[str, str]]:
    """Map symbol -> (strategy_code, horizon) from configured PaperPlanLegs."""
    rows = (
        await session.execute(
            select(PaperPlanLeg.symbol, PaperPlanLeg.strategy_code, PaperPlanLeg.horizon)
            .join(PaperPlan, PaperPlan.id == PaperPlanLeg.plan_id)
            .order_by(PaperPlan.updated_at.desc())
        )
    ).all()
    mapping: dict[str, tuple[str, str]] = {}
    for sym, strat, hor in rows:
        mapping.setdefault(sym, (strat, hor))
    return mapping


async def _pipeline_diag(session: AsyncSession, item: WatchlistItem, dataset: MarketDataset | None) -> str:
    """Compact data-pipeline breadcrumb: owner / instrument / dataset / job.

    The Actions run logs are unreachable from outside, so when a symbol
    cannot be scanned the report itself must say which link is broken —
    including the ingest job's status, attempts and last error.
    """
    owners = (
        await session.execute(select(func.count()).select_from(User).where(User.is_active.is_(True)))
    ).scalar_one()
    instruments = (
        await session.execute(
            select(func.count())
            .select_from(ExchangeInstrument)
            .where(
                ExchangeInstrument.exchange_code == item.exchange_code,
                ExchangeInstrument.symbol_internal == item.symbol,
            )
        )
    ).scalar_one()
    parts = [f"owner={owners}", f"inst={instruments}"]
    if dataset is None:
        sync = (
            await session.execute(
                select(IngestJob)
                .where(
                    IngestJob.kind == IngestKind.INSTRUMENT_SYNC.value,
                    IngestJob.exchange_code == item.exchange_code,
                )
                .order_by(IngestJob.created_at.desc())
                .limit(1)
            )
        ).scalar_one_or_none()
        if sync is None:
            parts.append("sync=none")
        else:
            err = f":{sync.last_error[:60]}" if sync.last_error else ""
            parts.append(f"sync={sync.status}:a{sync.attempts}{err}")
        return ",".join(parts)

    parts.append(f"rows={dataset.row_count or 0}")
    job = (
        await session.execute(
            select(IngestJob)
            .where(IngestJob.dataset_id == dataset.id)
            .order_by(IngestJob.created_at.desc())
            .limit(1)
        )
    ).scalar_one_or_none()
    if job is None:
        parts.append("job=none")
    else:
        err = f":{job.last_error[:60]}" if job.last_error else ""
        parts.append(f"job={job.kind}:{job.status}:a{job.attempts}{err}")
    return ",".join(parts)


async def scan_watchlist(
    session: AsyncSession,
    *,
    now: datetime | None = None,
) -> tuple[list[WatchlistScanRow], bool]:
    """Evaluate active watchlist symbols across `ultra_short`, `short`, `mid`, `long`.

    Returns `(rows, has_actionable_signal)`.
    """
    now = now or datetime.now(UTC)
    items = await ensure_default_watchlist(session)
    active_items = [item for item in items if item.status == "active"]

    # Held assets across PAPER accounts
    paper_accounts = list(
        (
            await session.execute(
                select(SimulationAccount).where(
                    SimulationAccount.environment == Environment.PAPER.value,
                    SimulationAccount.is_active.is_(True),
                )
            )
        )
        .scalars()
        .all()
    )
    held_assets: set[str] = set()
    for acc in paper_accounts:
        view = await equity_service.account_equity_view(session, acc)
        for w in view["wallets"]:
            if w["asset"] != acc.quote_asset and Decimal(w["total"]) > ZERO:
                held_assets.add(w["asset"])

    scan_rows: list[WatchlistScanRow] = []
    any_signal = False

    for item in active_items:
        # Recent explicit rejection for this symbol (last 10 minutes)
        recent_reject = (
            (
                await session.execute(
                    select(DecisionRecord)
                    .where(
                        DecisionRecord.environment == Environment.PAPER.value,
                        DecisionRecord.outcome.in_(["rejected", "skipped"]),
                    )
                    .order_by(DecisionRecord.created_at.desc())
                    .limit(40)
                )
            )
            .scalars()
            .all()
        )
        symbol_reject_reason: str | None = None
        for rec in recent_reject:
            age_sec = (now - rec.created_at).total_seconds()
            if age_sec <= 600 and rec.payload.get("symbol") == item.symbol and rec.reason:
                symbol_reject_reason = rec.reason
                break

        dataset = (
            await session.execute(
                select(MarketDataset)
                .where(MarketDataset.symbol == item.symbol, MarketDataset.timeframe == "1h")
                .order_by(MarketDataset.last_ts.desc().nullslast(), MarketDataset.updated_at.desc())
                .limit(1)
            )
        ).scalar_one_or_none()

        quote = (
            await session.execute(
                select(LiveQuote)
                .where(LiveQuote.symbol_internal == item.symbol)
                .order_by(LiveQuote.as_of.desc())
                .limit(1)
            )
        ).scalar_one_or_none()

        last_price: Decimal | None = None
        quote_is_stale = False
        if quote is not None:
            last_price = quote.mid
            if int((now - quote.as_of).total_seconds()) > MAX_QUOTE_AGE_SECONDS:
                quote_is_stale = True

        horizons_out: list[HorizonEvaluation] = []
        pipeline_note: str | None = None
        if dataset is None:
            if not symbol_reject_reason:
                pipeline_note = await _pipeline_diag(session, item, None)
            for h_key, (s_code, _) in HORIZON_PROBES.items():
                horizons_out.append(
                    HorizonEvaluation(
                        horizon=h_key,
                        signal="REJECTED",
                        reason=symbol_reject_reason or "insufficient_history",
                        strategy_code=s_code,
                    )
                )
            scan_rows.append(
                WatchlistScanRow(
                    symbol=item.symbol,
                    status=item.status,
                    last_price=last_price,
                    tick_size=Decimal("0.01"),
                    horizons=horizons_out,
                    pipeline_note=pipeline_note,
                )
            )
            continue

        if dataset.status == DatasetStatus.QUARANTINED.value:
            for h_key, (s_code, _) in HORIZON_PROBES.items():
                horizons_out.append(
                    HorizonEvaluation(
                        horizon=h_key,
                        signal="REJECTED",
                        reason="dataset_quarantined",
                        strategy_code=s_code,
                    )
                )
            scan_rows.append(
                WatchlistScanRow(
                    symbol=item.symbol,
                    status=item.status,
                    last_price=last_price,
                    tick_size=Decimal("0.01"),
                    horizons=horizons_out,
                )
            )
            continue

        candles = list(
            (
                await session.execute(
                    select(MarketCandle)
                    .where(MarketCandle.dataset_id == dataset.id)
                    .order_by(MarketCandle.ts.desc())
                    .limit(120)
                )
            )
            .scalars()
            .all()
        )
        candles.reverse()
        if last_price is None and candles:
            last_price = candles[-1].close

        bars = [
            Bar(
                ts=c.ts,
                open=c.open,
                high=c.high,
                low=c.low,
                close=c.close,
                volume=c.volume,
            )
            for c in candles
        ]
        in_pos = item.base_asset in held_assets

        for h_key in (
            Horizon.ULTRA_SHORT.value,
            Horizon.SHORT.value,
            Horizon.MID.value,
            Horizon.LONG.value,
        ):
            s_code, s_params = HORIZON_PROBES[h_key]
            strat = strategies.build(s_code, "1.0.0", s_params)
            if len(bars) < strat.warmup():
                if pipeline_note is None:
                    pipeline_note = await _pipeline_diag(session, item, dataset)
                horizons_out.append(
                    HorizonEvaluation(
                        horizon=h_key,
                        signal="REJECTED",
                        reason="insufficient_history",
                        strategy_code=s_code,
                    )
                )
                continue

            raw_sig = strat.decide(BarWindow.at_end(bars), in_pos)
            # Also evaluate exit condition even if not currently holding so watchlist
            # reports surface bearish/SELL setups transparently.
            sell_probe = strat.decide(BarWindow.at_end(bars), True)

            if raw_sig is strategies.Signal.ENTER_LONG:
                if symbol_reject_reason:
                    horizons_out.append(
                        HorizonEvaluation(
                            horizon=h_key,
                            signal="REJECTED",
                            reason=symbol_reject_reason,
                            strategy_code=s_code,
                        )
                    )
                elif quote_is_stale:
                    horizons_out.append(
                        HorizonEvaluation(
                            horizon=h_key,
                            signal="REJECTED",
                            reason="stale_quote",
                            strategy_code=s_code,
                        )
                    )
                else:
                    any_signal = True
                    horizons_out.append(
                        HorizonEvaluation(
                            horizon=h_key,
                            signal="BUY",
                            reason=None,
                            strategy_code=s_code,
                        )
                    )
            elif sell_probe is strategies.Signal.EXIT:
                if quote_is_stale:
                    horizons_out.append(
                        HorizonEvaluation(
                            horizon=h_key,
                            signal="REJECTED",
                            reason="stale_quote",
                            strategy_code=s_code,
                        )
                    )
                else:
                    any_signal = True
                    horizons_out.append(
                        HorizonEvaluation(
                            horizon=h_key,
                            signal="SELL",
                            reason=None,
                            strategy_code=s_code,
                        )
                    )
            else:
                # Extra ultra-short momentum check if zscore holds flat
                if h_key == Horizon.ULTRA_SHORT.value and len(bars) >= 15:
                    closes = [b.close for b in bars[-15:]]
                    fast_m = ind.sma(closes, 5)
                    slow_m = ind.sma(closes, 14)
                    if fast_m > slow_m * Decimal("1.015") and not quote_is_stale:
                        any_signal = True
                        horizons_out.append(
                            HorizonEvaluation(
                                horizon=h_key,
                                signal="BUY",
                                reason=None,
                                strategy_code="momentum_sma_5_14",
                            )
                        )
                        continue
                horizons_out.append(
                    HorizonEvaluation(
                        horizon=h_key,
                        signal="HOLD",
                        reason=symbol_reject_reason,
                        strategy_code=s_code,
                    )
                )

        scan_rows.append(
            WatchlistScanRow(
                symbol=item.symbol,
                status=item.status,
                last_price=last_price,
                tick_size=Decimal("0.01"),
                horizons=horizons_out,
                pipeline_note=pipeline_note,
            )
        )

    return scan_rows, any_signal


def render_5m_scan_report(
    rows: list[WatchlistScanRow],
    has_signal: bool,
    *,
    compact_when_idle: bool = True,
    only_actionable: bool = False,
    now: datetime | None = None,
    display_tz: str = "utc",
) -> str:
    now = now or datetime.now(UTC)
    if only_actionable:
        # "فقط سیگنال‌های جدید" content: rows/horizons without a BUY/SELL
        # signal are omitted entirely — silence when nothing actionable.
        actionable = [r for r in rows if any(h.signal in {"BUY", "SELL"} for h in r.horizons)]
        lines = [f"🔔 <b>سیگنال‌های جدید دیده‌بان</b>\n🕒 {fmt_ts(now, tz_mode=display_tz)}\n"]
        badge_map = {"BUY": "🟢 خرید (BUY)", "SELL": "🔴 فروش (SELL)"}
        for r in actionable:
            p_txt = fmt_decimal(r.last_price, r.tick_size) if r.last_price is not None else "—"
            lines.append(f"🔹 <b>{esc(r.symbol)}</b> | قیمت: <code>{esc(p_txt)}</code>")
            for h in r.horizons:
                if h.signal not in badge_map:
                    continue
                lines.append(
                    f"  • {esc(h.horizon)}: {badge_map[h.signal]} "
                    f"(استراتژی: <code>{esc(h.strategy_code)}</code>)"
                )
        return "\n".join(lines)
    if compact_when_idle and not has_signal:
        syms = "، ".join(esc(r.symbol.split("/")[0]) for r in rows) or "بدون ارز فعال"
        rejected_notes: list[str] = []
        for r in rows:
            reasons = {h.reason for h in r.horizons if h.reason}
            if reasons:
                first_r = sorted(reasons)[0]
                note = f"{esc(r.symbol)}: {reason_label(first_r)}"
                if r.pipeline_note:
                    note += f" [{esc(r.pipeline_note)}]"
                rejected_notes.append(note)
        extra = ""
        if rejected_notes:
            extra = "\n⚠️ محدودیت‌ها: " + " | ".join(rejected_notes[:3])
        return (
            f"⏱ <b>پایش ۵ دقیقه‌ای دیده‌بان</b> ({fmt_ts(now, tz_mode=display_tz)})\n"
            f"وضعیت: بدون سیگنال جدید (HOLD) روی [{syms}].{extra}"
        )

    lines = [f"📡 <b>گزارش پایش دیده‌بان در افق‌های زمانی</b>\n🕒 {fmt_ts(now, tz_mode=display_tz)}\n"]
    badge_map = {
        "BUY": "🟢 خرید (BUY)",
        "SELL": "🔴 فروش (SELL)",
        "HOLD": "⚪️ انتظار (HOLD)",
        "REJECTED": "🟠 رد شده",
    }
    for r in rows:
        p_txt = fmt_decimal(r.last_price, r.tick_size) if r.last_price is not None else "—"
        lines.append(f"🔹 <b>{esc(r.symbol)}</b> | قیمت: <code>{esc(p_txt)}</code>")
        for h in r.horizons:
            b_txt = badge_map.get(h.signal, esc(h.signal))
            if h.signal == "REJECTED" and h.reason:
                lines.append(f"  • {esc(h.horizon)}: {b_txt} — {reason_label(h.reason)}")
            elif h.signal in {"BUY", "SELL"}:
                lines.append(f"  • {esc(h.horizon)}: {b_txt} (استراتژی: <code>{esc(h.strategy_code)}</code>)")
            else:
                lines.append(f"  • {esc(h.horizon)}: {b_txt}")
    return "\n".join(lines)


def render_trade_summary_report(
    trades: list[TradeEntry],
    snap: PerformanceSnapshot,
    *,
    now: datetime | None = None,
    display_tz: str = "utc",
) -> str:
    """\"فقط گزارش خلاصهٔ ترید\" content: compact equity + last trades (PAPER)."""
    now = now or datetime.now(UTC)
    q = esc(snap.quote_asset)
    lines = [
        f"🧾 <b>خلاصهٔ معاملات (PAPER)</b> — {fmt_ts(now, tz_mode=display_tz)}",
        (
            f"💎 سرمایه کل: <code>{fmt_decimal(snap.current_equity)}</code> {q} | "
            f"سود/زیان خالص: <code>{fmt_decimal(snap.net_pnl, signed=True)}</code> {q}"
        ),
        (
            f"📈 معاملات بسته‌شده: <code>{snap.closed_round_trips}</code> | "
            f"برد: <code>{snap.winning_round_trips}</code>"
        ),
        "",
        "آخرین معاملات:",
    ]
    if not trades:
        lines.append("• معامله‌ای ثبت نشده است.")
    for t in trades[:8]:
        pnl = (
            f" | PnL <code>{fmt_decimal(t.realized_pnl, signed=True)}</code>"
            if t.realized_pnl is not None
            else ""
        )
        lines.append(
            f"• <code>{fmt_ts(t.filled_at, tz_mode=display_tz)}</code> "
            f"{esc(t.side)} <b>{esc(t.symbol)}</b>{pnl}"
        )
    return "\n".join(lines)


def render_events_report(
    events: list[tuple[datetime, str]],
    *,
    now: datetime | None = None,
    display_tz: str = "utc",
) -> str:
    """\"تغییرات، هشدارها و خطاها\" content.

    `events` are ``(timestamp, html_fragment)`` pairs produced by the caller
    (already HTML-escaped); the monitor only enqueues this text when the list
    is non-empty, so silence produces no duplicate message.
    """
    now = now or datetime.now(UTC)
    lines = [
        f"🔔 <b>تغییرات، هشدارها و خطاها</b> — {fmt_ts(now, tz_mode=display_tz)}",
        "",
    ]
    for ts, fragment in events:
        lines.append(f"• <code>{fmt_ts(ts, tz_mode=display_tz)}</code> — {fragment}")
    return "\n".join(lines)


async def fetch_trades(
    session: AsyncSession,
    *,
    since: datetime | None = None,
    until: datetime | None = None,
    limit: int = 200,
) -> list[TradeEntry]:
    """Fetch PAPER trades (`fills` joined with `orders`, `instruments`, `simulation_accounts`)
    and compute exact FIFO realized PnL on SELL fills using `Decimal` only.
    """
    leg_map = await _leg_metadata_map(session)

    stmt = (
        select(Fill, Order, Instrument, SimulationAccount)
        .join(Order, Order.id == Fill.order_id)
        .join(Instrument, Instrument.id == Order.instrument_id)
        .join(SimulationAccount, SimulationAccount.id == Order.account_id)
        .where(SimulationAccount.environment == Environment.PAPER.value)
        .order_by(Fill.filled_at.asc(), Fill.id.asc())
    )
    all_rows = (await session.execute(stmt)).all()

    # Compute exact Decimal average cost per (account_id, symbol) to derive realized PnL on sells
    inventory_qty: dict[tuple[uuid.UUID, str], Decimal] = {}
    inventory_cost: dict[tuple[uuid.UUID, str], Decimal] = {}

    enriched: list[TradeEntry] = []
    for fill, order, instrument, account in all_rows:
        key = (account.id, instrument.symbol)
        qty = fill.quantity
        price = fill.price
        notional = qty * price
        fee = fill.fee_quantity
        realized: Decimal | None = None

        cur_qty = inventory_qty.get(key, ZERO)
        cur_cost = inventory_cost.get(key, ZERO)

        if order.side == OrderSide.BUY.value:
            inventory_qty[key] = cur_qty + qty
            inventory_cost[key] = cur_cost + notional + fee
        else:
            avg_unit_cost = (cur_cost / cur_qty) if cur_qty > ZERO else price
            matched_qty = min(qty, cur_qty) if cur_qty > ZERO else qty
            cost_basis = avg_unit_cost * matched_qty
            proceeds = (qty * price) - fee
            realized = proceeds - cost_basis
            remaining_qty = max(cur_qty - qty, ZERO)
            inventory_qty[key] = remaining_qty
            inventory_cost[key] = avg_unit_cost * remaining_qty if remaining_qty > ZERO else ZERO

        strat_code, hor = leg_map.get(instrument.symbol, ("manual_or_plan", "short"))
        enriched.append(
            TradeEntry(
                fill_id=str(fill.id),
                order_id=str(order.id),
                client_order_id=order.client_order_id,
                account_name=account.name,
                symbol=instrument.symbol,
                side=order.side.upper(),
                horizon=hor,
                strategy_code=strat_code,
                price=price,
                quantity=qty,
                notional=notional,
                fee_quantity=fee,
                fee_asset=fill.fee_asset,
                realized_pnl=realized,
                filled_at=fill.filled_at,
                tick_size=instrument.tick_size,
                qty_step=instrument.qty_step,
            )
        )

    filtered = [
        t
        for t in enriched
        if (since is None or t.filled_at >= since) and (until is None or t.filled_at <= until)
    ]
    filtered.reverse()  # newest first
    return filtered[:limit]


async def compute_performance(
    session: AsyncSession,
    *,
    plan_id: uuid.UUID | None = None,
) -> PerformanceSnapshot:
    stmt = select(SimulationAccount).where(
        SimulationAccount.environment == Environment.PAPER.value,
        SimulationAccount.is_active.is_(True),
    )
    if plan_id is not None:
        plan = await session.get(PaperPlan, plan_id)
        if plan is not None:
            stmt = stmt.where(SimulationAccount.id == plan.account_id)

    accounts = list((await session.execute(stmt)).scalars().all())
    if not accounts:
        return PerformanceSnapshot(
            account_count=0,
            initial_balance=ZERO,
            current_equity=ZERO,
            cash_available=ZERO,
            net_pnl=ZERO,
            net_pnl_pct=ZERO,
            total_fees=ZERO,
            closed_round_trips=0,
            winning_round_trips=0,
            win_rate_pct=ZERO,
            max_drawdown_pct=ZERO,
            quote_asset="USDT",
            by_symbol={},
            by_horizon={},
        )

    initial_total = ZERO
    equity_total = ZERO
    cash_total = ZERO
    max_dd = ZERO
    quote_asset = accounts[0].quote_asset

    for acc in accounts:
        initial_total += acc.initial_balance
        view = await equity_service.account_equity_view(session, acc)
        eq = Decimal(view["equity"])
        equity_total += eq
        for w in view["wallets"]:
            if w["asset"] == acc.quote_asset:
                cash_total += Decimal(w["available"])

        marks = list(
            (
                await session.execute(
                    select(AccountEquityMark)
                    .where(AccountEquityMark.account_id == acc.id)
                    .order_by(AccountEquityMark.day.asc())
                )
            )
            .scalars()
            .all()
        )
        peak = acc.initial_balance
        for m in marks:
            if m.high_equity > peak:
                peak = m.high_equity
            if peak > ZERO:
                dd = max((peak - m.last_equity) / peak * HUNDRED, ZERO)
                if dd > max_dd:
                    max_dd = dd
        if eq > peak:
            peak = eq
        if peak > ZERO:
            cur_dd = max((peak - eq) / peak * HUNDRED, ZERO)
            if cur_dd > max_dd:
                max_dd = cur_dd

    trades = await fetch_trades(session, limit=5000)
    account_names = {a.name for a in accounts}
    trades = [t for t in trades if t.account_name in account_names]

    total_fees = sum((t.fee_quantity for t in trades), ZERO)
    closed = [t for t in trades if t.realized_pnl is not None]
    wins = [t for t in closed if (t.realized_pnl or ZERO) > ZERO]
    win_rate = (Decimal(len(wins)) / Decimal(len(closed)) * HUNDRED) if closed else ZERO

    net_pnl = equity_total - initial_total
    net_pnl_pct = (net_pnl / initial_total * HUNDRED) if initial_total > ZERO else ZERO

    by_symbol: dict[str, dict[str, Decimal | int]] = {}
    by_horizon: dict[str, dict[str, Decimal | int]] = {}
    for t in trades:
        sym_bucket = by_symbol.setdefault(t.symbol, {"trades": 0, "pnl": ZERO, "fees": ZERO})
        sym_bucket["trades"] = int(sym_bucket["trades"]) + 1
        sym_bucket["fees"] = Decimal(sym_bucket["fees"]) + t.fee_quantity
        if t.realized_pnl is not None:
            sym_bucket["pnl"] = Decimal(sym_bucket["pnl"]) + t.realized_pnl

        hor_bucket = by_horizon.setdefault(t.horizon, {"trades": 0, "pnl": ZERO, "fees": ZERO})
        hor_bucket["trades"] = int(hor_bucket["trades"]) + 1
        hor_bucket["fees"] = Decimal(hor_bucket["fees"]) + t.fee_quantity
        if t.realized_pnl is not None:
            hor_bucket["pnl"] = Decimal(hor_bucket["pnl"]) + t.realized_pnl

    return PerformanceSnapshot(
        account_count=len(accounts),
        initial_balance=initial_total,
        current_equity=equity_total,
        cash_available=cash_total,
        net_pnl=net_pnl,
        net_pnl_pct=net_pnl_pct,
        total_fees=total_fees,
        closed_round_trips=len(closed),
        winning_round_trips=len(wins),
        win_rate_pct=win_rate,
        max_drawdown_pct=max_dd,
        quote_asset=quote_asset,
        by_symbol=by_symbol,
        by_horizon=by_horizon,
    )


def render_performance_summary(snap: PerformanceSnapshot, *, title: str | None = None) -> str:
    header = title or "💰 <b>گزارش خلاصه عملکرد و سوددهی (PAPER)</b>"
    if snap.account_count == 0:
        return f"{header}\n\nهنوز هیچ حساب آزمایشی (PAPER) فعالی ثبت نشده است."

    q = esc(snap.quote_asset)
    pnl_icon = "🟢" if snap.net_pnl >= ZERO else "🔴"
    return (
        f"{header}\n\n"
        f"🏦 تعداد حساب‌های فعال: <code>{snap.account_count}</code>\n"
        f"💵 موجودی اولیه: <code>{fmt_decimal(snap.initial_balance)}</code> {q}\n"
        f"💎 ارزش کل فعلی (Equity): <code>{fmt_decimal(snap.current_equity)}</code> {q}\n"
        f"💶 موجودی نقد آزاد: <code>{fmt_decimal(snap.cash_available)}</code> {q}\n"
        f"{pnl_icon} سود/زیان خالص پس از کارمزد (Net PnL): "
        f"<code>{fmt_decimal(snap.net_pnl, signed=True)}</code> {q} "
        f"(<code>{fmt_pct(snap.net_pnl_pct, signed=True)}</code>)\n"
        f"🧾 مجموع کارمزد کسرشده: <code>{fmt_decimal(snap.total_fees, default_places='0.0001')}</code> {q}\n"
        f"🎯 نرخ برد (Win Rate): <code>{fmt_pct(snap.win_rate_pct)}</code> "
        f"({snap.winning_round_trips} از {snap.closed_round_trips} معامله بسته‌شده)\n"
        f"📉 بیشترین افت سرمایه (Max Drawdown): <code>{fmt_pct(snap.max_drawdown_pct)}</code>"
    )


def render_performance_breakdown(snap: PerformanceSnapshot) -> str:
    lines = ["🧭 <b>تفکیک عملکرد بر اساس افق دید و ارز</b>\n"]
    q = esc(snap.quote_asset)
    lines.append("<b>الف) بر اساس افق دید:</b>")
    if not snap.by_horizon:
        lines.append("  • هنوز معامله‌ای ثبت نشده است.")
    else:
        for hor, data in sorted(snap.by_horizon.items()):
            pnl = Decimal(data["pnl"])
            fees = Decimal(data["fees"])
            lines.append(
                f"  • {horizon_label(hor)}: <code>{data['trades']}</code> اجرا | "
                f"PnL تحقق‌یافته: <code>{fmt_decimal(pnl, signed=True)}</code> {q} | "
                f"کارمزد: <code>{fmt_decimal(fees, default_places='0.0001')}</code>"
            )

    lines.append("\n<b>ب) بر اساس نماد ارز:</b>")
    if not snap.by_symbol:
        lines.append("  • هنوز معامله‌ای ثبت نشده است.")
    else:
        for sym, data in sorted(snap.by_symbol.items()):
            pnl = Decimal(data["pnl"])
            fees = Decimal(data["fees"])
            lines.append(
                f"  • <b>{esc(sym)}</b>: <code>{data['trades']}</code> اجرا | "
                f"PnL تحقق‌یافته: <code>{fmt_decimal(pnl, signed=True)}</code> {q} | "
                f"کارمزد: <code>{fmt_decimal(fees, default_places='0.0001')}</code>"
            )
    return "\n".join(lines)


async def render_live_window(
    session: AsyncSession, *, now: datetime | None = None, display_tz: str = "utc"
) -> str:
    now = now or datetime.now(UTC)
    snap = await compute_performance(session)
    trades = await fetch_trades(session, limit=8)
    plans = list(
        (await session.execute(select(PaperPlan).order_by(PaperPlan.updated_at.desc()).limit(6)))
        .scalars()
        .all()
    )

    q = esc(snap.quote_asset)
    pnl_icon = "🟢" if snap.net_pnl >= ZERO else "🔴"
    lines = [
        "🖥 <b>پنجره زنده تمام معاملات (Live Trades Monitor)</b>",
        f"🕒 آخرین بروزرسانی: <code>{fmt_ts(now, tz_mode=display_tz)}</code>\n",
        f"💎 سرمایه کل (Equity): <code>{fmt_decimal(snap.current_equity)}</code> {q}",
        f"💶 مانده نقد آزاد: <code>{fmt_decimal(snap.cash_available)}</code> {q}",
        f"{pnl_icon} سود/زیان خالص: <code>{fmt_decimal(snap.net_pnl, signed=True)}</code> {q} "
        f"(<code>{fmt_pct(snap.net_pnl_pct, signed=True)}</code>)",
        f"📉 بیشترین افت سرمایه (Max DD): <code>{fmt_pct(snap.max_drawdown_pct)}</code>\n",
        "<b>📋 وضعیت پلن‌های آزمایشی:</b>",
    ]
    if not plans:
        lines.append("  • هیچ پلنی ثبت نشده است.")
    else:
        for p in plans:
            badge = "🟢" if p.status == "running" else ("⏸" if p.status == "paused" else "⚪️")
            lines.append(
                f"  {badge} <b>{esc(p.name)}</b> [{esc(p.timeframe)}] — {plan_status_label(p.status)}"
            )

    lines.append("\n<b>⚡ جدیدترین معاملات ثبت‌شده (Fills):</b>")
    if not trades:
        lines.append("  • هنوز معامله‌ای در محیط PAPER اجرا نشده است.")
    else:
        for t in trades:
            s_icon = "🟢 خرید" if t.side == "BUY" else "🔴 فروش"
            lines.append(
                f"  • {s_icon} <b>{esc(t.symbol)}</b> | "
                f"قیمت: <code>{fmt_decimal(t.price, t.tick_size)}</code> | "
                f"حجم: <code>{fmt_decimal(t.quantity, t.qty_step)}</code> | "
                f"کارمزد: <code>{fmt_decimal(t.fee_quantity, default_places='0.0001')}</code>"
            )
    return "\n".join(lines)


def render_fill_alert(
    trade: TradeEntry,
    *,
    cash_remaining: Decimal,
    equity_now: Decimal,
    quote_asset: str,
    display_tz: str = "utc",
) -> str:
    side_fa = "🟢 خرید آزمایشی (BUY)" if trade.side == "BUY" else "🔴 فروش آزمایشی (SELL)"
    q = esc(quote_asset)
    pnl_line = ""
    if trade.realized_pnl is not None:
        p_icon = "🟢" if trade.realized_pnl >= ZERO else "🔴"
        pnl_line = (
            f"{p_icon} سود/زیان این معامله: <code>{fmt_decimal(trade.realized_pnl, signed=True)}</code> {q}\n"
        )
    return (
        f"⚡ <b>گزارش اجرای معامله (PAPER)</b>\n\n"
        f"📌 نماد: <b>{esc(trade.symbol)}</b>\n"
        f"🧭 جهت: {side_fa}\n"
        f"⏱ افق زمانی: {horizon_label(trade.horizon)}\n"
        f"🧠 استراتژی: <code>{esc(trade.strategy_code)}</code>\n"
        f"💵 قیمت اجرا: <code>{fmt_decimal(trade.price, trade.tick_size)}</code> {q}\n"
        f"📦 حجم معامله: <code>{fmt_decimal(trade.quantity, trade.qty_step)}</code>\n"
        f"💰 ارزش کل (Notional): <code>{fmt_decimal(trade.notional)}</code> {q}\n"
        f"🧾 کارمزد کسرشده: <code>{fmt_decimal(trade.fee_quantity, default_places='0.0001')}</code> "
        f"{esc(trade.fee_asset)}\n"
        f"{pnl_line}"
        f"💶 موجودی نقد باقی‌مانده: <code>{fmt_decimal(cash_remaining)}</code> {q}\n"
        f"💎 سرمایه کل حساب (Equity): <code>{fmt_decimal(equity_now)}</code> {q}\n"
        f"🆔 شناسه سفارش: <code>{esc(trade.client_order_id)}</code>\n"
        f"🕒 زمان: <code>{fmt_ts(trade.filled_at, tz_mode=display_tz)}</code>"
    )


async def render_plans_status(
    session: AsyncSession, *, display_tz: str = "utc"
) -> tuple[str, list[PaperPlan]]:
    plans = list(
        (await session.execute(select(PaperPlan).order_by(PaperPlan.created_at.desc()).limit(20)))
        .scalars()
        .all()
    )
    if not plans:
        return "📋 <b>وضعیت پلن‌های آزمایشی</b>\n\nهیچ PaperPlan در سیستم ثبت نشده است.", []

    lines = ["📋 <b>وضعیت پلن‌های آزمایشی (PaperPlan)</b>\n"]
    for p in plans:
        last_cycle = (
            await session.execute(
                select(PlanCycle).where(PlanCycle.plan_id == p.id).order_by(PlanCycle.bar_ts.desc()).limit(1)
            )
        ).scalar_one_or_none()
        leg_count = len(
            list(
                (await session.execute(select(PaperPlanLeg.id).where(PaperPlanLeg.plan_id == p.id)))
                .scalars()
                .all()
            )
        )
        lines.append(
            f"🔹 <b>{esc(p.name)}</b> (<code>{str(p.id)[:8]}</code>)\n"
            f"  • وضعیت: {plan_status_label(p.status)}\n"
            f"  • تایم‌فریم: <code>{esc(p.timeframe)}</code> | تعداد Legها: <code>{leg_count}</code>\n"
            f"  • حد ضرر: <code>{fmt_pct(p.stop_loss_pct)}</code> | "
            f"ریسک هر معامله: <code>{fmt_pct(p.risk_per_trade_pct)}</code>"
        )
        if p.halt_reason:
            lines.append(f"  • علت توقف: {esc(p.halt_reason)}")
        if last_cycle:
            lines.append(
                f"  • آخرین چرخه: <code>{fmt_ts(last_cycle.bar_ts, tz_mode=display_tz)}</code> "
                f"({esc(last_cycle.status)})"
            )
    return "\n".join(lines), plans


async def render_rejections_report(session: AsyncSession, limit: int = 15, *, display_tz: str = "utc") -> str:
    rows = list(
        (
            await session.execute(
                select(DecisionRecord)
                .where(
                    DecisionRecord.environment == Environment.PAPER.value,
                    DecisionRecord.outcome.in_(["rejected", "skipped"]),
                )
                .order_by(DecisionRecord.created_at.desc())
                .limit(limit)
            )
        )
        .scalars()
        .all()
    )
    if not rows:
        return "🚫 <b>گزارش دلایل رد شدن فرصت‌ها</b>\n\nدر دوره اخیر هیچ سیگنال یا سفارشی رد نشده است."

    lines = ["🚫 <b>گزارش شفاف دلایل رد شدن سیگنال‌ها و سفارش‌ها</b>\n"]
    for rec in rows:
        sym = rec.payload.get("symbol", "—")
        strat = rec.payload.get("strategy_code", rec.kind)
        lines.append(
            f"• <b>{esc(sym)}</b> (<code>{esc(strat)}</code>)\n"
            f"  علت: {reason_label(rec.reason)}\n"
            f"  زمان: <code>{fmt_ts(rec.created_at, tz_mode=display_tz)}</code>"
        )
    return "\n".join(lines)


def build_export_payload(
    trades: list[TradeEntry],
    snap: PerformanceSnapshot,
    export_format: str,
    *,
    label: str,
) -> tuple[str, bytes | None, str]:
    """Build `(summary_html, file_bytes_or_none, filename)` in CSV, JSON, or text."""
    ts_slug = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    q = esc(snap.quote_asset)
    caption = (
        f"📁 <b>خروجی معاملات ({esc(label)})</b>\n"
        f"تعداد معاملات در بازه: <code>{len(trades)}</code>\n"
        f"سرمایه فعلی (Equity): <code>{fmt_decimal(snap.current_equity)}</code> {q}\n"
        f"سود/زیان خالص کل: <code>{fmt_decimal(snap.net_pnl, signed=True)}</code> {q}"
    )

    if export_format == "text":
        lines = [caption, ""]
        if not trades:
            lines.append("در این بازه زمانی معامله‌ای ثبت نشده است.")
        for t in trades[:25]:
            pnl_s = (
                f" | PnL: {fmt_decimal(t.realized_pnl, signed=True)}" if t.realized_pnl is not None else ""
            )
            lines.append(
                f"• {fmt_ts(t.filled_at)} | {esc(t.side)} {esc(t.symbol)} | "
                f"قیمت: <code>{fmt_decimal(t.price, t.tick_size)}</code> | "
                f"حجم: <code>{fmt_decimal(t.quantity, t.qty_step)}</code> | "
                f"کارمزد: <code>{fmt_decimal(t.fee_quantity, default_places='0.0001')}</code>"
                f"{esc(pnl_s)}"
            )
        return "\n".join(lines), None, ""

    if export_format == "json":
        payload = {
            "generated_at": datetime.now(UTC).isoformat(),
            "range_label": label,
            "environment": "paper",
            "live_trading_supported": False,
            "summary": {
                "initial_balance": fmt_decimal(snap.initial_balance),
                "current_equity": fmt_decimal(snap.current_equity),
                "cash_available": fmt_decimal(snap.cash_available),
                "net_pnl": fmt_decimal(snap.net_pnl),
                "net_pnl_pct": fmt_decimal(snap.net_pnl_pct),
                "total_fees": fmt_decimal(snap.total_fees, default_places="0.00000001"),
                "win_rate_pct": fmt_decimal(snap.win_rate_pct),
                "max_drawdown_pct": fmt_decimal(snap.max_drawdown_pct),
                "quote_asset": snap.quote_asset,
            },
            "trades": [
                {
                    "fill_id": t.fill_id,
                    "client_order_id": t.client_order_id,
                    "account": t.account_name,
                    "symbol": t.symbol,
                    "side": t.side,
                    "horizon": t.horizon,
                    "strategy_code": t.strategy_code,
                    "price": fmt_decimal(t.price, t.tick_size),
                    "quantity": fmt_decimal(t.quantity, t.qty_step),
                    "notional": fmt_decimal(t.notional),
                    "fee_quantity": fmt_decimal(t.fee_quantity, default_places="0.00000001"),
                    "fee_asset": t.fee_asset,
                    "realized_pnl": (
                        fmt_decimal(t.realized_pnl, signed=False) if t.realized_pnl is not None else None
                    ),
                    "filled_at": t.filled_at.isoformat(),
                }
                for t in trades
            ],
        }
        raw = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        return caption, raw, f"cts_paper_trades_{ts_slug}.json"

    # Default: CSV
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "filled_at",
            "fill_id",
            "client_order_id",
            "account",
            "symbol",
            "side",
            "horizon",
            "strategy_code",
            "price",
            "quantity",
            "notional",
            "fee_quantity",
            "fee_asset",
            "realized_pnl",
        ]
    )
    for t in trades:
        writer.writerow(
            [
                t.filled_at.isoformat(),
                t.fill_id,
                t.client_order_id,
                t.account_name,
                t.symbol,
                t.side,
                t.horizon,
                t.strategy_code,
                fmt_decimal(t.price, t.tick_size),
                fmt_decimal(t.quantity, t.qty_step),
                fmt_decimal(t.notional),
                fmt_decimal(t.fee_quantity, default_places="0.00000001"),
                t.fee_asset,
                fmt_decimal(t.realized_pnl) if t.realized_pnl is not None else "",
            ]
        )
    return caption, buf.getvalue().encode("utf-8"), f"cts_paper_trades_{ts_slug}.csv"
