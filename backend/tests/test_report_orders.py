"""Read-only orders reports: the `instruments` join + plan attribution.

Regression guard: the recent-orders queries in `report_bot_state` and
`forensic_quick_exit` joined `ExchangeInstrument.id == Order.instrument_id`,
but `Order.instrument_id` is a foreign key to `instruments` — the join never
matched, so the sections always rendered empty and `plan_id` (the per-order
attribution stamped by the exit-ownership fix) could never be displayed.

These tests seed orders three ways — plan present, dangling plan_id (no FK
by design) and legacy plan_id=None — and assert the join returns rows with
the instrument symbol plus a readable plan name/id in the rendered report.
Reporting-only: no trading logic, guards or calibration code is touched.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.core.constants import Environment, PlanStatus
from app.models.live import PaperPlan
from app.models.portfolio import PortfolioPolicy
from app.models.simulation import Fill, Order
from scripts import forensic_quick_exit, report_bot_state
from tests import factories


async def _seed_plan_bundle(db):
    owner = await factories.user(db, f"orders-{uuid.uuid4().hex[:6]}@example.test")
    account = await factories.account(db, owner, environment=Environment.PAPER.value)
    instrument = await factories.instrument(db, account)
    policy = PortfolioPolicy(user_id=owner.id, name=f"ord-pol-{uuid.uuid4().hex[:6]}")
    db.add(policy)
    await db.flush()
    plan = PaperPlan(
        user_id=owner.id,
        account_id=account.id,
        policy_id=policy.id,
        name="z25-mid",
        timeframe="1h",
        hypothesis="orders-report join test",
        stop_loss_pct=Decimal("3"),
        risk_per_trade_pct=Decimal("1"),
        status=PlanStatus.RUNNING.value,
    )
    db.add(plan)
    await db.flush()
    return owner, account, instrument, plan


def _order(account, instrument, *, cid: str, plan_id, created_at: datetime | None = None) -> Order:
    row = Order(
        account_id=account.id,
        instrument_id=instrument.id,
        environment=Environment.PAPER.value,
        client_order_id=cid,
        side="buy",
        order_type="market",
        quantity=Decimal("1"),
        status="filled",
        filled_quantity=Decimal("1"),
        avg_fill_price=Decimal("1.016"),
        plan_id=plan_id,
    )
    if created_at is not None:
        row.created_at = created_at
    return row


@pytest.mark.asyncio
async def test_recent_orders_join_instruments_and_plan_names(test_engine) -> None:
    """The join must return rows (it used to match nothing) with symbol+plan."""
    factory = async_sessionmaker(test_engine, expire_on_commit=False)
    async with factory() as session:
        async with session.begin():
            _owner, account, instrument, plan = await _seed_plan_bundle(session)
            session.add(_order(account, instrument, cid="pp-owned", plan_id=plan.id))
            session.add(_order(account, instrument, cid="pp-legacy", plan_id=None))
            # plan_id without a matching plan row: no FK by design, the
            # report must fall back to the raw id instead of crashing.
            session.add(_order(account, instrument, cid="pp-dangling", plan_id=uuid.uuid4()))
            await session.flush()

            since = datetime.now(UTC) - timedelta(hours=48)
            rows = await report_bot_state.fetch_recent_orders(session, since)

            assert len(rows) == 3, "instruments join returned no rows"
            by_cid = {o.client_order_id: (symbol, name) for o, symbol, name in rows}
            assert by_cid["pp-owned"] == ("BTC/USDT", "z25-mid")
            assert by_cid["pp-legacy"] == ("BTC/USDT", None)
            assert by_cid["pp-dangling"] == ("BTC/USDT", None)
            # plan_id itself survives the round-trip (attribution intact)
            owned = next(o for o, _, _ in rows if o.client_order_id == "pp-owned")
            assert owned.plan_id == plan.id


@pytest.mark.asyncio
async def test_recent_orders_render_shows_plan_attribution(test_engine) -> None:
    """The report renders plan name+id, raw id for dangling, '-' for legacy."""
    factory = async_sessionmaker(test_engine, expire_on_commit=False)
    async with factory() as session:
        async with session.begin():
            _owner, account, instrument, plan = await _seed_plan_bundle(session)
            dangling_id = uuid.uuid4()
            session.add(_order(account, instrument, cid="pp-owned", plan_id=plan.id))
            session.add(_order(account, instrument, cid="pp-dangling", plan_id=dangling_id))
            session.add(_order(account, instrument, cid="pp-legacy", plan_id=None))
            await session.flush()

            since = datetime.now(UTC) - timedelta(hours=48)
            rows = await report_bot_state.fetch_recent_orders(session, since)
            data = {
                "now": datetime.now(UTC),
                "plans": [],
                "cycles": [],
                "decisions": [],
                "recent_decisions": [],
                "orders": [],
                "recent_orders": rows,
                "fills": [],
                "probes": [],
            }
            text = report_bot_state.render(data)

            assert f"plan=z25-mid ({str(plan.id)[:8]})" in text
            assert f"plan={str(dangling_id)[:8]}" in text
            assert "plan=-" in text


@pytest.mark.asyncio
async def test_bot_state_collect_orders_end_to_end(test_engine) -> None:
    """Full `_collect()` (the workflow's entrypoint) reports orders with plans."""
    factory = async_sessionmaker(test_engine, expire_on_commit=False)
    async with factory() as session:
        async with session.begin():
            _owner, account, instrument, plan = await _seed_plan_bundle(session)
            session.add(_order(account, instrument, cid="pp-owned", plan_id=plan.id))
            session.add(_order(account, instrument, cid="pp-legacy", plan_id=None))
            await session.flush()

    data = await report_bot_state._collect()

    recent = {o.client_order_id: (symbol, name) for o, symbol, name in data["recent_orders"]}
    assert recent["pp-owned"] == ("BTC/USDT", "z25-mid")
    assert recent["pp-legacy"] == ("BTC/USDT", None)
    # the aggregate orders table (worked before) still counts the same rows
    assert ("filled", "buy", 2) in [tuple(row) for row in data["orders"]]
    text = report_bot_state.render(data)
    assert "plan=z25-mid" in text


@pytest.mark.asyncio
async def test_forensic_orders_join_symbol_and_plan(test_engine, monkeypatch) -> None:
    """Both forensic order queries (by-cid and by-window) use the instruments
    join and carry the plan name through to the rendered markdown."""
    # `_collect()` builds its own engine from this env var; pin it to the
    # test database regardless of what the outer environment provides.
    monkeypatch.setenv("CTS_DATABASE_URL", test_engine.url.render_as_string(hide_password=False))
    factory = async_sessionmaker(test_engine, expire_on_commit=False)
    async with factory() as session:
        async with session.begin():
            _owner, account, instrument, plan = await _seed_plan_bundle(session)
            instrument.symbol = "ATOM/USDT"  # the window query filters on it
            await session.flush()

            # cid path: outside the fixed incident window on purpose
            by_cid = _order(
                account,
                instrument,
                cid=forensic_quick_exit.BUY_CID,
                plan_id=plan.id,
                created_at=forensic_quick_exit.WINDOW_START - timedelta(minutes=30),
            )
            session.add(by_cid)
            # window path: inside 18:00-18:10 UTC, cid unknown to the replay
            session.add(
                _order(
                    account,
                    instrument,
                    cid="pp-window-probe",
                    plan_id=plan.id,
                    created_at=forensic_quick_exit.WINDOW_START + timedelta(minutes=5),
                )
            )
            await session.flush()
            session.add(
                Fill(
                    order_id=by_cid.id,
                    quantity=Decimal("1"),
                    price=Decimal("1.016"),
                    fee_asset="USDT",
                    fee_quantity=Decimal("0"),
                    filled_at=forensic_quick_exit.WINDOW_START - timedelta(minutes=29),
                )
            )
            await session.flush()

    data = await forensic_quick_exit._collect()

    orders = {row["cid"]: row for row in data["orders"]}
    assert forensic_quick_exit.BUY_CID in orders, "by-cid query returned no rows"
    assert "pp-window-probe" in orders, "by-window query returned no rows"
    assert orders[forensic_quick_exit.BUY_CID]["symbol"] == "ATOM/USDT"
    assert orders[forensic_quick_exit.BUY_CID]["plan"] == "z25-mid"
    assert orders[forensic_quick_exit.BUY_CID]["known"] is True
    assert orders["pp-window-probe"]["symbol"] == "ATOM/USDT"
    assert orders["pp-window-probe"]["plan"] == "z25-mid"
    assert orders["pp-window-probe"]["known"] is False
    # fills follow the fixed order ids (they used to be empty as well)
    assert [f["cid"] for f in data["fills"]] == [forensic_quick_exit.BUY_CID]

    markdown = forensic_quick_exit._render(data)
    assert "| plan |" in markdown
    assert "z25-mid" in markdown
