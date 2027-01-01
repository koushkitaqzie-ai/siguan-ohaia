from decimal import Decimal
from uuid import uuid4

from sqlalchemy import select

from app.bot.reporter import HORIZON_PROBES
from app.core.constants import PlanStatus
from app.models.bot import WatchlistItem
from app.models.feed import ExchangeInstrument
from app.models.live import PaperPlan, PaperPlanLeg
from app.models.market import MarketDataset
from app.models.portfolio import PortfolioPolicy
from app.models.simulation import SimulationAccount
from app.services import strategies
from scripts import provision_paper_plan
from tests import factories


async def _seed(db) -> None:
    owner = await factories.user(db, f"prov-{uuid4().hex[:6]}@example.test")
    await factories.account(db, owner, environment="paper")
    exchange_instrument = ExchangeInstrument(
        exchange_code="binance",
        symbol_internal="BTC/USDT",
        symbol_external=f"BTCUSDT-{uuid4().hex[:6]}",
        base_asset="BTC",
        quote_asset="USDT",
        tick_size=Decimal("0.01"),
        qty_step=Decimal("0.00001"),
        min_qty=Decimal("0.00001"),
        min_notional=Decimal("5"),
        is_tradable=True,
    )
    db.add(exchange_instrument)
    await db.flush()
    dataset = await factories.dataset_with_bars(db, owner, count=80)
    dataset.instrument_id = exchange_instrument.id
    db.add(
        WatchlistItem(
            symbol="BTC/USDT",
            base_asset="BTC",
            quote_asset="USDT",
            exchange_code="binance",
        )
    )
    await db.commit()


async def test_provision_creates_five_running_plans(db) -> None:
    await _seed(db)

    lines = await provision_paper_plan.provision(db)
    assert any("created" in line for line in lines)

    plans = list((await db.execute(select(PaperPlan))).scalars())
    assert len(plans) == 5
    assert {plan.name for plan in plans} == {
        "z25-ultra-short",
        "z25-short",
        "z25-mid",
        "z25-long",
        "rsi-momentum",
    }
    for plan in plans:
        assert plan.status == PlanStatus.RUNNING.value
        assert plan.stop_loss_pct == Decimal("3")
        assert plan.risk_per_trade_pct == Decimal("1")
        assert plan.timeframe == "1h"

    # one BTC leg per plan with the data-picked params
    legs = list((await db.execute(select(PaperPlanLeg))).scalars())
    assert len(legs) == 5
    # two plans share the mid horizon (z25-mid + rsi-momentum): key by name
    name_of = {plan.id: plan.name for plan in plans}
    by_name = {name_of[leg.plan_id]: leg for leg in legs}
    assert by_name["z25-ultra-short"].params["enter_z"] == "-2.5"
    assert by_name["z25-ultra-short"].params["period"] == 12
    assert by_name["z25-short"].params["enter_z"] == "-3.0"
    assert by_name["z25-short"].params["period"] == 30
    assert by_name["z25-mid"].params == dict(HORIZON_PROBES["mid"][1])
    # both mid-horizon plans ride the regime gate (trend entries only in TREND_UP)
    assert by_name["z25-mid"].params["regime_gate"] is True
    assert by_name["rsi-momentum"].params["regime_gate"] is True
    assert by_name["z25-long"].params == dict(HORIZON_PROBES["long"][1])
    # momentum: sweep-picked overrides on top of the strategy defaults
    assert by_name["rsi-momentum"].params["rsi_period"] == 7
    assert by_name["rsi-momentum"].params["sell_level"] == 75
    assert by_name["rsi-momentum"].params["adx_min"] == 20

    # policy was auto-created
    policies = list((await db.execute(select(PortfolioPolicy))).scalars())
    assert len(policies) == 1


async def test_provision_is_idempotent(db) -> None:
    await _seed(db)
    await provision_paper_plan.provision(db)

    second_lines = await provision_paper_plan.provision(db)
    assert any("existing" in line for line in second_lines)
    assert all("+0" in line for line in second_lines if line.startswith("- **"))

    plans = list((await db.execute(select(PaperPlan))).scalars())
    legs = list((await db.execute(select(PaperPlanLeg))).scalars())
    assert len(plans) == 5
    assert len(legs) == 5


def test_plan_specs_build_and_anchor_to_reporter_probes() -> None:
    assert [spec["name"] for spec in provision_paper_plan.PLAN_SPECS] == [
        "z25-ultra-short",
        "z25-short",
        "z25-mid",
        "z25-long",
        "rsi-momentum",
    ]
    for spec in provision_paper_plan.PLAN_SPECS:
        if spec["code"] == "rsi_pullback":
            # momentum anchors to the strategy catalogue instead (mid horizon)
            defaults = next(
                entry["defaults"] for entry in strategies.catalogue() if entry["code"] == "rsi_pullback"
            )
            # catalogue defaults, plus the explicit regime_gate switch
            assert set(spec["params"]) == set(defaults) | {"regime_gate"}
        else:
            probe_code, probe_params = HORIZON_PROBES[spec["horizon"]]
            assert spec["code"] == probe_code
            # every probe key survives; overrides may only re-value, not drop
            assert set(spec["params"]) == set(probe_params)
        strategy = strategies.build(spec["code"], provision_paper_plan.LEG_VERSION, spec["params"])
        assert strategy.warmup() >= 1
    # the z25 overrides are the data-picked thresholds (Issue #14)
    ultra, short = provision_paper_plan.PLAN_SPECS[0], provision_paper_plan.PLAN_SPECS[1]
    assert ultra["params"]["enter_z"] == "-2.5"
    assert short["params"]["enter_z"] == "-3.0"


async def test_provision_relabels_never_traded_account_to_dataset_exchange(db) -> None:
    """The feed switched to kraken (#8); a pre-switch binance account with
    zero orders must be relabeled so kraken datasets can be used."""
    await _seed(db)
    # flip the seeded dataset/instrument/watchlist to kraken (account stays binance)
    dataset = (await db.execute(select(MarketDataset))).scalars().one()
    dataset.exchange_code = "kraken"
    exchange_instrument = (await db.execute(select(ExchangeInstrument))).scalars().one()
    exchange_instrument.exchange_code = "kraken"
    watch = (await db.execute(select(WatchlistItem))).scalars().one()
    watch.exchange_code = "kraken"
    await db.commit()

    lines = await provision_paper_plan.provision(db)

    assert any("relabeled" in line for line in lines)
    account = (await db.execute(select(SimulationAccount))).scalars().one()
    assert account.exchange_code == "kraken"
    plans = list((await db.execute(select(PaperPlan))).scalars())
    assert len(plans) == 5
