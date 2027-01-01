"""update_portfolio_policy: owner-approved gate changes must stick."""

from __future__ import annotations

from decimal import Decimal

from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.models.portfolio import PortfolioPolicy
from scripts.update_portfolio_policy import _run
from tests import factories


async def test_run_patches_active_policy(test_engine) -> None:
    factory = async_sessionmaker(test_engine, expire_on_commit=False)
    async with factory() as session:
        owner = await factories.user(session)
        policy = PortfolioPolicy(
            user_id=owner.id,
            name=f"pol-{owner.id.hex[:6]}",
            min_trade_count=20,
            min_net_edge_bps=Decimal("10"),
        )
        session.add(policy)
        await session.commit()
        policy_id = policy.id

    rc = await _run(5, Decimal("0"))
    assert rc == 0

    async with factory() as session:
        row = (
            await session.execute(select(PortfolioPolicy).where(PortfolioPolicy.id == policy_id))
        ).scalar_one()
        assert row.min_trade_count == 5
        assert row.min_net_edge_bps == Decimal("0")


async def test_run_tightens_back_to_coded_defaults(test_engine) -> None:
    """The loss-driven tightening: 5/0 back to 20 trades / +10 bps net."""
    factory = async_sessionmaker(test_engine, expire_on_commit=False)
    async with factory() as session:
        owner = await factories.user(session)
        policy = PortfolioPolicy(
            user_id=owner.id,
            name=f"pol-{owner.id.hex[:6]}",
            min_trade_count=5,
            min_net_edge_bps=Decimal("0"),
        )
        session.add(policy)
        await session.commit()
        policy_id = policy.id

    rc = await _run(20, Decimal("10"))
    assert rc == 0

    async with factory() as session:
        row = (
            await session.execute(select(PortfolioPolicy).where(PortfolioPolicy.id == policy_id))
        ).scalar_one()
        assert row.min_trade_count == 20
        assert row.min_net_edge_bps == Decimal("10")
