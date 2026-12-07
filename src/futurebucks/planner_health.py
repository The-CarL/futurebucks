"""Financial health measures from the same annual ledgers used by the simulator."""

from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from futurebucks.models import MonteCarloResult, Scenario, SimulationResult
from futurebucks.simulation import RETIREMENT_ACCOUNT_TYPES


class TimelineEvent(BaseModel):
    year: int
    month: int | None
    kind: Literal["retirement", "retirement_event", "social_security", "income_change",
                  "expense_change", "windfall", "liquidity", "asset_purchase", "child"]
    label: str
    probability: float = Field(ge=0, le=1, description="Configured event probability.")


class HealthAmounts(BaseModel):
    withdrawals: float = Field(description="Gross account withdrawals, including required distributions and HSA draws.")
    retirement_withdrawals: float = Field(description="Portion of withdrawals from retirement accounts and HSAs.")
    required_distributions: float = Field(description="Required distributions already included in retirement withdrawals.")
    fire_capital: float = Field(description="Post-tax eligible investable capital.")
    fire_target: float = Field(description="25× the annual FIRE spending reference; staged-access rules also apply.")
    bridge_capital: float = Field(description="Accessible capital after estimated liquidation taxes and shortfall debt.")
    income: float = Field(description="Gross household cash income, excluding required distributions and direct asset deposits.")
    spending: float = Field(description="Cash expenses including debt service. Taxes are shown separately.")
    taxes: float
    withdrawals_by_account: dict[str, float] | None = Field(
        default=None, description="Gross withdrawals by account on the deterministic projection."
    )


class HealthYear(BaseModel):
    year: int
    nominal: HealthAmounts | None
    real: HealthAmounts | None
    drawing_paths: int | None = Field(default=None, ge=0, description="Completed paths with a positive gross portfolio withdrawal in this year.")


class ProjectionHealth(BaseModel):
    events: list[TimelineEvent]
    years: list[HealthYear] = Field(description="Actual values for one deterministic projection or means across completed simulation paths.")
    primary_name: str
    primary_birth_year: int
    primary_retirement_year: int = Field(description="Year the primary person reaches their configured target retirement age.")
    lifetime_year: int = Field(description="Last modeled life-expectancy year across all household members.")
    projection_end_year: int = Field(description="Last year covered by this run, including any horizon override.")
    fire_year: int | None = Field(description="First pass of the bridge and 4% screen, or median first-pass year among paths that reached it.")
    fire_reached_paths: int
    fire_by_retirement_paths: int | None = Field(description="Completers that first passed by the primary target retirement year, when covered.")
    first_draw_year: int | None = Field(default=None, description="First withdrawal year, or median first withdrawal year among completed paths that ever drew.")
    drawing_paths: int | None = Field(default=None, ge=0, description="Completed paths that made a positive gross portfolio withdrawal at least once.")
    funded_paths: int = Field(description="Attempts completing the full horizon without unfunded spending.")
    completed: int
    attempted: int


def _timeline(scenario: Scenario) -> list[TimelineEvent]:
    events = []
    for person in [scenario.person, *scenario.household_members]:
        if person.retirement_age <= person.life_expectancy:
            events.append(TimelineEvent(
                year=person.birth_year + person.retirement_age, month=None, kind="retirement",
                label=f"{person.name} reaches retirement age {person.retirement_age}", probability=1,
            ))
        if person.social_security_annual_benefit > 0 and person.social_security_start_age <= person.life_expectancy:
            events.append(TimelineEvent(
                year=person.birth_year + person.social_security_start_age, month=None, kind="social_security",
                label=f"{person.name} starts Social Security", probability=1,
            ))

    for event in scenario.life_events:
        if event.probability <= 0:
            continue
        label = event.name
        if event.type == "retirement":
            owner = event.details.get("owner")
            scope = f"{owner}’s active earned income" if owner else "active household earned income"
            label = f"{event.name} · ends {scope}"
        events.append(TimelineEvent(
            year=event.year, month=event.month, kind="retirement_event" if event.type == "retirement" else event.type,
            label=label, probability=event.probability,
        ))
        if event.type == "windfall":
            liquidity_year = int(event.details.get("liquidity_year", event.year))
            if liquidity_year != event.year:
                events.append(TimelineEvent(
                    year=liquidity_year, month=1, kind="liquidity",
                    label=f"{event.name} · liquidity", probability=event.probability,
                ))
    last = scenario.start_year + scenario.simulation_years
    return sorted((e for e in events if scenario.start_year <= e.year <= last),
                  key=lambda e: (e.year, e.month or 0, e.label))


# Columns in the streaming totals. Keep the labels explicit, independent of JSON field order.
_MEASURES = ("withdrawals", "retirement_withdrawals", "required_distributions", "fire_capital",
             "fire_target", "bridge_capital", "income", "spending", "taxes")


class HealthAccumulator:
    """Store annual totals, keeping memory proportional to years rather than path count."""

    def __init__(self, scenario: Scenario):
        self.scenario = scenario
        self.retirement_accounts = {asset.name for asset in scenario.assets if asset.type in RETIREMENT_ACCOUNT_TYPES}
        shape = (scenario.simulation_years + 1, len(_MEASURES))
        self.nominal = np.zeros(shape)
        self.real = np.zeros(shape)
        self.annual_draws = np.zeros(shape[0], dtype=np.int64)
        self.first_draws = np.zeros(shape[0], dtype=np.int64)
        self.completed = 0

    def record(self, path: SimulationResult) -> None:
        rows = []
        prices = []
        for snap in path.snapshots:
            ledger = snap.ledger
            if ledger is None or snap.fire_capital_target is None:
                raise ValueError("The financial health projection requires the annual ledger and FIRE spending reference.")
            pension_draw = sum(amount for name, amount in ledger.withdrawals_by_account.items()
                               if name in self.retirement_accounts)
            rows.append((snap.assets_sold, pension_draw, sum(ledger.required_distributions.values()),
                         snap.fire_net_worth, snap.fire_capital_target, snap.post_tax_accessible_net_worth,
                         ledger.income, snap.total_expenses, snap.total_tax))
            prices.append(snap.price_index)
        amounts = np.asarray(rows)
        drew = amounts[:, _MEASURES.index("withdrawals")] > 0
        self.annual_draws += drew
        if drew.any():
            self.first_draws[drew.argmax()] += 1
        price_index = np.asarray(prices)
        valid = np.isfinite(price_index) & (price_index > 0)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            self.nominal += amounts
            self.real += amounts / np.where(valid, price_index, np.nan)[:, None]
        self.completed += 1

    def _years(self, deterministic: SimulationResult | None = None) -> list[HealthYear]:
        if self.completed == 0:
            return []
        years = []
        for idx in range(len(self.nominal)):
            nominal = self._amounts(self.nominal[idx])
            real = self._amounts(self.real[idx])
            if deterministic is not None:
                point = deterministic.snapshots[idx]
                assert point.ledger is not None
                withdrawals = point.ledger.withdrawals_by_account
                if nominal is not None:
                    nominal.withdrawals_by_account = dict(withdrawals)
                if real is not None:
                    real.withdrawals_by_account = {name: value / point.price_index for name, value in withdrawals.items()}
            years.append(HealthYear(year=self.scenario.start_year + idx, nominal=nominal, real=real,
                                    drawing_paths=int(self.annual_draws[idx])))
        return years

    def _amounts(self, values: np.ndarray) -> HealthAmounts | None:
        if not np.isfinite(values).all():
            return None
        return HealthAmounts.model_validate(dict(zip(_MEASURES, values / self.completed, strict=True)))

    def finish(self, *, attempted: int, funded: int, first_fire_year: int | None,
               reached: int, by_retirement: int | None, path: SimulationResult | None = None) -> ProjectionHealth:
        person = self.scenario.person
        drawing_paths = int(self.first_draws.sum())
        first_draw_year = None
        if drawing_paths:
            # Locate the two central order statistics in the histogram. Use the same
            # whole-year convention as the FIRE milestone for even-sized cohorts.
            ranks = [(drawing_paths + 1) // 2, drawing_paths // 2 + 1]
            central = np.searchsorted(np.cumsum(self.first_draws), ranks)
            first_draw_year = self.scenario.start_year + int(central.sum() // 2)
        return ProjectionHealth(
            years=self._years(path), events=_timeline(self.scenario),
            primary_name=person.name, primary_birth_year=person.birth_year,
            primary_retirement_year=person.birth_year + person.retirement_age,
            lifetime_year=max(member.birth_year + member.life_expectancy
                              for member in [person, *self.scenario.household_members]),
            projection_end_year=self.scenario.start_year + self.scenario.simulation_years,
            fire_year=first_fire_year, fire_reached_paths=reached, fire_by_retirement_paths=by_retirement,
            first_draw_year=first_draw_year, drawing_paths=drawing_paths,
            funded_paths=funded, completed=self.completed, attempted=attempted,
        )

    def monte_carlo_health(self, result: MonteCarloResult) -> ProjectionHealth:
        assert self.completed == result.completed_paths
        fire = next((milestone for milestone in result.milestone_probabilities if milestone.milestone == "fire_number"), None)
        return self.finish(
            attempted=result.num_simulations,
            funded=round(result.lifetime_solvency_probability * result.num_simulations),
            first_fire_year=fire.median_year if fire else None,
            reached=round(fire.probability * self.completed) if fire else 0,
            by_retirement=(round(fire.probability_by_target * self.completed)
                           if fire and fire.probability_by_target is not None else None),
        )


def deterministic_health(scenario: Scenario, result: SimulationResult | None) -> ProjectionHealth:
    totals = HealthAccumulator(scenario)
    if result is not None:
        totals.record(result)
    first = result.milestones.get("fire_number") if result is not None else None
    target = scenario.person.birth_year + scenario.person.retirement_age
    covered = scenario.start_year <= target <= scenario.start_year + scenario.simulation_years
    return totals.finish(
        attempted=1, funded=int(result is not None and result.lifetime_solvency), first_fire_year=first,
        reached=int(first is not None), by_retirement=int(first is not None and first <= target) if covered and result else None,
        path=result,
    )
