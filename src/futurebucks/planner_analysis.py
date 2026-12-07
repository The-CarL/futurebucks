"""Net-worth projections and matched comparisons for the local planner."""

from collections import Counter
from collections.abc import Callable
import math
from statistics import median
from typing import Annotated, Literal

from pydantic import BaseModel, Field, field_validator

from futurebucks.models import (
    Distribution,
    MarketStress,
    MonteCarloConfig,
    MonteCarloLoanYear,
    MonteCarloResult,
    PurchaseFundingFailure,
    Scenario,
    ScenarioConfigModel,
    SimulationResult,
)
from futurebucks.monte_carlo import run_monte_carlo
from futurebucks.planner_health import HealthAccumulator, ProjectionHealth


class AssetReturnChange(ScenarioConfigModel):
    kind: Literal["asset_return"] = "asset_return"
    asset_name: str = Field(min_length=1)
    mean: float = Field(gt=-1, description="Alternative average annual return as a decimal.")


class EquityDelay(ScenarioConfigModel):
    kind: Literal["equity_delay"] = "equity_delay"
    event_indices: list[Annotated[int, Field(ge=0, strict=True)]] = Field(min_length=1)
    years: int = Field(ge=1, strict=True)

    @field_validator("event_indices")
    @classmethod
    def unique_indices(cls, indices: list[int]) -> list[int]:
        if len(set(indices)) != len(indices):
            raise ValueError("Choose each payout only once.")
        return indices


AssumptionChange = Annotated[AssetReturnChange | EquityDelay, Field(discriminator="kind")]


class PercentileBand(BaseModel):
    p10: float
    p50: float
    p90: float


class ProjectionYear(BaseModel):
    year: int
    nominal: PercentileBand | None
    real: PercentileBand | None
    shortfall_paths: int = Field(description="Full-horizon completers with a spending shortfall by this year.")
    stopped_this_year: int = Field(description="Attempted paths first stopped by a purchase in this year.")


class SimulationAssumptions(BaseModel):
    market_correlation: float
    fallback_market_volatility: float
    conservative: bool
    inflation: dict[str, Distribution]
    returns: dict[str, Distribution]
    exposed_accounts: list[str]
    market_stress: MarketStress | None

    @classmethod
    def from_scenario(cls, scenario: Scenario) -> "SimulationAssumptions":
        settings = scenario.assumptions
        return cls(
            market_correlation=settings.asset_return_correlation,
            fallback_market_volatility=settings.market_return_stddev,
            conservative=settings.use_conservative_defaults,
            inflation={category: settings.get_inflation_rate(category)
                       for category in ("general", "healthcare", "education", "housing")},
            returns={a.name: a.expected_return for a in scenario.assets},
            exposed_accounts=[a.name for a in scenario.assets if a.has_market_exposure],
            market_stress=settings.market_stress,
        )


class ShortfallRisk(BaseModel):
    affected: int
    first_year: int | None
    median_first_year: float | None
    median_peak_debt_nominal: float | None
    median_peak_debt_real: float | None
    assumptions: SimulationAssumptions


class PlanProjection(BaseModel):
    attempted: int
    completed: int
    stopped: int
    years: list[ProjectionYear]
    funding_findings: list[PurchaseFundingFailure]
    gap_loan_history: dict[str, list[MonteCarloLoanYear]]
    health: ProjectionHealth | None = None
    risk: ShortfallRisk | None = None


class PlannerResult(BaseModel):
    seed: int
    base_year: int
    baseline: PlanProjection
    comparison: PlanProjection | None


def liquidity_events(scenario: Scenario) -> list[int]:
    """Payouts the runner can explicitly select; the scenario has no dedicated RSU type."""
    return [
        index for index, event in enumerate(scenario.life_events)
        if event.type == "windfall" and float(event.details.get("amount", 0)) > 0
    ]


def comparison_scenario(scenario: Scenario, change: AssumptionChange) -> Scenario:
    """Copy only validated changes. Keep sampling dimensions and event order identical."""
    alternative = scenario.model_copy(deep=True)
    if isinstance(change, EquityDelay):
        allowed = set(liquidity_events(scenario))
        for index in change.event_indices:
            if index not in allowed:
                raise ValueError(f"Event {index} must identify a positive windfall in this scenario.")
            event = alternative.life_events[index]
            event.details["liquidity_year"] = int(event.details.get("liquidity_year", event.year)) + change.years
        return alternative

    asset = next((item for item in alternative.assets if item.name == change.asset_name), None)
    if asset is None:
        raise ValueError(f"Unknown asset {change.asset_name!r}.")
    original = asset.expected_return
    # When a lognormal mean becomes non-positive the sampler uses a constant
    # and consumes no random draws. Crossing that boundary would unpair paths.
    adjustment = 0.01 if scenario.assumptions.use_conservative_defaults else 0.0
    if original.type == "lognormal" and min(original.mean, change.mean) <= adjustment:
        raise ValueError("Paired lognormal returns require positive effective means in both runs.")
    values = original.model_dump()
    values["mean"] = change.mean
    if original.type == "uniform":
        # Explicit bounds take precedence over the mean in the sampler.
        # Translate both ends (including any implicit end) by the same delta.
        delta = change.mean - original.mean
        if original.min is not None:
            values["min"] = original.min + delta
        if original.max is not None:
            values["max"] = original.max + delta
    asset.expected_return = Distribution.model_validate(values)
    return alternative


def _projection(scenario: Scenario, result: MonteCarloResult, health: ProjectionHealth) -> PlanProjection:
    findings = sorted(
        result.purchase_funding_failures + result.resolved_purchase_findings,
        key=lambda item: (item.year, item.month, item.event_index, item.action),
    )
    stops: Counter[int] = Counter()
    for finding in result.purchase_funding_failures:
        stops[finding.year] += finding.path_count
    snapshots = {point.year: point for point in result.snapshots}
    years = []
    cumulative_shortfalls = 0
    for year in range(scenario.start_year, scenario.start_year + scenario.simulation_years + 1):
        point = snapshots.get(year)
        nominal = real = None
        if point is not None:
            nominal = PercentileBand(p10=point.net_worth_p10, p50=point.net_worth_p50, p90=point.net_worth_p90)
            ranks = point.start_year_net_worth_percentiles
            if ranks is not None:
                real = PercentileBand(p10=ranks[10], p50=ranks[50], p90=ranks[90])
            cumulative_shortfalls += point.first_shortfall_paths
        years.append(ProjectionYear(
            year=year, nominal=nominal, real=real, shortfall_paths=cumulative_shortfalls,
            stopped_this_year=stops[year],
        ))
    return PlanProjection(
        attempted=result.num_simulations, completed=result.completed_paths,
        stopped=result.num_simulations - result.completed_paths, years=years, funding_findings=findings,
        gap_loan_history=result.gap_loan_history, health=health,
    )


def run_planner_analysis(
    scenario: Scenario,
    paths: int,
    seed: int,
    comparison: AssumptionChange | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> PlannerResult:
    """Run each arm on the same seed sequence; bands use each arm's completed cohort."""
    if seed < 0:
        raise ValueError("The simulation seed must be non-negative.")
    config = MonteCarloConfig(num_simulations=paths, seed=seed, percentiles=[10, 50, 90])
    alternate = comparison_scenario(scenario, comparison) if comparison is not None else None
    total = paths * (2 if alternate is not None else 1)

    def evaluate(arm: Scenario, offset: int) -> PlanProjection:
        def progress(done: int, arm_total: int) -> None:
            if progress_callback is not None:
                progress_callback(offset + done, total)

        totals = HealthAccumulator(arm)
        first_years: list[int] = []
        real_peaks: list[float] = []

        def record(path: SimulationResult) -> None:
            totals.record(path)
            if not path.lifetime_solvency:
                affected = [point for point in path.snapshots if point.shortfall_debt > 0]
                first_years.append(affected[0].year)
                if all(point.price_index > 0 and math.isfinite(point.shortfall_debt / point.price_index)
                       for point in affected):
                    real_peaks.append(max(point.shortfall_debt / point.price_index for point in affected))

        result = run_monte_carlo(
            arm, config, progress_callback=progress if progress_callback is not None else None,
            include_start_year_dollars=True, on_completed_path=record,
        )
        projection = _projection(arm, result, totals.monte_carlo_health(result))
        projection.risk = ShortfallRisk(
            affected=result.shortfall_paths, first_year=min(first_years, default=None),
            median_first_year=median(first_years) if first_years else None,
            median_peak_debt_nominal=result.median_peak_shortfall_among_affected,
            median_peak_debt_real=median(real_peaks) if real_peaks and len(real_peaks) == len(first_years) else None,
            assumptions=SimulationAssumptions.from_scenario(arm),
        )
        return projection

    return PlannerResult(
        seed=seed, base_year=scenario.start_year, baseline=evaluate(scenario, 0),
        comparison=evaluate(alternate, paths) if alternate is not None else None,
    )
