"""Monte Carlo simulation engine for financial projections."""

from array import array
from collections import defaultdict
from dataclasses import dataclass, field
import math
import secrets
from typing import Callable

import numpy as np

from futurebucks.models import (
    Scenario,
    MonteCarloConfig,
    MonteCarloResult,
    MonteCarloSnapshot,
    MonteCarloLoanYear,
    LoanYear,
    MilestoneProbability,
    PurchaseFundingFailure,
    PurchaseFinding,
    SimulationResult,
    IncomeSource,
    LifeEvent,
    Distribution,
)
from futurebucks.simulation import UnderfundedPurchase, run_simulation


_AGGREGATED_MILESTONE_NAMES = (
    "net_worth_1m",
    "net_worth_2m",
    "net_worth_5m",
    "net_worth_10m",
    "net_worth_20m",
    "net_worth_50m",
    "fire_number",
)


# Each event index is stable across stochastic paths, including paths in which other events are skipped.
PurchaseKey = tuple[int, str, int, int, str, str | None, float]
PurchaseAmounts = tuple[float, float, float]  # Cash required, cash available, funding gap


def _summarize_purchases(observations: dict[PurchaseKey, list[PurchaseAmounts]]) -> list[PurchaseFundingFailure]:
    summaries = []
    for (index, name, year, month, action, loan, cost), amounts in observations.items():
        required, available, gap = np.median(amounts, axis=0)
        summaries.append(PurchaseFundingFailure(
            event_index=index, event_name=name, year=year, month=month,
            cost=cost, required=float(required), available=float(available), action=action, loan_name=loan,
            median_funding_gap=float(gap), path_count=len(amounts),
        ))
    return sorted(summaries, key=lambda item: (item.year, item.month, item.event_index))


@dataclass(slots=True)
class _LoanYearTotals:
    # Keep only positive observations needed for exact conditional medians.
    # Paths without a loan contribute zero to the full-cohort means.
    originations: array = field(default_factory=lambda: array("d"))
    balances: array = field(default_factory=lambda: array("d"))
    principal_paid: float = 0.0
    interest_paid: float = 0.0

    def record(self, activity: LoanYear) -> None:
        if activity.borrowed > 0:
            self.originations.append(activity.borrowed)
        if activity.closing_balance > 0:
            self.balances.append(activity.closing_balance)
        self.principal_paid += activity.principal_paid
        self.interest_paid += activity.interest_paid

    def summarize(self, year: int, completed: int) -> MonteCarloLoanYear:
        return MonteCarloLoanYear(
            year=year, originated_paths=len(self.originations),
            median_new_principal=float(np.median(self.originations)) if self.originations else None,
            paths_with_closing_balance=len(self.balances),
            share_with_closing_balance=len(self.balances) / completed,
            median_balance_among_outstanding=float(np.median(self.balances)) if self.balances else None,
            mean_closing_balance=sum(self.balances) / completed,
            mean_principal_paid=self.principal_paid / completed,
            mean_interest_paid=self.interest_paid / completed,
        )


@dataclass(slots=True)
class _CompactMonteCarloResults:
    """Numeric path data retained while Monte Carlo simulations are aggregated."""

    years: np.ndarray
    ages: np.ndarray
    net_worths: np.ndarray
    start_year_net_worths: np.ndarray | None
    gross_incomes: np.ndarray
    total_expenses: np.ndarray
    savings: np.ndarray
    shortfall_debts: np.ndarray
    lifetime_solvency: np.ndarray
    milestone_years: dict[str, np.ndarray]
    resolved_purchases: dict[PurchaseKey, list[PurchaseAmounts]]
    gap_loan_activity: dict[tuple[str, int], _LoanYearTotals]

    @classmethod
    def allocate(
        cls,
        num_simulations: int,
        num_years: int,
        include_start_year_dollars: bool = False,
    ) -> "_CompactMonteCarloResults":
        """Allocate fixed-size arrays for a complete Monte Carlo run."""
        matrix_shape = (num_simulations, num_years)
        return cls(
            years=np.empty(num_years, dtype=np.int64),
            ages=np.empty(num_years, dtype=np.int64),
            net_worths=np.empty(matrix_shape, dtype=np.float64),
            start_year_net_worths=(
                np.empty(matrix_shape, dtype=np.float64) if include_start_year_dollars else None
            ),
            gross_incomes=np.empty(matrix_shape, dtype=np.float64),
            total_expenses=np.empty(matrix_shape, dtype=np.float64),
            savings=np.empty(matrix_shape, dtype=np.float64),
            shortfall_debts=np.empty(matrix_shape, dtype=np.float64),
            lifetime_solvency=np.empty(num_simulations, dtype=np.bool_),
            resolved_purchases=defaultdict(list),
            gap_loan_activity=defaultdict(_LoanYearTotals),
            milestone_years={
                name: np.full(num_simulations, -1, dtype=np.int64)
                for name in _AGGREGATED_MILESTONE_NAMES
            },
        )

    @property
    def num_simulations(self) -> int:
        """Return the allocated number of simulation paths."""
        return int(self.net_worths.shape[0])

    @property
    def num_years(self) -> int:
        """Return the number of annual observations in each path."""
        return int(self.net_worths.shape[1])

    def record_purchase_findings(self, findings: list[PurchaseFinding]) -> None:
        for finding in findings:
            key = (finding.event_index, finding.event_name, finding.year, finding.month,
                   finding.action, finding.loan_name, finding.cost)
            self.resolved_purchases[key].append(
                (finding.available + finding.gap, finding.available, finding.gap)
            )

    def record(self, simulation_index: int, result: SimulationResult) -> None:
        """Copy one rich simulation result into its compact numeric row."""
        if len(result.snapshots) != self.num_years:
            raise ValueError(
                "Monte Carlo paths must all contain the configured projection horizon"
            )

        gap_loans: set[str] = set()
        for year_index, snapshot in enumerate(result.snapshots):
            if simulation_index == 0:
                self.years[year_index] = snapshot.year
                self.ages[year_index] = snapshot.age
            elif (
                snapshot.year != self.years[year_index]
                or snapshot.age != self.ages[year_index]
            ):
                raise ValueError(
                    "Monte Carlo paths must share identical year and age coordinates"
                )

            self.net_worths[simulation_index, year_index] = snapshot.net_worth
            if self.start_year_net_worths is not None:
                index = snapshot.price_index
                self.start_year_net_worths[simulation_index, year_index] = (
                    snapshot.net_worth / index if math.isfinite(index) and index > 0 else math.nan
                )
            self.gross_incomes[simulation_index, year_index] = snapshot.gross_income
            self.total_expenses[simulation_index, year_index] = snapshot.total_expenses
            self.savings[simulation_index, year_index] = snapshot.savings
            self.shortfall_debts[simulation_index, year_index] = (
                snapshot.shortfall_debt
            )

            if snapshot.ledger:
                self.record_purchase_findings(snapshot.ledger.purchase_findings)
                gap_loans.update(finding.loan_name for finding in snapshot.ledger.purchase_findings
                                 if finding.loan_name is not None and finding.action == "financed")
            for name, activity in snapshot.loan_activity.items():
                if name in gap_loans:
                    self.gap_loan_activity[name, snapshot.year].record(activity)

        self.lifetime_solvency[simulation_index] = result.lifetime_solvency
        for name, years in self.milestone_years.items():
            achieved_year = result.milestones.get(name)
            if achieved_year is not None:
                years[simulation_index] = achieved_year


class SampledScenario:
    """A scenario with pre-sampled stochastic values for Monte Carlo simulation."""

    def __init__(self, scenario: Scenario, rng: np.random.Generator):
        self.scenario = scenario
        self.rng = rng
        self.num_years = scenario.simulation_years + 1

        # Check for conservative defaults mode
        self.use_conservative = scenario.assumptions.use_conservative_defaults

        # Pre-sample all stochastic values
        self._sample_all_values()

        # Event occurrence is a per-simulation decision. Keep these draws after
        # the continuous financial samples so changing an event probability
        # does not also change that simulation's market-return path.
        self.life_events = self._sample_life_events()
        self._sample_income_event_growth()

    def _apply_conservative_adjustment(self, dist: Distribution, is_return: bool = False) -> Distribution:
        """Apply conservative adjustments to a distribution.

        Conservative mode:
        - Reduces return means by 1% (e.g., 7% -> 6%)
        - Increases stddevs by 20% (e.g., 0.15 -> 0.18)
        """
        if not self.use_conservative:
            return dist

        new_mean = dist.mean - 0.01 if is_return else dist.mean
        new_stddev = dist.stddev * 1.20 if dist.stddev > 0 else dist.stddev

        return Distribution(
            type=dist.type,
            mean=new_mean,
            stddev=new_stddev,
            min=dist.min,
            max=dist.max,
        )

    def _sample_all_values(self) -> None:
        """Pre-sample all stochastic values for each year."""
        assumptions = self.scenario.assumptions

        # Sample category-specific inflation rates
        self.inflation_samples = {}
        for category in ["general", "healthcare", "education", "housing"]:
            inflation_dist = assumptions.get_inflation_rate(category)

            # Apply conservative adjustments
            inflation_dist = self._apply_conservative_adjustment(inflation_dist)
            self.inflation_samples[category] = self._sample_distribution(
                inflation_dist, self.num_years
            )

        # Prepare the marginal return distribution for every asset first, then
        # sample annual returns with the configured cross-asset correlation.
        # A shared annual shock prevents multiple accounts holding market
        # assets from being treated as independent diversification.
        asset_distributions: dict[str, Distribution] = {}
        market_exposed_assets: set[str] = set()
        for asset in self.scenario.assets:
            asset_dist = asset.expected_return
            is_market_exposed = asset.has_market_exposure
            if is_market_exposed:
                market_exposed_assets.add(asset.name)

            # Market-exposed accounts use the scenario-level market volatility
            # when their own distribution does not specify one. A zero-volatility
            # non-market asset is intentionally deterministic.
            if asset_dist.stddev == 0 and is_market_exposed:
                default_stddev = float(
                    getattr(
                        assumptions,
                        "market_return_stddev",
                        0.15,
                    )
                )
                if not math.isfinite(default_stddev) or default_stddev < 0:
                    raise ValueError(
                        "Default asset-return volatility must be finite and non-negative"
                    )
                asset_dist = Distribution(
                    type=asset_dist.type,
                    mean=asset_dist.mean,
                    stddev=default_stddev,
                    min=asset_dist.min,
                    max=asset_dist.max,
                )

            # Apply conservative adjustments (returns get mean reduction)
            asset_dist = self._apply_conservative_adjustment(asset_dist, is_return=True)
            asset_distributions[asset.name] = asset_dist

        self.asset_return_samples = self._sample_correlated_asset_returns(
            asset_distributions,
            market_exposed_assets,
        )

        # Sample income growth per year per source
        self.income_growth_samples = {}
        for source in self.scenario.income_sources:
            self.income_growth_samples[source.name] = self._sample_income_growth(
                source.growth_rate
            )

    def _sample_income_event_growth(self) -> None:
        """Sample growth paths only for income events selected in this run."""
        # Income-change events can replace a source's growth distribution. Keep
        # a separately sampled series for each activation boundary so later
        # years do not continue using the superseded source's distribution.
        self.income_event_growth_samples: dict[tuple[str, int], np.ndarray] = {}
        for event in self.life_events:
            if event.type != "income_change":
                continue
            source_name = event.details.get("source_name", "Primary Job")
            event_source = IncomeSource(
                name=source_name,
                amount=event.details.get("new_amount", 0),
                growth_rate=event.details.get("growth_rate", 0.03),
                start_year=event.year,
            )
            self.income_event_growth_samples[(source_name, event.year)] = (
                self._sample_income_growth(event_source.growth_rate)
            )

    def _sample_life_events(self) -> list[LifeEvent]:
        """Select each probabilistic life event once for this simulation."""
        selected = []
        for event in self.scenario.life_events:
            configured_probability = getattr(event, "probability", 1.0)
            probability = (
                1.0
                if configured_probability is None
                else float(configured_probability)
            )
            if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
                raise ValueError("Life-event probability must be between 0 and 1")
            if probability >= 1.0 or (
                probability > 0.0 and self.rng.random() < probability
            ):
                selected.append(event)
        return selected

    def _sample_correlated_asset_returns(
        self,
        distributions: dict[str, Distribution],
        market_exposed_assets: set[str],
    ) -> dict[str, np.ndarray]:
        """Sample market-exposed marginals using a shared annual shock."""
        if not distributions:
            return {}

        configured_correlation = getattr(
            self.scenario.assumptions,
            "asset_return_correlation",
            0.75,
        )
        correlation = (
            0.0 if configured_correlation is None else float(configured_correlation)
        )
        if not math.isfinite(correlation) or not 0.0 <= correlation <= 1.0:
            raise ValueError("Asset-return correlation must be between 0 and 1")

        # Preserve the previous independent-marginal sampling path when the
        # configured correlation is zero.
        if correlation == 0.0 or len(market_exposed_assets) < 2:
            return {
                name: self._sample_distribution(dist, self.num_years)
                for name, dist in distributions.items()
            }

        shared_shocks = self.rng.standard_normal(self.num_years)
        shared_weight = math.sqrt(correlation)
        independent_weight = math.sqrt(1.0 - correlation)
        samples: dict[str, np.ndarray] = {}
        for name, dist in distributions.items():
            if name not in market_exposed_assets:
                samples[name] = self._sample_distribution(dist, self.num_years)
                continue
            independent_shocks = self.rng.standard_normal(self.num_years)
            normal_scores = (
                shared_weight * shared_shocks
                + independent_weight * independent_shocks
            )
            samples[name] = self._distribution_from_normal_scores(
                dist,
                normal_scores,
            )
        return samples

    @staticmethod
    def _distribution_from_normal_scores(
        dist: Distribution,
        normal_scores: np.ndarray,
    ) -> np.ndarray:
        """Map correlated standard-normal scores to a configured marginal."""
        if dist.type == "normal":
            return dist.mean + dist.stddev * normal_scores

        if dist.type == "lognormal":
            if dist.mean <= 0 or dist.stddev == 0:
                return np.full(normal_scores.shape, dist.mean, dtype=float)
            variance = dist.stddev**2
            mu = math.log(dist.mean**2 / math.sqrt(variance + dist.mean**2))
            sigma = math.sqrt(math.log(1 + variance / dist.mean**2))
            return np.exp(mu + sigma * normal_scores)

        if dist.type == "uniform":
            low = dist.min if dist.min is not None else dist.mean - dist.stddev * 1.732
            high = dist.max if dist.max is not None else dist.mean + dist.stddev * 1.732
            probabilities = np.fromiter(
                (
                    0.5 * (1.0 + math.erf(score / math.sqrt(2.0)))
                    for score in normal_scores
                ),
                dtype=float,
                count=len(normal_scores),
            )
            return low + probabilities * (high - low)

        return np.full(normal_scores.shape, dist.mean, dtype=float)

    def _sample_income_growth(self, growth_dist: Distribution) -> np.ndarray:
        """Sample income growth, preserving an explicit zero volatility."""
        growth_dist = self._apply_conservative_adjustment(growth_dist)
        return self._sample_distribution(growth_dist, self.num_years)

    def activate_income_growth(self, source_name: str, start_year: int) -> None:
        """Switch a changed source to the samples for its new growth policy."""
        event_samples = self.income_event_growth_samples.get((source_name, start_year))
        if event_samples is not None:
            self.income_growth_samples[source_name] = event_samples

    def _sample_distribution(self, dist: Distribution, n: int) -> np.ndarray:
        """Sample n values from a distribution."""
        # Use the Distribution's sample method to respect distribution type
        return np.array([dist.sample(self.rng) for _ in range(n)])

    def get_inflation_rate(self, year_index: int, category: str = "general") -> float:
        """Get sampled inflation rate for a year and category."""
        if category in self.inflation_samples:
            return float(self.inflation_samples[category][year_index])
        # Fallback to general inflation
        return float(self.inflation_samples["general"][year_index])

    def get_asset_return(self, asset_name: str, year_index: int) -> float:
        """Get sampled return for an asset in a year."""
        if asset_name in self.asset_return_samples:
            return float(self.asset_return_samples[asset_name][year_index])
        return self.scenario.assumptions.market_return_mean

    def get_income_growth(self, source_name: str, year_index: int) -> float:
        """Get sampled growth rate for an income source in a year."""
        if source_name in self.income_growth_samples:
            return float(self.income_growth_samples[source_name][year_index])
        return 0.03  # Default growth rate


def run_simulation_with_samples(
    scenario: Scenario,
    sampled: SampledScenario,
) -> SimulationResult:
    """Run one stochastic path through the shared accounting engine."""
    return run_simulation(scenario, sampled=sampled)


def run_monte_carlo(
    scenario: Scenario,
    config: MonteCarloConfig | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    *,
    include_start_year_dollars: bool = False,
    on_completed_path: Callable[[SimulationResult], None] | None = None,
) -> MonteCarloResult:
    """Run Monte Carlo simulation.

    Args:
        scenario: The scenario to simulate
        config: Monte Carlo configuration (uses scenario.monte_carlo if None)
        progress_callback: Optional callback(completed, total) for progress updates
        include_start_year_dollars: Also rank inflation-adjusted paths at each year.
        on_completed_path: Consume a completed path's ledger before releasing it.

    Returns:
        MonteCarloResult with aggregated statistics
    """
    if config is None:
        config = scenario.monte_carlo

    # Use effective_num_simulations which handles detailed_analysis_mode
    num_sims = config.effective_num_simulations

    # Generate seeds for reproducibility
    run_seed = config.seed if config.seed is not None else secrets.randbits(63)
    master_rng = np.random.default_rng(run_seed)
    seeds = master_rng.integers(0, 2**31, size=num_sims)

    results = _CompactMonteCarloResults.allocate(
        num_simulations=num_sims,
        num_years=scenario.simulation_years + 1,
        include_start_year_dollars=include_start_year_dollars,
    )

    failures: dict[PurchaseKey, list[PurchaseAmounts]] = defaultdict(list)
    completed = 0
    for i, seed in enumerate(seeds):
        sampled = SampledScenario(scenario, np.random.default_rng(int(seed)))
        try:
            result = run_simulation_with_samples(scenario, sampled)
        except UnderfundedPurchase as exc:
            results.record_purchase_findings(exc.prior_findings)
            key = (exc.event_index, exc.event_name, exc.year, exc.month, "stop", None, exc.cost)
            failures[key].append((exc.required, exc.available, exc.gap))
        else:
            results.record(completed, result)
            if on_completed_path is not None:
                on_completed_path(result)
            completed += 1
            del result
        if progress_callback:
            progress_callback(i + 1, num_sims)

    return _aggregate_compact_results(
        scenario, results, config.percentiles, completed, _summarize_purchases(failures), run_seed,
    )


def _aggregate_compact_results(
    scenario: Scenario,
    results: _CompactMonteCarloResults,
    percentiles: list[int],
    completed: int,
    failures: list[PurchaseFundingFailure],
    seed: int | None = None,
) -> MonteCarloResult:
    """Financial distributions condition on completed paths; plan success uses all attempts."""
    final_wealth = results.net_worths[:completed, -1]
    debt = results.shortfall_debts[:completed]
    affected = np.any(debt > 0, axis=1)
    affected_debt = debt[affected]
    first_shortfalls = np.argmax(affected_debt > 0, axis=1)
    peak_debts = np.max(affected_debt, axis=1)
    snapshots = []
    for year_idx in range(results.num_years if completed else 0):
        net_worths = results.net_worths[:completed, year_idx]
        incomes = results.gross_incomes[:completed, year_idx]
        expenses_arr = results.total_expenses[:completed, year_idx]
        savings_arr = results.savings[:completed, year_idx]
        shortfall_debts = results.shortfall_debts[:completed, year_idx]
        real_percentiles = None
        if results.start_year_net_worths is not None:
            real = results.start_year_net_worths[:completed, year_idx]
            # Preserve the same population in both bases. A non-finite price
            # adjustment makes this year's real band unavailable for the cohort.
            if np.isfinite(real).all():
                real_percentiles = dict(zip(percentiles, np.percentile(real, percentiles).tolist(), strict=True))

        snapshot = MonteCarloSnapshot(
            year=int(results.years[year_idx]),
            age=int(results.ages[year_idx]),
            net_worth_p10=float(np.percentile(net_worths, 10)),
            net_worth_p25=float(np.percentile(net_worths, 25)),
            net_worth_p50=float(np.percentile(net_worths, 50)),
            net_worth_p75=float(np.percentile(net_worths, 75)),
            net_worth_p90=float(np.percentile(net_worths, 90)),
            net_worth_mean=float(np.mean(net_worths)),
            net_worth_stddev=float(np.std(net_worths)),
            start_year_net_worth_percentiles=real_percentiles,
            net_worth_percentiles={
                percentile: float(np.percentile(net_worths, percentile))
                for percentile in percentiles
            },
            gross_income_median=float(np.median(incomes)),
            total_expenses_median=float(np.median(expenses_arr)),
            savings_median=float(np.median(savings_arr)),
            shortfall_debt_median=float(np.median(shortfall_debts)),
            probability_of_shortfall=float(np.mean(shortfall_debts > 0)),
            first_shortfall_paths=int(np.count_nonzero(first_shortfalls == year_idx)),
            shortfall_debt_median_among_affected=(
                float(np.median(shortfall_debts[shortfall_debts > 0])) if np.any(shortfall_debts > 0) else None
            ),
        )
        snapshots.append(snapshot)

    retirement_year = scenario.person.birth_year + scenario.person.retirement_age
    target_covered = bool(snapshots and snapshots[0].year <= retirement_year <= snapshots[-1].year)
    milestone_probs = (
        _calculate_compact_milestone_probabilities(
            final_net_worths=final_wealth, milestone_years=results.milestone_years,
            num_simulations=completed, target_year=retirement_year,
            target_age=scenario.person.retirement_age, target_covered=target_covered,
        ) if completed else []
    )
    resolved = _summarize_purchases(results.resolved_purchases)
    gap_names = sorted({purchase.loan_name for purchase in resolved if purchase.loan_name is not None})
    empty_loan_year = _LoanYearTotals()
    loan_history = {
        name: [results.gap_loan_activity.get((name, snapshot.year), empty_loan_year).summarize(
            snapshot.year, completed
        ) for snapshot in snapshots]
        for name in gap_names
    }
    return MonteCarloResult(
        scenario_name=scenario.name,
        num_simulations=results.num_simulations,
        snapshots=snapshots,
        milestone_probabilities=milestone_probs,
        final_net_worth_distribution=final_wealth.tolist(),
        seed=seed, purchase_funding_failures=failures,
        resolved_purchase_findings=resolved, gap_loan_history=loan_history,
        shortfall_paths=int(affected.sum()),
        median_peak_shortfall_among_affected=float(np.median(peak_debts)) if len(peak_debts) else None,
        lifetime_solvency_probability=float(results.lifetime_solvency[:completed].sum()) / results.num_simulations,
    )


def _aggregate_results(
    scenario: Scenario, results: list[SimulationResult], percentiles: list[int],
) -> MonteCarloResult:
    """Aggregate precomputed, completed paths using the same reporting contract."""
    compact = _CompactMonteCarloResults.allocate(len(results), len(results[0].snapshots))
    for index, result in enumerate(results):
        compact.record(index, result)
    return _aggregate_compact_results(scenario, compact, percentiles, len(results), [])


def _calculate_compact_milestone_probabilities(
    final_net_worths: np.ndarray,
    milestone_years: dict[str, np.ndarray],
    num_simulations: int,
    target_year: int | None = None,
    target_age: int | None = None,
    target_covered: bool = True,
) -> list[MilestoneProbability]:
    """Calculate milestone probabilities from compact achievement-year arrays."""
    median_final = float(np.median(final_net_worths))

    milestones = [
        ("net_worth_1m", 1_000_000),
        ("net_worth_2m", 2_000_000),
        ("net_worth_5m", 5_000_000),
        ("fire_number", None),
    ]
    if median_final > 5_000_000:
        milestones.insert(3, ("net_worth_10m", 10_000_000))
    if median_final > 10_000_000:
        milestones.insert(4, ("net_worth_20m", 20_000_000))
    if median_final > 20_000_000:
        milestones.insert(5, ("net_worth_50m", 50_000_000))

    probabilities = []
    for name, target in milestones:
        achieved = milestone_years[name][:num_simulations]
        years_achieved = [int(year) for year in achieved if year >= 0]
        probability = len(years_achieved) / num_simulations

        probability_by_target = None
        if target_covered and target_year is not None:
            achieved_by_target = sum(
                1 for year in years_achieved if year <= target_year
            )
            probability_by_target = achieved_by_target / num_simulations

        median_year: int | None
        p10_year: int | None
        p90_year: int | None
        if years_achieved:
            years_achieved_sorted = sorted(years_achieved)
            median_year = int(np.median(years_achieved_sorted))
            p10_year = int(np.percentile(years_achieved_sorted, 10))
            p90_year = int(np.percentile(years_achieved_sorted, 90))
        else:
            median_year = p10_year = p90_year = None

        probabilities.append(MilestoneProbability(
            milestone=name,
            target_value=target,
            probability=probability,
            probability_by_target=probability_by_target,
            target_year=target_year,
            target_age=target_age,
            median_year=median_year,
            p10_year=p10_year,
            p90_year=p90_year,
        ))

    return probabilities
