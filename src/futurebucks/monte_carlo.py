"""Monte Carlo simulation engine for financial projections."""

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np

from futurebucks.models import (
    Scenario,
    MonteCarloConfig,
    MonteCarloResult,
    MonteCarloSnapshot,
    MilestoneProbability,
    SimulationResult,
    IncomeSource,
    LifeEvent,
    Asset,
    Distribution,
)
from futurebucks.simulation import run_simulation


RETIREMENT_MARKET_ASSET_TYPES = frozenset(
    {"401k", "roth_ira", "traditional_ira", "hsa"}
)
CASH_LIKE_NAME_MARKERS = ("cash", "saving", "checking")
_AGGREGATED_MILESTONE_NAMES = (
    "net_worth_1m",
    "net_worth_2m",
    "net_worth_5m",
    "net_worth_10m",
    "net_worth_20m",
    "net_worth_50m",
    "fire_number",
)


@dataclass(slots=True)
class _CompactMonteCarloResults:
    """Numeric path data retained while Monte Carlo simulations are aggregated."""

    years: np.ndarray
    ages: np.ndarray
    net_worths: np.ndarray
    gross_incomes: np.ndarray
    total_expenses: np.ndarray
    savings: np.ndarray
    shortfall_debts: np.ndarray
    lifetime_solvency: np.ndarray
    milestone_years: dict[str, np.ndarray]

    @classmethod
    def allocate(
        cls,
        num_simulations: int,
        num_years: int,
    ) -> "_CompactMonteCarloResults":
        """Allocate fixed-size arrays for a complete Monte Carlo run."""
        matrix_shape = (num_simulations, num_years)
        return cls(
            years=np.empty(num_years, dtype=np.int64),
            ages=np.empty(num_years, dtype=np.int64),
            net_worths=np.empty(matrix_shape, dtype=np.float64),
            gross_incomes=np.empty(matrix_shape, dtype=np.float64),
            total_expenses=np.empty(matrix_shape, dtype=np.float64),
            savings=np.empty(matrix_shape, dtype=np.float64),
            shortfall_debts=np.empty(matrix_shape, dtype=np.float64),
            lifetime_solvency=np.empty(num_simulations, dtype=np.bool_),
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

    def record(self, simulation_index: int, result: SimulationResult) -> None:
        """Copy one rich simulation result into its compact numeric row."""
        if len(result.snapshots) != self.num_years:
            raise ValueError(
                "Monte Carlo paths must all contain the configured projection horizon"
            )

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
            self.gross_incomes[simulation_index, year_index] = snapshot.gross_income
            self.total_expenses[simulation_index, year_index] = snapshot.total_expenses
            self.savings[simulation_index, year_index] = snapshot.savings
            self.shortfall_debts[simulation_index, year_index] = (
                snapshot.shortfall_debt
            )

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
            is_market_exposed = self._is_market_exposed(asset)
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
    def _is_market_exposed(asset: Asset) -> bool:
        """Resolve explicit exposure or infer it for legacy asset records."""
        configured = getattr(asset, "market_exposed", None)
        if configured is not None:
            return bool(configured)
        if asset.type in RETIREMENT_MARKET_ASSET_TYPES:
            return True
        if asset.type != "taxable":
            return False
        normalized_name = asset.name.casefold()
        return not any(marker in normalized_name for marker in CASH_LIKE_NAME_MARKERS)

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
) -> MonteCarloResult:
    """Run Monte Carlo simulation.

    Args:
        scenario: The scenario to simulate
        config: Monte Carlo configuration (uses scenario.monte_carlo if None)
        progress_callback: Optional callback(completed, total) for progress updates

    Returns:
        MonteCarloResult with aggregated statistics
    """
    if config is None:
        config = scenario.monte_carlo

    # Use effective_num_simulations which handles detailed_analysis_mode
    num_sims = config.effective_num_simulations

    # Generate seeds for reproducibility
    master_rng = np.random.default_rng(config.seed)
    seeds = master_rng.integers(0, 2**31, size=num_sims)

    results = _CompactMonteCarloResults.allocate(
        num_simulations=num_sims,
        num_years=scenario.simulation_years + 1,
    )

    # Run simulations
    for i, seed in enumerate(seeds):
        rng = np.random.default_rng(int(seed))
        sampled = SampledScenario(scenario, rng)
        result = run_simulation_with_samples(scenario, sampled)
        results.record(i, result)
        # The path's Pydantic snapshots and asset dictionaries are no longer
        # needed once their aggregate fields have been copied into NumPy.
        del result, sampled

        if progress_callback:
            progress_callback(i + 1, num_sims)

    return _aggregate_compact_results(scenario, results, config.percentiles)


def _aggregate_compact_results(
    scenario: Scenario,
    results: _CompactMonteCarloResults,
    percentiles: list[int],
) -> MonteCarloResult:
    """Aggregate compact Monte Carlo matrices without retaining rich paths."""
    snapshots = []
    for year_idx in range(results.num_years):
        net_worths = results.net_worths[:, year_idx]
        incomes = results.gross_incomes[:, year_idx]
        expenses_arr = results.total_expenses[:, year_idx]
        savings_arr = results.savings[:, year_idx]
        shortfall_debts = results.shortfall_debts[:, year_idx]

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
            net_worth_percentiles={
                percentile: float(np.percentile(net_worths, percentile))
                for percentile in percentiles
            },
            gross_income_median=float(np.median(incomes)),
            total_expenses_median=float(np.median(expenses_arr)),
            savings_median=float(np.median(savings_arr)),
            shortfall_debt_median=float(np.median(shortfall_debts)),
            probability_of_shortfall=float(np.mean(shortfall_debts > 0)),
        )
        snapshots.append(snapshot)

    retirement_year = scenario.person.birth_year + scenario.person.retirement_age
    milestone_probs = _calculate_compact_milestone_probabilities(
        final_net_worths=results.net_worths[:, -1],
        milestone_years=results.milestone_years,
        num_simulations=results.num_simulations,
        target_year=retirement_year,
        target_age=scenario.person.retirement_age,
    )

    return MonteCarloResult(
        scenario_name=scenario.name,
        num_simulations=results.num_simulations,
        snapshots=snapshots,
        milestone_probabilities=milestone_probs,
        final_net_worth_distribution=results.net_worths[:, -1].tolist(),
        lifetime_solvency_probability=float(np.mean(results.lifetime_solvency)),
        nominal_dollars=True,
    )


def _aggregate_results(
    scenario: Scenario,
    results: list[SimulationResult],
    percentiles: list[int],
) -> MonteCarloResult:
    """Aggregate individual simulation results into Monte Carlo statistics."""
    num_years = len(results[0].snapshots)
    num_sims = len(results)

    snapshots = []
    for year_idx in range(num_years):
        year_data = [r.snapshots[year_idx] for r in results]

        net_worths = np.array([s.net_worth for s in year_data])
        incomes = np.array([s.gross_income for s in year_data])
        expenses_arr = np.array([s.total_expenses for s in year_data])
        savings_arr = np.array([s.savings for s in year_data])
        shortfall_debts = np.array([s.shortfall_debt for s in year_data])

        snapshot = MonteCarloSnapshot(
            year=year_data[0].year,
            age=year_data[0].age,
            net_worth_p10=float(np.percentile(net_worths, 10)),
            net_worth_p25=float(np.percentile(net_worths, 25)),
            net_worth_p50=float(np.percentile(net_worths, 50)),
            net_worth_p75=float(np.percentile(net_worths, 75)),
            net_worth_p90=float(np.percentile(net_worths, 90)),
            net_worth_mean=float(np.mean(net_worths)),
            net_worth_stddev=float(np.std(net_worths)),
            net_worth_percentiles={
                percentile: float(np.percentile(net_worths, percentile))
                for percentile in percentiles
            },
            gross_income_median=float(np.median(incomes)),
            total_expenses_median=float(np.median(expenses_arr)),
            savings_median=float(np.median(savings_arr)),
            shortfall_debt_median=float(np.median(shortfall_debts)),
            probability_of_shortfall=float(np.mean(shortfall_debts > 0)),
        )
        snapshots.append(snapshot)

    # Calculate milestone probabilities with retirement context
    retirement_year = scenario.person.birth_year + scenario.person.retirement_age
    milestone_probs = _calculate_milestone_probabilities(
        results,
        target_year=retirement_year,
        target_age=scenario.person.retirement_age,
    )

    # Final net worth distribution
    final_net_worths = [r.snapshots[-1].net_worth for r in results]

    return MonteCarloResult(
        scenario_name=scenario.name,
        num_simulations=num_sims,
        snapshots=snapshots,
        milestone_probabilities=milestone_probs,
        final_net_worth_distribution=final_net_worths,
        lifetime_solvency_probability=float(
            np.mean([result.lifetime_solvency for result in results])
        ),
        nominal_dollars=True,
    )


def _calculate_compact_milestone_probabilities(
    final_net_worths: np.ndarray,
    milestone_years: dict[str, np.ndarray],
    num_simulations: int,
    target_year: int | None = None,
    target_age: int | None = None,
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
        achieved = milestone_years[name]
        years_achieved = [int(year) for year in achieved if year >= 0]
        probability = len(years_achieved) / num_simulations

        probability_by_target = None
        if target_year is not None:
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


def _calculate_milestone_probabilities(
    results: list[SimulationResult],
    target_year: int | None = None,
    target_age: int | None = None,
) -> list[MilestoneProbability]:
    """Calculate probability of reaching various milestones.

    Args:
        results: List of simulation results
        target_year: Target year for "probability by" calculations (e.g., retirement year)
        target_age: Target age for display purposes
    """
    # Determine which milestones to show based on final net worth range
    final_net_worths = [r.snapshots[-1].net_worth for r in results]
    median_final = float(np.median(final_net_worths))

    # Always include these core milestones
    milestones = [
        ("net_worth_1m", 1_000_000),
        ("net_worth_2m", 2_000_000),
        ("net_worth_5m", 5_000_000),
        ("fire_number", None),
    ]

    # Add higher milestones if relevant
    if median_final > 5_000_000:
        milestones.insert(3, ("net_worth_10m", 10_000_000))
    if median_final > 10_000_000:
        milestones.insert(4, ("net_worth_20m", 20_000_000))
    if median_final > 20_000_000:
        milestones.insert(5, ("net_worth_50m", 50_000_000))

    probs = []
    for name, target in milestones:
        years_achieved = []

        for result in results:
            year = result.milestones.get(name)
            if year is not None:
                years_achieved.append(year)

        # Overall probability of ever reaching
        probability = len(years_achieved) / len(results)

        # Probability of reaching BY the target year (e.g., retirement age)
        probability_by_target = None
        if target_year is not None:
            achieved_by_target = sum(1 for y in years_achieved if y <= target_year)
            probability_by_target = achieved_by_target / len(results)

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

        probs.append(MilestoneProbability(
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

    return probs
