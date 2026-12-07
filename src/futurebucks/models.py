"""Pydantic models for financial simulation configuration and state."""

from typing import Annotated, Literal, Union
import logging
import math
import numpy as np
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    field_validator,
    model_serializer,
    SerializerFunctionWrapHandler,
    model_validator,
)

logger = logging.getLogger(__name__)


class ScenarioConfigModel(BaseModel):
    """Base model for user-provided scenario configuration."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Distribution(ScenarioConfigModel):
    """A distribution for stochastic parameters.

    Supports multiple distribution types:
    - normal: Standard normal distribution (default)
    - lognormal: Lognormal distribution (good for returns, always positive)
    - uniform: Uniform distribution between min and max
    """

    type: Literal["normal", "lognormal", "uniform"] = "normal"
    mean: float
    stddev: float = Field(default=0.0, ge=0.0)
    min: float | None = Field(default=None, description="Minimum value (for uniform)")
    max: float | None = Field(default=None, description="Maximum value (for uniform)")

    def sample(self, rng: np.random.Generator) -> float:
        """Sample a value from this distribution."""
        if self.stddev == 0 and self.type != "uniform":
            return self.mean

        if self.type == "normal":
            return float(rng.normal(self.mean, self.stddev))
        elif self.type == "lognormal":
            # Convert mean/stddev to lognormal parameters
            # For lognormal, we want the actual mean to be self.mean
            # mu = ln(mean^2 / sqrt(var + mean^2))
            # sigma = sqrt(ln(1 + var/mean^2))
            if self.mean <= 0:
                return self.mean  # Can't do lognormal with non-positive mean
            var = self.stddev ** 2
            mu = np.log(self.mean**2 / np.sqrt(var + self.mean**2))
            sigma = np.sqrt(np.log(1 + var / self.mean**2))
            return float(rng.lognormal(mu, sigma))
        elif self.type == "uniform":
            low = self.min if self.min is not None else (self.mean - self.stddev * 1.732)
            high = self.max if self.max is not None else (self.mean + self.stddev * 1.732)
            return float(rng.uniform(low, high))
        else:
            return self.mean

    def __float__(self) -> float:
        """Return the mean for backward compatibility with float operations."""
        return self.mean


def _coerce_to_distribution(v: Union[float, int, dict, Distribution]) -> Distribution:
    """Validator to convert scalar or dict to Distribution."""
    if isinstance(v, Distribution):
        return v
    if isinstance(v, (int, float)):
        return Distribution(mean=float(v), stddev=0.0)
    if isinstance(v, dict):
        return Distribution(**v)
    raise ValueError(f"Cannot convert {type(v)} to Distribution")


# Type alias for fields that can be either float or Distribution
StochasticFloat = Annotated[Distribution, BeforeValidator(_coerce_to_distribution)]


class PersonConfig(ScenarioConfigModel):
    """Configuration for a person in the simulation."""

    name: str
    birth_year: int
    retirement_age: int = 65
    life_expectancy: int = Field(
        default=95,
        description="Expected lifespan and default projection end age",
    )
    social_security_start_age: int = Field(
        default=67,
        ge=62,
        le=70,
        description="Age at which Social Security benefits begin",
    )
    social_security_annual_benefit: float = Field(
        default=0.0,
        ge=0.0,
        description="Annual Social Security benefit in start-year dollars",
    )


class IncomeSource(ScenarioConfigModel):
    """An income source (job, rental income, etc.)."""

    name: str
    owner: str | None = None
    income_type: Literal[
        "wages",
        "self_employment",
        "unemployment",
        "passive",
        "non_taxable",
        "social_security",
        "capital_gains",
    ] = "wages"
    amount: float = Field(ge=0.0, description="Annual income amount")
    growth_rate: StochasticFloat = Field(
        default_factory=lambda: Distribution(mean=0.03, stddev=0.0),
        description="Annual raise percentage (can be distribution)",
    )
    start_year: int | None = None
    start_month: int = Field(default=1, ge=1, le=12)
    end_year: int | None = None
    end_month: int = Field(default=12, ge=1, le=12)
    continues_after_retirement: bool = False
    target_asset: str | None = Field(
        default=None,
        min_length=1,
        description="Optional taxable destination for net proceeds from one-time income",
    )

    @model_validator(mode="after")
    def validate_active_period(self) -> "IncomeSource":
        """Reject an end date earlier than the source's start date."""
        if self.start_year == self.end_year and self.end_month < self.start_month:
            raise ValueError("income source end date must not precede its start date")
        if (
            self.start_year is not None
            and self.end_year is not None
            and self.end_year < self.start_year
        ):
            raise ValueError("income source end date must not precede its start date")
        return self


class Asset(ScenarioConfigModel):
    """A financial asset (investment account, property, etc.)."""

    name: str
    owner: str | None = None
    type: Literal["taxable", "401k", "roth_ira", "traditional_ira", "hsa", "real_estate", "other"]
    balance: float = Field(ge=0.0)
    expected_return: StochasticFloat = Field(
        default_factory=lambda: Distribution(mean=0.07, stddev=0.0),
        description="Expected annual return (can be distribution)",
    )
    contribution_limit: float | None = Field(
        default=None,
        ge=0.0,
        description="Annual contribution limit (None for unlimited)",
    )
    is_primary_residence: bool = False
    include_in_fire: bool = True
    liquid: bool = True
    market_exposed: bool | None = None
    tax_basis: float | None = Field(default=None, ge=0.0)

    @property
    def has_market_exposure(self) -> bool:
        """Honor explicit exposure and the shared fallback for older scenario files."""
        if self.market_exposed is not None:
            return self.market_exposed
        if self.type in {"401k", "roth_ira", "traditional_ira", "hsa"}:
            return True
        return self.type == "taxable" and not any(
            marker in self.name.casefold() for marker in ("cash", "saving", "checking")
        )


class Expense(ScenarioConfigModel):
    """A recurring expense."""

    name: str
    amount: float = Field(ge=0.0, description="Annual expense amount")
    inflation_adjusted: bool = True
    hsa_qualified: bool = False
    goal_name: str | None = Field(default=None, min_length=1)
    funding_account: str | None = Field(default=None, min_length=1)
    inflation_category: str = Field(
        default="general",
        description="Inflation category: 'general', 'healthcare', 'education', etc.",
    )
    start_year: int | None = None
    start_month: int = Field(default=1, ge=1, le=12)
    end_year: int | None = None
    end_month: int = Field(default=12, ge=1, le=12)

    @model_validator(mode="after")
    def validate_active_period(self) -> "Expense":
        """Reject an end date earlier than the expense's start date."""
        if self.start_year == self.end_year and self.end_month < self.start_month:
            raise ValueError("expense end date must not precede its start date")
        if (
            self.start_year is not None
            and self.end_year is not None
            and self.end_year < self.start_year
        ):
            raise ValueError("expense end date must not precede its start date")
        return self


class PurchaseFinancing(ScenarioConfigModel):
    principal: float = Field(gt=0)
    annual_rate: float = Field(ge=0, le=1)
    term_months: int = Field(gt=0, le=1200)


class GapLoanTerms(ScenarioConfigModel):
    name: str = Field(min_length=1)
    annual_rate: float = Field(ge=0, le=1)
    term_months: int = Field(gt=0, le=1200)


class LifeEvent(ScenarioConfigModel):
    """A life event that affects finances."""

    name: str
    year: int
    month: int = Field(default=1, ge=1, le=12)
    probability: float = Field(default=1.0, ge=0.0, le=1.0)
    type: Literal["income_change", "expense_change", "windfall", "asset_purchase", "child", "retirement"]
    details: dict = Field(default_factory=dict, description="Event-specific details")

    @model_validator(mode="after")
    def validate_detail_keys(self) -> "LifeEvent":
        """Reject misspelled event inputs that the simulation would otherwise ignore."""
        allowed_keys = {
            "income_change": {
                "source_name",
                "end_source_name",
                "new_amount",
                "growth_rate",
                "owner",
                "income_type",
                "start_month",
                "end_month",
            },
            "expense_change": {
                "expense_name",
                "goal_name",
                "one_time",
                "funding_account",
                "hsa_qualified",
                "new_amount",
                "inflation_adjusted",
                "inflation_category",
                "end_year",
                "start_month",
                "end_month",
            },
            "windfall": {
                "amount",
                "target_asset",
                "tax_treatment",
                "liquidity_year",
                "owner",
            },
            "asset_purchase": {"asset_name", "cost", "asset_value", "source_asset", "optional",
                               "reserve_cash", "financing", "is_primary_residence",
                               "on_shortfall", "shortfall_loan"},
            "child": {"name", "annual_cost", "end_year", "inflation_category"},
            "retirement": {"owner"},
        }
        unknown_keys = set(self.details) - allowed_keys[self.type]
        if unknown_keys:
            rendered = ", ".join(sorted(repr(key) for key in unknown_keys))
            raise ValueError(f"Unsupported {self.type} detail keys: {rendered}")

        if self.type == "asset_purchase":
            choice = self.details.get("on_shortfall", "stop")
            if choice not in ("stop", "skip", "finance"):
                raise ValueError("on_shortfall must be stop, skip or finance")
            if "optional" in self.details and "on_shortfall" in self.details:
                raise ValueError("use just one of optional or on_shortfall")
            if choice == "finance":
                GapLoanTerms.model_validate(self.details.get("shortfall_loan"))
            elif "shortfall_loan" in self.details:
                raise ValueError("shortfall_loan requires on_shortfall: finance")
            for key in ("optional", "reserve_cash", "is_primary_residence"):
                if key in self.details and type(self.details[key]) is not bool:
                    raise ValueError(f"asset_purchase detail '{key}' must be a boolean")
            if "financing" in self.details:
                financing = PurchaseFinancing.model_validate(self.details["financing"])
                if financing.principal > float(self.details.get("cost", 0)):
                    raise ValueError("purchase financing principal must not exceed cost")

        monetary_keys = {
            "income_change": {"new_amount"},
            "expense_change": {"new_amount"},
            "windfall": set(),
            "asset_purchase": {"cost", "asset_value"},
            "child": {"annual_cost"},
            "retirement": set(),
        }
        for key in monetary_keys[self.type] & self.details.keys():
            value = self.details[key]
            if isinstance(value, bool):
                raise ValueError(f"{self.type} detail '{key}' must be a finite number")
            try:
                amount = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{self.type} detail '{key}' must be a finite number"
                ) from exc
            if not math.isfinite(amount) or amount < 0:
                raise ValueError(
                    f"{self.type} detail '{key}' must be non-negative and finite"
                )

        if self.type == "windfall" and "amount" in self.details:
            value = self.details["amount"]
            if isinstance(value, bool):
                raise ValueError("windfall detail 'amount' must be a finite number")
            try:
                amount = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError("windfall detail 'amount' must be a finite number") from exc
            if not math.isfinite(amount):
                raise ValueError("windfall detail 'amount' must be a finite number")
            if amount < 0 and not self.details.get("target_asset"):
                raise ValueError(
                    "negative windfall amounts require target_asset so the outflow is conserved"
                )

        name_keys = {
            "income_change": {"source_name", "end_source_name", "owner"},
            "expense_change": {"expense_name", "inflation_category", "goal_name", "funding_account"},
            "windfall": {"target_asset", "owner"},
            "asset_purchase": {"asset_name", "source_asset"},
            "child": {"name", "inflation_category"},
            "retirement": {"owner"},
        }
        for key in name_keys[self.type] & self.details.keys():
            value = self.details[key]
            if key in {"target_asset", "funding_account", "owner"} and value is None:
                continue
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{self.type} detail '{key}' must be a non-empty string")

        if self.type == "income_change" and "growth_rate" in self.details:
            _coerce_to_distribution(self.details["growth_rate"])
        if self.type == "income_change" and "income_type" in self.details:
            income_types = {
                "wages",
                "self_employment",
                "unemployment",
                "passive",
                "non_taxable",
                "social_security",
                "capital_gains",
            }
            income_type = self.details["income_type"]
            if not isinstance(income_type, str) or income_type not in income_types:
                raise ValueError(
                    "income_change detail 'income_type' must be one of: "
                    + ", ".join(sorted(income_types))
                )
        if self.type == "expense_change":
            for key in {"inflation_adjusted", "hsa_qualified", "one_time"} & self.details.keys():
                if not isinstance(self.details[key], bool):
                    raise ValueError(f"expense_change detail '{key}' must be a boolean")
        if self.type in {"income_change", "expense_change"}:
            for month_key in {"start_month", "end_month"} & self.details.keys():
                month = self.details[month_key]
                if isinstance(month, bool) or not isinstance(month, int) or not 1 <= month <= 12:
                    raise ValueError(
                        f"{self.type} detail '{month_key}' must be an integer from 1 to 12"
                    )
        if self.type in {"expense_change", "child"} and "end_year" in self.details:
            end_year = self.details["end_year"]
            if isinstance(end_year, bool) or not isinstance(end_year, int):
                raise ValueError(f"{self.type} detail 'end_year' must be an integer")
            if end_year < self.year:
                raise ValueError(
                    f"{self.type} detail 'end_year' must not precede the event year"
                )
        if self.type == "windfall":
            if "tax_treatment" in self.details:
                tax_treatments = {
                    "net",
                    "wages",
                    "ordinary_income",
                    "capital_gains",
                }
                tax_treatment = self.details["tax_treatment"]
                if (
                    not isinstance(tax_treatment, str)
                    or tax_treatment not in tax_treatments
                ):
                    raise ValueError(
                        "windfall detail 'tax_treatment' must be one of: "
                        + ", ".join(sorted(tax_treatments))
                    )
            if "liquidity_year" in self.details:
                liquidity_year = self.details["liquidity_year"]
                if isinstance(liquidity_year, bool) or not isinstance(liquidity_year, int):
                    raise ValueError("windfall detail 'liquidity_year' must be an integer")
                if liquidity_year < self.year:
                    raise ValueError(
                        "windfall detail 'liquidity_year' must not precede the event year"
                    )
        return self


class CategoryInflationRates(ScenarioConfigModel):
    """Category-specific inflation rates.

    Different expense categories often inflate at different rates:
    - Healthcare typically inflates at 5-6% annually (faster than general)
    - Education inflates at 4-5% annually
    - General goods/services at 2-3%
    """

    general: StochasticFloat = Field(
        default_factory=lambda: Distribution(mean=0.025, stddev=0.01),
        description="General inflation rate (2.5% historical average)",
    )
    healthcare: StochasticFloat = Field(
        default_factory=lambda: Distribution(mean=0.055, stddev=0.015),
        description="Healthcare inflation (historically 5-6% annually)",
    )
    education: StochasticFloat = Field(
        default_factory=lambda: Distribution(mean=0.04, stddev=0.01),
        description="Education cost inflation (historically 4-5%)",
    )
    housing: StochasticFloat = Field(
        default_factory=lambda: Distribution(mean=0.03, stddev=0.015),
        description="Housing cost inflation",
    )

    def get_rate(self, category: str) -> Distribution:
        """Get inflation rate for a category, defaulting to general if not found."""
        if hasattr(self, category):
            return getattr(self, category)
        logger.warning(f"Unknown inflation category '{category}', using general rate")
        return self.general


class MarketStress(ScenarioConfigModel):
    kind: Literal["retirement_drop", "persistent_drag"]
    magnitude: float = Field(gt=0, le=1, description="Loss or annual percentage-point reduction, as a positive decimal.")


class Assumptions(ScenarioConfigModel):
    """Economic and tax assumptions for the simulation."""

    # Support both old single inflation_rate and new category-specific rates
    inflation_rate: StochasticFloat | None = Field(
        default=None,
        description="DEPRECATED: Use inflation_rates instead. Kept for backward compatibility.",
    )
    inflation_rates: CategoryInflationRates = Field(
        default_factory=CategoryInflationRates,
        description="Category-specific inflation rates",
    )
    filing_status: Literal["married_joint", "single"] = "married_joint"
    spouse_name: str | None = Field(default=None, description="When supplied, switch from joint to single after either spouse's death year.")
    required_distributions: bool = False
    policy_calendar: Literal["published", "2026_baseline"] = "2026_baseline"
    market_return_mean: float = 0.07  # Kept for reference/default
    market_return_stddev: float = Field(default=0.15, ge=0.0)
    state: str = "NC"
    state_tax_rate: float = Field(
        default=0.0399,
        ge=0.0,
        le=1.0,
        description="North Carolina individual income-tax rate for tax year 2026",
    )
    market_stress: MarketStress | None = None
    asset_return_correlation: float = Field(
        default=0.75,
        ge=0.0,
        le=1.0,
        description="Correlation applied across asset returns in Monte Carlo runs",
    )
    retirement_withdrawal_tax_rate: float = Field(
        default=0.20,
        ge=0.0,
        lt=1.0,
        description="Effective tax rate applied to taxable retirement withdrawals",
    )
    social_security_taxable_fraction: float = Field(
        default=0.85,
        ge=0.0,
        le=1.0,
        description="Fraction of Social Security benefits treated as taxable income",
    )
    # Legacy scenario overrides. These remain optional for compatibility with
    # existing YAML files while unknown assumption keys are rejected.
    federal_standard_deduction: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional 2026 base-year federal standard deduction override",
    )
    contribution_401k_limit: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional 2026 base-year 401k contribution limit override",
    )
    contribution_401k_catchup: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional 2026 base-year 401k catch-up limit override",
    )
    contribution_ira_limit: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional 2026 base-year IRA contribution limit override",
    )
    contribution_ira_catchup: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional 2026 base-year IRA catch-up limit override",
    )
    contribution_hsa_limit: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional 2026 base-year HSA contribution limit override",
    )
    # FIRE calculation settings
    fire_expense_basis: Literal["max", "first_year", "current", "target"] = Field(
        default="max",
        description="How to calculate FIRE target: 'max' (highest expenses in simulation), "
        "'first_year' (starting expenses), 'current' (each year's expenses), "
        "'target' (use fire_target_expenses value)",
    )
    fire_target_expenses: float | None = Field(
        default=None,
        ge=0.0,
        description="Target annual expenses for FIRE calculation (only used if fire_expense_basis='target')",
    )
    # IRS retirement age settings (for penalty-free retirement account access)
    irs_retirement_age: float = Field(
        default=59.5,
        ge=0.0,
        le=100.0,
        description="Current IRS retirement age for penalty-free 401k/IRA withdrawals",
    )
    irs_retirement_age_increase_per_decade: float = Field(
        default=0.0,
        ge=0.0,
        lt=10.0,
        description="Expected increase in IRS retirement age per decade",
    )
    hsa_nonmedical_access_age: float = Field(
        default=65.0,
        ge=0.0,
        le=100.0,
        description="Age when HSA withdrawals may be used for nonmedical spending without penalty",
    )
    # Cash buffer strategy
    cash_buffer_months: float = Field(
        default=2.0,
        ge=0.0,
        description="Target cash buffer as months of expenses. High-risk tolerance = 1-2 months, conservative = 3-6 months.",
    )
    # Monte Carlo mode options
    use_conservative_defaults: bool = Field(
        default=False,
        description="If True, reduces return means by 1% and increases stddevs by 20% for stress testing",
    )

    @model_serializer(mode="wrap")
    def serialize_assumptions(self, handler: SerializerFunctionWrapHandler) -> dict:
        # An omitted state rate follows the policy calendar. Persist explicit
        # overrides even when their value equals the 2026 base-year rate.
        data = handler(self)
        if "state_tax_rate" not in self.model_fields_set:
            data.pop("state_tax_rate", None)
        return data

    @model_validator(mode="after")
    def handle_legacy_inflation_rate(self) -> "Assumptions":
        """Convert legacy single inflation_rate to category-specific rates."""
        if self.inflation_rate is not None:
            # Use the legacy rate as the general rate
            self.inflation_rates = CategoryInflationRates(
                general=self.inflation_rate,
                healthcare=Distribution(mean=0.055, stddev=0.015),  # Default healthcare
                education=Distribution(mean=0.04, stddev=0.01),  # Default education
                housing=Distribution(mean=0.03, stddev=0.015),  # Default housing
            )
            logger.info("Converted legacy inflation_rate to inflation_rates.general")
        if self.fire_expense_basis == "target" and self.fire_target_expenses is None:
            raise ValueError(
                "fire_target_expenses is required when fire_expense_basis is 'target'"
            )
        return self

    def get_inflation_rate(self, category: str = "general") -> Distribution:
        """Get inflation rate for a category."""
        return self.inflation_rates.get_rate(category)

    def get_irs_retirement_age(self, years_from_now: float = 0) -> float:
        """Get the projected IRS retirement age for a future year.

        Args:
            years_from_now: Number of years in the future

        Returns:
            Projected IRS retirement age (increases over time)
        """
        decades = years_from_now / 10.0
        return self.irs_retirement_age + (decades * self.irs_retirement_age_increase_per_decade)

    def get_years_until_irs_access(
        self,
        current_age: float,
        years_from_start: float = 0,
    ) -> float:
        """Calculate years until a person can access retirement accounts.

        The IRS retirement age increases over time, so we need to find when
        the person's age will catch up to the moving target.

        Math: Person is eligible when age + t = irs_age + (t/10) * increase_per_decade
        Solving: t = (irs_age - current_age) / (1 - increase_per_decade/10)

        Args:
            current_age: Person's current age
            years_from_start: Elapsed projection time at the current age

        Returns:
            Years until IRS retirement age eligibility (0 if already eligible)
        """
        current_access_age = self.get_irs_retirement_age(years_from_start)
        if current_age >= current_access_age:
            return 0.0

        # Rate at which IRS age increases per year
        increase_per_year = self.irs_retirement_age_increase_per_decade / 10.0

        # If IRS age increases >= 1 year per year, person never catches up
        if increase_per_year >= 1.0:
            return float("inf")

        # Solve for t: current_age + t = irs_age + t * increase_per_year
        # t * (1 - increase_per_year) = irs_age - current_age
        # t = (irs_age - current_age) / (1 - increase_per_year)
        years_until = (current_access_age - current_age) / (1 - increase_per_year)

        return max(0.0, years_until)


class HealthcareConfig(ScenarioConfigModel):
    """Healthcare cost configuration across pre-Medicare and later-life years.

    Supports transitions from employer-subsidized coverage to marketplace/COBRA,
    Medicare, and optional long-term care.

    Annual cost calculation:
    - During employer coverage: employer_monthly_cost * 12
    - After employer coverage: (monthly_premium * 12) + annual_deductible +
                               (annual_out_of_pocket_max * expected_utilization)
    """

    coverage_type: Literal["individual", "family"] = Field(
        default="family",
        description="Type of healthcare coverage",
    )
    hsa_eligible: bool = True  # Existing HSA scenarios assume qualifying coverage.
    # Employer-subsidized period
    employer_subsidized_until: int | None = Field(
        default=None,
        description="Year when employer coverage ends (None if no employer coverage)",
    )
    employer_monthly_cost: float = Field(
        default=400.0,
        ge=0.0,
        description="Monthly cost while employer-subsidized",
    )
    # Post-employer coverage (ACA marketplace, COBRA, etc.)
    monthly_premium: float = Field(
        default=1500.0,
        ge=0.0,
        description="Monthly premium for marketplace/COBRA coverage",
    )
    annual_deductible: float = Field(
        default=6000.0,
        ge=0.0,
        description="Annual deductible amount",
    )
    annual_out_of_pocket_max: float = Field(
        default=12000.0,
        ge=0.0,
        description="Annual out-of-pocket maximum",
    )
    expected_utilization: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="Expected utilization as fraction of OOP max (0.0-1.0)",
    )
    # Medicare-era coverage
    medicare_start_age: int = Field(
        default=65,
        ge=0,
        description="Age at which Medicare-era costs replace pre-Medicare coverage",
    )
    medicare_monthly_premium: float = Field(
        default=0.0,
        ge=0.0,
        description="Monthly Medicare-era premium",
    )
    medicare_annual_out_of_pocket: float = Field(
        default=0.0,
        ge=0.0,
        description="Expected annual Medicare-era out-of-pocket spending",
    )
    # Optional long-term care
    long_term_care_start_age: int | None = Field(
        default=None,
        ge=0,
        description="Age at which annual long-term-care costs begin",
    )
    long_term_care_annual_cost: float = Field(
        default=0.0,
        ge=0.0,
        description="Annual long-term-care cost after its configured start age",
    )

    @model_validator(mode="after")
    def validate_long_term_care_schedule(self) -> "HealthcareConfig":
        """Ensure configured long-term-care spending has a start age."""
        if self.long_term_care_annual_cost > 0 and self.long_term_care_start_age is None:
            raise ValueError(
                "long_term_care_start_age is required when long_term_care_annual_cost is positive"
            )
        return self

    def household_costs(self, year: int, ages: list[int]) -> tuple[float, float]:
        """Return total cost and HSA-qualified cost sharing, before inflation."""
        medicare = sum(age >= self.medicare_start_age for age in ages)
        younger = len(ages) - medicare
        contracts = min(1, younger) if self.coverage_type == "family" else younger
        premiums = medicare * self.medicare_monthly_premium * 12
        qualified = medicare * self.medicare_annual_out_of_pocket
        if self.employer_subsidized_until is not None and year < self.employer_subsidized_until:
            premiums += contracts * self.employer_monthly_cost * 12
        else:
            premiums += contracts * self.monthly_premium * 12
            cost_sharing = min(self.annual_out_of_pocket_max,
                               self.annual_deductible + self.annual_out_of_pocket_max * self.expected_utilization)
            qualified += contracts * cost_sharing
        care = sum(self.long_term_care_annual_cost for age in ages
                   if self.long_term_care_start_age is not None and age >= self.long_term_care_start_age)
        return premiums + qualified + care, qualified

    def calculate_annual_cost(self, year: int, person_birth_year: int) -> float:
        return self.household_costs(year, [year - person_birth_year])[0]


# Default volatilities for Monte Carlo simulation
# Based on historical data and financial planning best practices
DEFAULT_VOLATILITIES = {
    # Asset types - based on historical volatility of underlying asset classes
    "401k": 0.15,           # Equity-heavy retirement accounts (S&P 500 ~15% annual vol)
    "roth_ira": 0.15,       # Similar to 401k
    "traditional_ira": 0.15,
    "taxable": 0.15,        # Typically equity-heavy
    "hsa": 0.12,            # Often more conservative allocation
    "real_estate": 0.08,    # Less volatile but illiquid (Case-Shiller ~5-10%)
    "other": 0.10,          # Mixed/unknown assets

    # Income volatility - job raises are somewhat predictable
    "income_growth": 0.03,  # Based on variance in annual raise distributions

    # Inflation volatility - based on historical CPI variation
    "inflation_general": 0.01,      # General CPI volatility
    "inflation_healthcare": 0.015,  # Healthcare CPI more volatile
    "inflation_education": 0.01,
    "inflation_housing": 0.015,
}


class MonteCarloConfig(ScenarioConfigModel):
    """Configuration for Monte Carlo simulation."""

    enabled: bool = False
    num_simulations: int = Field(
        default=2000,  # Increased from 1000 for better tail coverage
        ge=10,
        le=100000,
        description="Number of simulations (2000 default, 10000+ for detailed analysis)",
    )
    seed: int | None = Field(default=None, description="Random seed for reproducibility")
    percentiles: list[int] = Field(
        default_factory=lambda: [10, 25, 50, 75, 90],
        description="Unique net-worth percentiles to expose for each projected year",
    )
    detailed_analysis_mode: bool = Field(
        default=False,
        description="If True, runs 10000 simulations for better statistical coverage",
    )

    @field_validator("percentiles")
    @classmethod
    def validate_percentiles(cls, percentiles: list[int]) -> list[int]:
        """Require an observable, unambiguous set of valid percentile ranks."""
        if not percentiles:
            raise ValueError("Monte Carlo percentiles must not be empty")
        if len(percentiles) != len(set(percentiles)):
            raise ValueError("Monte Carlo percentiles must be unique")
        if any(percentile < 0 or percentile > 100 for percentile in percentiles):
            raise ValueError("Monte Carlo percentiles must be between 0 and 100")
        return percentiles

    @property
    def effective_num_simulations(self) -> int:
        """Get actual number of simulations to run."""
        if self.detailed_analysis_mode:
            return 10000
        return self.num_simulations


class InstallmentLoan(ScenarioConfigModel):
    """Outstanding principal at the opening of the first projection year."""
    name: str = Field(min_length=1)
    balance: float = Field(gt=0)
    annual_rate: float = Field(ge=0, le=1)
    remaining_months: int = Field(gt=0, le=1200)
    collateral_asset: str | None = None

    @property
    def monthly_payment(self) -> float:
        rate = self.annual_rate / 12
        if rate == 0:
            return self.balance / self.remaining_months
        return self.balance * rate / -math.expm1(-self.remaining_months * math.log1p(rate))


class Scenario(ScenarioConfigModel):
    """A complete financial scenario configuration."""

    schema_version: Literal[1] = 1
    name: str
    description: str = ""
    person: PersonConfig
    household_members: list[PersonConfig] = Field(
        default_factory=list,
        description="Additional household members besides the primary person",
    )
    income_sources: list[IncomeSource] = Field(default_factory=list)
    assets: list[Asset] = Field(default_factory=list)
    liabilities: list[InstallmentLoan] = Field(default_factory=list)
    expenses: list[Expense] = Field(default_factory=list)
    life_events: list[LifeEvent] = Field(default_factory=list)
    assumptions: Assumptions = Field(default_factory=Assumptions)
    healthcare: HealthcareConfig | None = Field(
        default=None,
        description="Healthcare cost configuration (pre-Medicare)",
    )
    start_year: int = Field(
        default=2026,
        description="Year to start the simulation (e.g., 2026)",
    )
    projection_end_age: int | None = Field(
        default=None,
        ge=0,
        description="Optional projection end age for the primary person",
    )
    monte_carlo: MonteCarloConfig = Field(default_factory=MonteCarloConfig)

    @field_validator("schema_version", mode="before")
    @classmethod
    def validate_schema_version_type(cls, value: object) -> object:
        """Keep booleans and numeric strings from masquerading as version 1."""
        if type(value) is not int:
            raise ValueError("schema_version must be the integer 1")
        return value

    @model_validator(mode="after")
    def validate_unique_item_names(self) -> "Scenario":
        """Ensure lookup keys and household owner references are unambiguous."""
        people = [self.person, *self.household_members]
        person_names = [person.name for person in people]
        duplicate_people = sorted(
            {name for name in person_names if person_names.count(name) > 1}
        )
        if duplicate_people:
            duplicates = ", ".join(repr(name) for name in duplicate_people)
            raise ValueError(
                "person and household_members names must be unique; "
                f"duplicates: {duplicates}"
            )

        for field_name in ("income_sources", "assets", "expenses"):
            items = getattr(self, field_name)
            names = [item.name for item in items]
            duplicate_names = sorted({name for name in names if names.count(name) > 1})
            if duplicate_names:
                duplicates = ", ".join(repr(name) for name in duplicate_names)
                raise ValueError(f"{field_name} names must be unique; duplicates: {duplicates}")

        valid_owners = set(person_names)
        assets_by_name = {asset.name: asset for asset in self.assets}
        for account in [*(expense.funding_account for expense in self.expenses),
                        *(event.details.get("funding_account") for event in self.life_events)]:
            if account is not None:
                asset = assets_by_name.get(account)
                if not asset or asset.type != "taxable" or not asset.liquid or asset.is_primary_residence:
                    raise ValueError("A goal funding account must name a liquid taxable account")
        loan_names = [loan.name for loan in self.liabilities]
        for event in self.life_events:
            if event.type != "asset_purchase":
                continue
            if event.details.get("financing"):
                loan_names.append(f"{event.details.get('asset_name', 'New Asset')} financing")
            if event.details.get("shortfall_loan"):
                loan_names.append(event.details["shortfall_loan"]["name"])
        if len(set(loan_names)) != len(loan_names):
            raise ValueError("liability names must be unique")
        for loan in self.liabilities:
            if loan.collateral_asset is not None and loan.collateral_asset not in assets_by_name:
                raise ValueError("loan collateral_asset must name a configured asset")
        spouse = self.assumptions.spouse_name
        if spouse is not None and (spouse not in valid_owners or spouse == self.person.name
                                   or self.assumptions.filing_status != "married_joint"):
            raise ValueError("spouse_name requires a different household member and married_joint filing status")
        for field_name in ("income_sources", "assets"):
            for item in getattr(self, field_name):
                if item.owner is not None and item.owner not in valid_owners:
                    raise ValueError(
                        f"{field_name} owner {item.owner!r} must match a household member name"
                    )
        for source in self.income_sources:
            if source.target_asset is None:
                continue
            target = assets_by_name.get(source.target_asset)
            if target is None:
                raise ValueError(
                    f"income source target_asset {source.target_asset!r} must match an asset name"
                )
            if target.type != "taxable" or not target.liquid or target.is_primary_residence:
                raise ValueError(
                    f"income source target_asset {source.target_asset!r} must be a liquid taxable account"
                )
        for event in self.life_events:
            owner = event.details.get("owner")
            if owner is not None and owner not in valid_owners:
                raise ValueError(
                    f"life event owner {owner!r} must match a household member name"
                )
            target_asset = event.details.get("target_asset")
            if target_asset is not None:
                target = assets_by_name.get(target_asset)
                if target is None:
                    raise ValueError(
                        f"life event target_asset {target_asset!r} must match an asset name"
                    )
                if (
                    target.type != "taxable"
                    or not target.liquid
                    or target.is_primary_residence
                ):
                    raise ValueError(
                        f"life event target_asset {target_asset!r} must be a liquid taxable account"
                    )
            if event.type == "asset_purchase":
                source_name = event.details.get("source_asset", "Taxable Brokerage")
                purchase_source = assets_by_name.get(source_name)
                if purchase_source is None:
                    raise ValueError(
                        f"asset purchase source_asset {source_name!r} must match an asset name"
                    )
                source_name_lower = purchase_source.name.lower()
                cash_like = not purchase_source.market_exposed if purchase_source.market_exposed is not None else any(
                    token in source_name_lower
                    for token in ("cash", "saving", "checking")
                )
                if (
                    purchase_source.type != "taxable"
                    or not purchase_source.liquid
                    or purchase_source.is_primary_residence
                    or not cash_like
                ):
                    raise ValueError(
                        "asset purchase source_asset must be a liquid, non-market-exposed "
                        "taxable cash account; sell investments explicitly before purchase"
                    )

        current_age = self.start_year - self.person.birth_year
        if self.projection_end_age is not None and self.projection_end_age < current_age:
            raise ValueError(
                "projection end age must not precede the primary person's age "
                "at the start year"
            )
        if self.assumptions.policy_calendar == "published" and self.start_year < 2026:
            raise ValueError("published policy is available for start years from 2026 onward")
        if self.simulation_years < 0:
            raise ValueError("projection end year must not precede the start year")
        return self

    @property
    def simulation_years(self) -> int:
        """Compute years through an explicit age or every member's lifespan."""
        if self.projection_end_age is not None:
            end_year = self.person.birth_year + self.projection_end_age
        else:
            end_year = max(
                person.birth_year + person.life_expectancy
                for person in (self.person, *self.household_members)
            )
        return end_year - self.start_year


class PurchaseFinding(BaseModel):
    event_index: int
    event_name: str
    year: int
    month: int
    cost: float
    available: float
    gap: float
    action: Literal["skipped", "financed"]
    loan_name: str | None = None


class LoanYear(BaseModel):
    opening_balance: float
    borrowed: float = 0.0
    principal_paid: float = 0.0
    interest_paid: float = 0.0
    closing_balance: float


class GoalFunding(BaseModel):
    """Annual goal cost and sources, net of any tax on designated account sales."""
    name: str
    kind: Literal["expense", "purchase"] = "expense"
    cost: float
    source_account: str | None = None
    from_account: float = 0.0
    from_household: float = 0.0
    unfunded: float = 0.0
    source_gap: float = 0.0
    planned_financing: float = 0.0
    gap_financing: float = 0.0


class YearlyLedger(BaseModel):
    """Annual wealth reconciliation, with internal transfers separately itemized."""
    opening_net_worth: float
    income: float
    investment_growth: float
    event_asset_change: float
    spending: float
    taxes: float
    closing_net_worth: float
    contributions_by_account: dict[str, float]
    withdrawals_by_account: dict[str, float]
    income_by_source: dict[str, float]
    spending_by_item: dict[str, float] = Field(default_factory=dict)
    healthcare_spending: float = 0.0
    goal_funding: list[GoalFunding] = Field(default_factory=list)
    skipped_purchases: list[str]
    purchase_findings: list[PurchaseFinding] = Field(default_factory=list)
    required_distributions: dict[str, float]
    loan_principal_repaid: float
    loan_interest_paid: float
    filing_status: str
    policy_year: int
    policy_projected: bool


class YearlySnapshot(BaseModel):
    """A snapshot of financial state for a single year."""

    year: int
    age: int
    gross_income: float = Field(
        description=(
            "Total gross cash inflow, including taxable income and non-taxable receipts"
        )
    )
    federal_tax: float
    state_tax: float
    fica_tax: float
    capital_gains_tax: float = Field(
        default=0.0,
        description="Tax drag from liquidating taxable or pre-tax retirement assets",
    )
    total_tax: float
    net_income: float
    total_expenses: float
    savings: float
    assets_sold: float = Field(
        default=0.0,
        description="Total assets liquidated this year to cover expenses and taxes",
    )
    shortfall_debt: float = Field(
        default=0.0,
        ge=0.0,
        description="Cumulative unfunded spending carried as a zero-interest liability",
    )
    new_shortfall_debt: float = Field(
        default=0.0,
        ge=0.0,
        description="New unfunded spending added to shortfall debt this year",
    )
    debt_repaid: float = Field(
        default=0.0,
        ge=0.0,
        description="Shortfall debt repaid from this year's positive cash flow",
    )
    assets: dict[str, float] = Field(description="Asset name -> balance")
    net_worth: float
    accessible_net_worth: float = Field(
        default=0.0,
        description="Net worth excluding retirement accounts (401k, IRA, HSA) - accessible before IRS retirement age",
    )
    post_tax_accessible_net_worth: float = Field(
        default=0.0,
        description="Liquid FIRE bridge capital after estimated taxable-sale drag and shortfall debt",
    )
    fire_net_worth: float = Field(
        default=0.0,
        description="Post-tax investable FIRE capital, net of shortfall debt",
    )
    fire_capital_target: float | None = Field(
        default=None,
        description="25 times this year's nominal spending reference under the scenario's FIRE policy.",
    )
    primary_residence_equity: float = Field(
        default=0.0,
        description="Retained primary-residence equity excluded from FIRE capital",
    )
    cumulative_taxes_paid: float = 0.0
    price_index: float = 1.0
    liabilities: dict[str, float] = Field(default_factory=dict)
    ledger: YearlyLedger | None = None
    loan_activity: dict[str, LoanYear] = Field(default_factory=dict)


class SimulationResult(BaseModel):
    """Complete results from a simulation run."""

    scenario_name: str
    snapshots: list[YearlySnapshot]
    milestones: dict[str, int | None] = Field(
        default_factory=dict,
        description="Milestone name -> year achieved (e.g., 'net_worth_1m': 2028)",
    )
    fire_target_expenses: float = Field(
        default=0.0,
        description="Start-year annual expense reference for the configured FIRE policy",
    )
    lifetime_solvency: bool = Field(
        default=False,
        description="True only if no unfunded-spending shortfall occurs through the projection",
    )
    ending_shortfall_debt: float = Field(default=0.0, ge=0.0)
    projection_end_age: int | None = None
    nominal_dollars: bool = True


class MonteCarloSnapshot(BaseModel):
    """Aggregated statistics for a single year across all Monte Carlo runs."""

    year: int
    age: int
    # Net worth percentiles
    net_worth_p10: float
    net_worth_p25: float
    net_worth_p50: float  # median
    net_worth_p75: float
    net_worth_p90: float
    net_worth_mean: float
    net_worth_stddev: float
    net_worth_percentiles: dict[int, float] = Field(
        default_factory=dict,
        description=(
            "Configured percentile rank -> cross-sectional net worth for this year"
        ),
    )
    start_year_net_worth_percentiles: dict[int, float] | None = Field(
        default=None,
        description="Optional percentiles after deflating each completed path by its own price index.",
    )
    # Other aggregated metrics
    gross_income_median: float = Field(
        description="Median total gross cash inflow across simulation paths"
    )
    total_expenses_median: float
    savings_median: float
    shortfall_debt_median: float = Field(
        default=0.0,
        ge=0.0,
        description="Median cumulative unfunded-spending liability",
    )
    first_shortfall_paths: int = Field(default=0, ge=0)
    shortfall_debt_median_among_affected: float | None = Field(default=None, ge=0)
    probability_of_shortfall: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Fraction of simulations carrying shortfall debt in this year",
    )


class MilestoneProbability(BaseModel):
    """Probability of reaching a milestone across Monte Carlo runs."""

    milestone: str
    target_value: float | None = None
    probability: float  # 0.0 to 1.0 - probability of ever reaching during simulation
    probability_by_target: float | None = None  # Probability of reaching by target year
    target_year: int | None = None  # The target year (e.g., retirement year)
    target_age: int | None = None  # The target age for context
    median_year: int | None = None  # Timing percentiles among paths reaching the milestone
    p10_year: int | None = None  # Year when 10% of runs achieve it (early achievers)
    p90_year: int | None = None  # Year when 90% of runs achieve it (late achievers)


class PurchaseFundingFailure(BaseModel):
    """Funding outcome for an event. Amounts summarize affected paths."""

    event_index: int
    event_name: str
    year: int
    month: int
    cost: float
    required: float
    available: float
    action: str = "stop"
    loan_name: str | None = None
    path_count: int = Field(ge=1)
    median_funding_gap: float = Field(ge=0)

    @property
    def gap(self) -> float:
        return self.median_funding_gap


class MonteCarloLoanYear(BaseModel):
    """Annual gap-loan activity across paths that completed the projection."""

    year: int
    originated_paths: int
    median_new_principal: float | None
    paths_with_closing_balance: int
    share_with_closing_balance: float
    median_balance_among_outstanding: float | None
    mean_closing_balance: float
    mean_principal_paid: float
    mean_interest_paid: float


class MonteCarloResult(BaseModel):
    """Results from Monte Carlo simulation."""

    scenario_name: str
    num_simulations: int
    snapshots: list[MonteCarloSnapshot]
    milestone_probabilities: list[MilestoneProbability]
    final_net_worth_distribution: list[float]  # All final net worth values
    seed: int | None = None
    gap_loan_history: dict[str, list[MonteCarloLoanYear]] = Field(default_factory=dict)
    resolved_purchase_findings: list[PurchaseFundingFailure] = Field(default_factory=list)
    purchase_funding_failures: list[PurchaseFundingFailure] = Field(default_factory=list)
    shortfall_paths: int = Field(default=0, ge=0)
    median_peak_shortfall_among_affected: float | None = Field(default=None, ge=0)
    lifetime_solvency_probability: float = Field(
        default=0.0, ge=0.0, le=1.0,
        description="Share of all attempted paths that complete the projection without a funding shortfall.",
    )

    nominal_dollars: bool = True

    @property
    def completed_paths(self) -> int:
        return len(self.final_net_worth_distribution)
