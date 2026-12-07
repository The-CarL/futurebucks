"""Published federal policy tables and North Carolina's enacted rate schedule.

Federal amounts come from IRS Rev. Procs. 2025-32 and 2026-35 (income tax),
Notices 2025-67 and 2026-66 (retirement), Rev. Procs. 2025-19 and 2026-24
(HSA), and the SSA Contribution and Benefit Base table (payroll). State rates
follow NC S.L. 2026-41 §44.1, excluding contingent future revenue triggers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from futurebucks.models import Scenario

FilingStatus = Literal["married_joint", "single"]


@dataclass(frozen=True)
class FilingSchedule:
    bracket_tops: tuple[int, ...]
    standard_deduction: int
    capital_gains_limits: tuple[int, int]
    roth_phaseout: tuple[int, int]


@dataclass(frozen=True)
class PolicyYear:
    married_joint: FilingSchedule
    single: FilingSchedule
    ss_wage_cap: int
    limit_401k: int
    catchup_401k: int
    enhanced_catchup_401k: int
    limit_ira: int
    catchup_ira: int
    hsa_individual: int
    hsa_family: int


POLICY = {
    2026: PolicyYear(
        married_joint=FilingSchedule(
            (24_800, 100_800, 211_400, 403_550, 512_450, 768_700),
            32_200,
            (98_900, 613_700),
            (242_000, 252_000),
        ),
        single=FilingSchedule(
            (12_400, 50_400, 105_700, 201_775, 256_225, 640_600),
            16_100,
            (49_450, 545_500),
            (153_000, 168_000),
        ),
        ss_wage_cap=184_500,
        limit_401k=24_500,
        catchup_401k=8_000,
        enhanced_catchup_401k=11_250,
        limit_ira=7_500,
        catchup_ira=1_100,
        hsa_individual=4_400,
        hsa_family=8_750,
    ),
    2027: PolicyYear(
        married_joint=FilingSchedule(
            (25_600, 104_050, 218_250, 416_650, 529_100, 793_650),
            33_200,
            (102_100, 633_600),
            (250_000, 260_000),
        ),
        single=FilingSchedule(
            (12_800, 52_025, 109_125, 208_325, 264_550, 661_375),
            16_600,
            (51_050, 563_200),
            (158_000, 173_000),
        ),
        ss_wage_cap=192_300,
        limit_401k=25_500,
        catchup_401k=8_500,
        enhanced_catchup_401k=11_750,
        limit_ira=7_500,
        catchup_ira=1_100,
        hsa_individual=4_500,
        hsa_family=9_000,
    ),
}
BRACKET_RATES = (0.10, 0.12, 0.22, 0.24, 0.32, 0.35)


def federal_brackets(schedule: FilingSchedule, factor: float = 1.0) -> list[tuple[float, float]]:
    limits = [
        (limit * factor, rate)
        for limit, rate in zip(schedule.bracket_tops, BRACKET_RATES, strict=True)
    ]
    return [*limits, (float("inf"), 0.37)]


def scenario_state_rate(scenario: Scenario, year: int) -> float:
    assumptions = scenario.assumptions
    if (
        assumptions.policy_calendar == "2026_baseline"
        or "state_tax_rate" in assumptions.model_fields_set
        or assumptions.state.upper() != "NC"
    ):
        return assumptions.state_tax_rate
    if year >= 2033:
        return 0.0299
    if year >= 2030:
        return 0.0324
    if year >= 2027:
        return 0.0349
    return 0.0399


def filing_status_for(scenario: Scenario, year: int, deaths: dict[str, int]) -> FilingStatus:
    spouse = scenario.assumptions.spouse_name
    if spouse and year > min(deaths[scenario.person.name], deaths[spouse]):
        return "single"
    return scenario.assumptions.filing_status


def policy_amount(
    published_amount: float,
    projection_factor: float,
    override: float | None,
    override_factor: float,
) -> float:
    """User overrides are expressed in 2026 dollars in both calendar modes."""
    if override is not None:
        return override * override_factor
    return published_amount * projection_factor
