# FutureBucks

FutureBucks is a local, scenario-driven household financial-planning simulator. It projects
income, spending, taxes, contributions, withdrawals, healthcare costs, assets, and explicit
cash shortfalls from a configured start year through a lifetime horizon. It also runs the same
accounting path with sampled assumptions for Monte Carlo analysis.

FutureBucks is useful for accumulation planning, retirement cash-flow exploration, and FIRE
screening. A FIRE result is a screening threshold—not proof that a retirement plan is safe.
Lifetime solvency and the Monte Carlo probability of avoiding a shortfall are the stronger
retirement-planning checks.

> FutureBucks is an educational personal-planning tool, not financial, investment, legal, or
> tax advice. It is designed for trusted local use and is not ready to host private financial
> data as a public or multi-user service.

## What it models

- A primary person plus named household members, with owner-specific income, retirement ages,
  Social Security inputs, retirement accounts, and per-earner payroll-tax caps.
- A lifetime projection ending at the latest modeled household member's death year by default,
  or at an explicit primary-person `projection_end_age` override.
- Annual income, category-specific inflation, spending, 2026-base-year federal/NC taxes,
  retirement contributions, liquid-asset withdrawals, retirement withdrawals after the
  configured access age, and an explicit shortfall liability when spending cannot be funded.
- Month-aware job, expense, windfall, purchase, child, and retirement events.
- Investable FIRE capital separated from retained primary-residence equity and other assets that
  are illiquid or excluded by policy.
- Monte Carlo sampling with a reproducible seed, correlated market returns, probabilistic life
  events, and per-year percentile and shortfall results.
- Streamlit scenario editing, comparison, sensitivity analysis, and result-state invalidation when
  inputs change.

All displayed dollars are nominal. A value in a future year includes the modeled inflation and
growth between the scenario start and that year; it is not expressed in today's purchasing power.

## Quick start from a clean clone

FutureBucks requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone <repository-url> futurebucks
cd futurebucks
uv sync --extra dev
mkdir -p scenarios
```

Create `scenarios/my_plan.yaml` from the minimal contract below, then start the local app:

```bash
uv run streamlit run src/futurebucks/app.py --server.address 127.0.0.1
```

Open the local address printed by Streamlit (normally `http://127.0.0.1:8501`). On a clean clone,
the scenario list is intentionally empty until you create a private YAML file or click **Load
Sample Scenarios**. The bundled starter example is copied into `scenarios/` without overwriting an
existing file; replace all generic sample inputs before relying on its output.

## Minimal household scenario

```yaml
schema_version: 1
name: "Household baseline"
description: "A deliberately simple starting point"
start_year: 2026

person:
  name: "Primary"
  birth_year: 1990
  retirement_age: 65
  life_expectancy: 95
  social_security_start_age: 67
  social_security_annual_benefit: 0  # Enter an estimate; zero means none modeled

household_members: []

income_sources:
  - name: "Primary job"
    owner: "Primary"
    income_type: "wages"
    amount: 150000
    growth_rate: 0.03
    start_year: 2026
    continues_after_retirement: false

assets:
  - name: "Primary 401k"
    owner: "Primary"
    type: "401k"
    balance: 100000
    expected_return: {type: normal, mean: 0.06, stddev: 0.15}
    liquid: false
    include_in_fire: true
  - name: "Taxable Brokerage"
    owner: "Primary"
    type: "taxable"
    balance: 50000
    tax_basis: 40000
    expected_return: {type: normal, mean: 0.06, stddev: 0.15}
    market_exposed: true
    liquid: true
    include_in_fire: true

expenses:
  - name: "Core living expenses"
    amount: 70000
    inflation_adjusted: true
    inflation_category: "general"

life_events: []

assumptions:
  inflation_rates:
    general: {mean: 0.025, stddev: 0.01}
    healthcare: {mean: 0.055, stddev: 0.015}
    education: {mean: 0.04, stddev: 0.01}
    housing: {mean: 0.03, stddev: 0.015}
  market_return_mean: 0.06
  market_return_stddev: 0.15
  asset_return_correlation: 0.75
  state: "NC"
  state_tax_rate: 0.0399
  retirement_withdrawal_tax_rate: 0.20
  social_security_taxable_fraction: 0.85
  fire_expense_basis: "max"
  cash_buffer_months: 6

monte_carlo:
  enabled: true
  num_simulations: 2000
  seed: 20260720
```

Scalar values such as `growth_rate: 0.03` remain accepted. Use a distribution mapping when you
want to specify `type`, `mean`, `stddev`, or uniform `min`/`max` explicitly.

## Scenario contract

The schema is strict: unknown fields, duplicate names, invalid dates, non-finite amounts, and owner
references that do not match a household member are rejected. Use unique names for every person,
income source, asset, and expense.

### People and income

`person` is the primary person used for chart ages and explicit `projection_end_age` overrides.
`household_members` adds other people whose names may be referenced by `owner`; without an
explicit override, the projection covers the latest life-expectancy year in the household.

Income types are `wages`, `self_employment`, `unemployment`, `passive`, `non_taxable`,
`social_security`, and `capital_gains`. `non_taxable` is spendable cash excluded from the modeled
income-tax base; use it only when the amount is genuinely already tax-free. Only wages and
self-employment income incur payroll tax. A source begins in `start_month` and ends in `end_month`
in its boundary years, so partial-year cash flow is prorated. Earned income ends at its owner's
retirement age unless `continues_after_retirement: true`; passive and Social Security sources can
continue. Overlapping ongoing earned-income sources for the same named owner are rejected.

Result field `gross_income` and the UI label “Gross Cash Inflow” include both taxable income and
non-taxable receipts. Taxable income, payroll-tax wages, and spendable cash are tracked separately.

An explicitly owned income source is active through its owner's death year and stops afterward.
When `owner` is omitted, wages, self-employment, unemployment, and Social Security sources use the
primary person for death semantics; ownerless passive, non-taxable, and capital-gains income is
household-level and follows only its configured dates. Per-person configured Social Security,
Medicare, and long-term-care amounts also stop after that person's death year. Recurring household
expenses do not automatically fall after a death; model that policy with an explicit event.

### Assets, liquidity, and ownership

Asset types are `taxable`, `401k`, `roth_ira`, `traditional_ira`, `hsa`, `real_estate`, and `other`.
Set these policy fields deliberately:

- `owner`: the person who owns an account; important for contribution and access rules. An
  ownerless retirement account uses the primary person for account access, earned-compensation
  limits, and whether contributions remain allowed after death.
- `liquid`: whether a non-retirement asset may fund a spending deficit; retirement-account
  access is governed by owner age instead.
- `include_in_fire`: whether it is eligible for the FIRE screen; a non-retirement asset must also
  be liquid to support the readiness calculation.
- `is_primary_residence`: retained home equity, always reported separately and excluded from FIRE.
- `tax_basis`: opening cost basis used to estimate tax drag when a taxable asset is sold; the
  engine then tracks after-tax deposits, transfers, purchases, and pro-rata basis reductions.
- `market_exposed`: explicit Monte Carlo treatment. When omitted, retirement accounts and
  non-cash taxable accounts are inferred as market-exposed.

The optional `assumptions.contribution_401k_limit` and `contribution_ira_limit` overrides are
per-owner statutory limits, not household totals; the HSA limit is household-level. Omit these
overrides to use the engine's current policy-year defaults.

Positive cash flow first repays any prior shortfall, then follows the configured account-allocation
policy (401k, eligible HSA, an explicit taxable income destination, Roth IRA, then general
taxable). For the general taxable remainder, the engine fills the first eligible cash-like account
to `cash_buffer_months` and then uses the first eligible taxable investment; this cash-versus-
investment choice does not depend on their order in YAML. Excess cash is rebalanced to a configured
taxable investment. 401k and Roth contributions cannot exceed modeled earned compensation. HSA
contributions stop at the modeled Medicare age, and HSA funds are not used for ordinary nonmedical
spending before `hsa_nonmedical_access_age` (65 by default). Spending deficits draw eligible
liquid taxable assets, then eligible retirement assets after the applicable owner's access age. If
no eligible asset can fund the remainder, the model records `shortfall_debt`; it never silently
discards the deficit.

### Expenses and healthcare

Recurring expenses can use `general`, `healthcare`, `education`, or `housing` inflation and can be
bounded by year and month. Mark fixed nominal payments, such as a fixed-rate mortgage payment,
with `inflation_adjusted: false`.

An optional household `healthcare` block models employer coverage, post-employer marketplace or
COBRA costs, per-person Medicare-era costs, and an optional long-term-care cost. These are planning
inputs, not premium quotes. Avoid also including the same insurance cost as a recurring expense.

### Life events

Each event has `year`, optional `month` (1–12), and optional `probability` (0–1). Supported types:

| Type | Main detail fields |
| --- | --- |
| `income_change` | `end_source_name`, `source_name`, `new_amount`, `growth_rate`, `owner`, `income_type`, `start_month`, `end_month` |
| `expense_change` | `expense_name`, `new_amount`, `inflation_adjusted`, `inflation_category`, `end_year`, `start_month`, `end_month` |
| `windfall` | `amount`, `target_asset`, `tax_treatment`, `liquidity_year`, `owner` |
| `asset_purchase` | `asset_name`, `cost`, `asset_value`, `source_asset` |
| `child` | `name`, `annual_cost`, `end_year`, `inflation_category` |
| `retirement` | optional `owner` |

Use an `income_change` to end the outgoing job when a replacement begins. Windfalls require an
explicit policy: `tax_treatment` is `net`, `wages`, `ordinary_income`, or `capital_gains`, and
`liquidity_year` can delay availability. `net` means the supplied amount is already after tax.
An explicit `target_asset` must be a liquid taxable account and controls where remaining proceeds
are deposited; it does not bypass taxes, expenses, debt repayment, or contribution limits.
Positive net windfalls enter that year's non-taxable cash flow and are allocated after the monthly
event/return loop; they are not deposited into the target in the event month and do not earn a
current-year return. A negative net windfall is an event-month draw from its required target.

An `asset_purchase` must be fully funded by a named liquid, non-market-exposed taxable cash
account. The purchase is applied before the return for its event month, so the source earns returns
only through the preceding month on cash that is spent. The newly created asset has no configured
return policy and stays at its declared value in later projections. Sell or transfer investments
to cash explicitly before a purchase. Capital-gains and asset-sale taxation remain planning-level
approximations, not tax-lot accounting.

## Reading the results

### Lifetime solvency

`lifetime_solvency` is true only when no new unfunded-spending shortfall occurs through the entire
projection. Ending net worth without the shortfall series can be misleading, so inspect both. A
projection that ends before retirement or later life is not a lifetime plan; omit
`projection_end_age` to run through the latest modeled household lifespan.

### FIRE screen

The default `fire_expense_basis: max` finds the highest modeled spending across the horizon in
start-year purchasing power, inflates that target to each future year, and applies the 4%/25×
screen. Retained primary-residence equity and assets with `include_in_fire: false` are excluded,
illiquid non-retirement property does not fund the screen, pre-tax retirement balances receive the
configured withdrawal-tax haircut, and taxable investments receive a flat 15% haircut on modeled
embedded gains. The taxable haircut uses the tracked aggregate cost basis, not tax lots. Before
each retirement account's access age—including `hsa_nonmedical_access_age` for an HSA—the screen
also requires enough post-tax accessible capital for an inflation-adjusted bridge.

Other expense policies are `first_year`, `current`, and `target` (with
`fire_target_expenses`, which is required when `target` is selected). `current` can make temporary
spending cuts look like readiness and should be used only for a specific sensitivity test.

Passing the FIRE screen does not model a dynamic withdrawal strategy, sequence-aware spending
rules, fees, RMDs, or every tax consequence. Treat “FIRE achieved” and its Monte Carlo probability
as screening outputs, not guarantees of sustainable retirement.

### Monte Carlo

Monte Carlo uses the deterministic accounting engine with sampled annual inflation, income growth,
asset returns, and event occurrence:

- `seed` makes the full run reproducible.
- An event's `probability` is sampled once per path; the event either occurs or does not.
- The deterministic projection treats every event with `probability > 0` as part of the narrative;
  a zero-probability event is disabled.
- Market-exposed assets share a Gaussian annual shock according to
  `asset_return_correlation`; account balances holding the same market are therefore not treated
  as independent diversification.
- A market-exposed scalar return uses `market_return_stddev` when no asset-specific volatility is
  supplied. For deterministic parity, set `market_return_stddev: 0` and use zero `stddev` values
  for inflation, income growth, and asset-return distributions.
- Percentiles are calculated independently in each year. The p10 series is not necessarily one
  particular simulated household path.
- `percentiles` must contain unique ranks from 0 through 100. Requested values are returned in
  each yearly snapshot's `net_worth_percentiles` mapping; the fixed p10/p25/p50/p75/p90 fields
  remain available for chart and API compatibility.
- Milestone probability means “ever reached within the configured horizon.” Probability by target
  means reached by the primary person's configured retirement year. Neither is the same as
  lifetime solvency probability.

## Tax-policy baseline

The engine uses a Married Filing Jointly planning baseline for tax year 2026: federal brackets and
the $32,200 standard deduction, $24,500 401k and $7,500 IRA limits, the $184,500 Social Security
wage base, and a 3.99% default NC income-tax rate. See the primary sources for the
[2026 federal adjustments](https://www.irs.gov/newsroom/irs-releases-tax-inflation-adjustments-for-tax-year-2026-including-amendments-from-the-one-big-beautiful-bill),
[retirement-plan limits](https://www.irs.gov/retirement-plans/cola-increases-for-dollar-limitations-on-benefits-and-contributions),
[HSA limits](https://www.irs.gov/irb/2025-21_IRB),
[Social Security wage base](https://www.ssa.gov/oact/cola/cbb.html), and
[North Carolina guidance](https://www.ncdor.gov/income-tax-withholding-tables-and-instructions-employers/open).

Future tax brackets and limits are projected by general inflation; this is a model policy, not a
claim about future law. The engine does not provide a return-level calculation and omits many
items, including filing-status choice, credits, itemized deductions, AMT, NIIT, detailed state
rules, and full Social Security taxation.

## Privacy and deployment boundary

In a source checkout, `scenarios/*.yaml` and `scenarios/*.yml` are ignored by Git. An installed
package instead stores scenarios in the platform's per-user application-data directory; set
`FUTUREBUCKS_SCENARIOS_DIR` to an absolute path to choose a different private directory. Saved
scenarios are written atomically. On supported Unix-like systems, the scenario directory is forced
to owner-only `0700` permissions and files that FutureBucks reads or saves are forced to owner-only
`0600`. Scenario file operations accept only direct YAML basenames, reject symlinks, and stay
within the configured scenario directory. Builds include only the public starter sample and
explicitly exclude private `scenarios/` and local `.claude/` state.

Gitignore and filesystem permissions are safeguards, not encryption. Scenario values still exist
on disk, in process memory, and in browser/app state. Do not commit private YAML under another
directory or paste it into issue logs. The UI fails closed unless Streamlit has an explicit
`localhost`, `127.0.0.1`, or `::1` server address; use the quick-start command above. This guard is
not a substitute for the controls required by a public service.

Public deployment would additionally require authentication and authorization, encrypted storage
and transport, tenant isolation, secret management, backup/retention policy, rate limiting,
dependency and vulnerability management, audit logs, observability, incident response, and a
reviewed privacy/security posture. Those controls are outside the current project.

## Development and verification

Install the locked development environment and run the same checks as CI:

```bash
uv sync --extra dev --frozen
uv run pytest
uv run ruff check .
uv run mypy
uv export --frozen --no-dev --no-emit-project | uvx pip-audit --disable-pip -r /dev/stdin
uv build
```

The initial mypy baseline covers the financial models and engine. The dynamic Streamlit session
state and mutable sensitivity-analysis boundary are explicitly excluded in `pyproject.toml` until
they have stable types.

CI runs on Python 3.12 and verifies install, tests, lint, type checks, the production dependency
audit, source/wheel builds, and that private scenario or local assistant-state paths are absent
from distribution artifacts.

## Known planning approximations

- Federal tax uses an MFJ baseline and state income tax is a configurable flat-rate approximation.
- Social Security benefits are user inputs; the engine does not estimate a person's SSA record or
  optimize claiming strategy.
- Long-term capital gains use simplified annual stacking, and taxable withdrawals without an
  explicit basis use a conservative fallback assumption. No tax-lot history is maintained.
- Pre-tax retirement withdrawals use a configurable effective tax haircut. Roth ordering,
  conversions, early-access exceptions, penalties, RMDs, and inherited-account rules are omitted.
- Contributions are a deterministic priority policy, not an employer-plan, match, benefit, or tax
  optimizer. Traditional IRA contributions are not automatically allocated.
- Real estate has no mortgage amortization, transaction costs, maintenance model, or sale-tax
  calculation. Financed purchases require an explicit liability model and are not inferred.
- Market shocks use a constant correlation and configured marginal distributions; there are no
  regimes, autocorrelation, fees, behavioral responses, or dynamic asset allocation.
- Event probabilities are independent Bernoulli decisions unless dependency is represented in
  separate scenarios. Mortality is a fixed horizon, not a random variable.
- Death stops person-specific income and healthcare inputs, but household spending and survivor
  tax/benefit policy do not change automatically; represent those changes explicitly.
- Healthcare and long-term-care inputs are simplified household estimates and do not model plan
  networks, subsidies, IRMAA, or claim-level spending.

## Intentional migration effects

Legacy YAML with scalar stochastic inputs remains readable, but corrected household and lifetime
semantics intentionally change results. For decision-grade scenarios:

1. Add `schema_version: 1` and run through life expectancy.
2. Add every household member and assign `owner` to earned income and retirement accounts.
3. Classify each income source and make job transitions non-overlapping, including event months.
4. Mark retained homes, liquidity, FIRE inclusion, market exposure, and taxable basis explicitly.
5. Classify every windfall's tax treatment and liquidity year.
6. Add Social Security and healthcare inputs or keep them visibly at zero—do not assume the engine
   invents missing benefits or later-life costs.
7. Use `fire_expense_basis: max`, a fixed Monte Carlo seed, and an explicit correlation policy for
   anchor scenarios.
8. Remove stale tax-year overrides unless they are intentional; 401k and IRA limit overrides are
   per owner, not household totals.

## License

MIT
