"""Installment balances and owner-lifetime retirement distributions."""

from futurebucks.models import InstallmentLoan, LoanYear, Scenario


class LoanBook:
    """Track each contract separately; new borrowing starts payments next month."""

    def __init__(self, loans: list[InstallmentLoan]):
        self.contracts = {loan.name: loan for loan in loans}
        self.balances = {loan.name: loan.balance for loan in loans}
        self.payments = {loan.name: loan.monthly_payment for loan in loans}
        self.months_left = {loan.name: loan.remaining_months for loan in loans}
        self.year: dict[str, LoanYear] = {}

    def begin_year(self) -> None:
        self.year = {
            name: LoanYear(opening_balance=balance, closing_balance=balance)
            for name, balance in self.balances.items()
            if balance > 0
        }

    def borrow(self, loan: InstallmentLoan) -> None:
        if loan.name in self.contracts:
            raise ValueError(f"Loan name already in use: {loan.name}")
        self.contracts[loan.name] = loan
        self.balances[loan.name] = loan.balance
        self.payments[loan.name] = loan.monthly_payment
        self.months_left[loan.name] = loan.remaining_months
        self.year[loan.name] = LoanYear(
            opening_balance=0, borrowed=loan.balance, closing_balance=loan.balance
        )

    def pay_month(self) -> None:
        for name, activity in self.year.items():
            balance = self.balances[name]
            if balance <= 0:
                continue
            interest = balance * self.contracts[name].annual_rate / 12
            principal = min(balance, self.payments[name] - interest)
            self.months_left[name] -= 1
            if self.months_left[name] == 0 or balance - principal < 1e-8:
                principal = balance
            self.balances[name] = balance - principal
            activity.interest_paid += interest
            activity.principal_paid += principal
            activity.closing_balance = self.balances[name]


# IRS Publication 590-B, Appendix B, Table III (ages 72 through 120+).
_UNIFORM_LIFETIME = (
    27.4,
    26.5,
    25.5,
    24.6,
    23.7,
    22.9,
    22.0,
    21.1,
    20.2,
    19.4,
    18.5,
    17.7,
    16.8,
    16.0,
    15.2,
    14.4,
    13.7,
    12.9,
    12.2,
    11.5,
    10.8,
    10.1,
    9.5,
    8.9,
    8.4,
    7.8,
    7.3,
    6.8,
    6.4,
    6.0,
    5.6,
    5.2,
    4.9,
    4.6,
    4.3,
    4.1,
    3.9,
    3.7,
    3.5,
    3.4,
    3.3,
    3.1,
    3.0,
    2.9,
    2.8,
    2.7,
    2.5,
    2.3,
    2.0,
)


def take_required_distributions(
    scenario: Scenario,
    year: int,
    opening: dict[str, float],
    assets: dict[str, float],
) -> dict[str, float]:
    """Take modeled owner RMDs using preceding December balances."""
    draws: dict[str, float] = {}
    if not scenario.assumptions.required_distributions:
        return draws
    people = {p.name: p for p in [scenario.person, *scenario.household_members]}
    for account in scenario.assets:
        if account.type not in ("traditional_ira", "401k"):
            continue
        owner = people[account.owner or scenario.person.name]
        age = year - owner.birth_year
        first_age = 75 if owner.birth_year >= 1960 else 73 if owner.birth_year >= 1951 else 72
        if not first_age <= age <= owner.life_expectancy:
            continue
        divisor = _UNIFORM_LIFETIME[min(age, 120) - 72]
        amount = min(opening[account.name] / divisor, assets[account.name])
        if amount:
            draws[account.name] = amount
            assets[account.name] -= amount
    return draws
