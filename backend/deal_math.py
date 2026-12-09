"""Transparent U.S. vehicle quote calculations."""
import math


def payment(principal: float, apr: float, months: int) -> float:
    rate = apr / 1200
    if not principal:
        return 0.0
    if not rate:
        return principal / months
    return principal * rate / -math.expm1(-months * math.log1p(rate))


def funding_limit(monthly: float, apr: float, months: int) -> float:
    return monthly / payment(1, apr, months)


def payoff(principal: float, apr: float, months: int, extra: float = 0) -> tuple[int, float]:
    if not principal:
        return 0, 0.0
    rate = apr / 1200
    installment = payment(principal, apr, months) + extra
    remaining = principal
    interest = 0.0
    for month in range(1, months + 1):
        fee = remaining * rate
        interest += fee
        remaining -= installment - fee
        if remaining <= 0.00001:
            return month, interest
    return months, interest


def lease_total(due: float, monthly: float, months: int, first_in_due: bool, end_fees: float) -> float:
    return due + monthly * (months - int(first_in_due)) + end_fees
