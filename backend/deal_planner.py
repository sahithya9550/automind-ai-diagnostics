from datetime import date
from pathlib import Path
import re

import streamlit as st

from deal_math import funding_limit, lease_total, payment, payoff

MARKET = "https://www.experianplc.com/newsroom/press-releases/2026/car-segment-gains-ground-in-new-vehicle-financing-in-q3-2026--ac"


def money(value):
    return f"${value:,.2f}"


def parse_request(text):
    query = text.lower().replace(",", "")
    intent = next((label for keyword, label in (
        ("sell", "Sell or trade"), ("trade", "Sell or trade"), ("lease", "Lease"),
        ("cash", "Buy with cash"), ("finance", "Finance"),
    ) if keyword in query), "Finance")
    monthly = re.search(r"\$?\s*(\d+(?:\.\d+)?)\s*(?:/\s*(?:mo|month)\b|(?:per|a) month\b|monthly\b)", query)
    down = re.search(r"\$?\s*(\d+(?:\.\d+)?)\s*(k)?\s*(?:down|upfront)\b", query)
    budget = re.search(r"\$\s*(\d+(?:\.\d+)?)\s*(k)?", query)
    amount = lambda match: float(match.group(1)) * (1000 if match.group(2) else 1)
    return {
        "intent": intent, "monthly": float(monthly.group(1)) if monthly else None,
        "down": amount(down) if down else None,
        "budget": amount(budget) if budget and not monthly and not down and intent == "Buy with cash" else None,
    }


def ask(prompt):
    request = parse_request(prompt[:1000])
    st.session_state.deal_intent = request["intent"]
    for key, limit in (("monthly", 10000), ("down", 200000), ("budget", 500000)):
        if (value := request[key]) is not None:
            st.session_state[f"deal_{key}"] = min(float(limit), value)
    st.session_state.conversation = prompt[:1000]


def dollars(label, default, key=None, maximum=500000):
    if key and key not in st.session_state:
        st.session_state[key] = float(default)
    if key:
        return st.number_input(label, min_value=0.0, max_value=float(maximum), step=50.0, key=key)
    return st.number_input(label, min_value=0.0, max_value=float(maximum), value=float(default), step=50.0)


def finance():
    budget_column, quotes_column = st.columns([1, 1.4], gap="large")
    with budget_column:
        with st.container(border=True):
            st.subheader("Budget and reserves")
            cap = dollars("Total monthly car budget", 550, "deal_monthly", 10000)
            running = dollars("Monthly insurance, fuel and maintenance estimate", 175, maximum=10000)
            cash = dollars("Available cash for this purchase", 5000, maximum=200000)
            reserve = dollars("Cash you want to retain", 1500, maximum=200000)
            requested = dollars("Proposed down payment", 3000, "deal_down", 200000)
            down = min(requested, max(cash - reserve, 0.0))
            if down < requested:
                st.info(f"Down payment reduced to {money(down)} to respect your cash reserve.")
    with quotes_column:
        with st.container(border=True):
            st.subheader("Quotes to compare")
            a, b = st.columns(2)
            with a:
                first = dollars("Quote A out-the-door price", 22000, maximum=500000)
                apr_a = st.number_input("Quote A APR (%)", 0.0, 50.0, 8.0, step=.25)
            with b:
                second = dollars("Quote B out-the-door price (0 to skip)", 0, maximum=500000)
                apr_b = st.number_input("Quote B APR (%)", 0.0, 50.0, 9.0, step=.25)
            extra = dollars("Optional extra principal each month", 0, maximum=10000)
            monthly_room = max(0, cap - running - extra)
            target = down + funding_limit(monthly_room, apr_a, 48)
            st.metric("48-month price target at Quote A’s APR", money(target))
    available = max(cap - running, 0)
    rows = []
    for label, price, apr in (("A", first, apr_a), ("B", second, apr_b)):
        if not price:
            continue
        for term in (36, 48, 60, 72):
            upfront = min(down, price)
            principal = price - upfront
            base = payment(principal, apr, term)
            extra_used = extra if principal else 0
            months, interest = payoff(principal, apr, term, extra_used)
            rows.append({
                "Quote": label, "Term": term, "Cash down": round(upfront, 2),
                "Monthly loan": round(base, 2), "Monthly with car costs": round(base + running + extra_used, 2),
                "Paid off in": months, "Interest": round(interest, 2), "Total purchase cost": round(price + interest, 2),
                "Within budget": base + running + extra_used <= cap,
                "48-month price ceiling": round(down + funding_limit(max(0, available - extra), apr, 48), 2),
            })
    st.subheader("Your financing options")
    if not rows:
        st.info("Enter at least one written out-the-door quote.")
        return
    affordable = [row for row in rows if row["Within budget"]]
    if affordable:
        best = min(affordable, key=lambda row: (row["Total purchase cost"], row["Paid off in"], row["Term"]))
        st.success(f"Lowest modeled purchase cost within budget: Quote {best['Quote']}, {best['Term']} months, "
                   f"{money(best['Cash down'])} upfront and {money(best['Monthly loan'])} scheduled loan payment. "
                   f"With your extra principal and operating estimates the modeled monthly outlay is {money(best['Monthly with car costs'])}.")
    else:
        st.warning(f"Neither entered option fits the budget at the modeled terms. At Quote A's APR, the 48-month out-the-door target is about {money(rows[0]['48-month price ceiling'])}.")
    st.dataframe(rows, hide_index=True)
    st.caption("Use written out-the-door prices including taxes and fees. Verify lender fees, prepayment terms, and how extra payments are applied. APR is used as an estimate of the amortization rate.")


def cash():
    budget = dollars("Cash on hand for the purchase", 20000, "deal_budget")
    reserve = dollars("Cash to keep after the purchase", 2500)
    repair = dollars("Inspection and initial repair allowance", 1000)
    target = max(budget - reserve - repair, 0)
    st.metric("Maximum out-the-door target", money(target))
    first = dollars("Written out-the-door price", 17500)
    remaining = budget - first - repair - reserve
    st.write(f"Room after quote, cash reserve and initial costs: **{money(remaining)}**.")


def lease():
    cap = dollars("Total monthly car budget", 550, "deal_monthly", 10000)
    running = dollars("Monthly insurance, fuel and other costs", 175)
    cash_limit = dollars("Maximum cash due at signing", 2500)
    rows = []
    for label, column in zip(("A", "B"), st.columns(2)):
        with column:
            st.subheader(f"Lease quote {label}")
            due = dollars("Due at signing", 2000 if label == "A" else 0, f"lease_due_{label}")
            per_month = dollars("Monthly with tax (0 to skip)", 350 if label == "A" else 0, f"lease_monthly_{label}")
            term = st.number_input("Lease months", 12, 60, 36, key=f"lease_term_{label}")
            first = st.checkbox("First payment included at signing", value=True, key=f"lease_first_{label}")
            end = dollars("Expected end, mileage and wear fees", 400, f"lease_end_{label}")
            if per_month:
                total = lease_total(due, per_month, term, first, end)
                effective = total / term
                rows.append({"Quote": label, "Upfront": due, "Months": term, "Lease total": round(total, 2),
                             "Effective monthly incl. running costs": round(effective + running, 2),
                             "Within budget": due <= cash_limit and effective + running <= cap})
    if rows:
        st.dataframe(rows, hide_index=True)
        affordable = [r for r in rows if r["Within budget"]]
        if affordable:
            result = min(affordable, key=lambda r: r["Effective monthly incl. running costs"])
            st.success(f"Lowest effective monthly cost within budget: Quote {result['Quote']}. Compare mileage allowances and return terms before deciding.")
        else:
            st.warning("The entered quotes exceed your monthly or upfront limits.")


def sell():
    payoff_amount = dollars("Current lender payoff quote", 5000)
    rows = []
    for label, column in zip(("Dealer or trade offer", "Private sale offer"), st.columns(2)):
        with column:
            st.subheader(label)
            offer = dollars("Written or expected offer", 10000, f"{label}_offer")
            fees = dollars("Selling, preparation or transfer costs", 250, f"{label}_fees")
            credit = dollars("Verified trade-in tax savings", 0) if label.startswith("Dealer") else 0
            net = offer - payoff_amount - fees
            rows.append({"Option": label, "Net cash after payoff": round(net, 2), "Effective value including tax savings": round(net + credit, 2)})
    st.dataframe(rows, hide_index=True)
    best = max(rows, key=lambda row: row["Effective value including tax savings"])
    st.write(f"Highest estimated effective value: **{best['Option']}**. A negative cash result is the amount you would have to cover.")
    st.caption("Use the lender’s dated payoff quote and verify any trade-in tax rules for your state.")


css = Path(__file__).with_name("portfolio.css").read_text()
st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
st.markdown(
    '<section class="deal-hero"><strong>AutoMind Car Deal Advisor</strong>'
    '<h1>A car deal that fits your budget</h1>'
    '<p>Describe your decision, compare written quotes, and see what you would pay up front and over time.</p></section>',
    unsafe_allow_html=True,
)
if prompt := st.chat_input("For example: Finance with $450/month and $2,000 down"):
    ask(prompt)
if "conversation" in st.session_state:
    with st.chat_message("user"):
        st.write(st.session_state.conversation)
    with st.chat_message("assistant"):
        st.write(f"I opened **{st.session_state.deal_intent}**. Check the values below and enter current written quotes. I’ll show what fits and where the total cost changes.")
plan = st.segmented_control("Decision", ["Finance", "Buy with cash", "Lease", "Sell or trade"],
                            default="Finance" if "deal_intent" not in st.session_state else None,
                            key="deal_intent") or "Finance"
with st.expander("Current pricing and rate sources"):
    st.write(f"Planning date: {date.today().isoformat()}. Enter offers available to you today. Dealer inventory, lender offers and trade-in quotes change by location and credit profile.")
    st.markdown(f"[Experian Q3 2026 market report]({MARKET}) · [CFPB auto-loan comparison guide](https://www.consumerfinance.gov/consumer-tools/auto-loans/answers/) · [Browse Cars.com inventory](https://www.cars.com/shopping/)")
    st.caption("Experian reported a 6.36% national average new-car loan interest rate for Q3 2026. The planner calculations use your entered quotes.")
{"Finance": finance, "Buy with cash": cash, "Lease": lease, "Sell or trade": sell}[plan]()
