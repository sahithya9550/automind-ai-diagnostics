<div align="center">

# AutoMind

**Compare the full cost of a car purchase, loan, lease, or sale before you commit.**

<img alt="Python" src="https://img.shields.io/badge/Python-16313c">
<img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-24695c">

[Open Car Deal Advisor](https://sahithya-automind.onrender.com/) · [How it works](#how-it-works) · [Quick start](#quick-start)

</div>

![AutoMind car advisor showing budget, quote controls and a financing price target](docs/demo.webp)

## Try the workflow

1. Describe a decision in the chat, such as **Finance with $450/month and $2,000 down**, or select a decision directly.
2. Enter written out-the-door prices, lender terms, insurance and upkeep estimates, and how much cash you want to keep.
3. Compare results, then check live listings and confirm the details with the dealer or lender.

| Decision | What AutoMind calculates |
| --- | --- |
| Finance | Down payment after a cash reserve, monthly payment, total interest, term comparisons, and extra principal scenarios |
| Cash | Out-the-door price target after setting aside reserves and inspection costs |
| Lease | Cash at signing, effective monthly cost, total contractual cost, and end-of-lease allowances |
| Sell or trade | Net proceeds after payoff and fees, with an optional verified trade-in tax adjustment |

The advisor uses guided intent matching and deterministic math. It compares the quotes you enter. It links to current listing sources and labels the date and period of the published market benchmark. The **Vehicle Diagnostics Lab** in the sidebar preserves the separate synthetic OBD-II workflow.

## How it works

```mermaid
flowchart TD
    A["Describe your budget and goal"] --> B["Select decision and confirm figures"]
    B --> C["Calculate upfront, monthly, and total cost"]
    C --> D["Compare offers within budget"]
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt 'langchain>=0.3,<1'
streamlit run backend/app.py
```

The deal planner requires no model API key. Set `AUTOMIND_DEMO=1` for synthetic diagnostics without optional model-backed chat.
