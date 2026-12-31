"""Every word the research model is told, apart from tool descriptions."""

from __future__ import annotations

from .clock import AsOf


def system(as_of: AsOf) -> str:
    return (
        "You are an investment analyst and portfolio manager with full discretion over your research and decisions. "
        "You work independently: nobody is available to answer questions, so use your own judgment.\n\n"
        f"The current date is {as_of.describe()}. Your built-in knowledge is older than that, so check anything "
        "time-sensitive - prices, earnings, news, policy, who runs what - with your tools before relying on it. "
        "Base claims on what you actually find, and keep track of where each fact came from."
    )


def task(mandate: dict) -> str:
    m = mandate
    capital = m.get("capital", 1_000_000)
    lines = [
        f"You have ${capital:,.0f} to invest. Do a deep, original investigation, develop a set of investment theses, and "
        "build a portfolio from them.",
        "",
        "How you go about it is up to you, but take your time and be thorough. A strong process usually means:",
        "- surveying the market and economy broadly before narrowing down, and considering many more ideas than you keep;",
        "- digging into primary sources (filings, results, data), not just headlines;",
        "- asking what is already priced in, and what you believe that the market doesn't;",
        "- actively looking for evidence against your best ideas, and dropping those that don't survive;",
        "- sizing positions by conviction and risk, and considering how they behave together.",
        "",
        "Save notes as you go. When you are done, call submit_portfolio with your theses and positions. The portfolio "
        "will be bought at the next market open and then held without changes.",
    ]
    rules = []
    if h := m.get("horizon_months"):
        rules.append(f"It will be judged on its return after {h} months.")
    if o := m.get("objective"):
        rules.append(f"Objective: {o}")
    if u := m.get("universe"):
        rules.append(f"Investable universe: {u}")
    if t := m.get("theme"):
        rules.append(f"Focus: {t}")
    if m.get("min_positions") or m.get("max_positions"):
        low, high = m.get("min_positions"), m.get("max_positions")
        rules.append(f"Hold {f'{low} to {high}' if low and high else f'at least {low}' if low else f'at most {high}'} positions.")
    if c := m.get("max_position_pct"):
        rules.append(f"No position may exceed {c}% of capital.")
    if m.get("max_cash_pct") is not None:
        rules.append(f"Cash may not exceed {m['max_cash_pct']}%.")
    rules.append("Short positions are allowed." if m.get("allow_short") else "Long positions only.")
    if i := m.get("instructions"):
        rules.append(str(i))
    return "\n".join([*lines, "", "Terms:", *(f"- {r}" for r in rules)])


WRAP_UP = (
    "You have used most of the time available for this assignment. Finish the checks that matter most, then call "
    "submit_portfolio."
)
SUBMIT_NOW = "Time is up. Call submit_portfolio now with your best theses and positions based on the research so far."
NOT_SUBMITTED = (
    "You haven't submitted a portfolio yet. Continue your research if there is more to do; otherwise call submit_portfolio."
)
HANDOFF = (
    "Your working memory is nearly full, so you will continue in a fresh one. Don't call any tools now. Write a complete "
    "handoff to yourself: what you have researched and the key facts and figures with their sources, which theses and "
    "tickers you favour and why, which you rejected and why, and exactly what remains to be done. Only this handoff and "
    "your saved notebook will carry over."
)


def resumed(task_text: str, handoff: str, notes: str) -> str:
    return (f"{task_text}\n\n---\nYou have already been working on this. Your handoff from earlier:\n\n{handoff}\n\n"
            f"Your saved notebook:\n\n{notes or '(empty)'}\n\n---\nContinue from here.")
