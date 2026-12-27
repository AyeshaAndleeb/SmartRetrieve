"""Markdown tables built from results.json. No number is ever typed by hand."""

from .evaluate import NAMES

ABLATION_NAMES = {
    "token_prob": "Token probability only", "entropy": "Entropy only",
    "consistency": "Consistency only", "no_token_prob": "All minus token probability",
    "no_entropy": "All minus entropy", "no_consistency": "All minus consistency",
    "combined": "All three",
}
FAILURE_NAMES = {
    "missed_search": "Missed search (did not search, was wrong, search would have fixed it)",
    "harmful_search": "Harmful search (was right without search, wrong with it)",
    "needless_search": "Needless search (was already right)",
    "search_did_not_help": "Search did not help (wrong either way)",
}


def pct(r, signed=False):
    if r["mean"] is None:
        return "n/a"
    sign = "+" if signed else ""
    return f"{100 * r['mean']:{sign}.1f} [{100 * r['low']:{sign}.1f}, {100 * r['high']:{sign}.1f}]"


def area(r):
    return "n/a" if r["mean"] is None else f"{r['mean']:.3f} [{r['low']:.3f}, {r['high']:.3f}]"


def markdown(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def main_table(results):
    rows = []
    for name, label in NAMES.items():
        r = results["main"][name]
        latency = f"{r['latency_s']['mean']:.2f}" if "latency_s" in r else "n/a"
        rows.append([label, pct(r["accuracy"]), pct(r["em"]), pct(r["f1"]),
                     f"{r['searches']} ({100 * r['search_rate']['mean']:.0f}%)",
                     f"{r['tokens']['mean']:.0f}", latency])
    return markdown(["Method", "Accuracy %", "EM %", "F1 %", "Searches", "Tokens/q", "Latency s/q"], rows)


def difference_table(results):
    rows = [[label, *(pct(results["main"][name][f"accuracy_minus_{k}"], True)
                      for k in ("always", "never", "random"))]
            for name, label in NAMES.items() if name not in ("always", "never")]
    return markdown(["Method", "vs always", "vs never", "vs random at same rate"], rows)


def dataset_table(results):
    datasets = list(results["by_dataset"])
    rows = [[label, *(f"{pct(results['by_dataset'][d][name]['accuracy'])}, "
                      f"{100 * results['by_dataset'][d][name]['search_rate']['mean']:.0f}%"
                      for d in datasets)] for name, label in NAMES.items()]
    return markdown(["Method", *(f"{d} (accuracy, search rate)" for d in datasets)], rows)


def ablation_table(results):
    rows = []
    for name, label in ABLATION_NAMES.items():
        r, a = results["ablation"][name], results["auroc"][name]
        rows.append([label, area(a["closed_book_wrong"]), area(a["search_helps"]),
                     pct(r["accuracy"]), f"{100 * r['search_rate']['mean']:.0f}%",
                     f"{r['tokens']['mean']:.0f}"])
    return markdown(["Signals", "AUROC: answer wrong", "AUROC: search helps", "Accuracy %",
                     "Search rate", "Tokens/q"], rows)


def router_auroc_table(results):
    rows = [[NAMES[n], area(results["auroc"][n]["closed_book_wrong"]),
             area(results["auroc"][n]["search_helps"])] for n in ("router_question", "router_full")]
    return markdown(["Classifier", "AUROC: answer wrong", "AUROC: search helps"], rows)


def budget_table(results):
    budgets = list(results["fixed_budget"])
    rows = [[NAMES[name], *(f"{100 * r['accuracy']['mean']:.1f} at {100 * r['search_rate']['mean']:.0f}% "
                            f"({pct(r['accuracy_minus_random'], True)})"
                            for r in (results["fixed_budget"][b][name] for b in budgets))]
            for name in NAMES if name in results["fixed_budget"][budgets[0]]]
    return markdown(["Method", *(f"Target {100 * float(b):.0f}% searched" for b in budgets)], rows)


def price_table(results):
    prices = list(results["price_sensitivity"])
    rows = [[NAMES[name], *(f"{100 * r['accuracy']['mean']:.1f} at {100 * r['search_rate']['mean']:.0f}%"
                            for r in (results["price_sensitivity"][p][name] for p in prices))]
            for name in NAMES if name in results["price_sensitivity"][prices[0]]]
    return markdown(["Method", *(f"price {p}" for p in prices)], rows)


def all_tables(results):
    n, c = results["n"], results["outcome_counts"]
    oracle = results["oracle"]
    parts = [f"# Results: {results['config']['name']}"]
    if results["config"].get("notice"):
        parts.append(f"> **{results['config']['notice']}**")
    parts += [
        f"Model: `{results['config']['model']['name']}`. Questions: {n['train']} train, "
        f"{n['validation']} validation, {n['test']} test. Brackets are 95% bootstrap intervals.",
        "## Main comparison (test)", main_table(results),
        "## Accuracy differences in points (test, paired)", difference_table(results),
        "## By dataset", dataset_table(results),
        "## Ablation of the uncertainty signals", ablation_table(results),
        "## Classifier ranking quality", router_auroc_table(results),
        "## Fixed search budgets (accuracy at realised rate; gap to random in brackets)",
        budget_table(results),
        "## Sensitivity to the search price used in tuning", price_table(results),
        "## What searching changed (test)",
        markdown(["Right both ways", "Right only without search", "Right only with search",
                  "Wrong both ways"], [[c["both_right"], c["only_closed_right"],
                                        c["only_search_right"], c["both_wrong"]]]),
        f"A perfect router would reach {pct(oracle['accuracy'])}% accuracy while searching "
        f"{pct(oracle['search_rate'])}% of questions.",
    ]
    return "\n\n".join(parts) + "\n"


def failure_page(results):
    parts = ["# Failure examples", "Drawn at random with the fixed seed from the test set, "
             "not hand-picked. Correct means that a gold alias appears in the answer."]
    for policy, types in results["failures"].items():
        parts.append(f"## {NAMES[policy]}")
        for name, group in types.items():
            parts.append(f"### {FAILURE_NAMES[name]}: {group['count']} questions")
            for e in group["examples"]:
                parts.append(f"- **{e['question']}** (`{e['id']}`)\n"
                             f"  - Gold: {'; '.join(e['gold'])}\n"
                             f"  - Without search: {e['without_search'] or '(empty)'}\n"
                             f"  - With search: {e['with_search'] or '(empty)'}\n"
                             f"  - Pages: {'; '.join(dict.fromkeys(e['titles'])) or '(none)'}")
    return "\n\n".join(parts) + "\n"
