"""Build the manuscript's print-size vector figures and tables from recorded outcomes."""
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
FIGS = PAPER / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

MM = 1 / 25.4
FULL_WIDTH = 168 * MM
COLUMN_WIDTH = 81.5 * MM
INK = "#18232c"
BLUE = "#284d65"
MUTED = "#4e5b65"
RULE = "#8e989f"
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.2,
    "pdf.fonttype": 42,
    "axes.unicode_minus": False,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
})


def read(path):
    with (ROOT / path).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def save(fig, name):
    # Preserve the physical page size. All figure typography is specified at print size.
    fig.savefig(
        FIGS / f"{name}.pdf", facecolor="white",
        metadata={"Creator": "TrustCourt research code", "CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


def architecture():
    """Draw the system topology at its final 150 mm article width."""
    config = json.loads((ROOT / "evidence/experiment/frozen/config.json").read_text())
    fig = plt.figure(figsize=(150 * MM, 71.5 * MM))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 150), ylim=(75.5, 4), aspect="equal")
    ax.axis("off")

    ink, secondary = "#183440", "#405A62"
    teal, mint, sea = "#226D69", "#BCE3D9", "#E4F4ED"
    rust, sand = "#9F521F", "#F2CF9D"
    wire = "#536D77"

    def label(x, y, s, size=8.1, color=secondary, **kwargs):
        ax.text(x, y, s, va="center", ha=kwargs.pop("ha", "center"), fontsize=size, color=color, **kwargs)

    def stroke(points, color=ink, lw=1.0, zorder=3, **style):
        x, y = zip(*points)
        ax.plot(x, y, color=color, lw=lw, solid_capstyle="round", solid_joinstyle="round",
                zorder=zorder, **style)

    def polygon(points, fill, edge=ink, lw=.95):
        ax.add_patch(Polygon(points, closed=True, facecolor=fill, edgecolor=edge,
                             linewidth=lw, joinstyle="round", zorder=3))

    def dot(x, y, r, fill, edge=ink, lw=.9):
        ax.add_patch(Circle((x,y), r, facecolor=fill, edgecolor=edge, lw=lw, zorder=4))

    def arrow(points, *, feedback=False):
        color = rust if feedback else wire
        ax.add_patch(FancyArrowPatch(path=MplPath(points), arrowstyle="-|>", mutation_scale=7.8,
                                     lw=.95, color=color, linestyle=(0,(3.1,2)) if feedback else "-",
                                     joinstyle="round", capstyle="round", zorder=1))

    # Independent inputs converge at the retriever. The Advocate and Challenger
    # both receive passages and send their respective records to the same graph.
    arrow([(16,15),(21.6,15),(25.2,20.5),(25.2,28),(32.9,28)])
    stroke([(16,43.5),(21.6,43.5),(25.2,37.8),(25.2,28)], wire, .95, 1)
    arrow([(47.6,27.8),(50.2,27.8),(56.2,14.8),(60.2,14.8)])
    arrow([(47.6,28.4),(50.2,28.4),(56.2,43.7),(60.2,43.7)])
    arrow([(75.5,14.8),(80.5,14.8),(87.3,25.5),(89.8,26.2)])
    arrow([(75.1,43.7),(79.4,43.7),(84.2,31.4),(90.2,31.4)])
    arrow([(67.7,32.5),(67.7,37.6)])
    arrow([(105.3,27.9),(115.5,27.9)])
    # Actions branch at the policy. Amber requests from either the Challenger or
    # the judge share one return path, which does not pass through the sources.
    arrow([(128.6,27.9),(130.7,27.9),(132.9,20.8),(134.5,20.8)])
    arrow([(130.7,27.9),(132.9,34.6),(134.5,34.6)])
    arrow([(122,35.7),(122,62.8),(40.2,62.8),(40.2,49.3)], feedback=True)
    stroke([(67.7,58.4),(67.7,62.8)], rust, .95, 1, linestyle=(0,(3.1,2)))
    dot(67.7,62.8,.58,rust,rust,.2)

    # Legal corpus: two source sheets, one turned corner, one marked passage.
    polygon([(4.6,8.0),(13.8,8.0),(13.8,19.0),(4.6,19.0)], mint, teal)
    polygon([(6.3,6.3),(13.0,6.3),(15.5,8.8),(15.5,17.6),(6.3,17.6)], "white", teal)
    polygon([(13,6.3),(13,8.8),(15.5,8.8)], mint, teal, .65)
    stroke([(7.9,10.2),(12.9,10.2)],teal,.7)
    stroke([(7.9,12.3),(13.8,12.3)],teal,.7)
    stroke([(8.1,14.8),(12.8,14.8)],"#D3A063",2.0)
    label(12.0,23.0,"Legal corpus",9.0,ink,weight="bold")
    label(12.0,27.3,"Chunks + IDs")

    # Query router: a current utterance over its conversation history.
    polygon([(4.1,40),(13.8,40),(13.8,46),(8.2,46),(5.9,48),(6.1,46),(4.1,46)], sea, teal,.8)
    polygon([(6.1,37.7),(16.2,37.7),(16.2,43.9),(13.6,43.9),(13.7,46),(11.1,43.9),(6.1,43.9)],
            "white",teal)
    stroke([(8.1,40),(13.9,40)],teal,.75)
    stroke([(8.1,41.8),(11.3,41.8)],teal,.75)
    label(12.0,52.2,"Query router",9.0,ink,weight="bold")
    label(12.0,56.5,"History + date")

    # Hybrid index: each plane represents a ranked source list.
    for y,fill in ((30.8,mint),(28.3,sea),(25.8,"white")):
        polygon([(33.1,y),(40.2,y-3.3),(47.2,y),(40.2,y+3.35)],fill,teal,.94)
    stroke([(37.2,25.8),(40.2,24.4),(42.8,25.6)],teal,.7)
    label(40.2,38.6,"Hybrid search",9.3,ink,weight="bold")
    label(40.2,43.0,"Rank fusion")
    label(40.2,47.0,"Rerank*")

    # Advocate: highlighted source lines with a pencil marking a citation.
    stroke([(61.8,16.2),(69.2,16.2)],mint,3.5)
    stroke([(61.7,16.2),(67.9,16.2)],teal,.8)
    stroke([(61.7,19.3),(70.4,19.3)],teal,.8)
    polygon([(65.3,14.3),(66,11.8),(72.5,5.3),(74.3,7.1),(67.8,13.6)],mint,teal)
    polygon([(65.3,14.3),(66,11.8),(67.8,13.6)],"white",teal,.65)
    stroke([(71.3,6.5),(73.1,8.3)],teal,.75)
    label(67.7,24.2,"Advocate",9.7,ink,weight="bold")
    label(67.7,28.5,"Claims + citations")

    # Challenger: independent inspection of possible counterevidence.
    dot(66.0,42.2,4.0,"#FDF3E2",rust,1.3)
    stroke([(68.9,45.2),(72.6,48.9)],rust,2.0)
    stroke([(63.8,42.1),(67.8,42.1)],rust,.8)
    stroke([(64.7,43.6),(67.2,43.6)],rust,.7)
    label(67.7,52.2,"Challenger",9.7,ink,weight="bold")
    label(67.7,56.5,"Counterevidence")

    # Evidence graph: source and claim nodes with a competing (dashed) relation.
    nodes = [(91.7,23.6),(99.6,21.5),(96.4,28.4),(103.3,29.7),(92.0,33.4)]
    for a,b in ((0,2),(1,2),(2,3),(2,4)):
        stroke([nodes[a],nodes[b]],teal,1.0)
    stroke([nodes[1],nodes[3]],rust,.8,linestyle=(0,(2,1.5)))
    for i,(x,y) in enumerate(nodes):
        dot(x,y,1.75 if i==2 else 1.3,teal if i==2 else ("#F4D6AA" if i==3 else "white"),rust if i==3 else teal)
    label(96.8,39.0,"Evidence graph",9.3,ink,weight="bold")
    label(96.8,43.5,"Spans, scope, dates")
    label(96.8,47.6,"Overrides · NLI*")

    # Judge: the balance represents the policy over the surviving claim set.
    polygon([(119.6,33.6),(124.4,33.6),(125.4,34.7),(118.6,34.7)],mint,teal,.8)
    stroke([(122.0,32.9),(122.0,22.5)],teal,1.2)
    stroke([(116.2,24.4),(127.8,22.8)],teal,1.15)
    dot(122,23.6,.86,"white",teal,.8)
    for x,y in ((116.9,24.3),(127.0,22.95)):
        stroke([(x,y),(x-2.0,y+4.4),(x+2.0,y+4.4),(x,y)],teal,.68)
        polygon([(x-2.2,y+4.45),(x+2.2,y+4.45),(x+.95,y+5.4),(x-.95,y+5.4)],mint,teal,.65)
    label(122.0,12.5,"RA-ECJ judge",9.4,ink,weight="bold")
    label(122.0,16.9,"Risk + budget")

    # Terminal output labels are directly on their branches.
    label(135.5,20.7,"Answer",8.8,ink,weight="bold",ha="left")
    label(135.5,25.0,"Citations",8.1,ha="left")
    label(135.5,34.6,"Abstain",8.8,ink,weight="bold",ha="left")
    label(135.5,38.8,"Reason",8.1,ha="left")
    label(94.0,59.9,f"Retrieve more · {config['max_searches']}-search limit",8.3,rust,weight="bold")

    # Offline scoring reads the completed trace and frozen labels together.
    # Reference labels never flow back into the retriever or decision policy.
    stroke([(1,66.5),(149,66.5)], "#BBCBCB", .6)
    for i,w in enumerate((4.3,3.1,4.3)):
        stroke([(1.4,70.9+1.55*i),(1.4+w,70.9+1.55*i)],teal,.95)
    label(8.7,72.5,"Audit log",9.1,ink,weight="bold",ha="left")
    label(28.2,72.5,"Ranks, claims, decisions",8.2,ha="left")
    arrow([(69,72.5),(80,72.5)])
    label(83.5,72.5,"Offline scoring",9.1,ink,weight="bold",ha="left")
    label(113.1,72.5,"Frozen references",8.2,ha="left")

    fig.savefig(FIGS / "controller.png", dpi=260, facecolor="white",
                metadata={"Software": "TrustCourt research code"})
    save(fig, "controller")


LABELS = {
    "bm25_first": "First passage, BM25", "rrf_first": "First passage, fused",
    "no_challenger": "No countersearch", "flat": "Flat evidence records",
    "no_temporal": "No date check", "fixed_depth": "Fixed-depth search",
    "no_history": "No history", "proposed": "Full controller",
}
MECH = {
    "ordinary": "Ordinary\nrule", "exception": "Explicit\nexception", "dated": "Dated\nversions",
    "collision": "Competing\nrules", "unknown_end": "Unknown\nend date",
    "missing_rule": "Missing\nrule", "paraphrased_exception": "Reworded\nexception",
    "scoped_only": "Restricted\nscope",
}


def performance():
    rows = read("evidence/experiment/results/by_mechanism.csv")
    counts = {(r["method"], r["mechanism"]): int(r["decisions_correct"]) for r in rows}
    if any(int(r["n"]) != 6 for r in rows):
        raise ValueError("The mechanism figure assumes six turns per mechanism.")
    methods = ("bm25_first", "rrf_first", "no_challenger", "no_temporal", "no_history", "proposed")
    # Low agreement is given the greatest visual weight. Exact counts remain legible in grayscale.
    fills = ("#253e50", "#385669", "#516e7e", "#859aa5", "#b1c0c7", "#d4dfe3", "#eef2f3")
    fig = plt.figure(figsize=(FULL_WIDTH, 45 * MM))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(-2.06, 8), ylim=(0, 7.68))
    ax.axis("off")
    for j, label in enumerate(MECH.values()):
        ax.text(j + .5, 7.04, label, ha="center", va="center", fontsize=7.8, linespacing=1.13)
    for i, method in enumerate(methods):
        center = 5.80 - i
        if i == len(methods) - 1:
            center -= .30
            ax.plot([-2.04, 7.99], [center + .64] * 2, color=RULE, lw=.65)
        ax.text(-.12, center, LABELS[method], va="center", ha="right", fontsize=8.0,
                weight="bold" if method == "proposed" else "normal")
        for j, mechanism in enumerate(MECH):
            value = counts[method, mechanism]
            ax.add_patch(Rectangle((j + .015, center - .46), .97, .92, lw=0, facecolor=fills[value]))
            ax.text(j + .5, center, str(value), va="center", ha="center", fontsize=8.6,
                    color="white" if value < 3 else INK)
    save(fig, "mechanisms")


def guard_plot():
    rows = {r["arm"]: r for r in read("evidence/override-panel/results/aggregate.csv")}
    audits = {r["arm"]: r for r in read("evidence/citation_audit/results/summary.csv")}
    categories = (
        ("supported", "Supported answer"),
        ("number_only", "Right number only"),
        ("wrong_answers", "Wrong answer"),
        ("correct_abstentions", "Warranted abstention"),
        ("missed_answers", "Missed answer"),
    )
    for arm, row in rows.items():
        row["supported"] = int(audits[arm]["supported_answer"])
        row["number_only"] = int(row["correct_answers"]) - row["supported"]
        if sum(int(row[key]) for key, _ in categories) != int(row["cases"]) or int(row["cases"]) != 16:
            raise ValueError("The guard categories must account for all 16 cases in each arm.")

    fig = plt.figure(figsize=(COLUMN_WIDTH, 53 * MM))
    ax = fig.add_axes((.411, .22, .575, .61))
    ax.set(xlim=(-.45, 10.8), ylim=(-.5, 4.5))
    ax.set_axisbelow(True)
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.grid(axis="x", color="#d9dfe2", lw=.55)
    ax.set_yticks([4, 3, 2, 1, 0], [label for _, label in categories], fontsize=7.5)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.tick_params(axis="x", length=2.5, width=.5, pad=3, labelsize=7.5)
    for edge in ("top", "left", "right"):
        ax.spines[edge].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.spines["bottom"].set_linewidth(.55)
    ax.set_xlabel("Cases (out of 16)", fontsize=8, labelpad=4)
    for arm, label, dy, shape, fill in (("original", "Original reader", .19, "o", "white"),
                                         ("guarded", "With guard", -.19, "s", BLUE)):
        counts = [int(rows[arm][key]) for key, _ in categories]
        positions = [4 - i + dy for i in range(len(categories))]
        ax.plot(counts, positions, ls="", marker=shape, ms=4.5, markerfacecolor=fill,
                markeredgecolor=BLUE, markeredgewidth=.85, label=label)
        for value, y in zip(counts, positions):
            ax.annotate(str(value), (value, y), xytext=(4, 0), textcoords="offset points",
                        fontsize=7, va="center", color=INK,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": .15})
    fig.legend(*ax.get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(.99, .995),
               frameon=False, ncol=2, fontsize=7.7, handlelength=.9, handletextpad=.32,
               columnspacing=.9, borderaxespad=0)
    save(fig, "override")


def tables():
    result=read("evidence/experiment/results/aggregate.csv")
    lines=[]
    for r in result:
        values=[LABELS[r["method"]]]+[r[k] for k in ("decisions_correct","answered","correct_answers",
                                                         "correct_abstentions","wrong_answers","search_calls")]
        if r["method"]=="proposed":
            lines.append(r"\midrule")
            values[0]=r"\textbf{"+values[0]+"}"
        lines.append(" & ".join(values)+r" \\")
    (PAPER/"outcomes.tex").write_text("\n".join(lines)+"\n")
    query_results = {r["arm"]: r for r in read("evidence/query_attribution/results/aggregate.csv")}
    lines = []
    for words, label in (("none", "None"), ("filing", "Four filing terms"), ("exception", "Four exception terms")):
        cells = [label]
        for count in (1, 2):
            row = query_results[f"topic{count}_{words}"]
            cells.extend([row["agreement"], str(int(row["correct_answers"]) + int(row["wrong_answers"])),
                          row["wrong_answers"]])
        lines.append(" & ".join(cells) + r" \\")
    (PAPER/"control.tex").write_text("\n".join(lines) + "\n")

def hosted_table():
    folder = ROOT / "pilots/gapgpt-qwen/comparison"
    scores = json.loads((folder / "scores.json").read_text())
    predictions = {}
    for line in (folder / "predictions.jsonl").read_text().splitlines():
        row = json.loads(line)
        predictions[row["case_id"], row["method"]] = row

    cases = {}
    for row in scores:
        cases.setdefault(row["case_id"], {})[row["method"]] = row

    lines = []
    for case, methods in cases.items():
        direct = methods["B2"]
        prediction = predictions[case, "B2"]
        reference = direct["expected_days"] if direct["expected_status"] == "ANSWER" else "Abstain"
        cells = [r"\texttt{" + prediction["conversation_id"] + "}" if prediction["turn_id"] == 0 else "",
                 "Ordinary" if prediction["turn_id"] == 0 else "Guest", str(reference)]
        for method in ("B2", "P_open"):
            row = methods[method]
            if row["status"] == "ABSTAIN":
                cells.append("Abstained")
            elif row["answer_days"] is not None:
                cells.append(str(row["answer_days"]))
            elif row["status"] == "ANSWER":
                answer = predictions[case, method]["answer"]
                days = [str(int(x)) for x in re.findall(r"(\d+)\s*روز", answer)]
                if len(days) != 2:
                    raise ValueError(f"Review the wording for {case}/{method} before typesetting")
                cells.append("Answered (" + " and ".join(days) + ")")
            else:
                cells.append(row["status"].title())
        lines.append(" & ".join(cells) + r" \\" + ("[2pt]" if prediction["turn_id"] == 1 else ""))
    (PAPER / "hosted_outcomes.tex").write_text("\n".join(lines) + "\n")


def natural_counts():
    summary = json.loads((ROOT / "evidence/persets/summary.json").read_text())
    counts = summary["counts"]
    names = {
        "NaturalRows": "rows", "NaturalUnique": "unique_normalized_questions", "NaturalCandidates": "candidates",
        "NaturalReplies": "nonempty_text_replies_on_all_rows",
        "NaturalArticle": "with_numbered_article_mention_in_reply",
        "NaturalMultiple": "with_multiple_single_value_replies", "NaturalSame": "same_mentioned_day",
        "NaturalDifferent": "different_mentioned_days",
    }
    values = {name: counts[field] for name, field in names.items()}
    labels = read("evidence/persets/scope_labels.csv")
    if len(labels) != 32 or len({r["sample_key"] for r in labels}) != 32:
        raise ValueError("Expected one scope judgment for each of the 32 sampled candidate questions")
    for action, name in (("filing_window", "NaturalWindow"), ("other_timing", "NaturalOtherTiming"),
                         ("other_issue", "NaturalOtherIssue"), ("unclear", "NaturalUnclear")):
        values[name] = sum(r["scope"] == action for r in labels)
    if sum(values[name] for name in ("NaturalWindow", "NaturalOtherTiming", "NaturalOtherIssue", "NaturalUnclear")) != 32:
        raise ValueError("Unknown editorial scope label")
    (PAPER / "persets_counts.tex").write_text("".join(
        rf"\newcommand{{\{name}}}{{{value:,}}}" + "\n" for name, value in values.items()
    ))

def statutory_table():
    folder = ROOT / "evidence/persets"
    original = json.loads((folder / "article_retrieval.json").read_text())["methods"]
    followup = json.loads((folder / "consolidated_retrieval.json").read_text())
    variants = [original, followup["results"]["wipo_repeals_only"], followup["results"]["consolidated"]]
    lines = []
    for key, name in (("bm25", "BM25"), ("char", "Character trigrams"), ("hybrid", "Rank fusion")):
        cells = [name]
        for variant in variants:
            row = variant[key]
            if row["questions"] != followup["questions"]:
                raise ValueError("Unequal case counts across editions")
            cells.extend((str(row["hit_at_1"]), str(row["hit_at_5"])))
        lines.append(" & ".join(cells) + " " + chr(92) * 2)
    (PAPER / "statutory_ranks.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    architecture()
    performance()
    guard_plot()
    tables()
    hosted_table()
    natural_counts()
    statutory_table()
