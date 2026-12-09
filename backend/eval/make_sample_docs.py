"""Generate the sample PDF corpus used by the evaluation.

These are SYNTHETIC research notes about fictional studies, written only to
exercise the pipeline. Run from backend/:  python -m eval.make_sample_docs
"""
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

OUT = Path(__file__).parent / "data" / "sample_docs"

DOCS = {
    "urban_heat_study.pdf": (
        "Urban Heat Islands in Mid-Sized Cities (Synthetic Study)",
        [
            "The Harlow Climate Lab monitored 42 street-level sensors across the city of Westbrook between "
            "May and September. Daytime surface temperatures in the industrial district averaged 6.1 degrees "
            "Celsius higher than in the riverside parks. The study defines an urban heat island as any zone "
            "that stays at least 3 degrees warmer than the city's vegetated baseline after sunset.",
            "Cool roofs painted with high-albedo coatings reduced rooftop temperatures by 11 degrees on average. "
            "However, the indoor temperature on the top floor fell by only 1.8 degrees, because poorly insulated "
            "walls continued to absorb heat. The authors conclude that cool roofs work best when combined with "
            "wall insulation retrofits.",
            "Street trees had the largest effect at pedestrian level. Blocks with canopy cover above 30 percent "
            "were 2.4 degrees cooler at 3 pm than blocks with under 10 percent cover. The lab recommends planting "
            "native species such as silver maple, which needed 40 percent less irrigation than imported species "
            "during the trial. The total cost of the tree programme was estimated at 1.2 million per year.",
        ],
    ),
    "battery_recycling_review.pdf": (
        "Lithium-Ion Battery Recycling Methods (Synthetic Review)",
        [
            "This review by the Ostrava Materials Group compares three recycling routes: pyrometallurgy, "
            "hydrometallurgy and direct recycling. Pyrometallurgy smelts cells at temperatures above 1,400 "
            "degrees Celsius and recovers cobalt and nickel, but most of the lithium is lost in the slag.",
            "Hydrometallurgy dissolves shredded black mass in acid and recovered 93 percent of lithium in the "
            "group's pilot plant. Its main drawback is wastewater: each tonne of black mass produced roughly "
            "4 cubic metres of acidic effluent that required neutralisation before discharge.",
            "Direct recycling keeps the cathode crystal structure intact and relithiates it, using 38 percent "
            "less energy than hydrometallurgy. The review notes that direct recycling only works when cells "
            "are sorted by chemistry, which is why the authors call for mandatory battery passports that record "
            "cathode type. They estimate that sorting adds 7 percent to collection costs.",
        ],
    ),
    "sleep_memory_trial.pdf": (
        "Sleep Timing and Memory Consolidation (Synthetic Trial)",
        [
            "The Kestrel Sleep Unit ran a randomised trial with 120 university students who learned 60 word pairs "
            "in the evening. Participants were split into a group that slept within 2 hours of learning and a group "
            "that stayed awake for 10 hours before sleeping.",
            "The early-sleep group recalled 18 percent more word pairs the next morning. The advantage remained "
            "after one week, although it shrank to 9 percent. Slow-wave sleep duration was the strongest predictor "
            "of recall, with each extra 10 minutes of slow-wave sleep linked to 1.5 more recalled pairs.",
            "Caffeine taken after 4 pm cut slow-wave sleep by an average of 14 minutes and removed most of the "
            "memory benefit. The authors advise students to study difficult material in the evening, sleep soon "
            "afterwards, and avoid caffeine late in the day. They list small sample size and a single age group "
            "as the main limitations.",
        ],
    ),
}


def build() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    for name, (title, pages) in DOCS.items():
        doc = SimpleDocTemplate(str(OUT / name), pagesize=A4, title=title)
        story = []
        for i, text in enumerate(pages):
            if i == 0:
                story += [Paragraph(title, styles["Title"]), Spacer(1, 12)]
            story += [Paragraph(f"Section {i + 1}", styles["Heading2"]), Paragraph(text, styles["BodyText"])]
            if i < len(pages) - 1:
                story.append(PageBreak())
        doc.build(story)
        print("wrote", OUT / name)


if __name__ == "__main__":
    build()
