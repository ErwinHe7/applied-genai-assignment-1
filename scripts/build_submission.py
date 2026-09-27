"""Build the assignment PDF. Requires reportlab; the API does not use it."""

import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak,
)

ROOT = Path(__file__).resolve().parents[1]


def build(font_dir: Path):
    for name, file in [("Body", "times.ttf"), ("BodyBold", "timesbd.ttf"),
                       ("BodyItalic", "timesi.ttf"), ("BodyBoldItalic", "timesbi.ttf")]:
        pdfmetrics.registerFont(TTFont(name, str(font_dir / file)))
    pdfmetrics.registerFontFamily("Body", normal="Body", bold="BodyBold",
                                  italic="BodyItalic", boldItalic="BodyBoldItalic")
    ink = colors.HexColor("#172332")
    blue = colors.HexColor("#183E62")
    styles = {
        "title": ParagraphStyle("title", fontName="BodyBold", fontSize=21,
                                leading=25, textColor=blue, spaceAfter=7),
        "subtitle": ParagraphStyle("subtitle", fontName="Body", fontSize=10,
                                   leading=13, textColor=colors.HexColor("#526170"), spaceAfter=12),
        "h": ParagraphStyle("h", fontName="BodyBold", fontSize=12,
                            leading=15, textColor=blue, spaceBefore=10, spaceAfter=5),
        "body": ParagraphStyle("body", fontName="Body", fontSize=10.5,
                               leading=14, textColor=ink, spaceAfter=5),
        "eq": ParagraphStyle("eq", fontName="Body", fontSize=10.5,
                             leading=14, leftIndent=12, textColor=ink, spaceAfter=6),
        "small": ParagraphStyle("small", fontName="Body", fontSize=9.5,
                                leading=13, textColor=ink, spaceAfter=5),
        "cell": ParagraphStyle("cell", fontName="Body", fontSize=10,
                               leading=13, alignment=TA_CENTER, textColor=ink),
    }
    story = []

    def p(text, style="body"):
        story.append(Paragraph(text, styles[style]))

    def h(text):
        p(text, "h")

    def eq(text):
        p(text, "eq")

    def table(rows, widths):
        data = [[Paragraph(str(c), styles["cell"]) for c in row] for row in rows]
        t = Table(data, colWidths=widths, hAlign="LEFT")
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E9EFF4")),
            ("LINEBELOW", (0, 0), (-1, 0), 0.6, blue),
            ("LINEBELOW", (0, -1), (-1, -1), 0.5, colors.HexColor("#AAB8C3")),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]))
        story.append(t)
        story.append(Spacer(1, 7))

    p("Assignment 1: Rules of Probability", "title")
    p("APANPS5560 - Applied Generative AI | Worked solutions to Assignment1-1.pdf", "subtitle")
    h("Question 1. Independent events")
    p("Given P(A) = 0.4 and P(B) = 0.3, with A and B independent:")
    eq("<b>(a)</b> P(A ∩ B) = P(A)P(B) = 0.4 × 0.3 = <b>0.12</b>.<br/>"
       "<b>(b)</b> P(A ∪ B) = P(A) + P(B) - P(A ∩ B)<br/>"
       "= 0.4 + 0.3 - 0.12 = <b>0.58</b>.")
    p("The intersection is subtracted in part (b) so outcomes in both events are counted once.")

    h("Question 2. Checking independence")
    p("Independence requires P(A | B) = P(A) when P(B) &gt; 0. Here, "
      "P(A | B) = 0.7 but P(A) = 0.5. Therefore, <b>A and B are not independent</b>.")
    eq("P(A ∩ B) = P(A | B)P(B) = 0.7 × 0.4 = 0.28.<br/>"
       "P(A)P(B) = 0.5 × 0.4 = 0.20. Since 0.28 ≠ 0.20, the product rule also fails.")

    h("Question 3. Bayes' rule")
    p("P(A) = 0.6, P(B | A) = 0.5, P(B | A′) = 0.2, and P(A′) = 1 - 0.6 = 0.4.")
    eq("P(B) = P(B | A)P(A) + P(B | A′)P(A′)<br/>"
       "= (0.5 × 0.6) + (0.2 × 0.4) = 0.30 + 0.08 = 0.38.<br/>"
       "P(A | B) = P(B | A)P(A) / P(B) = 0.30 / 0.38<br/>"
       "= <b>15/19 ≈ 0.789474 = 78.9474%</b>.")

    h("Question 4. Probability of disease after a positive test")
    p("Let D mean having the disease and + mean a positive test. P(D) = 0.02, "
      "P(+ | D) = 0.95, and P(- | D′) = 0.90. Thus P(D′) = 0.98 and the "
      "false-positive rate is P(+ | D′) = 1 - 0.90 = 0.10.")
    eq("P(+) = P(+ | D)P(D) + P(+ | D′)P(D′)<br/>"
       "= (0.95 × 0.02) + (0.10 × 0.98) = 0.019 + 0.098 = 0.117.<br/>"
       "P(D | +) = P(+ | D)P(D) / P(+) = 0.019 / 0.117<br/>"
       "= <b>19/117 ≈ 0.162393 = 16.2393%</b>.")
    p("Check using 10,000 people: 200 have the disease, with 190 positive tests; "
      "9,800 are healthy, with 980 false positives. The fraction of positive tests "
      "that are true positives is 190 / (190 + 980) = 19/117. The low prevalence "
      "explains why this probability is much lower than the 95% sensitivity.")

    story.append(PageBreak())
    p("Expected Value and Information Theory", "title")
    h("Question 5. Expected value, variance, and sample mean")
    table([
        ["<b>x</b>", "<b>P(X = x)</b>", "<b>x P(X = x)</b>", "<b>x² P(X = x)</b>"],
        [85, "0.375", "31.875", "2709.375"],
        [90, "0.375", "33.750", "3037.500"],
        [95, "0.125", "11.875", "1128.125"],
        [100, "0.125", "12.500", "1250.000"],
        ["<b>Total</b>", "<b>1.000</b>", "<b>90.000</b>", "<b>8125.000</b>"],
    ], [65, 110, 143, 174])
    p("<b>(a) Expected value.</b> Weight each possible score by its probability:")
    eq("E[X] = Σ x P(X = x)<br/>"
       "= 85(0.375) + 90(0.375) + 95(0.125) + 100(0.125)<br/>"
       "= 31.875 + 33.750 + 11.875 + 12.500 = <b>90 points</b>.")
    p("<b>(b) Variance.</b> First compute the second moment using the squared scores:")
    eq("E[X²] = 85²(0.375) + 90²(0.375) + 95²(0.125) + 100²(0.125)<br/>"
       "= 2709.375 + 3037.500 + 1128.125 + 1250.000 = 8125.<br/>"
       "Var(X) = E[X²] - (E[X])² = 8125 - 90² = <b>25 points²</b>.")
    p("<b>(c) Sample mean.</b> Add all eight observed scores and divide by eight:")
    eq("Sample mean = (85 + 90 + 85 + 95 + 90 + 85 + 100 + 90) / 8<br/>"
       "= 720 / 8 = <b>90 points</b>.")
    p("The sample mean equals E[X]. This sample's relative frequencies "
      "(3/8, 3/8, 1/8, 1/8) exactly match the distribution. Other random samples "
      "need not have the same mean.")

    h("Question 6. Entropy in bits")
    p("<b>(a)</b> For probabilities 0.4, 0.3, 0.2, and 0.1, use base-2 logarithms:")
    eq("H(X) = -Σ p(x) log<sub>2</sub> p(x)<br/>"
       "= -[0.4 log<sub>2</sub>(0.4) + 0.3 log<sub>2</sub>(0.3) "
       "+ 0.2 log<sub>2</sub>(0.2) + 0.1 log<sub>2</sub>(0.1)]<br/>"
       "= 0.528771238 + 0.521089678 + 0.464385619 + 0.332192809<br/>"
       "= <b>1.846439344671 bits ≈ 1.84644 bits</b>.")
    p("<b>(b)</b> With four equally likely messages, each has probability 1/4:")
    eq("H(X) = -4[(1/4) log<sub>2</sub>(1/4)] = -4[(1/4)(-2)] = <b>2 bits</b>.")
    p("This is the maximum entropy for four messages, log<sub>2</sub>(4) = 2. "
      "The increase is approximately 0.153561 bits.")

    story.append(PageBreak())
    p("API Implementation", "title")
    p("Assignment 1 | Source code and deployment guide", "subtitle")
    h("Implementation")
    p("The accompanying project provides a FastAPI server with a word embedding endpoint. "
      "It loads spaCy's en_core_web_md model once at startup and returns the complete "
      "300-dimensional vector for a query word as JSON. The model is installed during the "
      "Docker build, so container startup does not download it.")
    p("The project includes source code, input validation, automated API tests, a Dockerfile, "
      "Docker Compose configuration, and a README with setup and query examples.")
    h("Run with Docker")
    eq("docker compose up --build -d")
    p("Run the command from the extracted project folder. Then query the endpoint:")
    eq('curl "http://localhost:8000/embedding?word=apple"')
    p('Interactive API documentation: <link href="http://localhost:8000/docs" color="#183E62">'
      'http://localhost:8000/docs</link>')
    p('To stop the deployment, run <b>docker compose down</b>. See README.md for local Python setup, '
      'validation behavior, and Windows PowerShell examples.')
    h("GitHub and verification")
    evidence_file = ROOT / "submission_metadata.json"
    metadata = json.loads(evidence_file.read_text(encoding="utf-8")) if evidence_file.exists() else {}
    repo = metadata.get("repository_url")
    if repo:
        p('Repository: <link href="' + escape(repo) + '" color="#183E62">' + escape(repo) + '</link>')
        p("The repository is private. The instructor needs collaborator access to view it; "
          "the submission ZIP also contains the source files.")
    else:
        p("GitHub publication is pending. Source code is included in the accompanying ZIP.")
    for check in metadata.get("validation", ["Verification evidence will be recorded before delivery."]):
        p(escape(check))
    h("Reproduce the probability calculations")
    eq("python probability/verify.py")
    p("This script uses Python's standard library and exact fractions where possible. "
      "It prints each answer and verifies the calculations. Editable worked solutions are "
      "also provided in probability/solutions.md.")
    h("References")
    p("Question source: Assignment1-1.pdf supplied with the assignment.", "small")
    p('<link href="https://spacy.io/usage/linguistic-features#vectors-similarity" color="#183E62">'
      'spaCy documentation: word vectors and semantic similarity</link>', "small")
    p('<link href="https://fastapi.tiangolo.com/deployment/docker/" color="#183E62">'
      'FastAPI documentation: deployment with Docker</link>', "small")

    out = ROOT / "output" / "pdf" / "Assignment1_Submission.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#D7DEE5"))
        canvas.line(54, 40, 558, 40)
        canvas.setFont("Body", 9)
        canvas.setFillColor(colors.HexColor("#526170"))
        canvas.drawString(54, 27, "APANPS5560 | Assignment 1")
        canvas.drawRightString(558, 27, str(doc.page))
        canvas.restoreState()

    doc = SimpleDocTemplate(str(out), pagesize=(8.5*inch, 11*inch),
                            leftMargin=54, rightMargin=54, topMargin=42, bottomMargin=53,
                            title="Assignment 1: API Implementation and Rules of Probability",
                            author="", subject="Applied Generative AI - Assignment 1")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--font-dir", type=Path, default=Path("C:/Windows/Fonts"),
                        help="Folder containing times.ttf, timesbd.ttf, timesi.ttf, timesbi.ttf")
    build(parser.parse_args().font_dir)
