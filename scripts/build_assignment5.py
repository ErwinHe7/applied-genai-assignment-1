"""Build the Assignment 5 submission PDF from the measured training results and verification files."""

from html import escape
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
BRANCH = "assignment-5-rl-llm"
REPO_URL = f"https://github.com/ErwinHe7/applied-genai-assignment-1/tree/{BRANCH}"
FONT_DIR = Path("/usr/share/fonts/truetype/liberation")


def fonts():
    for name, f in [("Text", "LiberationSerif-Regular.ttf"), ("TextBold", "LiberationSerif-Bold.ttf"),
                     ("TextItalic", "LiberationSerif-Italic.ttf"), ("Mono", "LiberationMono-Regular.ttf")]:
        pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / f)))
    pdfmetrics.registerFontFamily("Text", normal="Text", bold="TextBold", italic="TextItalic", boldItalic="TextBold")


def plot_curve():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hist = json.loads((ROOT / "models/rl_training_metrics.json").read_text(encoding="utf-8"))["history"]
    steps = [h["step"] for h in hist]

    def smooth(v, k=15):
        return [sum(v[max(0, i - k + 1): i + 1]) / len(v[max(0, i - k + 1): i + 1]) for i in range(len(v))]

    fig, ax1 = plt.subplots(figsize=(8, 3.4), dpi=150)
    r = [h["mean_reward"] for h in hist]
    ax1.plot(steps, r, color="#9DB0C0", lw=0.8, label="mean reward (raw)")
    ax1.plot(steps, smooth(r), color="#164667", lw=2, label="mean reward (15-step average)")
    ax1.set_xlabel("RL update")
    ax1.set_ylabel("format reward (max 4.5)")
    ax2 = ax1.twinx()
    ax2.plot(steps, smooth([100 * h["train_format_rate"] for h in hist]), color="#C2571A", lw=2,
             label="exact format, % of samples (avg)")
    ax2.set_ylabel("% exact format")
    ax2.set_ylim(0, 100)
    lines = ax1.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    labels = ax1.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
    ax1.legend(lines, labels, loc="lower right", fontsize=7.5, frameon=False)
    ax1.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    fig.tight_layout()
    out = ROOT / "evidence/assignment5_rl_curve.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out)


def main():
    plot_curve()
    fonts()
    ink, blue = colors.HexColor("#182637"), colors.HexColor("#164667")
    S = {
        "title": ParagraphStyle("t", fontName="TextBold", fontSize=20, leading=24, textColor=blue, spaceAfter=6),
        "h": ParagraphStyle("h", fontName="TextBold", fontSize=13, leading=16, textColor=blue, spaceBefore=10, spaceAfter=5, keepWithNext=1),
        "h2": ParagraphStyle("h2", fontName="TextBold", fontSize=11.5, leading=14, textColor=blue, spaceBefore=7, spaceAfter=4, keepWithNext=1),
        "body": ParagraphStyle("b", fontName="Text", fontSize=10.5, leading=14, textColor=ink, spaceAfter=6),
        "eq": ParagraphStyle("e", fontName="Text", fontSize=10.5, leading=14, leftIndent=16, textColor=ink, spaceAfter=5),
        "code": ParagraphStyle("c", fontName="Mono", fontSize=8, leading=10.5, textColor=ink,
                               backColor=colors.HexColor("#F0F4F7"), borderPadding=5, spaceBefore=3, spaceAfter=9),
        "cell": ParagraphStyle("cell", fontName="Text", fontSize=9.3, leading=11.5, textColor=ink),
        "small": ParagraphStyle("s", fontName="TextItalic", fontSize=9, leading=12, textColor=ink, spaceAfter=6),
    }
    rl = json.loads((ROOT / "models/rl_training_metrics.json").read_text(encoding="utf-8"))
    sft = json.loads((ROOT / "models/sft_training_metrics.json").read_text(encoding="utf-8"))
    http = ROOT / "evidence/assignment5_http_verification.json"
    http = json.loads(http.read_text(encoding="utf-8")) if http.exists() else None
    tests = (ROOT / "evidence/assignment5_tests.txt")
    tests = tests.read_text(encoding="utf-8").strip().splitlines()[-1] if tests.exists() else "not run"

    story = []
    P = lambda t, s="body": story.append(Paragraph(t, S[s]))

    def table(rows, widths):
        data = [[Paragraph(c if isinstance(c, str) else str(c), S["cell"]) for c in r] for r in rows]
        t = Table(data, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9DB0C0")),
                               ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E3ECF3")),
                               ("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
        story.append(t)
        story.append(Spacer(1, 7))

    P("Assignment 5: Post-Training with RL, and RL Theory", "title")
    P("APANPS5560 Applied Generative AI &nbsp;·&nbsp; Guantao (Erwin) He &nbsp;·&nbsp; "
      f'Code: <link href="{REPO_URL}" color="#164667"><u>{REPO_URL}</u></link>')

    # ---------------- Part 1 ----------------
    P("1 &nbsp; Practice: Post-Training with RL", "h")
    P("<b>Chosen format.</b> Every answer must start with <b>“That is a great question.”</b> and end with "
      "<b>“Let me know if you have any other questions.”</b>, with the actual answer in between.")
    P("<b>Base model (Module 9 step).</b> A small decoder-only Transformer (GPT) is first trained by supervised "
      "fine-tuning on question/answer pairs in the template <font name='Mono'>Question: …\\nAnswer: …</font>, "
      "with the loss only on answer tokens. It answers questions but has never seen the target format. To train "
      "on a 2-core CPU without downloading pretrained weights the model is small: "
      f"{sft['parameters']:,} parameters (4 layers, 4 heads, width 256, 192-token context, byte-level BPE "
      f"vocabulary 4,096). Data: {sft['train_pairs']:,} instruction-only Stanford Alpaca pairs "
      f"({sft['held_out_pairs']} held out). After {sft['steps']:,} steps the held-out loss is "
      f"{sft['final_eval_loss']:.2f} (perplexity {sft['final_eval_perplexity']:.0f}).")
    P("<b>RL formulation.</b>", "h2")
    table([["RL term", "In this task"],
           ["Agent / policy π<sub>θ</sub>(a|s)", "the GPT; its softmax over the vocabulary is the action distribution"],
           ["State s<sub>t</sub>", "the prompt plus all tokens generated so far"],
           ["Action a<sub>t</sub>", "the next token"],
           ["Environment", "appends the token; the episode ends at the end-of-text token or after 64 tokens"],
           ["Reward R(τ)", "rule-based format reward, given once at the end of the episode (as in DeepSeek-R1-Zero)"]],
          [130, 340])
    P("<b>Reward</b> (maximum 4.5): character similarity of the first 25 characters to the required "
      "opening and of the last 44 characters to the required closing (0–1 each, dense partial credit), +1 for an "
      "exact opening, +1 for an exact closing, +0.5 for at least 3 words of answer in between, −1 for every extra "
      "copy of either phrase, and −0.5 when the answer runs out of tokens without finishing.")
    P("<b>Reward hacking.</b> The first RL run had no repetition penalty. Within 60 updates the policy reached about "
      "90% “exact format” by answering every question with the opening phrase repeated "
      "(“That is a great question. That is a great question. Let me know if you have any other questions.”), which "
      "satisfied every reward term without answering. The penalty above makes that answer score 3.0 instead of 4.5, "
      "and the KL weight was raised from 0.02 to 0.05. All results below come from the corrected run.")
    P("<b>Why the base model sees the phrases at all.</b> Policy gradient can only reinforce behaviour the policy "
      "sometimes produces. A smoke test from a base model that had never seen the phrases raised the mean reward "
      "only from 0.48 to 0.75 in 100 updates, with no exact match. A pretrained model such as GPT-2 has seen such "
      "pleasantries in web text; to mimic that prior, each phrase was attached to a random 5% of the SFT answers "
      f"independently ({sft['phrase_exposure']['both']} of {sft['train_pairs']:,} answers have both). The base model "
      "therefore uses the full format only rarely; RL makes it consistent.")
    P("<b>Algorithm</b> (the Module 11 policy gradient, <font name='Mono'>loss = -(logp * weights).mean()</font>), "
      "with a group baseline and a KL penalty. Each step samples G = 8 answers for each of 8 questions "
      "(64 episodes). The weight of answer i is its group-relative advantage "
      "A<sub>i</sub> = (R<sub>i</sub> − mean<sub>group</sub>) / std<sub>group</sub> (GRPO style), which reduces the "
      "variance of plain REINFORCE. A KL penalty to the frozen SFT model (β = 0.05) keeps answers close to it:")
    P("L(θ) = − mean<sub>i</sub> [ A<sub>i</sub> · Σ<sub>t</sub> log π<sub>θ</sub>(a<sub>t</sub>|s<sub>t</sub>) / T<sub>i</sub> ] "
      "+ β · KL(π<sub>θ</sub> ‖ π<sub>SFT</sub>)", "eq")

    P("<b>Results</b> (300 held-out questions, temperature 0.7, top-k 50)", "h2")
    b, a = rl["before_rl"], rl["after_rl"]
    table([["", "Before RL (SFT)", "After RL"],
           ["Answers with exact format", f"{b['format_compliance']:.1%}", f"{a['format_compliance']:.1%}"],
           ["Mean format reward (max 4.5)", f"{b['mean_reward']:.2f}", f"{a['mean_reward']:.2f}"]],
          [190, 140, 140])
    P(f"RL ran {rl['steps']} policy updates ({rl['episodes']:,} episodes) in {rl['minutes']:.0f} minutes on CPU.")
    curve = ROOT / "evidence/assignment5_rl_curve.png"
    if curve.exists():
        story.append(Image(str(curve), width=440, height=190))
        P("Mean reward and exact-format rate of the training samples at each RL step.", "small")
    P("Sample answers to held-out questions", "h2")
    rows = [["Question", "Before RL", "After RL"]]
    for x, y in list(zip(rl["before_samples"], rl["after_samples"]))[:4]:
        rows.append([escape(x["question"]), escape(x["answer"]), escape(y["answer"])])
    table(rows, [110, 175, 185])
    P("The model is tiny, so the answer content is often weak; the point of the experiment is the behavior change "
      "that RL adds on top of the same base model without any labelled examples of the format.", "small")

    P("Deployment: FastAPI and Docker", "h2")
    table([["Endpoint", "Purpose"],
           ["POST /llm/answer", "answer a question; <font name='Mono'>model</font> = rl (default) or sft; returns answers, format flag, reward"],
           ["GET /llm/answer?question=…", "same with default settings, for a browser"],
           ["POST /llm/compare", "same question before RL and after RL with the same seed"],
           ["GET /llm/model", "architecture, required format, checkpoint SHA256, RL results"]], [150, 320])
    story.append(Paragraph(escape(
        "git clone --branch assignment-5-rl-llm https://github.com/ErwinHe7/applied-genai-assignment-1.git\n"
        "cd applied-genai-assignment-1 && docker compose up --build -d\n"
        "curl -X POST http://localhost:8000/llm/answer -H \"Content-Type: application/json\" \\\n"
        "     -d '{\"question\": \"Give three tips for staying healthy.\", \"seed\": 1}'").replace("\n", "<br/>"), S["code"]))
    if http:
        passed = sum(c["passed"] for c in http["checks"])
        P(f"HTTP verification against the running API: {passed}/{len(http['checks'])} checks passed; "
          f"format rate of the RL model on the check questions: {http['format_rate']:.0%}. Unit tests: {escape(tests)}.")
    P("Code: <font name='Mono'>helper_lib/llm.py</font> (GPT, sampler, log-probabilities, reward), "
      "<font name='Mono'>scripts/train_sft.py</font>, <font name='Mono'>scripts/train_rl.py</font>, "
      "<font name='Mono'>app/llm.py</font>, <font name='Mono'>app/main.py</font>, "
      "<font name='Mono'>tests/test_llm.py</font>, <font name='Mono'>.github/workflows/assignment5.yml</font>.")

    # ---------------- Part 2 ----------------
    P("2 &nbsp; Theory: Reinforcement Learning", "h")
    P("All values below are re-checked by <font name='Mono'>theory/verify_assignment5.py</font> "
      "(exact enumeration, 300,000-episode Monte Carlo, and the Q-update): 13/13 checks pass.", "small")
    P("Question 1", "h2")
    P("<b>1.</b> A state is the partial sentence. Each position holds one of 3 words, so there are 3<super>1</super> = 3 "
      "one-word states and 3<super>2</super> = 9 two-word states.")
    P("1-word: [I], [like], [pizza]<br/>2-word: [I, I], [I, like], [I, pizza], [like, I], [like, like], "
      "[like, pizza], [pizza, I], [pizza, like], [pizza, pizza]", "eq")
    P("<b>2.</b> Terminal states are full sentences: 3 × 3 × 3 = <b>27</b>. Only <b>1</b> (“I like pizza”) has a "
      "non-zero reward (+10); the other 26 give 0.")
    P("<b>3.</b> With the reward only at the end and γ = 1, the return is 10 or 0, so "
      "V(s) = 10 × P(reach “I like pizza” from s). Under the uniform policy each remaining word is the needed one "
      "with probability 1/3, independently.")
    table([["State", "Words still needed", "P(goal)", "V(s)"],
           ["(a) s<sub>0</sub> = [ ]", "I, like, pizza", "(1/3)<super>3</super> = 1/27", "10/27 ≈ <b>0.370</b>"],
           ["(b) s<sub>1</sub> = [I]", "like, pizza", "(1/3)<super>2</super> = 1/9", "10/9 ≈ <b>1.111</b>"],
           ["(c) s<sub>2</sub> = [I, like]", "pizza", "1/3", "10/3 ≈ <b>3.333</b>"],
           ["(d) s<sub>3</sub> = [I, pizza]", "impossible (2nd word is wrong)", "0", "<b>0</b>"]], [110, 150, 100, 110])
    P("Bellman check, V(s) = Σ<sub>a</sub> π(a|s)[r + γV(s′)] with r = 0 before the last word: "
      "V([I, like]) = ⅓·10 + ⅓·0 + ⅓·0 = 10/3; V([I]) = ⅓(V([I,I]) + V([I,like]) + V([I,pizza])) = ⅓(0 + 10/3 + 0) = 10/9; "
      "V([ ]) = ⅓(V([I]) + V([like]) + V([pizza])) = ⅓(10/9 + 0 + 0) = 10/27.")
    P("Question 2", "h2")
    P("<b>1.</b> Q-learning update rule:")
    P("Q(s, a) ← Q(s, a) + α [ r + γ · max<sub>a′</sub> Q(s′, a′) − Q(s, a) ]", "eq")
    P("r + γ·max<sub>a′</sub>Q(s′, a′) is the TD target (reward now plus the best value believed reachable from the "
      "next state); the bracket is the TD error; α is the fraction of the error corrected in one update.")
    P("<b>2.</b> s = [I], a = like, s′ = [I, like]. The sentence is not finished, so <b>r = 0</b>. "
      "max<sub>a′</sub> Q([I, like], a′) = max(1.0, 0.5, 2.0) = 2.0.")
    P("TD target = 0 + 1 × 2.0 = 2.0 &nbsp;&nbsp; TD error = 2.0 − 1.0 = 1.0<br/>"
      "Q([I], like) ← 1.0 + 0.5 × 1.0 = <b>1.5</b>", "eq")
    P("The estimate moves halfway (α = 0.5) from 1.0 toward the target 2.0; Q([I], I) and Q([I], pizza) are unchanged "
      "because only the action taken is updated.")

    P("AI use", "h2")
    P("As the syllabus requires: this assignment was prepared with Claude (Anthropic; model Claude Opus 5.5), which "
      "wrote the code, ran the training and tests, and drafted the written answers.")

    out = ROOT / "output/pdf/Assignment5_Submission.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(str(out), pagesize=letter, leftMargin=54, rightMargin=54, topMargin=50, bottomMargin=50,
                      title="Assignment 5 - Guantao He", author="Guantao (Erwin) He").build(story)
    print(out)


if __name__ == "__main__":
    main()
