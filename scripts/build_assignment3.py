"""Build the Assignment 3 PDF from the measured training results."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
REPO_URL = "https://github.com/ErwinHe7/applied-genai-assignment-1/tree/assignment-3-gan"
FONT_SETS = [
    (Path("C:/Windows/Fonts"), "times.ttf", "timesbd.ttf", "timesi.ttf"),
    (Path("/usr/share/fonts/truetype/liberation"), "LiberationSerif-Regular.ttf",
     "LiberationSerif-Bold.ttf", "LiberationSerif-Italic.ttf"),
]
SERIES_1 = "#2a78d6"  # Validated chart palette: blue, then orange.
SERIES_2 = "#eb6834"
SURFACE = "#fcfcfb"
INK = "#52514e"


def loss_chart(history, selected_epoch, path):
    """Draw both training losses per epoch on one axis."""
    epochs = [row["epoch"] for row in history]
    d_loss = [row["d_loss"] for row in history]
    g_loss = [row["g_loss"] for row in history]
    figure, axis = plt.subplots(figsize=(6.4, 2.7), dpi=220, facecolor=SURFACE)
    axis.set_facecolor(SURFACE)
    axis.plot(epochs, d_loss, color=SERIES_1, linewidth=2, label="Discriminator loss")
    axis.plot(epochs, g_loss, color=SERIES_2, linewidth=2, label="Generator loss")
    axis.axvline(selected_epoch, color="#b7b6b0", linewidth=1, linestyle=(0, (3, 3)))
    top = max(max(d_loss), max(g_loss))
    axis.annotate(f"Selected: epoch {selected_epoch}", (selected_epoch, top), xytext=(-5, 0),
                  textcoords="offset points", ha="right", va="top", fontsize=8, color=INK)
    axis.set_xlabel("Epoch", fontsize=9, color=INK)
    axis.set_ylabel("Average loss", fontsize=9, color=INK)
    axis.set_ylim(bottom=0)
    axis.set_xlim(1, max(epochs))
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))  # Whole epochs only.
    axis.grid(axis="y", color="#e6e5e0", linewidth=0.7)
    axis.tick_params(colors=INK, labelsize=8, length=0)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color("#b7b6b0")
    legend = axis.legend(frameon=False, fontsize=8, loc="center right")
    for text in legend.get_texts():
        text.set_color(INK)
    figure.tight_layout()
    figure.savefig(path, facecolor=SURFACE)
    plt.close(figure)


def register_fonts():
    for folder, regular, bold, italic in FONT_SETS:
        if (folder / regular).is_file():
            for name, filename in [("Text", regular), ("TextBold", bold), ("TextItalic", italic)]:
                pdfmetrics.registerFont(TTFont(name, str(folder / filename)))
            pdfmetrics.registerFontFamily("Text", normal="Text", bold="TextBold", italic="TextItalic",
                                          boldItalic="TextBold")
            return
    raise FileNotFoundError("Times New Roman or Liberation Serif is required for math symbols.")


def build(document_date):
    register_fonts()
    ink = colors.HexColor("#182637")
    blue = colors.HexColor("#164667")
    styles = {
        "title": ParagraphStyle("title", fontName="TextBold", fontSize=21, leading=25, textColor=blue, spaceAfter=9),
        "h": ParagraphStyle("h", fontName="TextBold", fontSize=12, leading=15, textColor=blue, spaceBefore=10, spaceAfter=5, keepWithNext=1),
        "q": ParagraphStyle("q", fontName="TextBold", fontSize=10.5, leading=14, textColor=ink, spaceBefore=6, spaceAfter=3, keepWithNext=1),
        "body": ParagraphStyle("body", fontName="Text", fontSize=10.5, leading=14, textColor=ink, spaceAfter=7),
        "small": ParagraphStyle("small", fontName="Text", fontSize=9, leading=12, textColor=ink, spaceAfter=5),
        "caption": ParagraphStyle("caption", fontName="TextItalic", fontSize=9, leading=12, textColor=ink, spaceAfter=9),
        "eq": ParagraphStyle("eq", fontName="Text", fontSize=10.5, leading=14, leftIndent=14, textColor=ink, spaceAfter=5),
        "code": ParagraphStyle("code", fontName="Courier", fontSize=8.1, leading=12, textColor=ink, backColor=colors.HexColor("#F0F4F7"), borderPadding=7, spaceBefore=4, spaceAfter=12),
        "cell": ParagraphStyle("cell", fontName="Text", fontSize=9.5, leading=12, textColor=ink),
    }
    metadata = json.loads((ROOT / "models/gan_training_metrics.json").read_text(encoding="utf-8"))
    selected = metadata["selected_epoch"]
    evaluation = metadata["evaluation"]
    config = metadata["config"]
    history = metadata["history"]
    selected_row = next(row for row in history if row["epoch"] == selected)
    counts = evaluation["predicted_class_counts"]
    chart = ROOT / "examples/gan_loss_curve.png"
    loss_chart(history, selected, chart)
    story = []

    def p(text, style="body"):
        story.append(Paragraph(text, styles[style]))

    def table(rows, widths):
        cells = [[Paragraph(str(cell), styles["cell"]) for cell in row] for row in rows]
        value = Table(cells, colWidths=widths, hAlign="LEFT", repeatRows=1)
        value.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E7EFF5")),
            ("LINEBELOW", (0, 0), (-1, 0), 0.7, blue),
            ("LINEBELOW", (0, -1), (-1, -1), 0.5, colors.HexColor("#A9BCC8")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(value)
        story.append(Spacer(1, 7))

    p("Assignment 3: Generative Adversarial Networks", "title")
    p(f"APANPS5560 - Applied Generative AI | Guantao He (gh2722) | GitHub: ErwinHe7 | {document_date}", "small")
    p(f'<b>Source code:</b> <link href="{REPO_URL}" color="#164667">GitHub - Assignment 3 branch</link> '
      "(assignment-3-gan). The ZIP contains the same code and the trained weights.", "small")

    p("Part 1. PyTorch GAN architecture", "h")
    p("<font name='Courier' size='9.5'>helper_lib/model.py</font> implements the specified networks. "
      "N is the batch size, and shapes are in (N, channels, height, width) order.")
    p("<b>Generator</b> (765,761 parameters)")
    table([
        ["<b>Layer</b>", "<b>Output shape</b>", "<b>Parameters</b>"],
        ["Input: noise vector", "(N, 100)", "0"],
        ["Linear to 7 × 7 × 128, then reshape", "(N, 128, 7, 7)", "633,472"],
        ["ConvTranspose2d: 128 → 64, kernel 4, stride 2, padding 1", "(N, 64, 14, 14)", "131,136"],
        ["BatchNorm2d(64), ReLU", "(N, 64, 14, 14)", "128"],
        ["ConvTranspose2d: 64 → 1, kernel 4, stride 2, padding 1", "(N, 1, 28, 28)", "1,025"],
        ["Tanh", "(N, 1, 28, 28)", "0"],
    ], [300, 100, 68])
    p("<b>Discriminator</b> (138,817 parameters)")
    table([
        ["<b>Layer</b>", "<b>Output shape</b>", "<b>Parameters</b>"],
        ["Input: image", "(N, 1, 28, 28)", "0"],
        ["Conv2d: 1 → 64, kernel 4, stride 2, padding 1", "(N, 64, 14, 14)", "1,088"],
        ["LeakyReLU(0.2)", "(N, 64, 14, 14)", "0"],
        ["Conv2d: 64 → 128, kernel 4, stride 2, padding 1", "(N, 128, 7, 7)", "131,200"],
        ["BatchNorm2d(128), LeakyReLU(0.2)", "(N, 128, 7, 7)", "256"],
        ["Flatten, then Linear to one output", "(N, 1)", "6,273"],
    ], [300, 100, 68])
    p("The final Linear layer outputs one logit, and sigmoid(logit) is the real/fake probability "
      "(<font name='Courier' size='9.5'>Discriminator.probability</font>). Training uses "
      "BCEWithLogitsLoss, which applies that sigmoid inside the loss for numerical stability.")

    p("Part 2. Training and API deployment", "h")
    p(f"The GAN trained on the 60,000 MNIST training images for {config['epochs']} epochs on CPU. "
      f"Each batch had {config['batch_size']} images, with pixels scaled to [-1, 1] to match Tanh. "
      f"Both networks used Adam (learning rate {config['learning_rate']}, betas {config['betas'][0]} and "
      f"{config['betas'][1]}). Each step updates the discriminator once, then the generator once, using "
      "binary cross-entropy from the class slides.")
    p(f"GANs have no accuracy score, so I trained a separate MNIST classifier "
      f"({evaluation['classifier_test_accuracy']:.2%} test accuracy) to measure the output. "
      f"Epoch {selected} had the lowest Fréchet distance to real training digits among the saved "
      f"snapshots, so the API uses that checkpoint. On 10,000 generated digits, the distance to the "
      f"MNIST test set was {evaluation['fid_vs_test']:.1f}, against {evaluation['fid_real_train_vs_real_test']:.1f} "
      f"between real training and test digits, so generated digits remain measurably different from real ones. "
      f"All ten digit classes appeared, but unevenly: {min(counts.values()):,} images for the rarest digit "
      f"({min(counts, key=counts.get)}) and {max(counts.values()):,} for the most common ({max(counts, key=counts.get)}), "
      f"against about 1,000 each in real MNIST. The classifier's mean confidence was "
      f"{evaluation['mean_classifier_confidence']:.1%}.")
    story.append(KeepTogether([
        Image(str(ROOT / "examples/gan_samples_seed42.png"), width=205, height=205),
        Paragraph(f"Generated digits from the deployed checkpoint (seed 42).", styles["caption"]),
    ]))
    story.append(KeepTogether([
        Image(str(chart), width=440, height=186),
        Paragraph(f"Average losses by epoch. At epoch {selected}, D(x) was {selected_row['d_real']:.2f} "
                  f"and D(G(z)) was {selected_row['d_fake']:.2f}.", styles["caption"]),
    ]))
    story.append(KeepTogether([
        Paragraph("API", styles["q"]),
        Paragraph("The trained weights are in the Docker image, so no dataset or GPU is needed:", styles["body"]),
        Paragraph("docker compose up --build -d<br/>"
                  'curl "http://localhost:8000/gan/generate?num_samples=16&amp;seed=42" --output digits.png<br/>'
                  'curl "http://localhost:8000/gan/generate/json?num_samples=4&amp;seed=42"<br/>'
                  'curl "http://localhost:8000/gan/model"', styles["code"]),
    ]))
    table([
        ["<b>Endpoint</b>", "<b>Result</b>"],
        ["GET /gan/generate", "PNG grid of digits. Options: num_samples (1-64), seed, scale (1-8)."],
        ["GET /gan/generate/json", "Seed, base64 grid PNG, and a 28 × 28 base64 PNG for each digit."],
        ["GET /gan/model", "Architecture sizes, checkpoint hash, training history, and evaluation."],
        ["Earlier endpoints", "/embedding, /classify, /cnn/model, /health, and /docs still work."],
    ], [150, 318])

    p("Part 3. Theory: Building Blocks of GAN", "h")
    p("Question 1", "q")
    p("Input size I = 8, kernel K = 4, stride S = 2, padding P = 1, output padding OP = 1.")
    p("O = (I − 1) × S − 2P + K + OP = (8 − 1) × 2 − 2(1) + 4 + 1 = 14 − 2 + 4 + 1 = 17", "eq")
    p("<b>The output is 17 × 17.</b>")
    p("Question 2", "q")
    p("Stride multiplies (I − 1) in the formula, so raising S from 2 to 3 adds (I − 1) to the output "
      "size in each dimension. The output grows. With the Question 1 values:")
    p("S = 3: (8 − 1) × 3 − 2 + 4 + 1 = 24, so the output grows from 17 × 17 to 24 × 24.", "eq")
    p("Question 3", "q")
    p("<b>O = (I − 1) × S − 2P + K + OP</b>", "eq")
    p("Question 4", "q")
    p("With P = 0 and OP = 0: 32 = (16 − 1) × S + K, so 15S + K = 32. Choosing S = 2 gives K = 2.")
    p("<b>One configuration: kernel size 2, stride 2, no padding.</b> Check: (16 − 1) × 2 + 2 = 32.")
    p("Question 5", "q")
    p("Mean: μ = (6 + 8 + 10 + 6) / 4 = 30 / 4 = 7.5", "eq")
    p("Deviations from the mean: −1.5, 0.5, 2.5, −1.5", "eq")
    p("Variance: σ² = (2.25 + 0.25 + 6.25 + 2.25) / 4 = 11 / 4 = 2.75 (BatchNorm divides by n, not n − 1)", "eq")
    p("Standard deviation: σ = √2.75 ≈ 1.6583", "eq")
    p("Each normalized value is (x − μ) / σ: −1.5 / 1.6583, 0.5 / 1.6583, 2.5 / 1.6583, −1.5 / 1.6583", "eq")
    p("<b>Result: [−0.9045, 0.3015, 1.5076, −0.9045]</b>, which has mean 0 and variance 1.")
    p("Question 6", "q")
    p("ReLU: f(x) = max(0, x), so f(x) = x when x &gt; 0 and f(x) = 0 when x ≤ 0.", "eq")
    p("LeakyReLU: f(x) = x when x ≥ 0 and f(x) = αx when x &lt; 0, where α is a small positive slope. "
      "Equivalently, f(x) = max(αx, x). This assignment's discriminator uses α = 0.2.", "eq")
    p("<b>Key difference:</b> for negative inputs, ReLU outputs 0 with gradient 0, while LeakyReLU "
      "outputs αx with gradient α.")
    p("Question 7", "q")
    p("ReLU's gradient is zero for every negative input. A neuron whose inputs stay negative stops "
      "updating and can remain inactive, which is called the dying ReLU problem. LeakyReLU keeps a "
      "small nonzero gradient for negative inputs, so those neurons can still learn and recover.")
    p("This matters in a GAN in particular. The generator learns only from gradients that pass back "
      "through the discriminator, so LeakyReLU in the discriminator gives the generator more useful "
      "gradient signal.")

    p("AI use acknowledgment", "h")
    p("As the syllabus requires, this acknowledges generative AI use. I prepared this assignment with "
      "Claude (Anthropic; model Claude Opus 5.5). Claude wrote the code, ran the training and tests, and "
      "drafted the written answers. Commits it helped with carry a co-author line. I am responsible "
      "for the submitted work.")
    p("References", "h")
    for reference in [
        "Foster, D. (2024). <i>Generative deep learning</i> (2nd ed.). O'Reilly Media.",
        "Goodfellow, I., Pouget-Abadie, J., Mirza, M., Xu, B., Warde-Farley, D., Ozair, S., Courville, A., "
        "&amp; Bengio, Y. (2014). Generative adversarial nets. <i>Advances in Neural Information Processing "
        "Systems, 27</i>, 2672-2680.",
        "Heusel, M., Ramsauer, H., Unterthiner, T., Nessler, B., &amp; Hochreiter, S. (2017). GANs trained by a "
        "two time-scale update rule converge to a local Nash equilibrium. <i>Advances in Neural Information "
        "Processing Systems, 30</i>.",
        "Ioffe, S., &amp; Szegedy, C. (2015). Batch normalization: Accelerating deep network training by "
        "reducing internal covariate shift. <i>Proceedings of the 32nd International Conference on Machine Learning</i>.",
        "LeCun, Y., Bottou, L., Bengio, Y., &amp; Haffner, P. (1998). Gradient-based learning applied to document "
        "recognition. <i>Proceedings of the IEEE, 86</i>(11), 2278-2324.",
        "Maas, A. L., Hannun, A. Y., &amp; Ng, A. Y. (2013). Rectifier nonlinearities improve neural network "
        "acoustic models. <i>ICML Workshop on Deep Learning for Audio, Speech and Language Processing</i>.",
        "PyTorch. (n.d.). <i>ConvTranspose2d</i>. https://pytorch.org/docs/stable/generated/torch.nn.ConvTranspose2d.html",
        "Radford, A., Metz, L., &amp; Chintala, S. (2016). Unsupervised representation learning with deep "
        "convolutional generative adversarial networks. <i>International Conference on Learning Representations</i>.",
    ]:
        p(reference, "small")

    def footer(canvas, document):
        canvas.setFont("Text", 8.5)
        canvas.setFillColor(ink)
        canvas.drawRightString(letter[0] - 54, 30, f"Page {document.page}")

    target = ROOT / "output/pdf/Assignment3_Submission.pdf"
    target.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(str(target), pagesize=letter, leftMargin=54, rightMargin=54, topMargin=50,
                      bottomMargin=50, title="Assignment 3: Generative Adversarial Networks",
                      author="Guantao He").build(story, onFirstPage=footer, onLaterPages=footer)
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="November 4, 2026")
    build(parser.parse_args().date)
