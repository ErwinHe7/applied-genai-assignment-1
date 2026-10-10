"""Build the complete Assignment 2 PDF from measured training/validation evidence."""

import json
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak

ROOT = Path(__file__).resolve().parents[1]
REPO_URL = "https://github.com/ErwinHe7/applied-genai-assignment-1/tree/assignment-2-cnn"


def build():
    fonts = Path("C:/Windows/Fonts")
    if fonts.exists():
        for name, filename in [("Text", "times.ttf"), ("TextBold", "timesbd.ttf"), ("TextItalic", "timesi.ttf")]:
            pdfmetrics.registerFont(TTFont(name, str(fonts / filename)))
        pdfmetrics.registerFontFamily("Text", normal="Text", bold="TextBold", italic="TextItalic", boldItalic="TextBold")
    else:
        pdfmetrics.registerFontFamily("Text", normal="Times-Roman", bold="Times-Bold", italic="Times-Italic", boldItalic="Times-BoldItalic")
        for alias, base in [("Text", "Times-Roman"), ("TextBold", "Times-Bold"), ("TextItalic", "Times-Italic")]:
            pdfmetrics.registerFont(pdfmetrics.Font(alias, base, "WinAnsiEncoding"))
    ink = colors.HexColor("#182637")
    blue = colors.HexColor("#164667")
    styles = {
        "title": ParagraphStyle("title", fontName="TextBold", fontSize=21, leading=25, textColor=blue, spaceAfter=9),
        "h": ParagraphStyle("h", fontName="TextBold", fontSize=12, leading=15, textColor=blue, spaceBefore=10, spaceAfter=5),
        "body": ParagraphStyle("body", fontName="Text", fontSize=10.5, leading=14, textColor=ink, spaceAfter=7),
        "small": ParagraphStyle("small", fontName="Text", fontSize=9, leading=12, textColor=ink, spaceAfter=5),
        "eq": ParagraphStyle("eq", fontName="Text", fontSize=10.5, leading=14, leftIndent=14, textColor=ink, spaceAfter=7),
        "code": ParagraphStyle("code", fontName="Courier", fontSize=8.1, leading=12, textColor=ink, backColor=colors.HexColor("#F0F4F7"), borderPadding=7, spaceAfter=10),
        "cell": ParagraphStyle("cell", fontName="Text", fontSize=9.5, leading=12, textColor=ink),
    }
    metrics = json.loads((ROOT / "models/training_metrics.json").read_text())
    verification = json.loads((ROOT / "evidence/assignment2_validation.json").read_text())
    story = []

    def p(text, style="body"):
        story.append(Paragraph(text, styles[style]))

    def table(rows, widths):
        cells = [[Paragraph(str(cell), styles["cell"]) for cell in row] for row in rows]
        value = Table(cells, colWidths=widths, hAlign="LEFT")
        value.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E7EFF5")),
            ("LINEBELOW", (0, 0), (-1, 0), 0.7, blue),
            ("LINEBELOW", (0, -1), (-1, -1), 0.5, colors.HexColor("#A9BCC8")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(value)
        story.append(Spacer(1, 7))

    p("Assignment 2: Convolutional Neural Networks", "title")
    p("APANPS5560 - Applied Generative AI | GitHub: ErwinHe7 | October 10, 2026", "small")
    p(f'<b>Source code:</b> <link href="{REPO_URL}" color="#164667">GitHub - Assignment 2 branch</link>', "small")
    p("Part 1. Exact PyTorch architecture", "h")
    p("The model accepts RGB images of size 64 x 64. PyTorch stores each batch in "
      "(N, channels, height, width) order. N denotes batch size. Bias terms are included.")
    table([
        ["<b>Layer / configuration</b>", "<b>Output shape</b>", "<b>Parameters</b>"],
        ["Input", "(N, 3, 64, 64)", "0"],
        ["Conv2d: 16 filters, 3 x 3, stride 1, padding 1", "(N, 16, 64, 64)", "448"],
        ["ReLU; MaxPool2d: 2 x 2, stride 2", "(N, 16, 32, 32)", "0"],
        ["Conv2d: 32 filters, 3 x 3, stride 1, padding 1", "(N, 32, 32, 32)", "4,640"],
        ["ReLU; MaxPool2d: 2 x 2, stride 2", "(N, 32, 16, 16)", "0"],
        ["Flatten (batch axis preserved)", "(N, 8192)", "0"],
        ["Linear: 8192 to 100; ReLU", "(N, 100)", "819,300"],
        ["Linear: 100 to 10 logits", "(N, 10)", "1,010"],
        ["<b>Total</b>", "", "<b>825,398</b>"],
    ], [286, 126, 72])
    p("32 x 16 x 16 = 8192 flattened features. Parameter counts are "
      "16(3 x 3 x 3 + 1) = 448; 32(16 x 3 x 3 + 1) = 4,640; "
      "8192 x 100 + 100 = 819,300; and 100 x 10 + 10 = 1,010.", "small")
    p("Part 2. CIFAR-10 training and measured results", "h")
    p("CIFAR-10 supplies 50,000 training and 10,000 test images. A seeded split assigns "
      "45,000 images to training and 5,000 to validation. The checkpoint is chosen by validation "
      "accuracy, with validation loss breaking ties. The test set is evaluated only after selection.")
    p("Every image is converted to RGB, resized from 32 x 32 to 64 x 64 using bilinear "
      "interpolation, scaled to [0,1], and normalized channelwise. Mean = (0.4914, 0.4822, 0.4465); "
      "standard deviation = (0.2470, 0.2430, 0.2610). Training and inference share this transform.", "small")
    p(f"Training uses CrossEntropyLoss on raw logits, AdamW with initial learning rate "
      f"{metrics['training']['initial_learning_rate']} and weight decay {metrics['training']['weight_decay']}, "
      f"a cosine schedule, seed {metrics['training']['seed']}, batch size {metrics['training']['batch_size']}, "
      f"and {metrics['training']['epochs_completed']} epochs. No extra layers or data augmentation are added.", "small")
    p(f"<b>Selected epoch:</b> {metrics['validation']['selected_epoch']} | "
      f"<b>Validation accuracy:</b> {metrics['validation']['accuracy']:.2%} | "
      f"<b>Test accuracy:</b> {metrics['test']['accuracy']:.2%} "
      f"({metrics['test']['correct']:,}/{metrics['test']['samples']:,}).", "small")

    story.append(PageBreak())
    p("API and Docker deployment", "title")
    p("The Assignment 1 FastAPI application is extended with an image classifier. The existing "
      "word embedding endpoint remains available. The trained CNN checkpoint is bundled in the "
      "ZIP and Docker image; startup requires neither CIFAR-10 downloads nor retraining.")
    p("Run the submission", "h")
    p("Extract Assignment2_Submission.zip, open a terminal in its assignment2 folder, "
      "and run the following with Docker Engine / Docker Desktop active. The first image build "
      "requires internet to install pinned packages and the existing spaCy model.")
    p("docker compose up --build -d<br/>"
      "curl http://localhost:8000/health<br/>"
      "curl -X POST http://localhost:8000/classify -F &quot;file=@examples/cifar10_test_0.png&quot;", "code")
    p("In PowerShell use curl.exe in place of curl. Interactive documentation: "
      '<link href="http://localhost:8000/docs" color="#164667">http://localhost:8000/docs</link>. '
      "Stop the deployment with <font name='Courier'>docker compose down</font>.", "small")
    table([
        ["<b>Endpoint</b>", "<b>Purpose</b>"],
        ["POST /classify", "Multipart field file; returns class_id, class_name, confidence, all ten probabilities, and model identifier."],
        ["GET /cnn/model", "Architecture metadata, input shape, class order, checkpoint SHA256, and measured training/validation/test results."],
        ["GET /embedding?word=apple", "Existing 300-dimensional pretrained spaCy embedding."],
        ["GET /health; GET /docs", "Readiness and interactive OpenAPI documentation."],
    ], [158, 326])
    p("Class order and input handling", "h")
    p("Class IDs 0-9 map to airplane, automobile, bird, cat, deer, dog, frog, horse, ship, "
      "and truck. PNG, JPEG, WebP, and BMP are accepted. Grayscale and RGBA inputs are converted "
      "to RGB; EXIF orientation is applied. Maximum upload: 5 MiB and 4 million decoded pixels. "
      "Invalid/empty uploads return 422, unsupported formats return 415, and oversized images return 413.")
    p("Inference calls model.eval() and torch.inference_mode(). Softmax is applied to the ten "
      "logits, and argmax selects the returned class. Confidence is the model's softmax score; "
      "classification is limited to CIFAR-10's ten categories.")
    p("Verification and reproducibility", "h")
    for item in verification["checks"]:
        p(escape(item), "small")
    if isinstance(verification.get("docker_ci"), dict):
        p(f'<link href="{verification["docker_ci"]["html_url"]}" color="#164667">'
          'View the successful GitHub Actions Docker verification</link>.', "small")
    p("The archive contains source code, tests, trained weights, complete training history, "
      "per-class test accuracy, a confusion matrix, fixed example images, theory solutions, "
      "and deployment evidence. See README.md and VALIDATION.md for commands and limitations.", "small")
    p("README.md provides the exact training, evaluation, API test, and theory-verification commands.", "small")

    story.append(PageBreak())
    p("Part 3. Worked CNN calculations", "title")
    p("For dilation 1, apply the following formula separately to height and width. P is padding "
      "on each side, K is kernel size, and S is stride. Convolution output channels equal the "
      "number of filters; pooling preserves channels.")
    p("L<sub>out</sub> = floor((L<sub>in</sub> + 2P - K) / S) + 1", "eq")
    p("Question 1. 32 x 32 x 3 input, eight 5 x 5 filters", "h")
    p("Given L<sub>in</sub> = 32, K = 5, S = 1, and P = 0:")
    p("H<sub>out</sub> = floor((32 + 2(0) - 5) / 1) + 1 = 27 + 1 = 28.<br/>"
      "W<sub>out</sub> = floor((32 + 2(0) - 5) / 1) + 1 = 28.<br/>"
      "C<sub>out</sub> = number of filters = 8.<br/><b>Answer: 28 x 28 x 8.</b>", "eq")
    p("Each filter spans all three input channels and produces one feature map; depth is 8.", "small")
    p("Question 2. Change padding to same", "h")
    p("Keep the Question 1 filter count, kernel, and stride. For stride 1 and an odd kernel:")
    p("P = (K - 1) / 2 = (5 - 1) / 2 = 2 pixels per side.<br/>"
      "H<sub>out</sub> = floor((32 + 2(2) - 5) / 1) + 1 = 31 + 1 = 32.<br/>"
      "W<sub>out</sub> = 32; C<sub>out</sub> = 8.<br/>"
      "<b>Answer: 32 x 32 x 8</b>, compared with 28 x 28 x 8 without padding.", "eq")
    p("Question 3. 64 x 64 input, 3 x 3 filter, stride 2", "h")
    p("Here K = 3, S = 2, and P = 0:")
    p("H<sub>out</sub> = floor((64 - 3) / 2) + 1 = floor(30.5) + 1 = 31.<br/>"
      "W<sub>out</sub> = floor((64 - 3) / 2) + 1 = 31.<br/><b>Answer: 31 x 31.</b>", "eq")
    p("The valid filter starts are 0, 2, ..., 60: 60/2 + 1 = 31 positions. A start at 62 "
      "would require input index 64, which is outside the input.", "small")
    p("Question 4. 2 x 2 max pooling on a 16 x 16 feature map", "h")
    p("Here K = 2, S = 2, and P = 0:")
    p("H<sub>out</sub> = floor((16 - 2) / 2) + 1 = 7 + 1 = 8.<br/>"
      "W<sub>out</sub> = floor((16 - 2) / 2) + 1 = 8.<br/>"
      "<b>Answer: 8 x 8</b>; any channel dimension remains unchanged.", "eq")
    story.append(PageBreak())
    p("Convolution and training mode", "title")
    p("Question 5. Two same-padded 3 x 3 convolutions", "h")
    p("Input is 128 x 128; each layer has K = 3 and S = 1:")
    p("P = (3 - 1) / 2 = 1 pixel per side for each layer.<br/>"
      "H<sub>1</sub> = W<sub>1</sub> = floor((128 + 2(1) - 3) / 1) + 1 = 128.<br/>"
      "H<sub>2</sub> = W<sub>2</sub> = floor((128 + 2(1) - 3) / 1) + 1 = 128.<br/>"
      "<b>Answer: 128 x 128 spatially.</b> With F<sub>2</sub> filters in the second layer, "
      "the full output is 128 x 128 x F<sub>2</sub>. Filter counts were not specified.", "eq")

    p("Question 6. What happens if model.train() is removed?", "h")
    p("<font name='Courier'>model.train()</font> sets the model and its submodules to training "
      "mode. Removing the line leaves the model's current mode unchanged. Newly created "
      "PyTorch modules start with <font name='Courier'>training=True</font>, so omission before "
      "a first training loop usually has no effect.")
    p("If an earlier validation or inference step called <font name='Courier'>model.eval()</font>, "
      "omitting <font name='Courier'>model.train()</font> leaves the model in evaluation mode. "
      "This matters for mode-sensitive layers: dropout no longer randomly drops activations; "
      "standard batch normalization uses stored running statistics and does not update them. "
      "Training a model with these layers in evaluation mode can change learning behavior.")
    p("Evaluation mode does <b>not</b> disable automatic differentiation. With gradient tracking "
      "enabled, <font name='Courier'>loss.backward()</font> still computes gradients and "
      "<font name='Courier'>optimizer.step()</font> still updates trainable weights. "
      "<font name='Courier'>torch.no_grad()</font> and <font name='Courier'>torch.inference_mode()</font> "
      "control gradient recording separately.")
    p("<b>For this assignment's exact CNN:</b> Conv2d, ReLU, MaxPool2d, Flatten, and Linear have "
      "the same forward behavior in training and evaluation modes. There are no dropout or "
      "batch-normalization layers. Removing the call therefore does not change its forward "
      "calculations or stop weight learning. The training script still explicitly calls "
      "model.train() at the beginning of every epoch after validation calls model.eval().")
    p("References", "h")
    p("Architecture and six theory questions: the provided Assignment2.pdf. Official references "
      "consulted for implementation and theory:", "small")
    references = [
        ("PyTorch Conv2d: output formula and same padding", "https://docs.pytorch.org/docs/2.6/generated/torch.nn.Conv2d.html"),
        ("PyTorch MaxPool2d: output shape and floor rounding", "https://docs.pytorch.org/docs/2.6/generated/torch.nn.MaxPool2d.html"),
        ("PyTorch Module.train and Module.eval", "https://docs.pytorch.org/docs/2.6/generated/torch.nn.Module.html#torch.nn.Module.train"),
        ("PyTorch autograd: evaluation mode and gradients", "https://docs.pytorch.org/docs/2.6/notes/autograd.html#evaluation-mode-nn-module-eval"),
        ("Torchvision CIFAR10 dataset", "https://docs.pytorch.org/vision/0.21/generated/torchvision.datasets.CIFAR10.html"),
        ("CIFAR-10 dataset and class descriptions", "https://www.cs.toronto.edu/~kriz/cifar.html"),
        ("FastAPI: request files", "https://fastapi.tiangolo.com/tutorial/request-files/"),
    ]
    for label, url in references:
        p(f'<link href="{url}" color="#164667">{escape(label)}</link>', "small")
    p("The full editable calculations are in theory/solutions.md. Run theory/verify.py to "
      "reproduce Questions 1-5, the layer dimensions, and all parameter counts.", "small")
    target = ROOT / "output/pdf/Assignment2_Submission.pdf"
    target.parent.mkdir(parents=True, exist_ok=True)

    def footer(canvas, document):
        canvas.saveState()
        canvas.setFont("Text", 8)
        canvas.setFillColor(colors.HexColor("#607184"))
        canvas.drawString(54, 32, "Assignment 2 | Applied Generative AI")
        canvas.drawRightString(558, 32, f"{document.page}")
        canvas.restoreState()

    document = SimpleDocTemplate(str(target), pagesize=(612, 792), rightMargin=54, leftMargin=54,
                                 topMargin=45, bottomMargin=49, title="Assignment 2: Convolutional Neural Networks",
                                 author="ErwinHe7")
    document.build(story, onFirstPage=footer, onLaterPages=footer)
    print(target)


if __name__ == "__main__":
    build()
