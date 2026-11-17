"""Build the Assignment 4 PDF from the measured training and evaluation results."""

import argparse
from html import escape
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
BRANCH = "assignment-4-diffusion-ebm"
GET_DIFFUSION = 'get_model("Diffusion")'
GET_EBM = 'get_model("EBM")'
REPO_URL = f"https://github.com/ErwinHe7/applied-genai-assignment-1/tree/{BRANCH}"
FONT_SETS = [
    (Path("C:/Windows/Fonts"), "times.ttf", "timesbd.ttf", "timesi.ttf"),
    (Path("/usr/share/fonts/truetype/liberation"), "LiberationSerif-Regular.ttf",
     "LiberationSerif-Bold.ttf", "LiberationSerif-Italic.ttf"),
]


def register_fonts():
    for folder, regular, bold, italic in FONT_SETS:
        if (folder / regular).is_file():
            for name, filename in [("Text", regular), ("TextBold", bold), ("TextItalic", italic)]:
                pdfmetrics.registerFont(TTFont(name, str(folder / filename)))
            pdfmetrics.registerFontFamily("Text", normal="Text", bold="TextBold", italic="TextItalic",
                                          boldItalic="TextBold")
            return
    raise FileNotFoundError("Times New Roman or Liberation Serif is required for math symbols.")


def build(document_date, verification):
    register_fonts()
    ink = colors.HexColor("#182637")
    blue = colors.HexColor("#164667")
    styles = {
        "title": ParagraphStyle("title", fontName="TextBold", fontSize=21, leading=25, textColor=blue, spaceAfter=9),
        "h": ParagraphStyle("h", fontName="TextBold", fontSize=13, leading=16, textColor=blue, spaceBefore=12, spaceAfter=5, keepWithNext=1),
        "h2": ParagraphStyle("h2", fontName="TextBold", fontSize=11.5, leading=14, textColor=blue, spaceBefore=8, spaceAfter=4, keepWithNext=1),
        "q": ParagraphStyle("q", fontName="TextBold", fontSize=10.5, leading=14, textColor=ink, spaceBefore=7, spaceAfter=3, keepWithNext=1),
        "body": ParagraphStyle("body", fontName="Text", fontSize=10.5, leading=14, textColor=ink, spaceAfter=7),
        "small": ParagraphStyle("small", fontName="Text", fontSize=9, leading=12, textColor=ink, spaceAfter=5),
        "caption": ParagraphStyle("caption", fontName="TextItalic", fontSize=9, leading=12, textColor=ink, spaceAfter=9),
        "eq": ParagraphStyle("eq", fontName="Text", fontSize=10.5, leading=14, leftIndent=14, textColor=ink, spaceAfter=5),
        "code": ParagraphStyle("code", fontName="Courier", fontSize=8.1, leading=11, textColor=ink,
                               backColor=colors.HexColor("#F0F4F7"), borderPadding=6, spaceBefore=4, spaceAfter=11),
        "cell": ParagraphStyle("cell", fontName="Text", fontSize=9.5, leading=12, textColor=ink),
    }
    diffusion = json.loads((ROOT / "models/diffusion_training_metrics.json").read_text(encoding="utf-8"))
    ebm = json.loads((ROOT / "models/ebm_training_metrics.json").read_text(encoding="utf-8"))
    dconf, deval = diffusion["config"], diffusion["evaluation"]
    econf, eeval = ebm["config"], ebm["evaluation"]
    story = []

    def p(text, style="body"):
        story.append(Paragraph(text, styles[style]))

    def code(text):
        lines = [escape(line).replace(" ", "&nbsp;") for line in text.strip("\n").split("\n")]
        story.append(Paragraph("<br/>".join(lines), styles["code"]))

    def tt(text):
        return f"<font name='Courier' size='9.5'>{escape(text)}</font>"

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

    def figure(path, width, height, caption):
        story.append(KeepTogether([Image(str(ROOT / path), width=width, height=height),
                                   Paragraph(caption, styles["caption"])]))

    minutes = lambda config: round(config["training_seconds"] / 60)

    p("Assignment 4: Diffusion and Energy-Based Models", "title")
    p(f"APANPS5560 - Applied Generative AI | Guantao He (gh2722) | GitHub: ErwinHe7 | {document_date}", "small")
    p(f'<b>Source code:</b> <link href="{REPO_URL}" color="#164667">GitHub - Assignment 4 branch</link> '
      f"({BRANCH}). The ZIP contains the same code and the trained weights.", "small")

    # ------------------------------------------------------------------ Part 1
    p("Part 1. Practice: model deployment", "h")
    p("Both models were trained on CIFAR-10 and added to the FastAPI service from the Module 6 class "
      "activity, which already serves the earlier assignments. Following the class activity's structure, "
      f"the models live in the helper library: {tt('helper_lib/model.py')} (architectures, "
      f"{tt(GET_DIFFUSION)} and {tt(GET_EBM)}), {tt('helper_lib/trainer.py')} "
      f"(training steps), and {tt('helper_lib/generator.py')} (sampling). The API loads the trained "
      f"weights once at startup through {tt('app/diffusion.py')} and {tt('app/ebm.py')}.")
    p("Training data: the 50,000 CIFAR-10 training images, scaled to [−1, 1], with random left-right "
      "flips. The development environment could not reach the usual CIFAR-10 host, so the archive came from a "
      "GitHub release mirror; its MD5 checksum matched the value torchvision uses for the official file. Both models trained on CPU only (2 cores, no GPU), each for about "
      f"{max(minutes(dconf), minutes(econf))} minutes, so these are small models with a short "
      "training budget.")

    p("1.1 Diffusion model (DDPM with a UNet)", "h2")
    channels = dconf["unet_channels"]
    table([
        ["<b>Part</b>", "<b>Output shape (B images)</b>", "<b>Details</b>"],
        ["Time embedding", "(B, 256)", "Sinusoidal, 64 dimensions (max period 10000), then Linear-SiLU-Linear"],
        ["Input x_t", "(B, 3, 32, 32)", "Noisy image at timestep t"],
        ["Level 1 + stride-2 conv", f"(B, {channels[0]}, 32, 32) → 16 × 16", "Residual block; time vector added to every channel"],
        ["Level 2 + stride-2 conv", f"(B, {channels[1]}, 16, 16) → 8 × 8", "Residual block"],
        ["Level 3 + stride-2 conv", f"(B, {channels[2]}, 8, 8) → 4 × 4", "Residual block"],
        ["Bottleneck", f"(B, {channels[3]}, 4, 4)", "Two residual blocks"],
        ["Up path", "4 → 8 → 16 → 32", "Concatenate the skip connection, residual block, upsample"],
        ["Output", "(B, 3, 32, 32)", "Predicted noise ε_θ(x_t, t), same shape as x_t"],
    ], [118, 140, 210])
    p(f"The network has {dconf['parameters']:,} parameters. The noise schedule uses T = {dconf['timesteps']:,} "
      "steps with β rising linearly from 0.0001 to 0.02. Each training step picks a random t for every image, "
      "adds noise in one jump with x_t = √ᾱ_t · x_0 + √(1 − ᾱ_t) · ε, and minimizes the mean squared error "
      f"between ε and the predicted noise (Question 5). Training ran {dconf['steps']:,} steps of "
      f"{dconf['batch_size']} images (about {dconf['epochs_equivalent']} passes over the data) with AdamW, "
      f"learning rate {dconf['learning_rate']} after a {dconf['warmup_steps']}-step warm-up, gradient clipping at 1.0, "
      f"and an exponential moving average of the weights (decay {dconf['ema_decay']}). The API uses the averaged "
      "weights and samples with DDIM, which visits 50 evenly spaced timesteps instead of all 1,000.")
    mse = deval["noise_prediction_mse_by_timestep"]
    table([["<b>Timestep t</b>"] + [f"<b>{t}</b>" for t in mse],
           ["Noise-prediction MSE"] + [f"{value:.3f}" for value in mse.values()]],
          [118] + [70] * len(mse))
    p(f"Held-out check on {deval['test_images']:,} CIFAR-10 test images: error of the predicted noise at five "
      "noise levels. Always predicting zero noise would score 1.0, so the model has learned to "
      "separate noise from image content, most easily at high noise levels.", "small")
    figure("examples/diffusion_forward_process.png", 456, 80,
           "Forward process on a CIFAR-10 test image at t = 0, 100, 250, 500, 750 and 999: the model learns to reverse this.")
    figure("examples/diffusion_samples_seed42.png", 250, 250,
           "64 images generated by the deployed model (seed 42, 50 DDIM steps).")
    figure("examples/diffusion_loss_curve.png", 400, 162, "Training loss (noise-prediction MSE, log scale).")
    p("The samples have CIFAR-like colours and layouts (sky, water, grass), and a few resemble airplanes, ships, "
      "or animals, but most objects are blurred or distorted. That is expected from a 3-million-parameter UNet "
      "trained for under two hours on CPU; the DDPM paper's CIFAR-10 model has about 36 million parameters and "
      "trained for 800,000 steps on TPUs.")

    p("1.2 Energy-based model (Langevin sampling)", "h2")
    table([
        ["<b>Layer</b>", "<b>Output shape</b>"],
        [f"Conv2d 3 → {econf['width']}, kernel 3, padding 1, SiLU", f"(B, {econf['width']}, 32, 32)"],
        [f"Conv2d {econf['width']} → {2 * econf['width']}, kernel 4, stride 2, padding 1, SiLU", f"(B, {2 * econf['width']}, 16, 16)"],
        [f"Conv2d {2 * econf['width']} → {4 * econf['width']}, kernel 4, stride 2, padding 1, SiLU", f"(B, {4 * econf['width']}, 8, 8)"],
        [f"Conv2d {4 * econf['width']} → {4 * econf['width']}, kernel 4, stride 2, padding 1, SiLU", f"(B, {4 * econf['width']}, 4, 4)"],
        [f"Flatten, Linear → {4 * econf['width']}, SiLU, Linear → 1", "(B,): one energy per image"],
    ], [330, 138])
    p(f"The energy network has {econf['parameters']:,} parameters. Training pushes the energy of real images down "
      "and the energy of generated images up. It uses smooth SiLU activations, because sampling follows the gradient "
      "of the energy, and no BatchNorm, so an image's energy does not depend on the rest of its batch.")
    p("Training uses contrastive divergence. Each step generates \"fake\" images by Langevin dynamics, then "
      "lowers the energy of real images and raises the energy of the fakes:")
    p(f"loss = mean E(x_real) − mean E(x_fake) + α (mean E(x_real)² + mean E(x_fake)²), with α = {econf['alpha']}", "eq")
    p(f"Langevin dynamics does gradient descent on the <i>image</i> rather than the weights: "
      f"{econf['langevin_steps_per_update']} steps of x ← x + noise, then x ← x − {econf['langevin_step_size']:g} · "
      f"clip(∂E/∂x, ±{econf['langevin_gradient_clip']}). Chains continue from a replay buffer of earlier "
      "samples, and 5% restart from noise. This is where the assignment's point about gradient tracking shows "
      f"up in code ({tt('helper_lib/generator.py')}): the weights are frozen and only the input requires a gradient.")
    code("""
for parameter in energy_model.parameters():
    parameter.requires_grad_(False)      # weights: no gradient needed
with torch.enable_grad():
    for _ in range(steps):
        x = (x + noise_std * torch.randn(x.shape)).clamp(-1, 1)
        x.requires_grad_(True)           # track dE/dx for every pixel
        energy = energy_model(x).sum()
        (gradient,) = torch.autograd.grad(energy, x)
        x = (x - step_size * gradient.clamp(-clip, clip)).detach().clamp(-1, 1)
# afterwards the original requires_grad flags are restored
""")
    p(f"The weight update then uses {tt('optimizer.zero_grad()')}, {tt('loss.backward()')} and "
      f"{tt('optimizer.step()')} as usual. The fake images are detached, so that loss reaches only the weights. "
      f"Training ran {econf['steps']:,} steps of {econf['batch_size']} real and {econf['batch_size']} sampled images "
      f"with Adam (learning rate {econf['learning_rate']}, betas 0.0 and 0.999).")
    chains = eeval["chain_samples_60_steps"]
    from_noise = eeval["noise_start_samples_256_steps"]
    table([
        ["<b>Images scored by the trained model</b>", "<b>Mean energy</b>", "<b>Std</b>"],
        [f"CIFAR-10 test images ({eeval['test_images']:,})", f"{eeval['energy_cifar10_test']['mean']:.3f}", f"{eeval['energy_cifar10_test']['std']:.3f}"],
        ["Uniform random noise", f"{eeval['energy_uniform_noise']['mean']:.3f}", f"{eeval['energy_uniform_noise']['std']:.3f}"],
        ["Smooth random colour blobs (4 × 4 colours enlarged)", f"{eeval['energy_smooth_random_colour_blobs']['mean']:.3f}", f"{eeval['energy_smooth_random_colour_blobs']['std']:.3f}"],
        ["API default: stored chains + 60 Langevin steps (64 images)", f"{chains['energy']['mean']:.3f}", f"{chains['energy']['std']:.3f}"],
        ["Uniform noise + 256 Langevin steps (64 images)", f"{from_noise['energy']['mean']:.3f}", f"{from_noise['energy']['std']:.3f}"],
    ], [300, 90, 78])
    p(f"Real test images received lower energy than uniform noise in {eeval['share_of_pairs_real_below_noise']:.1%} of "
      f"(real, noise) pairs, and Langevin sampling lowered the energy of noise from "
      f"{from_noise['starting_noise_energy']['mean']:.3f} to {from_noise['energy']['mean']:.3f}. But low energy "
      "does not mean realistic here: chains started from noise end in a grainy texture whose energy is "
      f"<i>below</i> that of real images, and the 64 results are much less varied than real images (average "
      f"per-pixel standard deviation across images {from_noise['diversity']:.2f}, against "
      f"{eeval['diversity_cifar10_test']:.2f} for real test images). Training only ever ran chains for 60 steps at a "
      "time from its replay buffer, so the model learned a good energy landscape only near those chains.", "small")
    p("The API therefore samples the way training did. It continues one of 1,024 stored chains, drawn at random "
      "(fixed seed) from the final replay buffer with nothing removed, for 60 more Langevin steps. These samples keep the "
      f"variety of real images (diversity {chains['diversity']:.2f}). Sampling from noise remains available with "
      f"{tt('start=noise')}, and its result is shown below as a limitation.")
    figure("examples/ebm_samples_seed42.png", 230, 230,
           "API default: 64 images from stored chains plus 60 Langevin steps (seed 42).")
    figure("examples/ebm_samples_from_noise_seed42.png", 230, 230,
           "Limitation: 64 images from uniform noise after 256 Langevin steps (start=noise, seed 42).")
    figure("examples/ebm_energy_curve.png", 400, 162, "Average energy of real images and Langevin samples during training.")
    p("Even the default samples are colour regions and soft shapes rather than objects. Energy-based models are "
      "known to be slow and unstable to train on natural images, and this is a small network trained for "
      f"{econf['steps']:,} updates on CPU. Some stored chains had recently restarted from noise, so a few look grainy.")

    p("1.3 API", "h2")
    p("The trained weights are inside the Docker image, so no dataset, GPU, or retraining is needed:")
    code("""
docker compose up --build -d
curl "http://localhost:8000/diffusion/generate?num_samples=16&seed=42" --output diffusion.png
curl "http://localhost:8000/ebm/generate?num_samples=16&seed=42" --output ebm.png
curl -X POST http://localhost:8000/ebm/energy -F "file=@examples/cifar10_test_0.png"
curl "http://localhost:8000/diffusion/model"
""")
    table([
        ["<b>Endpoint</b>", "<b>Result</b>"],
        ["GET /diffusion/generate", "PNG grid. Options: num_samples (1-64), seed, steps (10-100 DDIM steps, default 50), scale (1-8)."],
        ["GET /diffusion/generate/json", "Seed, steps, a base64 grid PNG, and a base64 32 × 32 PNG for each image."],
        ["GET /diffusion/model", "Architecture size, checkpoint SHA256, training history, and evaluation."],
        ["GET /ebm/generate", "PNG grid from Langevin sampling. Options: num_samples, seed, start (chains or noise), "
         "steps (10-512; default 60 for chains, 256 for noise), scale."],
        ["GET /ebm/generate/json", "Same as above, as JSON with base64 PNGs."],
        ["POST /ebm/energy", "Energy of an uploaded image (resized to 32 × 32), with reference averages and a note on interpreting it."],
        ["GET /ebm/model", "Checkpoint SHA256, training history, and evaluation."],
        ["Earlier endpoints", "/embedding, /classify, /cnn/model, /gan/generate, /gan/model, /health, and /docs still work."],
    ], [150, 318])
    p("Verification", "q")
    for line in verification:
        p(f"• {line}", "small")

    # ------------------------------------------------------------------ Part 2
    p("Part 2. Theory: building blocks of a diffusion model", "h")
    p("Question 1", "q")
    p("The timestep t (an integer) is turned into a d-dimensional vector (d even) of sines and cosines at "
      "geometrically spaced frequencies. Let half = d/2.")
    p("1. Frequencies: ω_k = 10000^(−k/half) = exp(−ln(10000) · k / half), for k = 0, 1, …, half − 1. "
      "They shrink from 1 to almost 1/10000.", "eq")
    p("2. Angles: multiply the timestep by each frequency, t · ω_k (radians).", "eq")
    p("3. Take the sine and the cosine of every angle and concatenate them into one vector of length d.", "eq")
    p("Formula for the i-th dimension, i = 0, 1, …, d − 1:")
    p("<b>e_i(t) = sin( t / 10000^(i/(d/2)) )</b> for 0 ≤ i &lt; d/2", "eq")
    p("<b>e_i(t) = cos( t / 10000^((i − d/2)/(d/2)) )</b> for d/2 ≤ i &lt; d", "eq")
    p("Implementations differ only in where the sines and cosines go; the frequencies are identical. OpenAI's "
      f"{tt('timestep_embedding(timesteps, dim, max_period=10000)')} (Dhariwal &amp; Nichol, 2021), where the name "
      "\"max period\" comes from, puts the cosines first: e_i(t) = cos(t · ω_i) for i &lt; d/2 and "
      "sin(t · ω_(i−d/2)) for i ≥ d/2. The Transformer interleaves them: PE(t, 2k) = sin(t / 10000^(2k/d)) and "
      "PE(t, 2k+1) = cos(t / 10000^(2k/d)), and 2k/d = k/half gives the same frequencies.")
    p("All values lie in [−1, 1]; fast dimensions separate neighbouring timesteps and slow ones change smoothly "
      "across all of them; and no weights are learned. In the UNet the vector passes through a small MLP and is "
      "added inside every residual block.")
    p("Question 2", "q")
    p("d = 8, so half = 4 and ω_k = 10000^(−k/4):")
    table([
        ["<b>k</b>", "<b>ω_k</b>", "<b>angle t·ω_k (t = 1)</b>", "<b>sin</b>", "<b>cos</b>"],
        ["0", "10000^0 = 1", "1", "0.8414710", "0.5403023"],
        ["1", "10000^(−1/4) = 0.1", "0.1", "0.0998334", "0.9950042"],
        ["2", "10000^(−2/4) = 0.01", "0.01", "0.0099998", "0.9999500"],
        ["3", "10000^(−3/4) = 0.001", "0.001", "0.0010000", "0.9999995"],
    ], [30, 130, 120, 94, 94])
    p("<b>Embedding (sines, then cosines): [0.8414710, 0.0998334, 0.0099998, 0.0010000, 0.5403023, "
      "0.9950042, 0.9999500, 0.9999995]</b>")
    p("The same eight numbers in the other common orders:")
    p("Cosines first (OpenAI's timestep_embedding): [0.5403023, 0.9950042, 0.9999500, 0.9999995, 0.8414710, "
      "0.0998334, 0.0099998, 0.0010000]", "eq")
    p("Interleaved (Transformer): [0.8414710, 0.5403023, 0.0998334, 0.9950042, 0.0099998, 0.9999500, "
      "0.0010000, 0.9999995]", "eq")
    p("Question 3", "q")
    p("<b>Relation.</b> Diffusion models (Ho et al., 2020) took the Transformer's sinusoidal encoding "
      "(Vaswani et al., 2017) directly: the same sin/cos formula turns an integer into a fixed, multi-scale "
      "vector, so nearby integers get similar vectors and nothing is learned.")
    p("Key difference in use.", "q")
    table([
        ["", "<b>Transformer positional encoding</b>", "<b>Diffusion time embedding</b>"],
        ["The integer is", "the position of a token (\"where\")", "the noise level of the image (\"how noisy\")"],
        ["Vectors per example", "one per token, different for each token", "one per image, shared by every pixel"],
        ["Where it enters", "added once to the token embeddings at the input",
         "passed through an MLP, then added inside every residual block"],
        ["Why it is needed", "attention ignores order, so order must be supplied",
         "one UNet denoises at every step, so it must know the step"],
    ], [100, 184, 184])
    p("Question 4", "q")
    p("Each stride-2 convolution halves height and width. With kernel K = 4, padding P = 1 and stride S = 2, "
      "O = floor((I + 2P − K) / S) + 1:")
    p("Block 1: (64 + 2 − 4)/2 + 1 = 32;  Block 2: (32 + 2 − 4)/2 + 1 = 16;  Block 3: (16 + 2 − 4)/2 + 1 = 8", "eq")
    p("Kernel 3 with padding 1 gives the same sizes. In general 64 / 2³ = 8. <b>The bottleneck is 8 × 8</b> "
      "(its channel count depends on the design). This assignment's UNet does the same on 32 × 32 CIFAR-10 "
      "images: 32 → 16 → 8 → 4.")
    p("Question 5", "q")
    p("The UNet outputs ε_θ(x_t, t), its prediction of the Gaussian noise inside x_t. The output has exactly "
      "the shape of x_t (here B × 3 × 32 × 32). The loss is computed as follows:")
    p("1. Take a clean image x_0, pick a random timestep t, and draw noise ε ~ N(0, I).", "eq")
    p("2. Build x_t = √ᾱ_t · x_0 + √(1 − ᾱ_t) · ε, where ᾱ_t = (1 − β_0)(1 − β_1)…(1 − β_t).", "eq")
    p("3. Predict ε_θ(x_t, t) and compute the mean squared error L = mean((ε − ε_θ(x_t, t))²) over all "
      "pixels and images; backpropagate and update the UNet.", "eq")
    p("When generating, the predicted noise gives an estimate of the clean image, (x_t − √(1 − ᾱ_t) · ε_θ) / √ᾱ_t, "
      "and one denoising step, e.g. the DDPM update x_(t−1) = (1/√α_t)(x_t − β_t / √(1 − ᾱ_t) · ε_θ) + σ_t z. "
      f"See {tt('diffusion_train_step')} in {tt('helper_lib/trainer.py')}.")

    # ------------------------------------------------------------------ Part 3
    p("Part 3. Theory: building blocks of an energy model", "h")
    p("Every snippet was run exactly as given with PyTorch 2.6.0; the outputs and errors below are copied from "
      f"those runs. {tt('theory/verify_assignment4.py')} reruns them and checks each value.", "small")
    p("Question 6: Basic gradient calculations", "q")
    p(f"Output: {tt('x.grad = tensor([7.])')}")
    p("<b>a)</b> y = x² + 3x, so dy/dx = 2x + 3. At x = 2 this is 2(2) + 3 = <b>7</b>, matching x.grad.")
    p(f"<b>b)</b> With {tt('requires_grad=False')} PyTorch builds no computational graph: {tt('y.requires_grad')} "
      f"is False and {tt('y.grad_fn')} is None. {tt('y.backward()')} then fails with "
      f"{tt('RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn')}, and x.grad stays None.")
    p(f"<b>c)</b> No. The {tt('torch.tensor')} documentation states: requires_grad (bool, optional): \"If autograd "
      "should record operations on the returned tensor. Default: False.\" A plain tensor is a constant "
      "to autograd until you opt in.")
    p("Question 7: Introduce weights", "q")
    code("""
x.grad = tensor([7.])
w.grad = None
""")
    p("<b>a)</b> x.grad = 2·w₀·x + w₁ = 2(1)(2) + 3 = 7. <b>w.grad is None</b> because w was created without "
      f"{tt('requires_grad=True')}: autograd treated it as a constant and never computed or stored its gradient.")
    p("<b>b)</b> Turn on tracking for w:")
    code("""
x = torch.tensor([2.0], requires_grad=True)
w = torch.tensor([1.0, 3.0], requires_grad=True)   # track w as well
y = w[0] * x**2 + w[1] * x
y.backward()
print("x.grad =", x.grad)   # x.grad = tensor([7.])
print("w.grad =", w.grad)   # w.grad = tensor([4., 2.])
""")
    p("∂y/∂w₀ = x² = 4 and ∂y/∂w₁ = x = 2. In a real network, nn.Parameter sets requires_grad=True "
      "automatically, which is why model weights receive gradients without this step.")
    p(f"<b>c)</b> No, the same default applies: {tt('torch.tensor([1.0, 3.0])')} has requires_grad=False, so "
      "w.grad stays None.")
    p("Question 8: Breaking the graph", "q")
    p(f"{tt('y.detach()')} returns a tensor with the same values but no link to the graph (z.requires_grad is "
      f"False). So {tt('w = z * 2')} has no grad_fn and no path back to x, and {tt('w.backward()')} raises "
      f"{tt('RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn')}. "
      "Fix: still use z, but do not detach it.")
    code("""
x = torch.tensor([1.0], requires_grad=True)
y = x * 3
z = y              # keep the graph (y.clone() also works)
w = z * 2
w.backward()
print("x.grad =", x.grad)   # x.grad = tensor([6.])
""")
    p("w = 2 · 3x, so dw/dx = 6. Writing z = y.detach().requires_grad_() would let backward() run, but the "
      "gradient would stop at z and x.grad would stay None. Detaching is useful when stopping gradients is "
      "intended: this assignment's energy model detaches its Langevin samples so the weight update does not "
      "backpropagate through the sampling chain.")
    p("Question 9: Gradient accumulation", "q")
    code("""
After first backward: x.grad = tensor([2.])
After second backward: x.grad = tensor([5.])
""")
    p("backward() <b>adds</b> new gradients to .grad instead of replacing them. The first call stores "
      "dy₁/dx = 2; the second adds dy₂/dx = 3, giving 5 instead of 3. PyTorch does this deliberately so "
      "gradients from several losses or mini-batches can be summed. To avoid it, clear the gradient before "
      "each new backward pass:")
    code("""
y1.backward()
x.grad.zero_()     # or x.grad = None
y2 = x * 3
y2.backward()      # x.grad = tensor([3.])
""")
    p(f"In training loops this is {tt('optimizer.zero_grad()')} before {tt('loss.backward()')}, as in "
      f"{tt('helper_lib/trainer.py')}. Langevin sampling uses {tt('torch.autograd.grad(energy, x)')}, which "
      "returns the gradient directly and does not accumulate into .grad.")

    p("AI use acknowledgment", "h")
    p("As the syllabus requires, this acknowledges generative AI use. I prepared this assignment with "
      "Claude (Anthropic; model Claude Opus 5.5). Claude wrote the code, ran the training and tests, and "
      "drafted the written answers. Commits it helped with carry a co-author line. I am responsible "
      "for the submitted work.")
    p("References", "h")
    for reference in [
        "Dhariwal, P., &amp; Nichol, A. (2021). Diffusion models beat GANs on image synthesis. <i>Advances in "
        "Neural Information Processing Systems, 34</i>. Code: https://github.com/openai/guided-diffusion",
        "Du, Y., &amp; Mordatch, I. (2019). Implicit generation and modeling with energy-based models. "
        "<i>Advances in Neural Information Processing Systems, 32</i>.",
        "Foster, D. (2024). <i>Generative deep learning</i> (2nd ed.). O'Reilly Media.",
        "Ho, J., Jain, A., &amp; Abbeel, P. (2020). Denoising diffusion probabilistic models. <i>Advances in "
        "Neural Information Processing Systems, 33</i>, 6840-6851.",
        "Krizhevsky, A. (2009). <i>Learning multiple layers of features from tiny images</i>. University of Toronto.",
        "Lippe, P. (2022). <i>Tutorial 8: Deep energy-based generative models</i>. UvA Deep Learning Tutorials. "
        "https://uvadlc-notebooks.readthedocs.io/",
        "PyTorch. (n.d.). <i>torch.tensor</i> and <i>Autograd mechanics</i>. https://pytorch.org/docs/stable/",
        "Ronneberger, O., Fischer, P., &amp; Brox, T. (2015). U-Net: Convolutional networks for biomedical image "
        "segmentation. <i>MICCAI 2015</i>, 234-241.",
        "Song, J., Meng, C., &amp; Ermon, S. (2021). Denoising diffusion implicit models. <i>International "
        "Conference on Learning Representations</i>.",
        "Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., &amp; "
        "Polosukhin, I. (2017). Attention is all you need. <i>Advances in Neural Information Processing Systems, 30</i>.",
    ]:
        p(reference, "small")

    def footer(canvas, document):
        canvas.setFont("Text", 8.5)
        canvas.setFillColor(ink)
        canvas.drawRightString(letter[0] - 54, 30, f"Page {document.page}")

    target = ROOT / "output/pdf/Assignment4_Submission.pdf"
    target.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(str(target), pagesize=letter, leftMargin=54, rightMargin=54, topMargin=50,
                      bottomMargin=50, title="Assignment 4: Diffusion and Energy-Based Models",
                      author="Guantao He").build(story, onFirstPage=footer, onLaterPages=footer)
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="November 17, 2026")
    parser.add_argument("--verification", default=str(ROOT / "evidence/assignment4_local_verification.json"))
    args = parser.parse_args()
    path = Path(args.verification)
    lines = json.loads(path.read_text(encoding="utf-8"))["summary"] if path.is_file() else [
        "Verification results have not been recorded yet."]
    build(args.date, lines)
