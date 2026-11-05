"""Adversarial training: the two networks take turns improving against each other."""

import torch


def gan_train_step(model, real_images, criterion, optimizer, device="cpu"):
    """Update the discriminator once, then the generator once, on one batch."""
    generator, discriminator = model.generator, model.discriminator
    batch_size = real_images.size(0)  # Number of images in this batch.
    real_images = real_images.to(device)  # Move images to the CPU or GPU in use.
    real_labels = torch.ones(batch_size, 1, device=device)  # Target 1 means "real".
    fake_labels = torch.zeros(batch_size, 1, device=device)  # Target 0 means "fake".

    # --- Step 1: teach the discriminator to separate real from fake. ---
    noise = torch.randn(batch_size, generator.latent_dim, device=device)  # Random inputs.
    # detach() cuts the link to the generator, so this step leaves it unchanged.
    fake_images = generator(noise).detach()
    real_logits = discriminator(real_images)  # Scores for real images.
    fake_logits = discriminator(fake_images)  # Scores for fake images.
    # Binary cross-entropy is small when real scores high and fake scores low.
    d_loss = criterion(real_logits, real_labels) + criterion(fake_logits, fake_labels)
    optimizer["discriminator"].zero_grad()  # Clear gradients from the last update.
    d_loss.backward()  # Work out how each discriminator weight affected the loss.
    optimizer["discriminator"].step()  # Move those weights to lower the loss.

    # --- Step 2: teach the generator to fool the discriminator. ---
    noise = torch.randn(batch_size, generator.latent_dim, device=device)  # New inputs.
    fake_images = generator(noise)  # No detach: gradients must reach the generator.
    fake_logits = discriminator(fake_images)
    # Label the fakes "real": the loss is small when the discriminator is fooled.
    g_loss = criterion(fake_logits, real_labels)
    optimizer["generator"].zero_grad()
    g_loss.backward()  # Gradients flow through the discriminator into the generator.
    optimizer["generator"].step()  # Only generator weights change here.

    return {
        "d_loss": d_loss.item(),
        "g_loss": g_loss.item(),
        # Average probabilities: D(x) for real images and D(G(z)) for fakes.
        "d_real": torch.sigmoid(real_logits).mean().item(),
        "d_fake": torch.sigmoid(fake_logits).mean().item(),
    }


def train_gan(model, data_loader, criterion, optimizer, device="cpu", epochs=10, on_epoch_end=None):
    """Run the training loop and return the model.

    optimizer is a dictionary with "generator" and "discriminator" entries,
    because each network has its own weights to update. on_epoch_end, if given,
    receives (epoch_number, average_metrics) after every full pass over the data.
    """
    model.to(device)  # Put both networks on the chosen device.
    model.train()  # Training mode: BatchNorm uses and updates batch statistics.
    for epoch in range(1, epochs + 1):  # One epoch is one pass over all images.
        totals = {}  # Running sum of each metric for this epoch.
        for real_images, _labels in data_loader:  # An unconditional GAN ignores labels.
            metrics = gan_train_step(model, real_images, criterion, optimizer, device)
            for name, value in metrics.items():
                totals[name] = totals.get(name, 0.0) + value
        averages = {name: total / len(data_loader) for name, total in totals.items()}
        print(f"Epoch {epoch}/{epochs}: " + ", ".join(
            f"{name}={value:.4f}" for name, value in averages.items()), flush=True)
        if on_epoch_end is not None:
            on_epoch_end(epoch, averages)
    return model
