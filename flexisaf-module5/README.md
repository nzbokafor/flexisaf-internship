# FlexiSAF Module 5: Generative AI for Fashion Design (GAN)

**Brief:** Build a generative model to practise one or more uses of Generative AI in Creative Industries.

**Creative use chosen:** Fashion design, generating new sketches of clothing and footwear for design inspiration.

A conditional DCGAN (Deep Convolutional Generative Adversarial Network), built with PyTorch, learns from 60,000 Fashion-MNIST images and then generates brand-new designs on request, e.g. "design 8 new sneakers". The generated items do not exist in the training data.

## How a GAN works
Two neural networks compete:
- **Generator**: takes random noise plus a clothing label (e.g. "Dress") and invents a 28x28 image.
- **Discriminator**: looks at an image plus its label and judges whether it is real or generated.

The Generator improves by trying to fool the Discriminator, and the Discriminator improves by catching fakes. Over time the Generator learns to produce realistic, varied new designs. Because the model is *conditional*, you choose which type of item it designs.

## Dataset
[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) by Zalando Research: 60,000 grayscale 28x28 training images across 10 categories (T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot). Downloaded automatically into `data/` on first run.

## Steps
1. **Load data**: download Fashion-MNIST and scale pixel values to the range -1 to 1.
2. **Train the GAN**: 8 epochs of adversarial training with the Adam optimiser (learning rate 0.0002) and label smoothing for stability.
3. **Generate**: ask the trained Generator for 8 new designs in each of the 10 categories, and save progress images and loss curves.

## Results
- Training progress is visible across `designs_epoch_01.png` → `designs_epoch_04.png` → `designs_epoch_08.png`: blurry shapes become clear garments.
- The final designs are clearly recognisable for trousers, dresses, T-shirts, pullovers, coats, sneakers and ankle boots, with variety in shape, length and shade.
- Sandals and bags are the weakest. Their shapes vary most in the real data, so some generated examples are noisy. More training epochs or a larger model would likely improve them.
- The Generator and Discriminator losses settle close to each other (around 1.15 each by the end), a sign of balanced adversarial training rather than one network overpowering the other.

## How to run
```
pip install -r requirements.txt
python fashion_gan/train_gan.py
```
Training takes about 10-15 minutes on a normal laptop CPU. Results will vary slightly between runs.

## Output
- `evidence/final_new_designs.png`: 80 brand-new generated designs (8 per category)
- `evidence/real_examples.png`: real training images, for comparison
- `evidence/designs_epoch_01/04/08.png`: how the generated designs improve during training
- `evidence/training_losses.png`: Generator and Discriminator losses per epoch
- `evidence/training_output.txt`: training log
- `fashion_gan/generator.pt`: the trained Generator weights
