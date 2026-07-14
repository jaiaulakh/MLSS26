# Neural Network From Scratch (NumPy) vs. a Library Implementation

**Amazon ML Summer School — Week 1 Project** (Supervised Learning + Deep Neural Networks)

I implemented a 2-layer neural network's forward pass, backpropagation, and gradient
descent entirely by hand in NumPy — no autograd, no framework — then benchmarked it
against `sklearn.neural_network.MLPClassifier` using the identical architecture.

## Setup
- **Dataset:** `sklearn.datasets.load_digits` (1,797 handwritten digit images, 8x8 pixels, 10 classes)
- **Architecture:** 64 → 32 (ReLU) → 10 (Softmax)
- **Training:** plain SGD, lr = 0.1, 300 epochs, same for both implementations

## Results

| Model | Test Accuracy | Training Time |
|---|---|---|
| From-scratch NumPy NN | 95.0% | 0.42s |
| sklearn MLPClassifier | 96.9% | 0.23s |

The from-scratch version gets within ~2 points of a mature library implementation on
the exact same math — the gap is mostly numerical robustness and engineering, not a
different algorithm.

## What I learned
- Why `dz2 = a2 - y_true` looks so clean: softmax + cross-entropy are paired specifically
  so their combined gradient collapses into a single subtraction.
- Weight initialization (He init, `sqrt(2/n)`) meaningfully affects how fast/stable
  training is through ReLU layers — this isn't just a "best practice," you can watch it
  matter in the loss curve.
- What a framework like Keras/PyTorch is actually doing when you call `.fit()`.

## Files
- `neural_net_from_scratch.ipynb` — the full, executed notebook (code + plots + explanations)
- `sample_digits.png`, `loss_curve.png`, `comparison.png` — exported plots
- A ready-to-run Keras and PyTorch version of the same architecture is included as an
  appendix in the notebook, for extending this comparison further.

---

## LinkedIn post draft

> I built backpropagation by hand so I'd stop treating neural nets like magic 🧠
>
> Week 1 of Amazon ML Summer School covered Supervised Learning and Deep Neural
> Networks — so instead of just calling `.fit()`, I implemented a full 2-layer neural
> network from scratch in NumPy: forward pass, manual backprop, gradient descent,
> zero autograd.
>
> Then I benchmarked it against scikit-learn's MLPClassifier on the same architecture
> (64 → 32 → 10, digit classification):
>
> → From-scratch NN: 95.0% test accuracy
> → sklearn MLP: 96.9% test accuracy
>
> Close enough to see they're running the same math — the gap is mostly the years of
> numerical engineering a real library gives you for free.
>
> The most useful thing I actually learned: why `softmax + cross-entropy` are always
> paired together — their combined gradient collapses into one clean subtraction
> (`prediction - true_label`). That one line is doing more work than it looks like.
>
> Notebook + code: [your GitHub link]
>
> #AmazonMLSummerSchool #MachineLearning #DeepLearning #100DaysOfML
