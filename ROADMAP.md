# Curriculum | AI Engineering from Scratch

20 phases and 542 lessons. Select a phase to jump to its lessons. Linked titles open the labs available in this repository. Every **Source** link points to the corresponding lesson in the reference curriculum.

Start with [Dev Environment](00-setup-and-tooling/01-dev-environment/README.md). See [implementation status](PROGRESS.md) for completed labs. Future lessons appear as plain text until their implementation is available. Each phase ends with a separate exam, excluded from the lesson count.

## Phases

| Phase | Name | Lessons |
|---|---|---:|
| 00 | [Setup & Tooling](#phase-00) | 13 |
| 01 | [Math Foundations](#phase-01) | 22 |
| 02 | [ML Fundamentals](#phase-02) | 21 |
| 03 | [Deep Learning Core](#phase-03) | 13 |
| 04 | [Computer Vision](#phase-04) | 28 |
| 05 | [NLP — Foundations to Advanced](#phase-05) | 29 |
| 06 | [Speech & Audio](#phase-06) | 17 |
| 07 | [Transformers Deep Dive](#phase-07) | 16 |
| 08 | [Generative AI](#phase-08) | 15 |
| 09 | [Reinforcement Learning](#phase-09) | 12 |
| 10 | [LLMs from Scratch](#phase-10) | 24 |
| 11 | [LLM Engineering](#phase-11) | 17 |
| 12 | [Multimodal AI](#phase-12) | 25 |
| 13 | [Tools & Protocols](#phase-13) | 45 |
| 14 | [Agent Engineering](#phase-14) | 54 |
| 15 | [Autonomous Systems](#phase-15) | 22 |
| 16 | [Multi-Agent & Swarms](#phase-16) | 25 |
| 17 | [Infrastructure & Production](#phase-17) | 29 |
| 18 | [Ethics, Safety & Alignment](#phase-18) | 30 |
| 19 | [Capstone Projects](#phase-19) | 85 |

## How the course order was verified

[Course website](https://aiengineeringfromscratch.com/) · [Repository index](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases) · [Project guidelines](AGENTS.md)

We compared the README links, ROADMAP rows and phase folders in the local reference at commit `f5c9b4ac0`. All three contain 542 lessons. The original ROADMAP footer says 523, which differs from its rows. We preserved the numbering gaps in phases 08, 10 and 19. Follow the next listed row in each phase.

<a id="phase-00"></a>

## 00 · Setup & Tooling

| No. | Lesson | Reference |
|---|---|---|
| 01 | [Dev Environment](00-setup-and-tooling/01-dev-environment/README.md) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/00-setup-and-tooling/01-dev-environment) |
| 02 | [Git & Collaboration](00-setup-and-tooling/02-git-and-collaboration/README.md) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/00-setup-and-tooling/02-git-and-collaboration) |
| 03 | [GPU Setup & Cloud](00-setup-and-tooling/03-gpu-setup-and-cloud/README.md) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/00-setup-and-tooling/03-gpu-setup-and-cloud) |
| 04 | [APIs & Keys](00-setup-and-tooling/04-apis-and-keys/README.md) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/00-setup-and-tooling/04-apis-and-keys) |
| 05 | [Jupyter Notebooks](00-setup-and-tooling/05-jupyter-notebooks/README.md) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/00-setup-and-tooling/05-jupyter-notebooks) |
| 06 | [Python Environments](00-setup-and-tooling/06-python-environments/README.md) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/00-setup-and-tooling/06-python-environments) |
| 07 | [Docker for AI](00-setup-and-tooling/07-docker-for-ai/README.md) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/00-setup-and-tooling/07-docker-for-ai) |
| 08 | [Editor Setup](00-setup-and-tooling/08-editor-setup/README.md) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/00-setup-and-tooling/08-editor-setup) |
| 09 | [Data Management](00-setup-and-tooling/09-data-management/README.md) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/00-setup-and-tooling/09-data-management) |
| 10 | [Terminal & Shell](00-setup-and-tooling/10-terminal-and-shell/README.md) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/00-setup-and-tooling/10-terminal-and-shell) |
| 11 | [Linux for AI](00-setup-and-tooling/11-linux-for-ai/README.md) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/00-setup-and-tooling/11-linux-for-ai) |
| 12 | [Debugging & Profiling](00-setup-and-tooling/12-debugging-and-profiling/README.md) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/00-setup-and-tooling/12-debugging-and-profiling) |
| 13 | [Python for AI Engineering](00-setup-and-tooling/13-python-for-ai-engineering/README.md) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/00-setup-and-tooling/13-python-for-ai-engineering) |

[Phase 00 summary](00-setup-and-tooling/SUMMARY.md) · [PDF](00-setup-and-tooling/SUMMARY.pdf) · [Phase 00 exam · 100 points](00-setup-and-tooling/exam/README.md) · [Back to phases](#phases)

<a id="phase-01"></a>

## 01 · Math Foundations

| No. | Lesson | Reference |
|---|---|---|
| 01 | [Linear Algebra Intuition](01-math-foundations/01-linear-algebra-intuition/README.md) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/01-linear-algebra-intuition) |
| 02 | [Vectors, Matrices & Operations](01-math-foundations/02-vectors-matrices-operations/README.md) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/02-vectors-matrices-operations) |
| 03 | [Matrix Transformations & Eigenvalues](01-math-foundations/03-matrix-transformations/README.md) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/03-matrix-transformations) |
| 04 | [Calculus for ML: Derivatives & Gradients](01-math-foundations/04-calculus-for-ml/README.md) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/04-calculus-for-ml) |
| 05 | [Chain Rule & Automatic Differentiation](01-math-foundations/05-chain-rule-and-autodiff/README.md) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/05-chain-rule-and-autodiff) |
| 06 | [Probability & Distributions](01-math-foundations/06-probability-and-distributions/README.md) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/06-probability-and-distributions) |
| 07 | [Bayes' Theorem & Statistical Thinking](01-math-foundations/07-bayes-theorem/README.md) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/07-bayes-theorem) |
| 08 | [Optimization: Gradient Descent Family](01-math-foundations/08-optimization/README.md) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/08-optimization) |
| 09 | [Information Theory: Entropy, KL Divergence](01-math-foundations/09-information-theory/README.md) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/09-information-theory) |
| 10 | [Dimensionality Reduction: PCA, t-SNE, UMAP](01-math-foundations/10-dimensionality-reduction/README.md) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/10-dimensionality-reduction) |
| 11 | [Singular Value Decomposition](01-math-foundations/11-singular-value-decomposition/README.md) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/11-singular-value-decomposition) |
| 12 | [Tensor Operations](01-math-foundations/12-tensor-operations/README.md) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/12-tensor-operations) |
| 13 | [Numerical Stability](01-math-foundations/13-numerical-stability/README.md) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/13-numerical-stability) |
| 14 | [Norms & Distances](01-math-foundations/14-norms-and-distances/README.md) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/14-norms-and-distances) |
| 15 | [Statistics for ML](01-math-foundations/15-statistics-for-ml/README.md) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/15-statistics-for-ml) |
| 16 | [Sampling Methods](01-math-foundations/16-sampling-methods/README.md) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/16-sampling-methods) |
| 17 | [Linear Systems](01-math-foundations/17-linear-systems/README.md) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/17-linear-systems) |
| 18 | [Convex Optimization](01-math-foundations/18-convex-optimization/README.md) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/18-convex-optimization) |
| 19 | [Complex Numbers for AI](01-math-foundations/19-complex-numbers/README.md) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/19-complex-numbers) |
| 20 | [The Fourier Transform](01-math-foundations/20-fourier-transform/README.md) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/20-fourier-transform) |
| 21 | [Graph Theory for ML](01-math-foundations/21-graph-theory/README.md) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/21-graph-theory) |
| 22 | [Stochastic Processes](01-math-foundations/22-stochastic-processes/README.md) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/01-math-foundations/22-stochastic-processes) |

[Phase 01 summary](01-math-foundations/SUMMARY.md) · [PDF](01-math-foundations/SUMMARY.pdf) · [Phase 01 exam · 100 points](01-math-foundations/exam/README.md) · [Back to phases](#phases)

<a id="phase-02"></a>

## 02 · ML Fundamentals

| No. | Lesson | Reference |
|---|---|---|
| 01 | [What Is Machine Learning](02-ml-fundamentals/01-what-is-machine-learning/README.md) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/02-ml-fundamentals/01-what-is-machine-learning) |
| 02 | [Linear Regression from Scratch](02-ml-fundamentals/02-linear-regression/README.md) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/02-ml-fundamentals/02-linear-regression) |
| 03 | Logistic Regression & Classification | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/02-ml-fundamentals/03-logistic-regression) |
| 04 | Decision Trees & Random Forests | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/02-ml-fundamentals/04-decision-trees) |
| 05 | Support Vector Machines | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/02-ml-fundamentals/05-support-vector-machines) |
| 06 | KNN & Distance Metrics | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/02-ml-fundamentals/06-knn-and-distances) |
| 07 | Unsupervised Learning: K-Means, DBSCAN | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/02-ml-fundamentals/07-unsupervised-learning) |
| 08 | Feature Engineering & Selection | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/02-ml-fundamentals/08-feature-engineering) |
| 09 | Model Evaluation: Metrics, Cross-Validation | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/02-ml-fundamentals/09-model-evaluation) |
| 10 | Bias, Variance & the Learning Curve | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/02-ml-fundamentals/10-bias-variance) |
| 11 | Ensemble Methods: Boosting, Bagging, Stacking | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/02-ml-fundamentals/11-ensemble-methods) |
| 12 | Hyperparameter Tuning | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/02-ml-fundamentals/12-hyperparameter-tuning) |
| 13 | ML Pipelines & Experiment Tracking | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/02-ml-fundamentals/13-ml-pipelines) |
| 14 | Naive Bayes | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/02-ml-fundamentals/14-naive-bayes) |
| 15 | Time Series Fundamentals | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/02-ml-fundamentals/15-time-series) |
| 16 | Anomaly Detection | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/02-ml-fundamentals/16-anomaly-detection) |
| 17 | Handling Imbalanced Data | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/02-ml-fundamentals/17-imbalanced-data) |
| 18 | Feature Selection | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/02-ml-fundamentals/18-feature-selection) |
| 19 | ML System Design — From Problem to Deployed Model | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/02-ml-fundamentals/19-ml-system-design) |
| 20 | Monitoring Models in Production — Data Drift and Concept Drift | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/02-ml-fundamentals/20-model-monitoring-and-drift) |
| 21 | Feature Stores and Training-Serving Skew | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/02-ml-fundamentals/21-feature-stores-and-training-serving-skew) |

Phase exam folder · `02-ml-fundamentals/exam/` · [Back to phases](#phases)

<a id="phase-03"></a>

## 03 · Deep Learning Core

| No. | Lesson | Reference |
|---|---|---|
| 01 | The Perceptron: Where It All Started | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/03-deep-learning-core/01-the-perceptron) |
| 02 | Multi-Layer Networks & Forward Pass | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/03-deep-learning-core/02-multi-layer-networks) |
| 03 | Backpropagation from Scratch | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/03-deep-learning-core/03-backpropagation) |
| 04 | Activation Functions: ReLU, Sigmoid, GELU & Why | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/03-deep-learning-core/04-activation-functions) |
| 05 | Loss Functions: MSE, Cross-Entropy, Contrastive | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/03-deep-learning-core/05-loss-functions) |
| 06 | Optimizers: SGD, Momentum, Adam, AdamW | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/03-deep-learning-core/06-optimizers) |
| 07 | Regularization: Dropout, Weight Decay, BatchNorm | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/03-deep-learning-core/07-regularization) |
| 08 | Weight Initialization & Training Stability | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/03-deep-learning-core/08-weight-initialization) |
| 09 | Learning Rate Schedules & Warmup | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/03-deep-learning-core/09-learning-rate-schedules) |
| 10 | Build Your Own Mini Framework | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/03-deep-learning-core/10-mini-framework) |
| 11 | Introduction to PyTorch | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/03-deep-learning-core/11-intro-to-pytorch) |
| 12 | Introduction to JAX | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/03-deep-learning-core/12-intro-to-jax) |
| 13 | Debugging Neural Networks | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/03-deep-learning-core/13-debugging-neural-networks) |

Phase exam folder · `03-deep-learning-core/exam/` · [Back to phases](#phases)

<a id="phase-04"></a>

## 04 · Computer Vision

| No. | Lesson | Reference |
|---|---|---|
| 01 | Image Fundamentals: Pixels, Channels, Color Spaces | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/04-computer-vision/01-image-fundamentals) |
| 02 | Convolutions from Scratch | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/04-computer-vision/02-convolutions-from-scratch) |
| 03 | CNNs: LeNet to ResNet | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/04-computer-vision/03-cnns-lenet-to-resnet) |
| 04 | Image Classification | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/04-computer-vision/04-image-classification) |
| 05 | Transfer Learning & Fine-Tuning | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/04-computer-vision/05-transfer-learning) |
| 06 | Object Detection — YOLO from Scratch | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/04-computer-vision/06-object-detection-yolo) |
| 07 | Semantic Segmentation — U-Net | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/04-computer-vision/07-semantic-segmentation-unet) |
| 08 | Instance Segmentation — Mask R-CNN | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/04-computer-vision/08-instance-segmentation-mask-rcnn) |
| 09 | Image Generation — GANs | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/04-computer-vision/09-image-generation-gans) |
| 10 | Image Generation — Diffusion Models | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/04-computer-vision/10-image-generation-diffusion) |
| 11 | Stable Diffusion — Architecture & Fine-Tuning | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/04-computer-vision/11-stable-diffusion) |
| 12 | Video Understanding — Temporal Modeling | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/04-computer-vision/12-video-understanding) |
| 13 | 3D Vision: Point Clouds, NeRFs | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/04-computer-vision/13-3d-vision-nerf) |
| 14 | Vision Transformers (ViT) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/04-computer-vision/14-vision-transformers) |
| 15 | Real-Time Vision: Edge Deployment | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/04-computer-vision/15-real-time-edge) |
| 16 | Build a Complete Vision Pipeline | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/04-computer-vision/16-vision-pipeline-capstone) |
| 17 | Self-Supervised Vision — SimCLR, DINO, MAE | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/04-computer-vision/17-self-supervised-vision) |
| 18 | Open-Vocabulary Vision — CLIP | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/04-computer-vision/18-open-vocab-clip) |
| 19 | OCR & Document Understanding | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/04-computer-vision/19-ocr-document-understanding) |
| 20 | Image Retrieval & Metric Learning | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/04-computer-vision/20-image-retrieval-metric) |
| 21 | Keypoint Detection & Pose Estimation | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/04-computer-vision/21-keypoint-pose) |
| 22 | 3D Gaussian Splatting from Scratch | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/04-computer-vision/22-3d-gaussian-splatting) |
| 23 | Diffusion Transformers & Rectified Flow | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/04-computer-vision/23-diffusion-transformers-rectified-flow) |
| 24 | SAM 3 & Open-Vocabulary Segmentation | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/04-computer-vision/24-sam3-open-vocab-segmentation) |
| 25 | Vision-Language Models (ViT-MLP-LLM) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/04-computer-vision/25-vision-language-models) |
| 26 | Monocular Depth & Geometry Estimation | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/04-computer-vision/26-monocular-depth) |
| 27 | Multi-Object Tracking & Video Memory | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/04-computer-vision/27-multi-object-tracking) |
| 28 | World Models & Video Diffusion | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/04-computer-vision/28-world-models-video-diffusion) |

Phase exam folder · `04-computer-vision/exam/` · [Back to phases](#phases)

<a id="phase-05"></a>

## 05 · NLP — Foundations to Advanced

| No. | Lesson | Reference |
|---|---|---|
| 01 | Text Processing: Tokenization, Stemming, Lemmatization | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/05-nlp-foundations-to-advanced/01-text-processing) |
| 02 | Bag of Words, TF-IDF & Text Representation | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/05-nlp-foundations-to-advanced/02-bag-of-words-tfidf) |
| 03 | Word Embeddings: Word2Vec from Scratch | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/05-nlp-foundations-to-advanced/03-word-embeddings-word2vec) |
| 04 | GloVe, FastText & Subword Embeddings | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/05-nlp-foundations-to-advanced/04-glove-fasttext-subword) |
| 05 | Sentiment Analysis | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/05-nlp-foundations-to-advanced/05-sentiment-analysis) |
| 06 | Named Entity Recognition (NER) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/05-nlp-foundations-to-advanced/06-named-entity-recognition) |
| 07 | POS Tagging & Syntactic Parsing | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/05-nlp-foundations-to-advanced/07-pos-tagging-parsing) |
| 08 | Text Classification — CNNs & RNNs for Text | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/05-nlp-foundations-to-advanced/08-cnns-rnns-for-text) |
| 09 | Sequence-to-Sequence Models | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/05-nlp-foundations-to-advanced/09-sequence-to-sequence) |
| 10 | Attention Mechanism — The Breakthrough | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/05-nlp-foundations-to-advanced/10-attention-mechanism) |
| 11 | Machine Translation | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/05-nlp-foundations-to-advanced/11-machine-translation) |
| 12 | Text Summarization | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/05-nlp-foundations-to-advanced/12-text-summarization) |
| 13 | Question Answering Systems | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/05-nlp-foundations-to-advanced/13-question-answering) |
| 14 | Information Retrieval & Search | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/05-nlp-foundations-to-advanced/14-information-retrieval-search) |
| 15 | Topic Modeling: LDA, BERTopic | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/05-nlp-foundations-to-advanced/15-topic-modeling) |
| 16 | Text Generation | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/05-nlp-foundations-to-advanced/16-text-generation-pre-transformer) |
| 17 | Chatbots: Rule-Based to Neural | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/05-nlp-foundations-to-advanced/17-chatbots-rule-to-neural) |
| 18 | Multilingual NLP | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/05-nlp-foundations-to-advanced/18-multilingual-nlp) |
| 19 | Subword Tokenization: BPE, WordPiece, Unigram, SentencePiece | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/05-nlp-foundations-to-advanced/19-subword-tokenization) |
| 20 | Structured Outputs & Constrained Decoding | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/05-nlp-foundations-to-advanced/20-structured-outputs-constrained-decoding) |
| 21 | NLI & Textual Entailment | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/05-nlp-foundations-to-advanced/21-nli-textual-entailment) |
| 22 | Embedding Models Deep Dive | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/05-nlp-foundations-to-advanced/22-embedding-models-deep-dive) |
| 23 | Chunking Strategies for RAG | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/05-nlp-foundations-to-advanced/23-chunking-strategies-rag) |
| 24 | Coreference Resolution | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/05-nlp-foundations-to-advanced/24-coreference-resolution) |
| 25 | Entity Linking & Disambiguation | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/05-nlp-foundations-to-advanced/25-entity-linking) |
| 26 | Relation Extraction & Knowledge Graph Construction | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/05-nlp-foundations-to-advanced/26-relation-extraction-kg) |
| 27 | LLM Evaluation: RAGAS, DeepEval, G-Eval | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/05-nlp-foundations-to-advanced/27-llm-evaluation-frameworks) |
| 28 | Long-Context Evaluation: NIAH, RULER, LongBench, MRCR | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/05-nlp-foundations-to-advanced/28-long-context-evaluation) |
| 29 | Dialogue State Tracking | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/05-nlp-foundations-to-advanced/29-dialogue-state-tracking) |

Phase exam folder · `05-nlp-foundations-to-advanced/exam/` · [Back to phases](#phases)

<a id="phase-06"></a>

## 06 · Speech & Audio

| No. | Lesson | Reference |
|---|---|---|
| 01 | Audio Fundamentals: Waveforms, Sampling, FFT | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/06-speech-and-audio/01-audio-fundamentals) |
| 02 | Spectrograms, Mel Scale & Audio Features | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/06-speech-and-audio/02-spectrograms-mel-features) |
| 03 | Audio Classification | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/06-speech-and-audio/03-audio-classification) |
| 04 | Speech Recognition (ASR) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/06-speech-and-audio/04-speech-recognition-asr) |
| 05 | Whisper: Architecture & Fine-Tuning | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/06-speech-and-audio/05-whisper-architecture-finetuning) |
| 06 | Speaker Recognition & Verification | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/06-speech-and-audio/06-speaker-recognition-verification) |
| 07 | Text-to-Speech (TTS) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/06-speech-and-audio/07-text-to-speech) |
| 08 | Voice Cloning & Voice Conversion | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/06-speech-and-audio/08-voice-cloning-conversion) |
| 09 | Music Generation | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/06-speech-and-audio/09-music-generation) |
| 10 | Audio-Language Models | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/06-speech-and-audio/10-audio-language-models) |
| 11 | Real-Time Audio Processing | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/06-speech-and-audio/11-real-time-audio-processing) |
| 12 | Build a Voice Assistant Pipeline | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/06-speech-and-audio/12-voice-assistant-pipeline) |
| 13 | Neural Audio Codecs — EnCodec, SNAC, Mimi, DAC | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/06-speech-and-audio/13-neural-audio-codecs) |
| 14 | Voice Activity Detection & Turn-Taking | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/06-speech-and-audio/14-voice-activity-detection-turn-taking) |
| 15 | Streaming Speech-to-Speech — Moshi, Hibiki | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/06-speech-and-audio/15-streaming-speech-to-speech-moshi-hibiki) |
| 16 | Voice Anti-Spoofing & Audio Watermarking | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/06-speech-and-audio/16-anti-spoofing-audio-watermarking) |
| 17 | Audio Evaluation — WER, MOS, MMAU, Leaderboards | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/06-speech-and-audio/17-audio-evaluation-metrics) |

Phase exam folder · `06-speech-and-audio/exam/` · [Back to phases](#phases)

<a id="phase-07"></a>

## 07 · Transformers Deep Dive

| No. | Lesson | Reference |
|---|---|---|
| 01 | Why Transformers: The Problems with RNNs | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/07-transformers-deep-dive/01-why-transformers) |
| 02 | Self-Attention from Scratch | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/07-transformers-deep-dive/02-self-attention-from-scratch) |
| 03 | Multi-Head Attention | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/07-transformers-deep-dive/03-multi-head-attention) |
| 04 | Positional Encoding: Sinusoidal, RoPE, ALiBi | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/07-transformers-deep-dive/04-positional-encoding) |
| 05 | The Full Transformer: Encoder + Decoder | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/07-transformers-deep-dive/05-full-transformer) |
| 06 | BERT — Masked Language Modeling | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/07-transformers-deep-dive/06-bert-masked-language-modeling) |
| 07 | GPT — Causal Language Modeling | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/07-transformers-deep-dive/07-gpt-causal-language-modeling) |
| 08 | T5, BART — Encoder-Decoder Models | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/07-transformers-deep-dive/08-t5-bart-encoder-decoder) |
| 09 | Vision Transformers (ViT) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/07-transformers-deep-dive/09-vision-transformers) |
| 10 | Audio Transformers — Whisper Architecture | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/07-transformers-deep-dive/10-audio-transformers-whisper) |
| 11 | Mixture of Experts (MoE) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/07-transformers-deep-dive/11-mixture-of-experts) |
| 12 | KV Cache, Flash Attention & Inference Optimization | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/07-transformers-deep-dive/12-kv-cache-flash-attention) |
| 13 | Scaling Laws | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/07-transformers-deep-dive/13-scaling-laws) |
| 14 | Build a Transformer from Scratch | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/07-transformers-deep-dive/14-build-a-transformer-capstone) |
| 15 | Attention Variants — Sliding Window, Sparse, Differential | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/07-transformers-deep-dive/15-attention-variants) |
| 16 | Speculative Decoding — Draft, Verify, Repeat | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/07-transformers-deep-dive/16-speculative-decoding) |

Phase exam folder · `07-transformers-deep-dive/exam/` · [Back to phases](#phases)

<a id="phase-08"></a>

## 08 · Generative AI

| No. | Lesson | Reference |
|---|---|---|
| 01 | Generative Models: Taxonomy & History | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/08-generative-ai/01-generative-models-taxonomy-history) |
| 02 | Autoencoders & VAE | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/08-generative-ai/02-autoencoders-vae) |
| 03 | GANs: Generator vs Discriminator | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/08-generative-ai/03-gans-generator-discriminator) |
| 04 | Conditional GANs & Pix2Pix | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/08-generative-ai/04-conditional-gans-pix2pix) |
| 05 | StyleGAN | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/08-generative-ai/05-stylegan) |
| 06 | Diffusion Models — DDPM from Scratch | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/08-generative-ai/06-diffusion-ddpm-from-scratch) |
| 07 | Latent Diffusion & Stable Diffusion | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/08-generative-ai/07-latent-diffusion-stable-diffusion) |
| 08 | ControlNet, LoRA & Conditioning | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/08-generative-ai/08-controlnet-lora-conditioning) |
| 09 | Inpainting, Outpainting & Editing | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/08-generative-ai/09-inpainting-outpainting-editing) |
| 10 | Video Generation | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/08-generative-ai/10-video-generation) |
| 11 | Audio Generation | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/08-generative-ai/11-audio-generation) |
| 12 | 3D Generation | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/08-generative-ai/12-3d-generation) |
| 13 | Flow Matching & Rectified Flows | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/08-generative-ai/13-flow-matching-rectified-flows) |
| 14 | Evaluation: FID, CLIP Score | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/08-generative-ai/14-evaluation-fid-clip-score) |
| 19 | Visual Autoregressive Modeling (VAR): Next-Scale Prediction | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/08-generative-ai/19-visual-autoregressive-var) |

Phase exam folder · `08-generative-ai/exam/` · [Back to phases](#phases)

<a id="phase-09"></a>

## 09 · Reinforcement Learning

| No. | Lesson | Reference |
|---|---|---|
| 01 | MDPs, States, Actions & Rewards | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/09-reinforcement-learning/01-mdps-states-actions-rewards) |
| 02 | Dynamic Programming | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/09-reinforcement-learning/02-dynamic-programming) |
| 03 | Monte Carlo Methods | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/09-reinforcement-learning/03-monte-carlo-methods) |
| 04 | Q-Learning, SARSA | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/09-reinforcement-learning/04-q-learning-sarsa) |
| 05 | Deep Q-Networks (DQN) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/09-reinforcement-learning/05-dqn) |
| 06 | Policy Gradients — REINFORCE | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/09-reinforcement-learning/06-policy-gradients-reinforce) |
| 07 | Actor-Critic — A2C, A3C | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/09-reinforcement-learning/07-actor-critic-a2c-a3c) |
| 08 | PPO | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/09-reinforcement-learning/08-ppo) |
| 09 | Reward Modeling & RLHF | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/09-reinforcement-learning/09-reward-modeling-rlhf) |
| 10 | Multi-Agent RL | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/09-reinforcement-learning/10-multi-agent-rl) |
| 11 | Sim-to-Real Transfer | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/09-reinforcement-learning/11-sim-to-real-transfer) |
| 12 | RL for Games | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/09-reinforcement-learning/12-rl-for-games) |

Phase exam folder · `09-reinforcement-learning/exam/` · [Back to phases](#phases)

<a id="phase-10"></a>

## 10 · LLMs from Scratch

| No. | Lesson | Reference |
|---|---|---|
| 01 | Tokenizers: BPE, WordPiece, SentencePiece | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/10-llms-from-scratch/01-tokenizers) |
| 02 | Building a Tokenizer from Scratch | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/10-llms-from-scratch/02-building-a-tokenizer) |
| 03 | Data Pipelines for Pre-Training | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/10-llms-from-scratch/03-data-pipelines) |
| 04 | Pre-Training a Mini GPT (124M) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/10-llms-from-scratch/04-pre-training-mini-gpt) |
| 05 | Distributed Training, FSDP, DeepSpeed | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/10-llms-from-scratch/05-scaling-distributed) |
| 06 | Instruction Tuning — SFT | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/10-llms-from-scratch/06-instruction-tuning-sft) |
| 07 | RLHF — Reward Model + PPO | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/10-llms-from-scratch/07-rlhf) |
| 08 | DPO — Direct Preference Optimization | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/10-llms-from-scratch/08-dpo) |
| 09 | Constitutional AI & Self-Improvement | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/10-llms-from-scratch/09-constitutional-ai-self-improvement) |
| 10 | Evaluation — Benchmarks, Evals | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/10-llms-from-scratch/10-evaluation) |
| 11 | Quantization: INT8, GPTQ, AWQ, GGUF | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/10-llms-from-scratch/11-quantization) |
| 12 | Inference Optimization | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/10-llms-from-scratch/12-inference-optimization) |
| 13 | Building a Complete LLM Pipeline | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/10-llms-from-scratch/13-building-complete-llm-pipeline) |
| 14 | Open Models: Architecture Walkthroughs | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/10-llms-from-scratch/14-open-models-architecture-walkthroughs) |
| 15 | Speculative Decoding and EAGLE-3 | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/10-llms-from-scratch/15-speculative-decoding-eagle3) |
| 16 | Differential Attention (V2) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/10-llms-from-scratch/16-differential-attention-v2) |
| 17 | Native Sparse Attention (DeepSeek NSA) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/10-llms-from-scratch/17-native-sparse-attention) |
| 18 | Multi-Token Prediction (MTP) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/10-llms-from-scratch/18-multi-token-prediction) |
| 19 | DualPipe Parallelism | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/10-llms-from-scratch/19-dualpipe-parallelism) |
| 20 | DeepSeek-V3 Architecture Walkthrough | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/10-llms-from-scratch/20-deepseek-v3-walkthrough) |
| 21 | Jamba — Hybrid SSM-Transformer | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/10-llms-from-scratch/21-jamba-hybrid-ssm-transformer) |
| 22 | Async and Hogwild! Inference | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/10-llms-from-scratch/22-async-hogwild-inference) |
| 25 | Speculative Decoding and EAGLE | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/10-llms-from-scratch/25-speculative-decoding) |
| 34 | Gradient Checkpointing and Activation Recomputation | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/10-llms-from-scratch/34-gradient-checkpointing) |

Phase exam folder · `10-llms-from-scratch/exam/` · [Back to phases](#phases)

<a id="phase-11"></a>

## 11 · LLM Engineering

| No. | Lesson | Reference |
|---|---|---|
| 01 | Prompt Engineering: Techniques & Patterns | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/11-llm-engineering/01-prompt-engineering) |
| 02 | Few-Shot, CoT, Tree-of-Thought | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/11-llm-engineering/02-few-shot-cot) |
| 03 | Structured Outputs | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/11-llm-engineering/03-structured-outputs) |
| 04 | Embeddings & Vector Representations | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/11-llm-engineering/04-embeddings) |
| 05 | Context Engineering | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/11-llm-engineering/05-context-engineering) |
| 06 | RAG: Retrieval-Augmented Generation | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/11-llm-engineering/06-rag) |
| 07 | Advanced RAG: Chunking, Reranking | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/11-llm-engineering/07-advanced-rag) |
| 08 | Fine-Tuning with LoRA & QLoRA | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/11-llm-engineering/08-fine-tuning-lora) |
| 09 | Function Calling & Tool Use | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/11-llm-engineering/09-function-calling) |
| 10 | Evaluation & Testing | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/11-llm-engineering/10-evaluation) |
| 11 | Caching, Rate Limiting & Cost | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/11-llm-engineering/11-caching-cost) |
| 12 | Guardrails & Safety | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/11-llm-engineering/12-guardrails) |
| 13 | Building a Production LLM App | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/11-llm-engineering/13-production-app) |
| 14 | Model Context Protocol (MCP) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/11-llm-engineering/14-model-context-protocol) |
| 15 | Prompt Caching & Context Caching | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/11-llm-engineering/15-prompt-caching) |
| 16 | Agent State Machines — Graphs, Nodes, Checkpoints | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/11-llm-engineering/16-langgraph-state-machines) |
| 17 | Agent Framework Tradeoffs | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/11-llm-engineering/17-agent-framework-tradeoffs) |

Phase exam folder · `11-llm-engineering/exam/` · [Back to phases](#phases)

<a id="phase-12"></a>

## 12 · Multimodal AI

| No. | Lesson | Reference |
|---|---|---|
| 01 | Vision Transformers and the Patch-Token Primitive | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/12-multimodal-ai/01-vision-transformer-patch-tokens) |
| 02 | CLIP and Contrastive Vision-Language Pretraining | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/12-multimodal-ai/02-clip-contrastive-pretraining) |
| 03 | BLIP-2 Q-Former as Modality Bridge | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/12-multimodal-ai/03-blip2-qformer-bridge) |
| 04 | Flamingo and Gated Cross-Attention | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/12-multimodal-ai/04-flamingo-gated-cross-attention) |
| 05 | LLaVA and Visual Instruction Tuning | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/12-multimodal-ai/05-llava-visual-instruction-tuning) |
| 06 | Any-Resolution Vision — Patch-n'-Pack and NaFlex | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/12-multimodal-ai/06-any-resolution-patch-n-pack) |
| 07 | Open-Weight VLM Recipes: What Actually Matters | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/12-multimodal-ai/07-open-weight-vlm-recipes) |
| 08 | LLaVA-OneVision: Single, Multi, Video | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/12-multimodal-ai/08-llava-onevision-single-multi-video) |
| 09 | Qwen-VL Family and Dynamic-FPS Video | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/12-multimodal-ai/09-qwen-vl-family-dynamic-fps) |
| 10 | InternVL3 Native Multimodal Pretraining | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/12-multimodal-ai/10-internvl3-native-multimodal) |
| 11 | Chameleon Early-Fusion Token-Only | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/12-multimodal-ai/11-chameleon-early-fusion-tokens) |
| 12 | Emu3 Next-Token Prediction for Generation | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/12-multimodal-ai/12-emu3-next-token-for-generation) |
| 13 | Transfusion Autoregressive + Diffusion | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/12-multimodal-ai/13-transfusion-autoregressive-diffusion) |
| 14 | Show-o Discrete-Diffusion Unified | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/12-multimodal-ai/14-show-o-discrete-diffusion-unified) |
| 15 | Janus-Pro Decoupled Encoders | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/12-multimodal-ai/15-janus-pro-decoupled-encoders) |
| 16 | MIO Any-to-Any Streaming | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/12-multimodal-ai/16-mio-any-to-any-streaming) |
| 17 | Video-Language Temporal Grounding | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/12-multimodal-ai/17-video-language-temporal-grounding) |
| 18 | Long-Video at Million-Token Context | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/12-multimodal-ai/18-long-video-million-token) |
| 19 | Audio-Language Models: Whisper to AF3 | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/12-multimodal-ai/19-audio-language-whisper-to-af3) |
| 20 | Omni Models: Thinker-Talker Streaming | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/12-multimodal-ai/20-omni-models-thinker-talker) |
| 21 | Embodied VLAs: RT-2, OpenVLA, π0, GR00T | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/12-multimodal-ai/21-embodied-vlas-openvla-pi0-groot) |
| 22 | Document and Diagram Understanding | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/12-multimodal-ai/22-document-diagram-understanding) |
| 23 | ColPali Vision-Native Document RAG | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/12-multimodal-ai/23-colpali-vision-native-rag) |
| 24 | Multimodal RAG and Cross-Modal Retrieval | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/12-multimodal-ai/24-multimodal-rag-cross-modal) |
| 25 | Multimodal Agents and Computer-Use (Capstone) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/12-multimodal-ai/25-multimodal-agents-computer-use) |

Phase exam folder · `12-multimodal-ai/exam/` · [Back to phases](#phases)

<a id="phase-13"></a>

## 13 · Tools & Protocols

| No. | Lesson | Reference |
|---|---|---|
| 01 | The Tool Interface | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/01-the-tool-interface) |
| 02 | Function Calling Deep Dive | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/02-function-calling-deep-dive) |
| 03 | Parallel and Streaming Tool Calls | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/03-parallel-and-streaming-tool-calls) |
| 04 | Structured Output | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/04-structured-output) |
| 05 | Tool Schema Design | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/05-tool-schema-design) |
| 06 | MCP Fundamentals: Stateless Requests and JSON-RPC | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/06-mcp-fundamentals) |
| 07 | Building an MCP Server: Stateless Python and TypeScript | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/07-building-an-mcp-server) |
| 08 | Building an MCP Client: Discovery, Routing, and Dual-Era Fallback | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/08-building-an-mcp-client) |
| 09 | MCP Transports: stdio and Stateless Streamable HTTP | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/09-mcp-transports) |
| 10 | MCP Resources and Prompts: Addressable Context for Stateless Servers | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/10-mcp-resources-and-prompts) |
| 11 | MCP Model Input: Sampling Migration and Stateless MRTR | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/11-mcp-sampling) |
| 12 | Explicit Scope and Stateless Elicitation | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/12-mcp-roots-and-elicitation) |
| 13 | MCP Tasks Extension: Durable Work on a Stateless Core | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/13-mcp-async-tasks) |
| 14 | MCP Apps on the Stateless Protocol | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/14-mcp-apps) |
| 15 | MCP Security: Poisoned Metadata, Routing, and MRTR State | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/15-mcp-security-tool-poisoning) |
| 16 | MCP Authorization: CIMD, Issuer Binding, PKCE, and Step-Up | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/16-mcp-security-oauth-2-1) |
| 17 | Stateless MCP Gateways and Registry Admission | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/17-mcp-gateways-and-registries) |
| 18 | MCP Auth in Production: Issuer-Bound Enrollment and Tokens | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/18-mcp-auth-production) |
| 19 | A2A Protocol | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/19-a2a-protocol) |
| 20 | OpenTelemetry GenAI | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/20-opentelemetry-genai) |
| 21 | LLM Routing Layer | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/21-llm-routing-layer) |
| 22 | Agent Skills: Portable Contract and Runtime Boundary | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/22-skills-and-agent-sdks) |
| 23 | Capstone: Stateless Tool Ecosystem | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/23-capstone-tool-ecosystem) |
| 24 | Skill Discovery and Progressive Disclosure | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/24-skill-discovery-and-progressive-disclosure) |
| 25 | Skill Invocation and Routing | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/25-skill-invocation-and-routing) |
| 26 | Skill Permissions, Sandboxes, and Trust | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/26-skill-permissions-sandboxes-and-trust) |
| 27 | Skill Evals, Packaging, and Portability | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/27-skill-evals-packaging-and-portability) |
| 28 | MCP Tool Contracts and Content | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/28-mcp-tool-contracts-and-content) |
| 29 | MCP Reliability, Cancellation, and Flow Control | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/29-mcp-reliability-cancellation-and-flow-control) |
| 30 | MCP Registry Supply Chain: Admission, Drift, and Rollback | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/30-mcp-registry-supply-chain-and-drift) |
| 31 | MCP Conformance Engineering: Versioning, Evidence, and Operations | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/31-mcp-conformance-versioning-and-operations) |
| 32 | Program Anatomy: An ELF Reader From Scratch | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/32-program-anatomy-elf-from-scratch) |
| 33 | Disassembly and Control Flow: From Bytes to a Graph You Can Check | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/33-disassembly-and-control-flow) |
| 34 | Lifting to Pseudocode: IR, SSA, and Structuring From Scratch | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/34-lifting-to-pseudocode) |
| 35 | Evidence, Confidence, and Unknowns in Binary Analysis | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/35-evidence-confidence-and-unknowns) |
| 36 | Rebuild and Prove Equal: Differential Tests, Byte Comparison, and the Evidence Loop | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/36-rebuild-and-prove-equal) |
| 37 | The Reverse Engineering Landscape: History, Tool Families, and How a Decompiler Is Built | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/37-the-reverse-engineering-landscape) |
| 38 | Calling Conventions and Stack Frames: System V, Windows x64, and AArch64 | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/38-calling-conventions-and-stack-frames) |
| 39 | Compiler Idioms: What Optimization Does to Your Code and How to Read It Back | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/39-compiler-idioms-and-optimization) |
| 40 | Linking, Loading, and Stripped Binaries: PLT, GOT, Imports, Fixups, and Function Identification | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/40-linking-loading-and-stripped-binaries) |
| 41 | Recovering Data and Types: Structs, Arrays, C++ Objects, and DWARF | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/41-recovering-data-and-types) |
| 42 | Dynamic Analysis of Your Own Program: Debuggers, Traces, and Confirming Static Claims | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/42-dynamic-analysis-of-your-own-program) |
| 43 | Beyond Native Code: Python, JVM, .NET, and WebAssembly Bytecode | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/43-bytecode-and-managed-formats) |
| 44 | Binary Diffing and Symbolic Execution: Matching Functions and Solving for Inputs | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/44-binary-diffing-and-symbolic-execution) |
| 45 | AI-Assisted Reverse Engineering: LLM Decompilers, Analysis Agents, and Ground Truth | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/13-tools-and-protocols/45-ai-assisted-reverse-engineering) |

Phase exam folder · `13-tools-and-protocols/exam/` · [Back to phases](#phases)

<a id="phase-14"></a>

## 14 · Agent Engineering

| No. | Lesson | Reference |
|---|---|---|
| 01 | The Agent Loop | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/01-the-agent-loop) |
| 02 | ReWOO and Plan-and-Execute | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/02-rewoo-plan-and-execute) |
| 03 | Reflexion and Verbal Reinforcement Learning | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/03-reflexion-verbal-rl) |
| 04 | Tree of Thoughts and LATS | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/04-tree-of-thoughts-lats) |
| 05 | Self-Refine and CRITIC | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/05-self-refine-and-critic) |
| 06 | Tool Use and Function Calling | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/06-tool-use-and-function-calling) |
| 07 | Agent Memory — Virtual Context and Memory Paging | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/07-memory-virtual-context-memgpt) |
| 08 | Memory Blocks and Sleep-Time Compute | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/08-memory-blocks-sleep-time-compute) |
| 09 | Hybrid Memory — Vector + Graph + KV | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/09-hybrid-memory-mem0) |
| 10 | Skill Libraries and Lifelong Learning (Voyager) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/10-skill-libraries-voyager) |
| 11 | Planning with HTN and Evolutionary Search | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/11-planning-htn-and-evolutionary) |
| 12 | Anthropic's Workflow Patterns | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/12-anthropic-workflow-patterns) |
| 13 | Stateful Graph Orchestration — Durable Execution and Checkpoints | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/13-langgraph-stateful-graphs) |
| 14 | The Actor Model for Agents | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/14-autogen-actor-model) |
| 15 | Role-Based Agent Teams — Roles, Tasks, Processes | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/15-crewai-role-based-crews) |
| 16 | OpenAI Agents SDK — Handoffs, Guardrails, Tracing | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/16-openai-agents-sdk) |
| 17 | The Harness as a Library — Subagents and Session Store | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/17-claude-agent-sdk) |
| 18 | Production Agent Runtimes | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/18-agno-and-mastra-runtimes) |
| 19 | Benchmarks — SWE-bench, GAIA, AgentBench | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/19-benchmarks-swebench-gaia) |
| 20 | Benchmarks — WebArena and OSWorld | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/20-benchmarks-webarena-osworld) |
| 21 | Computer Use — Claude, OpenAI CUA, Gemini | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/21-computer-use-agents) |
| 22 | Voice Agents — Pipecat and LiveKit | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/22-voice-agents-pipecat-livekit) |
| 23 | OpenTelemetry GenAI Semantic Conventions | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/23-otel-genai-conventions) |
| 24 | Agent Observability — Langfuse, Phoenix, Opik | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/24-agent-observability-platforms) |
| 25 | Multi-Agent Debate and Collaboration | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/25-multi-agent-debate) |
| 26 | Failure Modes — Why Agents Break | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/26-failure-modes-agentic) |
| 27 | Prompt Injection and the PVE Defense | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/27-prompt-injection-defense) |
| 28 | Orchestration Patterns — Supervisor, Swarm, Hierarchical | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/28-orchestration-patterns) |
| 29 | Production Runtimes — Queue, Event, Cron | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/29-production-runtimes) |
| 30 | Eval-Driven Agent Development | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/30-eval-driven-agent-development) |
| 31 | Agent Workbench: Why Capable Models Still Fail | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/31-agent-workbench-why-models-fail) |
| 32 | The Minimal Agent Workbench | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/32-minimal-agent-workbench) |
| 33 | Agent Instructions as Executable Constraints | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/33-instructions-as-executable-constraints) |
| 34 | Repo Memory and Durable State | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/34-repo-memory-and-state) |
| 35 | Initialization Scripts for Agents | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/35-initialization-scripts) |
| 36 | Scope Contracts and Task Boundaries | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/36-scope-contracts) |
| 37 | Runtime Feedback Loops | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/37-runtime-feedback-loops) |
| 38 | Verification Gates | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/38-verification-gates) |
| 39 | Reviewer Agent: Separate Builder from Marker | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/39-reviewer-agent) |
| 40 | Multi-Session Handoff | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/40-multi-session-handoff) |
| 41 | The Workbench on a Real Repo | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/41-workbench-for-real-repos) |
| 42 | Capstone: Ship a Reusable Agent Workbench Pack | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/42-agent-workbench-capstone) |
| 43 | Frame the Task Before the Agent Writes Code | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/43-frame-the-task-before-code) |
| 44 | Build an Evidence-Backed Execution Plan | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/44-plan-from-evidence) |
| 45 | Delegate Agent Work with Isolation and Merge Contracts | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/45-delegate-with-isolation) |
| 46 | Turn Every Agent Correction into a System Improvement | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/46-turn-feedback-into-system) |
| 47 | Define the Outcome Before You Choose the Output | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/47-outcomes-before-output) |
| 48 | Discover the Workflow People Actually Perform | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/48-discover-the-real-workflow) |
| 49 | Map Assumptions and Resolve the Riskiest One First | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/49-map-assumptions-and-risk) |
| 50 | Choose the Smallest Slice That Can Change the Decision | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/50-choose-the-smallest-testable-slice) |
| 51 | Write Specifications That Preserve Judgment | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/51-write-specifications-that-preserve-judgment) |
| 52 | Design Success Metrics Before the Result Exists | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/52-design-success-metrics) |
| 53 | Choose Prototype, Pilot, or Production Deliberately | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/53-prototype-pilot-or-production) |
| 54 | Build a Feedback Ratchet with Ownership and Retirement | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/14-agent-engineering/54-build-the-feedback-ratchet) |

Phase exam folder · `14-agent-engineering/exam/` · [Back to phases](#phases)

<a id="phase-15"></a>

## 15 · Autonomous Systems

| No. | Lesson | Reference |
|---|---|---|
| 01 | From Chatbots to Long-Horizon Agents (METR) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/15-autonomous-systems/01-long-horizon-agents) |
| 02 | STaR, V-STaR, Quiet-STaR: Self-Taught Reasoning | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/15-autonomous-systems/02-star-family-reasoning) |
| 03 | AlphaEvolve: Evolutionary Coding Agents | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/15-autonomous-systems/03-alphaevolve-evolutionary-coding) |
| 04 | Darwin Gödel Machine: Self-Modifying Agents | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/15-autonomous-systems/04-darwin-godel-machine) |
| 05 | AI Scientist v2: Workshop-Level Research | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/15-autonomous-systems/05-ai-scientist-v2) |
| 06 | Automated Alignment Research (Anthropic AAR) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/15-autonomous-systems/06-automated-alignment-research) |
| 07 | Recursive Self-Improvement: Capability vs Alignment | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/15-autonomous-systems/07-recursive-self-improvement) |
| 08 | Bounded Self-Improvement Designs | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/15-autonomous-systems/08-bounded-self-improvement) |
| 09 | Autonomous Coding Agent Landscape (SWE-bench, CodeAct) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/15-autonomous-systems/09-coding-agent-landscape) |
| 10 | Permission Modes for Autonomous Agents | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/15-autonomous-systems/10-claude-code-permission-modes) |
| 11 | Browser Agents and Indirect Prompt Injection | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/15-autonomous-systems/11-browser-agents) |
| 12 | Durable Execution for Long-Running Agents | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/15-autonomous-systems/12-durable-execution) |
| 13 | Action Budgets, Iteration Caps, Cost Governors | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/15-autonomous-systems/13-cost-governors) |
| 14 | Kill Switches, Circuit Breakers, Canary Tokens | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/15-autonomous-systems/14-kill-switches-canaries) |
| 15 | HITL: Propose-Then-Commit | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/15-autonomous-systems/15-propose-then-commit) |
| 16 | Checkpoints and Rollback | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/15-autonomous-systems/16-checkpoints-rollback) |
| 17 | Constitutional AI and Rule Overrides | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/15-autonomous-systems/17-constitutional-ai) |
| 18 | Llama Guard and Input/Output Classification | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/15-autonomous-systems/18-llama-guard) |
| 19 | Anthropic Responsible Scaling Policy v3.0 | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/15-autonomous-systems/19-anthropic-rsp) |
| 20 | OpenAI Preparedness Framework and DeepMind FSF | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/15-autonomous-systems/20-openai-preparedness-deepmind-fsf) |
| 21 | METR Time Horizons and External Evaluation | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/15-autonomous-systems/21-metr-external-evaluation) |
| 22 | CAIS, CAISI, and Societal-Scale Risk | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/15-autonomous-systems/22-cais-caisi-societal-risk) |

Phase exam folder · `15-autonomous-systems/exam/` · [Back to phases](#phases)

<a id="phase-16"></a>

## 16 · Multi-Agent & Swarms

| No. | Lesson | Reference |
|---|---|---|
| 01 | Why Multi-Agent | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/16-multi-agent-and-swarms/01-why-multi-agent) |
| 02 | FIPA-ACL Heritage and Speech Acts | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/16-multi-agent-and-swarms/02-fipa-acl-heritage) |
| 03 | Communication Protocols | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/16-multi-agent-and-swarms/03-communication-protocols) |
| 04 | The Multi-Agent Primitive Model | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/16-multi-agent-and-swarms/04-primitive-model) |
| 05 | Supervisor / Orchestrator-Worker Pattern | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/16-multi-agent-and-swarms/05-supervisor-orchestrator-pattern) |
| 06 | Hierarchical Architecture and Decomposition Drift | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/16-multi-agent-and-swarms/06-hierarchical-architecture) |
| 07 | Society of Mind and Multi-Agent Debate | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/16-multi-agent-and-swarms/07-society-of-mind-debate) |
| 08 | Role Specialization — Planner / Critic / Executor / Verifier | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/16-multi-agent-and-swarms/08-role-specialization) |
| 09 | Parallel Swarm and Networked Architectures | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/16-multi-agent-and-swarms/09-parallel-swarm-networks) |
| 10 | Group Chat and Speaker Selection | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/16-multi-agent-and-swarms/10-group-chat-speaker-selection) |
| 11 | Handoffs and Routines (Stateless Orchestration) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/16-multi-agent-and-swarms/11-handoffs-and-routines) |
| 12 | A2A — The Agent-to-Agent Protocol | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/16-multi-agent-and-swarms/12-a2a-protocol) |
| 13 | Shared Memory and Blackboard Patterns | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/16-multi-agent-and-swarms/13-shared-memory-blackboard) |
| 14 | Consensus and Byzantine Fault Tolerance | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/16-multi-agent-and-swarms/14-consensus-and-bft) |
| 15 | Voting, Self-Consistency, and Debate Topology | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/16-multi-agent-and-swarms/15-voting-debate-topology) |
| 16 | Negotiation and Bargaining | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/16-multi-agent-and-swarms/16-negotiation-bargaining) |
| 17 | Generative Agents and Emergent Simulation | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/16-multi-agent-and-swarms/17-generative-agents-simulation) |
| 18 | Theory of Mind and Emergent Coordination | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/16-multi-agent-and-swarms/18-theory-of-mind-coordination) |
| 19 | Swarm Optimization (PSO, ACO) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/16-multi-agent-and-swarms/19-swarm-optimization-pso-aco) |
| 20 | MARL — MADDPG, QMIX, MAPPO | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/16-multi-agent-and-swarms/20-marl-maddpg-qmix-mappo) |
| 21 | Agent Economies, Token Incentives, Reputation | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/16-multi-agent-and-swarms/21-agent-economies) |
| 22 | Production Scaling — Queues, Checkpoints, Durability | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/16-multi-agent-and-swarms/22-production-scaling-queues-checkpoints) |
| 23 | Failure Modes — MAST, Groupthink, Monoculture | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/16-multi-agent-and-swarms/23-failure-modes-mast-groupthink) |
| 24 | Evaluation and Coordination Benchmarks | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/16-multi-agent-and-swarms/24-evaluation-coordination-benchmarks) |
| 25 | Case Studies and State of the Art | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/16-multi-agent-and-swarms/25-case-studies-2026-sota) |

Phase exam folder · `16-multi-agent-and-swarms/exam/` · [Back to phases](#phases)

<a id="phase-17"></a>

## 17 · Infrastructure & Production

| No. | Lesson | Reference |
|---|---|---|
| 01 | Managed LLM Platforms — Bedrock, Azure OpenAI, Vertex AI | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/17-infrastructure-and-production/01-managed-llm-platforms) |
| 02 | Inference Platform Economics — Fireworks, Together, Baseten, Modal | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/17-infrastructure-and-production/02-inference-platform-economics) |
| 03 | GPU Autoscaling on Kubernetes — Karpenter, KAI Scheduler | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/17-infrastructure-and-production/03-gpu-autoscaling-kubernetes) |
| 04 | Serving Engine Internals — PagedAttention, Continuous Batching, Chunked Prefill | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/17-infrastructure-and-production/04-vllm-serving-internals) |
| 05 | EAGLE-3 Speculative Decoding in Production | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/17-infrastructure-and-production/05-eagle3-speculative-decoding) |
| 06 | Prefix-Cache Serving — RadixAttention and KV Reuse | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/17-infrastructure-and-production/06-sglang-radixattention) |
| 07 | Hardware-Specialized Inference Compilation — FP8 and NVFP4 on Blackwell | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/17-infrastructure-and-production/07-tensorrt-llm-blackwell) |
| 08 | Inference Metrics — TTFT, TPOT, ITL, Goodput, P99 | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/17-infrastructure-and-production/08-inference-metrics-goodput) |
| 09 | Production Quantization — AWQ, GPTQ, GGUF, FP8, NVFP4 | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/17-infrastructure-and-production/09-production-quantization) |
| 10 | Cold Start Mitigation for Serverless LLMs | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/17-infrastructure-and-production/10-cold-start-mitigation) |
| 11 | Multi-Region LLM Serving and KV Cache Locality | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/17-infrastructure-and-production/11-multi-region-kv-locality) |
| 12 | Edge Inference — ANE, Hexagon, WebGPU, Jetson | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/17-infrastructure-and-production/12-edge-inference) |
| 13 | LLM Observability Stack Selection | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/17-infrastructure-and-production/13-llm-observability) |
| 14 | Prompt Caching and Semantic Caching Economics | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/17-infrastructure-and-production/14-prompt-semantic-caching) |
| 15 | Batch APIs — the 50% Discount as Industry Standard | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/17-infrastructure-and-production/15-batch-apis) |
| 16 | Model Routing as a Cost-Reduction Primitive | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/17-infrastructure-and-production/16-model-routing) |
| 17 | Disaggregated Prefill/Decode — NVIDIA Dynamo and llm-d | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/17-infrastructure-and-production/17-disaggregated-prefill-decode) |
| 18 | Production Serving Stack — KV Offloading and Cache-Aware Routing | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/17-infrastructure-and-production/18-vllm-production-stack-lmcache) |
| 19 | AI Gateways — LiteLLM, Portkey, Kong, Bifrost | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/17-infrastructure-and-production/19-ai-gateways) |
| 20 | Shadow, Canary, and Progressive Deployment | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/17-infrastructure-and-production/20-shadow-canary-progressive) |
| 21 | A/B Testing LLM Features — GrowthBook and Statsig | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/17-infrastructure-and-production/21-ab-testing-llm-features) |
| 22 | Load Testing LLM APIs — k6, LLMPerf, GenAI-Perf | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/17-infrastructure-and-production/22-load-testing-llm-apis) |
| 23 | SRE for AI — Multi-Agent Incident Response | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/17-infrastructure-and-production/23-sre-for-ai) |
| 24 | Chaos Engineering for LLM Production | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/17-infrastructure-and-production/24-chaos-engineering-llm) |
| 25 | Security — Secrets, PII Scrubbing, Audit Logs | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/17-infrastructure-and-production/25-security-secrets-audit) |
| 26 | Compliance — SOC 2, HIPAA, GDPR, EU AI Act, ISO 42001 | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/17-infrastructure-and-production/26-compliance-frameworks) |
| 27 | FinOps for LLMs — Unit Economics and Multi-Tenant Attribution | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/17-infrastructure-and-production/27-finops-llms) |
| 28 | Self-Hosted Serving Selection — Matching Engine to Hardware and Scale | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/17-infrastructure-and-production/28-self-hosted-serving-selection) |
| 29 | Model Demo Interfaces — From a Function to a Shareable App | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/17-infrastructure-and-production/29-model-demo-interfaces) |

Phase exam folder · `17-infrastructure-and-production/exam/` · [Back to phases](#phases)

<a id="phase-18"></a>

## 18 · Ethics, Safety & Alignment

| No. | Lesson | Reference |
|---|---|---|
| 01 | Instruction-Following as Alignment Signal | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/18-ethics-safety-alignment/01-instruction-following-alignment-signal) |
| 02 | Reward Hacking & Goodhart's Law | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/18-ethics-safety-alignment/02-reward-hacking-goodhart) |
| 03 | Direct Preference Optimization Family | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/18-ethics-safety-alignment/03-direct-preference-optimization-family) |
| 04 | Sycophancy as RLHF Amplification | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/18-ethics-safety-alignment/04-sycophancy-rlhf-amplification) |
| 05 | Constitutional AI & RLAIF | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/18-ethics-safety-alignment/05-constitutional-ai-rlaif) |
| 06 | Mesa-Optimization & Deceptive Alignment | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/18-ethics-safety-alignment/06-mesa-optimization-deceptive-alignment) |
| 07 | Sleeper Agents — Persistent Deception | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/18-ethics-safety-alignment/07-sleeper-agents-persistent-deception) |
| 08 | In-Context Scheming in Frontier Models | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/18-ethics-safety-alignment/08-in-context-scheming-frontier-models) |
| 09 | Alignment Faking | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/18-ethics-safety-alignment/09-alignment-faking) |
| 10 | AI Control — Safety Despite Subversion | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/18-ethics-safety-alignment/10-ai-control-subversion) |
| 11 | Scalable Oversight & Weak-to-Strong | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/18-ethics-safety-alignment/11-scalable-oversight-weak-to-strong) |
| 12 | Red-Teaming: PAIR & Automated Attacks | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/18-ethics-safety-alignment/12-red-teaming-pair-automated-attacks) |
| 13 | Many-Shot Jailbreaking | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/18-ethics-safety-alignment/13-many-shot-jailbreaking) |
| 14 | ASCII Art & Visual Jailbreaks | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/18-ethics-safety-alignment/14-ascii-art-visual-jailbreaks) |
| 15 | Indirect Prompt Injection | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/18-ethics-safety-alignment/15-indirect-prompt-injection) |
| 16 | Red-Team Tooling: Garak, Llama Guard, PyRIT | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/18-ethics-safety-alignment/16-red-team-tooling-garak-llamaguard-pyrit) |
| 17 | WMDP & Dual-Use Capability Evaluation | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/18-ethics-safety-alignment/17-wmdp-dual-use-evaluation) |
| 18 | Frontier Safety Frameworks — RSP, PF, FSF | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/18-ethics-safety-alignment/18-frontier-safety-frameworks-rsp-pf-fsf) |
| 19 | Model Welfare Research | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/18-ethics-safety-alignment/19-model-welfare-research) |
| 20 | Bias & Representational Harm | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/18-ethics-safety-alignment/20-bias-representational-harm) |
| 21 | Fairness Criteria: Group, Individual, Counterfactual | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/18-ethics-safety-alignment/21-fairness-criteria-group-individual-counterfactual) |
| 22 | Differential Privacy for LLMs | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/18-ethics-safety-alignment/22-differential-privacy-for-llms) |
| 23 | Watermarking: SynthID, Stable Signature, C2PA | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/18-ethics-safety-alignment/23-watermarking-synthid-stable-signature-c2pa) |
| 24 | Regulatory Frameworks: EU, US, UK, Korea | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/18-ethics-safety-alignment/24-regulatory-frameworks-eu-us-uk-korea) |
| 25 | EchoLeak & CVEs for AI | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/18-ethics-safety-alignment/25-echoleak-cves-for-ai) |
| 26 | Model, System & Dataset Cards | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/18-ethics-safety-alignment/26-model-system-dataset-cards) |
| 27 | Data Provenance & Training-Data Governance | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/18-ethics-safety-alignment/27-data-provenance-training-governance) |
| 28 | Alignment Research Ecosystem: MATS, Redwood, Apollo, METR | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/18-ethics-safety-alignment/28-alignment-research-ecosystem) |
| 29 | Moderation Systems: OpenAI, Perspective, Llama Guard | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/18-ethics-safety-alignment/29-moderation-systems-openai-perspective-llamaguard) |
| 30 | Dual-Use Risk: Cyber, Bio, Chem, Nuclear | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/18-ethics-safety-alignment/30-dual-use-risk-cyber-bio-chem-nuclear) |

Phase exam folder · `18-ethics-safety-alignment/exam/` · [Back to phases](#phases)

<a id="phase-19"></a>

## 19 · Capstone Projects

| No. | Lesson | Reference |
|---|---|---|
| 01 | Terminal-Native Coding Agent | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/01-terminal-native-coding-agent) |
| 02 | RAG over Codebase (Cross-Repo Semantic Search) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/02-rag-over-codebase) |
| 03 | Real-Time Voice Assistant (ASR → LLM → TTS) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/03-realtime-voice-assistant) |
| 04 | Multimodal Document QA (Vision-First) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/04-multimodal-document-qa) |
| 05 | Autonomous Research Agent (AI-Scientist Class) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/05-autonomous-research-agent) |
| 06 | DevOps Troubleshooting Agent for Kubernetes | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/06-devops-troubleshooting-agent) |
| 07 | End-to-End Fine-Tuning Pipeline | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/07-end-to-end-fine-tuning-pipeline) |
| 08 | Production RAG Chatbot (Regulated Vertical) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/08-production-rag-chatbot) |
| 09 | Code Migration Agent (Repo-Level Upgrade) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/09-code-migration-agent) |
| 10 | Multi-Agent Software Engineering Team | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/10-multi-agent-software-team) |
| 11 | LLM Observability & Eval Dashboard | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/11-llm-observability-dashboard) |
| 12 | Video Understanding Pipeline (Scene → QA) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/12-video-understanding-pipeline) |
| 13 | Stateless MCP Server with Registry and Governance | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/13-mcp-server-with-registry) |
| 14 | Speculative-Decoding Inference Server | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/14-speculative-decoding-server) |
| 15 | Constitutional Safety Harness + Red-Team Range | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/15-constitutional-safety-harness) |
| 16 | GitHub Issue-to-PR Autonomous Agent | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/16-github-issue-to-pr-agent) |
| 17 | Personal AI Tutor (Adaptive, Multimodal) | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/17-personal-ai-tutor) |
| 20 | Agent Harness Loop Contract | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/20-agent-harness-loop-contract) |
| 21 | Tool Registry with Schema Validation | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/21-tool-registry-schema-validation) |
| 22 | JSON-RPC 2.0 Over Newline-Delimited Stdio | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/22-jsonrpc-stdio-transport) |
| 23 | Function Call Dispatcher | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/23-function-call-dispatcher) |
| 24 | Plan-Execute Control Flow | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/24-plan-execute-control-flow) |
| 25 | Verification Gates and Observation Budget | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/25-verification-gates-observation-budget) |
| 26 | Sandbox Runner with Denylist and Path Jail | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/26-sandbox-runner-denylist) |
| 27 | Eval Harness with Fixture Tasks | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/27-eval-harness-fixture-tasks) |
| 28 | Observability with OTel GenAI Spans and Prometheus Metrics | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/28-observability-otel-traces) |
| 29 | End-to-End Coding Agent on the Harness | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/29-end-to-end-coding-task-demo) |
| 30 | BPE Tokenizer From Scratch | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/30-bpe-tokenizer-from-scratch) |
| 31 | Tokenized Dataset with Sliding Window | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/31-tokenized-dataset-sliding-window) |
| 32 | Token and Positional Embeddings | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/32-token-positional-embeddings) |
| 33 | Multi-Head Self-Attention | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/33-multihead-self-attention) |
| 34 | Transformer Block from Scratch | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/34-transformer-block) |
| 35 | GPT Model Assembly | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/35-gpt-model-assembly) |
| 36 | Training Loop and Evaluation | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/36-training-loop-eval) |
| 37 | Loading Pretrained Weights | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/37-loading-pretrained-weights) |
| 38 | Classifier Fine-Tuning by Head Swap | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/38-classifier-finetuning) |
| 39 | Instruction Tuning by Supervised Fine-Tuning | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/39-instruction-tuning-sft) |
| 40 | Direct Preference Optimization from Scratch | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/40-dpo-from-scratch) |
| 41 | Full Evaluation Pipeline | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/41-eval-pipeline) |
| 42 | Large Corpus Downloader | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/42-large-corpus-downloader) |
| 43 | HDF5 Tokenized Corpus | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/43-hdf5-tokenized-corpus) |
| 44 | Cosine LR with Linear Warmup | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/44-cosine-lr-warmup) |
| 45 | Gradient Clipping and Mixed Precision | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/45-gradient-clipping-amp) |
| 46 | Gradient Accumulation | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/46-gradient-accumulation) |
| 47 | Checkpoint Save and Resume | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/47-checkpoint-save-resume) |
| 48 | Distributed Data Parallel and FSDP from Scratch | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/48-distributed-fsdp-ddp) |
| 49 | Language Model Evaluation Harness | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/49-lm-eval-harness) |
| 50 | Hypothesis Generator | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/50-hypothesis-generator) |
| 51 | Literature Retrieval | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/51-literature-retrieval) |
| 52 | Experiment Runner | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/52-experiment-runner) |
| 53 | Result Evaluator | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/53-result-evaluator) |
| 54 | Paper Writer | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/54-paper-writer) |
| 55 | Critic Loop | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/55-critic-loop) |
| 56 | Iteration Scheduler | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/56-iteration-scheduler) |
| 57 | End-to-End Research Demo | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/57-end-to-end-research-demo) |
| 58 | Vision Encoder Patches | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/58-vision-encoder-patches) |
| 59 | Vision Transformer Encoder | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/59-vit-transformer) |
| 60 | Projection Layer for Modality Alignment | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/60-projection-layer-modality-align) |
| 61 | Cross-Attention Fusion | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/61-cross-attention-fusion) |
| 62 | Vision-Language Pretraining | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/62-vision-language-pretraining) |
| 63 | Multimodal Evaluation | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/63-multimodal-eval) |
| 64 | Chunking Strategies, Compared | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/64-chunking-strategies-advanced) |
| 65 | Hybrid Retrieval with BM25 and Dense Embeddings | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/65-hybrid-retrieval-bm25-dense) |
| 66 | Cross-Encoder Reranker | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/66-reranker-cross-encoder) |
| 67 | Query Rewriting: HyDE, Multi-Query, and Decomposition | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/67-query-rewriting-hyde) |
| 68 | RAG Evaluation: Precision, Recall, MRR, nDCG, Faithfulness, Answer Relevance | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/68-rag-eval-precision-recall) |
| 69 | End-to-End RAG System | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/69-end-to-end-rag-system) |
| 70 | Task Spec Format | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/70-task-spec-format) |
| 71 | Classical Metrics | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/71-classical-metrics) |
| 72 | Code Exec Metric | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/72-code-exec-metric) |
| 73 | Perplexity and Calibration | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/73-perplexity-calibration) |
| 74 | Leaderboard Aggregation | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/74-leaderboard-aggregation) |
| 75 | End-to-End Eval Runner | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/75-end-to-end-eval-runner) |
| 76 | Collective Ops From Scratch | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/76-collective-ops-from-scratch) |
| 77 | Data Parallel DDP From Scratch | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/77-data-parallel-ddp) |
| 78 | ZeRO Optimizer State Sharding | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/78-zero-parameter-sharding) |
| 79 | Pipeline Parallel and Bubble Analysis | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/79-pipeline-parallel) |
| 80 | Sharded Checkpoint and Atomic Resume | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/80-checkpoint-sharded-resume) |
| 81 | End-to-End Distributed Training | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/81-end-to-end-distributed-train) |
| 82 | Jailbreak Taxonomy | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/82-jailbreak-taxonomy) |
| 83 | Prompt Injection Detector | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/83-prompt-injection-detector) |
| 84 | Refusal Evaluation | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/84-refusal-evaluation) |
| 85 | Content Classifier Integration | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/85-content-classifier-integration) |
| 86 | Constitutional Rules Engine | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/86-constitutional-rules-engine) |
| 87 | End-to-End Safety Gate | [Source](https://github.com/rohitg00/ai-engineering-from-scratch/tree/f5c9b4ac005ef93cc2200b565387f658660859e9/phases/19-capstone-projects/87-end-to-end-safety-gate) |

Phase exam folder · `19-capstone-projects/exam/` · [Back to phases](#phases)
