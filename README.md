# NLP Interpretability

An applied NLP interpretability portfolio exploring **what neural text classifiers learn, how they use that knowledge, and whether internal components matter to their predictions**.

The project uses DistilBERT and the SST-2 sentiment benchmark to compare three complementary perspectives:

1. **Feature attribution** - which input tokens contribute to a prediction?
2. **Representation analysis** - what information is accessible in hidden states at each layer?
3. **Causal interpretability** - what happens when model components or representations are changed?

> Interpretability methods answer different kinds of questions. Feature and representation methods provide associations or diagnostic signals; ablation and related interventions provide sensitivity evidence. Neither alone proves a complete causal explanation of model behavior.

---

## Highlights

- Compares three attribution families: Vanilla Saliency, Captum Integrated Gradients, and text SHAP
- Measures deletion and insertion sensitivity with multiple masking orders
- Trains and evaluates linear probes on frozen transformer representations
- Compares each layer against majority, shuffled-label, and TF-IDF baselines
- Performs block, sublayer, attention-head, MLP-unit, hidden-dimension, and input-token ablations
- Saves publication-friendly plots, CSV tables, and interactive SHAP HTML reports
- Documents the difference between correlation, information accessibility, and causal sensitivity

## Repository structure

```text
nlp-interpretability/
├── notebooks/
│   ├── 01_feature_attribution.ipynb
│   ├── 02_probing_and_representations.ipynb
│   └── 03_causal_interpretability/
│       └── 03-1_ablation.ipynb
├── src/
│   └── explainable_ai/
│       └── shap_xai.py
├── docs/
│   └── causal_interpretability/
│       └── ablation.md
├── outputs/
│   ├── feature_attribution/
│   ├── probing_and_representations/
│   └── causal_interpretability/
├── data/
├── .gitignore
├── .python-version
├── requirements.in
├── requirements-windows-py313.txt
├── requirements-colab-py313-linux.txt
├── pyproject.toml
├── uv.lock
└── README.md
```

## Experiments

### 1. Feature attribution

[Open the feature-attribution notebook](./notebooks/01_feature_attribution.ipynb)

This analysis compares token-level explanations while keeping the model, tokenizer, examples, and target class consistent:

- **Vanilla Saliency**: unsigned embedding-gradient sensitivity
- **Integrated Gradients**: path-integrated, signed token contributions
- **SHAP**: model-agnostic input-perturbation attributions
- **Attribution agreement**: Jaccard overlap of the top-ranked tokens
- **Deletion/insertion faithfulness**: prediction sensitivity when top-ranked or random tokens are masked

Generated outputs include normalized attribution plots, perturbation curves, agreement tables, token-attribution tables, and interactive SHAP HTML visualizations.

### 2. Probing and representations

[Open the probing notebook](./notebooks/02_probing_and_representations.ipynb)

This experiment extracts frozen contextual representations from DistilBERT and fits linear sentiment probes on the training set. A deterministic balanced subset makes the runs practical while reducing class-distribution effects.

The notebook reports:

- Layer-wise probe accuracy and F1
- PCA projections of final-layer representations
- Majority-class and TF-IDF baselines
- A shuffled-label control
- Balanced evaluation of SST-2 validation examples

A successful probe establishes that sentiment is **linearly accessible** in the representation under this setup. It does not establish that DistilBERT itself uses that information in the tested decision process.

### 3. Causal interpretability through ablation

[Open the ablation notebook](./notebooks/03_causal_interpretability/03-1_ablation.ipynb)

The ablation experiment suppresses components during a forward pass and measures prediction changes:

| Scope | Target | Example intervention |
|---|---|---|
| Block | Transformer layer | Bypass a complete block |
| Sublayer | Attention or MLP | Suppress one sublayer output |
| Component | Attention head or MLP unit | Zero selected coordinates |
| Representation | Hidden dimension | Zero selected residual coordinates |
| Input | Token | Mask a token before encoding |

[Read the ablation guide](./docs/causal_interpretability/ablation.md) for target definitions, hook examples, implementation details, and interpretation guidance.

## Main model and data

- **Architecture:** DistilBERT
- **Task:** Binary sentiment classification
- **Dataset:** [SST-2](https://huggingface.co/datasets/stanfordnlp/sst2)
- **Primary model:** `distilbert/distilbert-base-uncased-finetuned-sst-2-english`
- **Probing encoder:** `distilbert-base-uncased`
- **Runtime:** PyTorch and Hugging Face Transformers

The SST-2 validation split is used for local, reproducible examples and measurements. No fine-tuning is performed in the supplied notebooks.

## Setup

The project uses [uv](https://docs.astral.sh/uv/) for Python environment and dependency management. Python 3.13 is specified by `.python-version`, with separate pinned requirement files for Windows and Linux/Colab.

### Google Colab (primary workflow)

Select a CPU or GPU runtime in **Runtime → Change runtime type** before running the notebooks. Then install the Linux/Colab dependencies in a notebook cell:

```python
!uv pip install -r requirements-colab-py313-linux.txt
```

If `uv` is not already available in the runtime, install it first:

```python
!pip install uv
```

Run the notebooks from the repository root so imports and output paths resolve consistently.

### Local development

A virtual environment is not required for the Colab workflow. For local development, `uv` can manage the project environment directly from `pyproject.toml` and `uv.lock`.

**Windows:**

```powershell
uv sync
```

**Linux:**

```bash
uv sync
```

This creates a project-local `.venv` if one does not already exist and installs the locked dependencies. To add or remove project dependencies, use `uv add` or `uv remove`, respectively.

### GPU support

The Colab GPU is optional for correctness but recommended for faster inference and attribution runs. Ensure the notebook selects CUDA when available; otherwise, use CPU mode. Package installation alone does not enable GPU access: the Colab runtime must have a GPU assigned.

## Running the project

Run the notebooks from the repository root so imports and output paths resolve consistently:

1. `notebooks/01_feature_attribution.ipynb`
2. `notebooks/02_probing_and_representations.ipynb`
3. `notebooks/03_causal_interpretability/03-1_ablation.ipynb`

The reusable SHAP utilities live in [src/explainable_ai/shap_xai.py](./src/explainable_ai/shap_xai.py). It provides:

- `build_explainer(...)` for Hugging Face sequence-classification models
- `save_shap_text_plot(...)` for saving interactive HTML explanations

## Outputs

All generated artifacts are stored beneath `outputs/`:

- **Feature attribution:** token scores, attribution agreement, perturbation curves, Integrated Gradients diagnostics, and SHAP HTML
- **Probing:** layer-wise scores, baseline comparisons, shuffled-label controls, and PCA representations
- **Causal ablation:** block, sublayer, head, unit, hidden-dimension, and input-token tables plus comparison plots

In the current setup, the generated output folders are ignored by Git.

## Interpretation guide

Use the results with these distinctions in mind:

- **Token attribution** identifies inputs associated with or sensitive to a prediction under a chosen method.
- **A probe** shows whether a target variable is linearly decodable from a representation.
- **Ablation** measures behavioral sensitivity to a specific suppression intervention.
- **Randomized and baseline controls** help detect trivial explanations or unstable estimates.
- **Redundancy and compensation** mean that suppressing one component may underestimate or obscure its functional role.
- **Out-of-distribution interventions** can change behavior for reasons unrelated to a clean semantic mechanism.

No single experiment should be treated as a complete explanation of a model.

## Reproducibility

The notebooks use seeded sampling and record configuration details alongside the generated tables and figures. Small differences are still possible because:

- Hugging Face dataset/model caches may change availability or package versions
- Hardware can influence floating-point execution or runtime
- SHAP perturbation counts and seed behavior depend on package versions
- CPU, CUDA, and library versions may affect exact numeric values

Use the corresponding locked requirements file and keep the model, dataset, and seed values fixed for repeat comparisons.

## Dependencies

The environment includes scientific computing, visualization, deep learning, and interpretability libraries:

- NumPy, pandas, SciPy, and scikit-learn
- PyTorch, Transformers, Datasets, Accelerate, and Evaluate
- Captum and SHAP
- Matplotlib and seaborn
- Jupyter, IPython, and ipywidgets
- tqdm

The direct dependency list is maintained in [requirements.in](./requirements.in).