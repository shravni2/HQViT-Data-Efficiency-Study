# Hybrid Quantum-Classical Vision Transformer (HQViT)

**An experimental study of low-data image classification, quantum circuit observability, and hybrid quantum-classical learning.**

This project investigates whether a small variational quantum circuit can serve as a useful classification readout for a Vision Transformer (ViT).

Built using **Python, PyTorch, PennyLane, and scikit-learn**, the project compares classical and hybrid architectures on CIFAR-10, examines their learned representations, and investigates why certain trainable quantum gates have no effect on the model's predictions.

Rather than assuming that adding quantum layers improves performance, the study evaluates what the quantum component actually contributes.

---

## Research Highlights

- Implemented a Vision Transformer with a four-qubit variational quantum readout.
- Trained and evaluated six classical and hybrid model configurations.
- Identified four quantum rotation parameters that are mathematically unobservable under the selected measurements.
- Identified four additional parameters that can be absorbed into the preceding classical projection bias.
- Tested an RZ-to-RX gate substitution to restore measurement sensitivity.
- Compared accuracy, macro-F1, intermediate representations, and quantum parameter derivatives.
- Developed a live demonstration script for checkpoint inspection and predictions.

### Main finding

The original quantum circuit contains **16 nominal trainable angles**, but four terminal RZ angles cannot change its measured outputs. Another four initial RY angles are functionally redundant with the preceding classical projection bias.

An equivalent parameterization therefore requires only eight explicit quantum angles, without establishing that those eight are independent.

Replacing the terminal RZ gates with RX gates restores measurement sensitivity, but does not produce a meaningful classification improvement in the single experimental run.

---

## Model Architecture

```text
Input Image (32 x 32 x 3)
          |
          v
Patch Embedding (4 x 4 patches)
          |
          v
64 Image Tokens + CLS Token
          |
          v
Vision Transformer
4 Encoder Layers, 4 Attention Heads
          |
          v
128-Dimensional CLS Representation
          |
          v
LayerNorm + Linear Projection
          |
          v
4-Dimensional Quantum Input
          |
          v
Four-Qubit Variational Circuit
2 Layers of RY/RZ Rotations + CNOTs
          |
          v
4 Pauli-Z Expectation Values
          |
          v
GELU Classifier (4 -> 32 -> 10)
          |
          v
CIFAR-10 Class Prediction
```

### Quantum readout

The quantum circuit uses:

- Four simulated qubits.
- RY rotations for classical input encoding.
- Trainable RY and RZ gates.
- A chain of CNOT entangling gates.
- Four Pauli-Z expectation measurements.
- Differentiable integration with PyTorch through PennyLane.

The modified experiment replaces the final RZ rotations with RX rotations while retaining the same overall readout structure.

---

## Experimental Setup

| Setting | Configuration |
|---|---|
| Dataset | CIFAR-10 |
| Image resolution | 32 x 32 RGB |
| Training samples | 4,500 |
| Validation samples | 5,000 |
| Test samples | 10,000 |
| Training seed | 109 |
| Epochs | 15 |
| Batch size | 16 |
| Optimizer | AdamW |
| Learning rate | 0.0001 |
| Weight decay | 0.0001 |
| Quantum simulator | PennyLane default.qubit |
| Classical training hardware | NVIDIA RTX 3050 |
| Quantum computation | CPU simulation |

Models were evaluated using a fixed low-data protocol. Test metrics were calculated using validation-selected checkpoints.

The quantum experiments use simulation, not physical quantum hardware.

---

## Results

### CIFAR-10 Test Performance

| Model | Test Accuracy | Macro-F1 |
|---|---:|---:|
| CNN | 62.66% | 0.6127 |
| Classical ViT | 47.86% | 0.4750 |
| Identity Bottleneck (4D) | 40.99% | 0.3958 |
| Nonlinear Bottleneck (4D) | 31.33% | 0.2368 |
| Original HQViT (RZ) | 30.09% | 0.2175 |
| Modified HQViT (RX) | 30.47% | 0.2150 |

The CNN performs best under the tested conditions.

The original HQViT performs below the classical four-dimensional bottleneck, suggesting that the quantum readout does not improve classification in this particular configuration.

Changing RZ to RX increases accuracy by just **0.38 percentage points**, while macro-F1 decreases slightly.

These are single-seed results and should not be treated as evidence of statistically reliable improvement.

### Model Comparison

![Model Accuracy Comparison](docs/figures/graph_accuracy_comparison.png)

![Macro-F1 Comparison](docs/figures/graph_macro_f1_comparison.png)

---

## Quantum Parameter Observability

A key part of this project is examining whether every declared trainable quantum parameter can influence the classifier's output.

The four final RZ rotations are invisible to the chosen Pauli-Z measurements because of the circuit's gate ordering and observable structure.

### Numerical verification

| Circuit | Maximum Terminal-Gate Jacobian Magnitude |
|---|---:|
| Original RZ readout | 3.632e-18 |
| Modified RX readout | 1.034e-02 |

The original RZ sensitivity is effectively numerical zero, agreeing with the algebraic result.

The modified RX gates have nonzero local sensitivity.

![Quantum Parameter Observability](docs/figures/graph_parameter_observability.png)

This establishes an architectural difference between the circuits, not a quantum classification advantage.

---

## Representation Analysis

Standardized logistic-regression probes were fitted to frozen representations from the original HQViT.

| Feature Representation | Validation Accuracy |
|---|---:|
| CLS token (128D) | 40.24% |
| Classical projection (4D) | 33.62% |
| Quantum readout (4D) | 32.48% |

These results indicate reduced linear label predictability after the four-dimensional projection and quantum readout.

They do not directly measure information-theoretic information loss.

![Representation Probe Comparison](docs/figures/graph_representation_probe.png)

---

## Repository Structure

```text
HQViT-Data-Efficiency-Study/
|
|-- HQViT_Clean_Restart.ipynb
|-- HQViT_Data-Efficiency-Study.ipynb
|-- HQViT_Matched_Retraining_GPU.ipynb
|
|-- hqvit_live_demo.py
|
|-- requirements.txt
|-- requirements-research.txt
|-- requirements-research-GPU.txt
|
|-- docs/
|   |-- figures/
|       |-- graph_accuracy_comparison.png
|       |-- graph_macro_f1_comparison.png
|       |-- graph_parameter_observability.png
|       |-- graph_representation_probe.png
|       |-- graph_summary_table.png
|
|-- publication_results/
|   |-- parameter_jacobian_audit.csv
|   |-- readout_rx_test_metrics.csv
|   |-- representation_probes.csv
|   |-- six_model_exploratory_comparison.csv
|
|-- data/
|   |-- README.md
|
|-- README.md
|-- .gitignore
```

The repository includes the main research notebooks, demonstration code, selected experimental summaries, and final visualizations.

Intermediate experiment outputs, downloaded datasets, and trained model checkpoints are excluded from Git tracking to keep the repository manageable.

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/shravni2/HQViT-Data-Efficiency-Study.git
cd HQViT-Data-Efficiency-Study
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements-research.txt
```

For GPU-related setup, see `requirements-research-GPU.txt`.

### 4. Run the research notebooks

Open the notebooks in Jupyter or VS Code.

The matched retraining notebook contains the controlled low-data experiments. The clean-restart notebook contains the final hybrid model development and analysis.

CIFAR-10 data and the required local output directories must be available for the relevant notebook sections.

---

## Live Demonstration

The project includes a Python demonstration script for inspecting the trained HQViT model.

With the required locally generated checkpoints available:

### Inspect the model and quantum readout

```bash
python hqvit_live_demo.py --audit-only
```

### Run example predictions

```bash
python hqvit_live_demo.py --ids 5,123,500
```

The demonstration can generate prediction visualizations under `results_clean/`.

**Note:** Trained model checkpoints are not included in this public repository. The demo requires the relevant checkpoint files to be available locally.

---

## Selected Research Outputs

The `publication_results/` directory provides compact, machine-readable results:

- `six_model_exploratory_comparison.csv` — model comparison including the terminal-RX follow-up.
- `parameter_jacobian_audit.csv` — measurements of quantum parameter sensitivity.
- `representation_probes.csv` — validation results for intermediate feature representations.
- `readout_rx_test_metrics.csv` — classification metrics for the modified readout.

Additional visualizations are available in `docs/figures/`.

---

## Limitations

This project is an exploratory study and has several limitations:

- Results are based on one random seed and a fixed low-data setting.
- The reported RX accuracy difference has not been validated across repeated runs.
- The quantum models use noiseless simulation rather than quantum hardware.
- Classical and quantum execution times are affected by different CPU/GPU workloads.
- No quantum computational advantage is claimed.
- The equivalent eight-angle parameterization has not been separately retrained.

Future work could investigate repeated seeds, different training-data budgets, alternative readout designs, and hardware-aware evaluation.

---

## Tech Stack

**Language:** Python

**Deep Learning:** PyTorch, Vision Transformers

**Quantum Machine Learning:** PennyLane, Variational Quantum Circuits

**Machine Learning & Analysis:** scikit-learn, NumPy, pandas

**Visualization:** Matplotlib

**Development:** Jupyter Notebook, VS Code, Git

---

## Author

**Shravni Kale**

B.Tech, Electronics and Telecommunication Engineering  
MIT Academy of Engineering, Pune, India

GitHub: [@shravni2](https://github.com/shravni2)

---

## Project Status

Research implementation and single-seed experimental analysis completed.

This repository presents the experimental methodology, implementation, and observed results. Findings should be interpreted within the stated experimental limitations.
