# Context-Aware Multilingual Defect Detection in Competitive Programming Using LLM-Based Explainable Agents

> **Publication Status:** Manuscript currently **under review** at *Engineering Applications of Artificial Intelligence* (Elsevier).  
> **Thesis:** The full B.Sc. thesis documenting this research is available at [`docs/thesis_final_committee_7.pdf`](docs/thesis_final_committee_7.pdf).

---

## Problem Statement & Motivation

Software defects compromise system reliability, inflate maintenance costs, and degrade developer productivity. Automated Software Defect Detection (SDD) faces three persistent limitations:

1. **Semantic Blindness of Static Metrics:** Traditional metric-based approaches capture syntactic structure and code complexity but cannot verify whether an implementation satisfies its functional specification.
2. **Context-Free Code Modeling:** Existing neural models (e.g., CodeBERT, CodeT5) typically operate on source code alone, ignoring natural-language task requirements and input/output constraints. This limitation is amplified in competitive programming—and increasingly in AI-generated code—where syntactically valid programs harbor subtle semantic defects that fail hidden test cases.
3. **Non-Actionable Post-Hoc Explanations:** Conventional Explainable AI (XAI) methods such as SHAP and LIME produce isolated feature attributions without connecting suspicious code regions to violated problem constraints or root-cause defect diagnosis.

Competitive programming submissions from **IBM Project CodeNet** provide a rigorous multilingual benchmark (Python, Java, and C#) for evaluating true semantic defect detection, where correctness depends on aligning program behavior with natural-language specifications.

---

## Research Objectives

1. **Context-Aware Multilingual Detection:** Develop an end-to-end multilingual binary defect detection framework across Python, Java, and C# that fuses source code with structured natural-language problem specifications to capture specification-level semantic correctness.
2. **Evidence-Grounded Explainable Diagnosis:** Design a unified Agentic Explainable AI (AgXAI) pipeline that pairs gradient-based token/line-level defect localization with tool-augmented LLM reasoning to generate transparent, actionable defect diagnoses.

---

## Key Contributions

1. **Transformer-Based Context-Aware Multilingual Defect Detection via Code–Description Representation (CDR):**  
   A multilingual defect detection framework built on a curated IBM Project CodeNet subset that integrates source code and cleaned problem descriptions in a code-first **Code–Description Representation (CDR)** (`[CODE] ... [PROBLEM] ...`), fine-tuning **CodeT5-base** with a RoBERTa-based Byte-Pair Encoding (BPE) tokenizer and sliding-window sequence handling.
2. **Unified Agentic Explainable AI (AgXAI) Framework:**  
   An explainable diagnosis architecture that combines **Integrated Gradients (IG)** for line-level and region-level (code vs. problem) attribution with a tool-augmented LLM reasoning agent (**Groq Llama 3.3 70B**) to produce structured, evidence-based explanations grounded in model predictions, IG attributions, static checks, and extracted problem constraints.

---

## Framework Workflow & Architecture

### End-to-End Framework Workflow

![End-to-End Framework Workflow](images/diagrams/new_model.png)

### System Architecture

![System Architecture](images/diagrams/model_architecture.png)

---

## Key Experimental Results

Evaluated on a problem-ID-stratified 70% / 15% / 15% train/validation/test split across **Python, Java, and C#** from IBM Project CodeNet:

| Model / Variant | Input Representation | Accuracy | Macro-F1 | ROC-AUC | Key Comparison |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **CodeT5-base (Proposed)** | **CDR (Code + Problem Description)** | **64.37%** | **0.6437** | **0.6868** | **Best overall performance** |
| CodeBERT (Baseline) | CDR (Code + Problem Description) | — | 0.6256 | — | −1.81 Macro-F1 vs. CodeT5-base |
| CodeT5-base (Ablation) | Code-Only (no description) | — | 0.6192 | — | −2.45 Macro-F1 vs. full CDR ($p < 0.001$) |

- **Context Gain:** Incorporating structured problem descriptions yields a statistically significant **+2.45-point Macro-F1** improvement over code-only input (paired bootstrap test, $N = 10{,}000$, $p < 0.001$).
- **Model Gain:** CodeT5-base outperforms CodeBERT by **+1.81 Macro-F1 points** under an identical evaluation protocol.
- **Interpretability:** Layer Integrated Gradients localizes top-k defective lines and decomposes attribution mass across code and problem regions, feeding constrained tool outputs into the AgXAI diagnosis agent.

---

## Repository Structure

The repository is organized chronologically following the stages of the framework:

```text
context-aware-defect-detection/
├── 01_data_preparation/
│   ├── dataset-problem-explore-v4.ipynb        # CodeNet exploration & HTML problem description cleaning
│   └── data-preprocessing-binary-v4.ipynb      # 20k status-aware balancing, 70/15/15 PID split, CDR build
├── 02_model_training/
│   ├── model-v4-codet5-binary.ipynb            # Proposed CodeT5-base binary classifier (CDR)
│   ├── model-v4-codebert-binary.ipynb          # CodeBERT baseline (identical protocol)
│   ├── model-v4-tfidf-loc-binary.ipynb         # Classical ML baseline (TF-IDF + LOC)
│   └── model-v4-codet5-encoder-binary.ipynb    # CodeT5 encoder-only ablation study
├── 03_ablation_and_evaluation/
│   ├── inference-ablation.ipynb                # Inference ablation (Full CDR vs. Code-Only vs. Desc-Only)
│   ├── inference-ablation-bootstrap.ipynb      # Paired bootstrap significance testing (N = 10,000)
│   ├── codebert-confusion-matrix.ipynb         # CodeBERT validation & test confusion matrices
│   ├── error-analysis-stage-7-v4.ipynb         # Verdict- and language-stratified error analysis
│   └── calibration-stage-8-v4.ipynb            # ECE, Brier score, and reliability diagrams
├── 04_xai_and_agxai/
│   ├── localization-stage-6-v4.ipynb           # Integrated Gradients token/line-level defect localization
│   └── agentic-diagnosis.ipynb                 # Tool-augmented AgXAI diagnosis agent (Groq Llama 3.3 70B)
├── images/
│   ├── diagrams/                               # Architecture, workflow, and graphical abstract figures
│   ├── data/                                   # CDR structure, token distributions, sliding window figures
│   ├── model/                                  # Training curves and confusion matrices
│   ├── calibration/                            # Ablation, attribution mass, calibration, and dashboard visuals
│   └── tools/                                  # Model architecture reference visuals
├── docs/
│   └── thesis_final_committee_7.pdf            # B.Sc. Thesis (Bangladesh University of Professionals)
├── .gitignore
└── README.md
```

---

## Environment & Tech Stack

All experiments, model training, ablations, and explainability pipelines were executed on **Kaggle Notebooks** (GPU-accelerated `kaggle/python` runtime).

| Category | Tools & Libraries |
| :--- | :--- |
| **Compute Environment** | Kaggle Notebooks (GPU-accelerated), Python 3, Jupyter (`.ipynb`) |
| **Deep Learning & NLP** | PyTorch, Hugging Face `transformers`, `tokenizers`, `datasets`, `huggingface_hub` |
| **Models & Baselines** | `Salesforce/codet5-base` (RoBERTa BPE), `microsoft/codebert-base`, TF-IDF + LOC (`scikit-learn`) |
| **Explainability (XAI)** | `captum` (Layer Integrated Gradients for token- and line-level attribution) |
| **Agentic Diagnosis (AgXAI)** | Groq API (`llama-3.3-70b-versatile`) with tool-augmented reasoning |
| **Data & HTML Processing** | `pandas`, `pyarrow` (Parquet), `numpy`, `beautifulsoup4`, `lxml` |
| **Evaluation & Visualization** | `scikit-learn`, `scipy`, `matplotlib`, `seaborn` |

---

## Pipeline Execution Order

To reproduce the workflow end-to-end:

1. **Data Preparation (`01_data_preparation/`):** Run `dataset-problem-explore-v4.ipynb` to clean and structure IBM CodeNet HTML problem descriptions, followed by `data-preprocessing-binary-v4.ipynb` to construct the balanced multilingual binary splits and CDR inputs.
2. **Model Training (`02_model_training/`):** Train the proposed model (`model-v4-codet5-binary.ipynb`) and baselines (`model-v4-codebert-binary.ipynb`, `model-v4-tfidf-loc-binary.ipynb`, `model-v4-codet5-encoder-binary.ipynb`).
3. **Evaluation & Ablation (`03_ablation_and_evaluation/`):** Run input-modality ablations (`inference-ablation.ipynb`, `inference-ablation-bootstrap.ipynb`), error analysis (`error-analysis-stage-7-v4.ipynb`), and calibration analysis (`calibration-stage-8-v4.ipynb`).
4. **Explainability & AgXAI Diagnosis (`04_xai_and_agxai/`):** Compute Integrated Gradients attributions (`localization-stage-6-v4.ipynb`) and run the tool-augmented LLM diagnosis pipeline (`agentic-diagnosis.ipynb`).

---

## Dataset Availability

This framework utilizes a privately curated and preprocessed multilingual dataset (Python, Java, and C#) derived from **IBM Project CodeNet** paired with cleaned HTML problem descriptions. Due to privacy restrictions and the ongoing peer-review status of the manuscript, the curated datasets are maintained privately and are **not publicly available** in this repository. Researchers with legitimate academic inquiries regarding the dataset or preprocessing pipeline may contact the authors directly.

---

## Citation

Citation details (including the full author list and DOI) will be updated here upon formal publication of the manuscript in *Engineering Applications of Artificial Intelligence*.

---

## Copyright & Usage Policy

**All Rights Reserved © 2026 The Authors.**

Because the associated manuscript is currently **under peer review** and has not yet been formally published, **no license is granted** at this time. Any use, reproduction, modification, redistribution, or derivative work based on the code, figures, methodology, or documentation in this repository is **strictly prohibited without prior written permission from the authors**.

For permission requests or academic inquiries, please contact the repository owner before using any material from this repository. An appropriate open-source license may be considered upon formal publication of the manuscript.
