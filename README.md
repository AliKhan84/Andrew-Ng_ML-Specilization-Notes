# Machine Learning Specialization — Study Notes & Interactive Notebooks

Comprehensive, publication-grade study guides, mathematical derivations, LaTeX sources, and self-contained interactive Jupyter notebooks covering **Andrew Ng's Machine Learning Specialization** (Stanford University & DeepLearning.AI on Coursera).

---

## Credits & Attribution

* **Course Instructor & Curriculum Creator:** **Prof. Andrew Ng** (Founder of [DeepLearning.AI](https://www.deeplearning.ai/specializations/machine-learning/), Co-Founder of Coursera, Adjunct Professor at Stanford University) in collaboration with **Stanford Online** and **DeepLearning.AI**.
* **Study Notes, Mathematical Derivations & Notebook Implementations Authored by:** **Ali Khan**

---

## Official Coursera Specialization & Course Links

* **Full Specialization:** [Machine Learning Specialization (Coursera)](https://www.coursera.org/specializations/machine-learning-introduction) | [DeepLearning.AI Program Page](https://www.deeplearning.ai/specializations/machine-learning/)
* **Course 1:** [Supervised Machine Learning: Regression and Classification](https://www.coursera.org/learn/machine-learning)
* **Course 2:** [Advanced Learning Algorithms](https://www.coursera.org/learn/advanced-learning-algorithms)
* **Course 3:** [Unsupervised Learning, Recommenders, Reinforcement Learning](https://www.coursera.org/learn/unsupervised-learning-recommenders-reinforcement-learning)

---

## Repository Structure & Curriculum Index

```text
Andrew-Ng-ML-Specialization-Notes/
├── README.md
├── requirements.txt
└── Course-1-Supervised-ML/
    └── Week-1-Introduction-Linear-Regression/
        ├── README.md
        ├── C1W1_Linear_Regression_Study_Notes.pdf
        ├── latex/
        │   ├── C1W1_Linear_Regression_Study_Notes.tex
        │   └── fig1–fig6 vector PDFs
        └── notebooks/
            ├── C1W1_01_Model_Representation.ipynb
            ├── C1W1_02_Cost_Function_Intuition.ipynb
            └── C1W1_03_Gradient_Descent_and_Scikit_Learn.ipynb
```

### Course 1: Supervised Machine Learning — Regression and Classification

| Week | Topic | Study Guide (Browser) | Compiled PDF | LaTeX Source | Interactive Notebooks |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **Week 1** | **Introduction to ML & Univariate Linear Regression** | [Read Guide](./Course-1-Supervised-ML/Week-1-Introduction-Linear-Regression/README.md) | [PDF Notes](./Course-1-Supervised-ML/Week-1-Introduction-Linear-Regression/C1W1_Linear_Regression_Study_Notes.pdf) | [`.tex` & Figures](./Course-1-Supervised-ML/Week-1-Introduction-Linear-Regression/latex/) | [01 Model Representation](./Course-1-Supervised-ML/Week-1-Introduction-Linear-Regression/notebooks/C1W1_01_Model_Representation.ipynb)<br>[02 Cost Function Intuition](./Course-1-Supervised-ML/Week-1-Introduction-Linear-Regression/notebooks/C1W1_02_Cost_Function_Intuition.ipynb)<br>[03 Gradient Descent & Scikit-Learn](./Course-1-Supervised-ML/Week-1-Introduction-Linear-Regression/notebooks/C1W1_03_Gradient_Descent_and_Scikit_Learn.ipynb) |
| **Week 2** | Multiple Linear Regression, Vectorization & Feature Scaling | *Planned* | — | — | — |
| **Week 3** | Logistic Regression, Classification & Regularization | *Planned* | — | — | — |

### Upcoming Courses

* **Course 2:** *Advanced Learning Algorithms* — Neural Networks, Backpropagation, Model Evaluation & Decision Trees (*Planned*)
* **Course 3:** *Unsupervised Learning, Recommenders, Reinforcement Learning* — Clustering, Anomaly Detection, Collaborative Filtering & Deep Q-Learning (*Planned*)

---

## Quickstart: Running the Notebooks Locally

All notebooks are pre-executed with saved outputs and plots so they render directly on GitHub. To run and modify them locally:

1. **Clone the repository:**
   ```bash
   git clone https://github.com/AliKhan84/Andrew-Ng_ML-Specilization-Notes.git
   cd Andrew-Ng_ML-Specilization-Notes
   ```

2. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .\.venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

3. **Launch Jupyter:**
   ```bash
   jupyter notebook
   ```

---

## What Each Week Includes

* **Compiled PDF Study Notes:** Typeset in LaTeX with vector figures, comparison tables, calculus derivations, and line-by-line code explanations.
* **Complete LaTeX Source:** Editable `.tex` source and vector `.pdf` figures for custom compilation.
* **Step-by-Step Browser Guide (`README.md`):** GitHub-native Markdown notes with rendered LaTeX equations (`$...$` and `$$...$$`), worked numerical examples, and code walkthroughs.
* **Runnable Interactive Notebooks (`.ipynb`):** Self-contained Python/NumPy/Matplotlib/Scikit-Learn implementations with pre-rendered visualizations.
