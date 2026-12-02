# Course 1, Week 1: Introduction to Machine Learning & Univariate Linear Regression

Comprehensive browser study guide, theoretical notes, step-by-step calculus derivations, worked numerical examples, and Python/NumPy/Scikit-Learn walkthroughs for **Week 1** of **Course 1: Supervised Machine Learning — Regression and Classification**.

---

## Quick Resources & Downloads

| Resource | Link | Description |
| :--- | :--- | :--- |
| **Compiled PDF Study Notes** | [C1W1_Linear_Regression_Study_Notes.pdf](./C1W1_Linear_Regression_Study_Notes.pdf) | Publication-formatted LaTeX study guide with vector diagrams (`fig1`–`fig6`) |
| **LaTeX Source & Vector Figures** | [./latex/](./latex/) | Complete `.tex` source ([`C1W1_Linear_Regression_Study_Notes.tex`](./latex/C1W1_Linear_Regression_Study_Notes.tex)) & vector PDF figures |
| **Interactive Notebooks Folder** | [./notebooks/](./notebooks/) | All pre-executed Jupyter notebooks with rendered plots & outputs |
| **Notebook 01** | [C1W1_01_Model_Representation.ipynb](./notebooks/C1W1_01_Model_Representation.ipynb) | Standard ML notation, 0-based vs. 1-based indexing, slope/intercept intuition, $f_{w,b}(x)$ & $1200\text{ sq ft}$ prediction |
| **Notebook 02** | [C1W1_02_Cost_Function_Intuition.ipynb](./notebooks/C1W1_02_Cost_Function_Intuition.ipynb) | Squared error $J(w,b)$, loop vs. vectorized cost, 1D parabola $J(w)$, 3D soup-bowl surface & 2D contours |
| **Notebook 03** | [C1W1_03_Gradient_Descent_and_Scikit_Learn.ipynb](./notebooks/C1W1_03_Gradient_Descent_and_Scikit_Learn.ipynb) | Batch gradient descent, calculus derivations, learning rate $\alpha$ (convergence vs. divergence), & `scikit-learn` |

---

## Credits & Attribution

* **Course Instructor & Curriculum Creator:** **Prof. Andrew Ng** (Founder of [DeepLearning.AI](https://www.deeplearning.ai/specializations/machine-learning/), Co-Founder of Coursera, Adjunct Professor at Stanford University) in collaboration with **Stanford Online** and **DeepLearning.AI**.
* **Study Notes, Mathematical Derivations & Notebook Implementations Authored by:** **Ali Khan**

### Official Coursera Specialization & Course Links

* **Full Specialization:** [Machine Learning Specialization (Coursera)](https://www.coursera.org/specializations/machine-learning-introduction) | [DeepLearning.AI Program Page](https://www.deeplearning.ai/specializations/machine-learning/)
* **Course 1:** [Supervised Machine Learning: Regression and Classification](https://www.coursera.org/learn/machine-learning)
* **Course 2:** [Advanced Learning Algorithms](https://www.coursera.org/learn/advanced-learning-algorithms)
* **Course 3:** [Unsupervised Learning, Recommenders, Reinforcement Learning](https://www.coursera.org/learn/unsupervised-learning-recommenders-reinforcement-learning)

---

## Table of Contents

1. [Overview of Machine Learning & Core Paradigms](#1-overview-of-machine-learning--core-paradigms)
2. [Univariate Linear Regression: Notation & Model Representation](#2-univariate-linear-regression-notation--model-representation)
3. [The Squared Error Cost Function $J(w,b)$](#3-the-squared-error-cost-function-jwb)
4. [Gradient Descent Algorithm: Theory, Calculus & Implementation](#4-gradient-descent-algorithm-theory-calculus--implementation)
5. [Master Formula & Concept Cheat Sheet](#5-master-formula--concept-cheat-sheet)

---

## 1. Overview of Machine Learning & Core Paradigms

### 1.1 Definition and Historical Context

Traditional software engineering works well when humans can write explicit, step-by-step rules (for example, computing the shortest GPS path from point $A$ to point $B$). However, for complex perceptual and decision tasks—such as web search ranking, human speech recognition, diagnosing diseases from X-rays, or building self-driving cars—writing explicit rules by hand is not feasible. Instead, we build algorithms that learn patterns directly from data.

* **Arthur Samuel's Definition (1950s):** Machine learning is the *"field of study that gives computers the ability to learn without being explicitly programmed."*
* **The Checkers Program Milestone:** Arthur Samuel was not a master checkers player himself, yet he programmed a computer to play tens of thousands of games of checkers against itself. By observing which board positions tended to lead to wins and which tended to lead to losses, the program learned to recognize good and bad board states and eventually surpassed Samuel's own playing ability.
* **Core Learning Principle:** Giving a learning algorithm more training opportunities (experience/data) generally improves its predictive performance.
* **Specialization Structure & Industry Impact:**
  * **Course 1 & Course 2:** Focus on **Supervised Learning** (regression, classification, neural networks, and decision trees), which accounts for roughly 99% of current real-world economic value created by machine learning.
  * **Course 3:** Focuses on **Unsupervised Learning**, **Recommender Systems**, and **Reinforcement Learning**.
  * **Economic Value & AGI:** A McKinsey study estimates that AI and machine learning will create an additional $\$13\text{ trillion USD}$ in annual economic value by 2030 across retail, travel, transportation, automotive, manufacturing, agriculture, and healthcare. While **Artificial General Intelligence (AGI)** remains decades or centuries away (50 to 500+ years), learning algorithms represent the most promising path forward.
  * **Tools vs. Practical Engineering Skill:** Knowing ML algorithms is like owning a state-of-the-art hammer and hand drill, whereas building a production ML system is like building a three-story house. Applying best practices prevents engineering teams from spending six months pursuing an ineffective direction.

### 1.2 Supervised vs. Unsupervised Learning

The two most widely used paradigms in machine learning are **supervised learning** and **unsupervised learning**, distinguished by whether the training dataset includes target output labels $y$.

| Attribute | Supervised Learning | Unsupervised Learning |
| :--- | :--- | :--- |
| **Training Data Format** | Paired examples $(x, y)$ containing both input features $x$ and "right answer" target labels $y$. | Unlabeled data $(x)$ containing only input features $x$ with **no** output labels $y$. |
| **Core Objective** | Learn an input-to-output mapping $x \rightarrow y$ so the model can predict $\hat{y}$ for brand-new, unseen inputs $x$. | Automatically discover hidden structure, patterns, groupings, or interesting properties in the data without human supervision. |
| **Major Sub-Types** | **1. Regression** (continuous numbers)<br>**2. Classification** (discrete categories) | **1. Clustering** (grouping similar points)<br>**2. Anomaly Detection** (flagging outliers)<br>**3. Dimensionality Reduction** (compressing data) |
| **Classic Applications** | Spam filtering, speech recognition, machine translation, online ad click prediction, self-driving car localization, visual defect inspection, housing prices, medical diagnosis. | Google News story grouping, DNA microarray gene expression grouping, customer market segmentation, financial fraud detection, feature compression. |

### 1.3 Deep Dive into Supervised Learning

#### Real-World Supervised Learning Input-to-Output Mappings

| Application | Input Feature ($x$) | Target Output Label ($y$) | Problem Type |
| :--- | :--- | :--- | :--- |
| **Email Spam Filter** | Text of an incoming email | Spam ($1$) or Not Spam ($0$) | Classification |
| **Speech Recognition** | Audio clip recording | Text transcript | Sequence / Supervised |
| **Machine Translation** | English sentence | Spanish, Arabic, Hindi, Chinese, or Japanese text | Sequence / Supervised |
| **Online Advertising** | Ad details + user profile info | Will user click? ($1 = \text{Click}, 0 = \text{No}$) | Classification |
| **Self-Driving Car** | Camera image + radar/sensor data | Position/location of other cars on road | Regression / Detection |
| **Visual Inspection** | Picture of manufactured cell phone | Has scratch, dent, or defect? (Yes/No) | Classification |
| **Real Estate Pricing** | Size of house (in square feet) | Selling price (in thousands of dollars) | Regression |
| **Breast Cancer Tool** | Tumor size (and patient age) | Benign ($0$) or Malignant ($1$ / Type 1, 2) | Classification |

#### Regression vs. Classification

| Dimension | Regression | Classification |
| :--- | :--- | :--- |
| **Output Nature** | Predicts a **continuous numerical value** chosen from infinitely many possible numbers. | Predicts a **discrete category (class)** chosen from a small, finite, limited set of possible outputs. |
| **Output Label Format** | Any real number within a continuous range (e.g., $\$150{,}000$, $\$70{,}000$, $\$183{,}000$, $1.5$, or $-33.2$). | Non-numeric labels ("cat" vs. "dog", "benign" vs. "malignant") or discrete integer codes ($0, 1$ or $0, 1, 2$) where intermediate numbers like $0.5$ or $1.7$ are invalid categories. |
| **Geometric Behavior** | Fits a continuous line or curve $f(x)$ passing close to the data points to interpolate/extrapolate values. | Fits a **decision boundary** line or curve separating classes (e.g., circles $\circ$ for benign vs. crosses $\times$ for malignant on age vs. tumor size). |
| **Lecture Example** | **Housing Price Prediction:** Given a $750\text{ sq ft}$ house, a straight line predicts $\approx \$150{,}000$, whereas a curve predicts $\approx \$200{,}000$. | **Breast Cancer Detection:** Given tumor size $x_1$ and patient age $x_2$ (plus clump thickness, cell size/shape uniformity), predict Benign ($0$) or Malignant ($1$, or Type 1 vs. Type 2). |

### 1.4 Deep Dive into Unsupervised Learning

In unsupervised learning, the dataset consists only of inputs $\{x^{(1)}, x^{(2)}, \dots, x^{(m)}\}$ without any right-answer labels $y$:

1. **Clustering Algorithms:** Automatically partition unlabeled data points into distinct groups (clusters) based on similarity.
   * **Google News Story Grouping:** Scans hundreds of thousands of daily articles and automatically groups related stories (e.g., articles sharing *"panda"*, *"twin"*, *"zoo"*) without pre-defined keywords.
   * **DNA Microarray Analysis:** Each column represents one person's DNA activity and each row represents a gene; clustering groups individuals into biological "types" (Type 1, Type 2, Type 3) without prior labels.
   * **Customer Market Segmentation:** Clustering the *DeepLearning.AI* community revealed three primary learner segments: (1) skill-building learners, (2) career-advancing learners, and (3) industry-AI professionals.
2. **Anomaly Detection:** Learns normal patterns and flags unusual outliers (e.g., credit card and financial fraud detection).
3. **Dimensionality Reduction:** Compresses a high-dimensional dataset into fewer features while preserving as much information as possible.

> **Quick Self-Check Quiz from Lecture:**
> * Email spam filtering (labeled) $\rightarrow$ **Supervised Learning (Classification)**
> * Diagnosing diabetes (labeled patient records) $\rightarrow$ **Supervised Learning (Classification)**
> * Grouping daily news articles by topic (unlabeled) $\rightarrow$ **Unsupervised Learning (Clustering)**
> * Discovering customer market segments automatically (unlabeled) $\rightarrow$ **Unsupervised Learning (Clustering)**

---

## 2. Univariate Linear Regression: Notation & Model Representation

> Interactive Implementation: [C1W1_01_Model_Representation.ipynb](./notebooks/C1W1_01_Model_Representation.ipynb)

### 2.1 Standard Machine Learning Notation

| Symbol | Python Variable | Formal Meaning & Description | Portland Dataset Example |
| :--- | :--- | :--- | :--- |
| $x$ | `x_train` | **Input variable** (feature / input feature). | House size in $\text{sq ft}$ (or $1000\text{ sq ft}$) |
| $y$ | `y_train` | **Output variable** (target / "right answer"). | Actual selling price in $\$1000\text{s}$ |
| $m$ | `m` | **Total number of training examples**. In Python: `m = x_train.shape[0]` or `len(x_train)`. | $m = 47$ houses ($m = 2$ in Lab 02) |
| $(x, y)$ | — | A **single training example** pair. | $(2104, 400)$ |
| $(x^{(i)}, y^{(i)})$ | `x_i, y_i` | The **$i^{\text{th}}$ training example**. Superscript $(i)$ is an **index**, *not* exponentiation ($x^{(2)} \neq x^2$). Lectures use 1-based indexing ($i = 1, \dots, m$); Python uses 0-based indexing ($i = 0, \dots, m-1$). | Row $i=1$: $x^{(1)} = 2104\text{ sq ft}$, $y^{(1)} = \$400\text{k}$ |
| $f_{w,b}(x)$ or $f(x)$ | `f_wb` | The **model function** (historically called the *hypothesis*) learned from training data. | $f_{w,b}(x) = wx + b$ |
| $\hat{y}$ ("y-hat") | `f_wb` | The model's **prediction** or **estimate** for $y$, where $\hat{y}^{(i)} = f_{w,b}(x^{(i)})$. | Predicted price $\approx \$220\text{k}$ for $x = 1250\text{ sq ft}$ |
| $w, b$ | `w, b` | **Parameters** (weights/coefficients): $w$ is the **weight/slope** and $b$ is the **bias/$y$-intercept**. | Adjusted during training to fit data |

### 2.2 The Supervised Learning Workflow & Linear Model Equation

1. **Training Phase:** Feed the training set $\{(x^{(1)}, y^{(1)}), \dots, (x^{(m)}, y^{(m)})\}$ into a **learning algorithm**.
2. **Inference (Prediction) Phase:** The algorithm outputs a trained function $f$ (the **model**). Given a brand-new input $x$, the model computes the prediction $\hat{y} = f(x)$.

For **Univariate Linear Regression** (linear regression with one variable), $f$ is a straight line:

$$
\hat{y}^{(i)} = f_{w,b}(x^{(i)}) = w x^{(i)} + b
$$

### 2.3 Geometric Intuition of Parameters $w$ (Slope) and $b$ (Intercept)

* **Parameter $w$ (Weight / Slope):** Controls the tilt and steepness of the line ($\text{rise} / \text{run}$). Positive $w$ slopes upward, negative $w$ slopes downward, and $w = 0$ is flat.
* **Parameter $b$ (Bias / $y$-Intercept):** Controls where the line crosses the vertical $y$-axis when $x = 0$, since $f_{w,b}(0) = w(0) + b = b$.

| Chosen Parameters | Model Equation $f_{w,b}(x)$ | Key Points $(x, \hat{y})$ | Geometric Line Behavior |
| :--- | :--- | :--- | :--- |
| $w = 0,\; b = 1.5$ | $f(x) = 0 \cdot x + 1.5 = 1.5$ | $(0, 1.5),\; (2, 1.5)$ | Flat **horizontal line** crossing the vertical axis at $y = 1.5$. |
| $w = 0.5,\; b = 0$ | $f(x) = 0.5x$ | $(0, 0),\; (2, 1)$ | Straight line passing directly through the **origin $(0,0)$** with slope $0.5$. |
| $w = 0.5,\; b = 1$ | $f(x) = 0.5x + 1$ | $(0, 1),\; (2, 2)$ | Straight line shifted upward to $y$-intercept $b = 1$ with slope $0.5$. |

### 2.4 Lab 01 & Lab 02 Code Walkthrough

Using the two-point housing training set where $x$ is measured in $1000\text{ sq ft}$ and $y$ is measured in $\$1000\text{s}$:
* House 1 ($i = 0$ in Python): $x^{(0)} = 1.0$ ($1000\text{ sq ft}$), $y^{(0)} = 300.0$ ($\$300{,}000$)
* House 2 ($i = 1$ in Python): $x^{(1)} = 2.0$ ($2000\text{ sq ft}$), $y^{(1)} = 500.0$ ($\$500{,}000$)

Testing $w = 100, b = 100$ gives $\hat{y}^{(0)} = 200$ and $\hat{y}^{(1)} = 300$ (large errors), whereas setting $w = 200, b = 100$ gives $\hat{y}^{(0)} = 300$ and $\hat{y}^{(1)} = 500$ (exact fit) and predicts $\$340{,}000$ for a $1200\text{ sq ft}$ house ($x = 1.2$).

```python
import numpy as np
import matplotlib.pyplot as plt

# 1. Define training set (x in 1000s of sqft, y in 1000s of dollars)
x_train = np.array([1.0, 2.0])
y_train = np.array([300.0, 500.0])

# Number of training examples m
m = x_train.shape[0]  # Alternatively: m = len(x_train)
print(f"x_train.shape: {x_train.shape}, Number of training examples m = {m}")

# 2. Define linear regression model function f_{w,b}(x)
def compute_model_output(x, w, b):
    """
    Computes the prediction of a linear model f_{w,b}(x) = w * x + b
    Args:
      x (ndarray (m,)): Data, m examples
      w, b (scalar)   : model parameters (weight and bias)
    Returns:
      f_wb (ndarray (m,)): model predictions
    """
    m = x.shape[0]
    f_wb = np.zeros(m)
    for i in range(m):
        f_wb[i] = w * x[i] + b
    return f_wb

# 3. Fit optimal parameters (w = 200, b = 100) and predict for a 1200 sqft house (x = 1.2)
w = 200
b = 100
tmp_f_wb = compute_model_output(x_train, w, b)

x_i = 1.2  # 1200 sqft expressed in 1000s of sqft
cost_1200sqft = w * x_i + b
print(f"Predicted price for 1200 sqft house: ${cost_1200sqft:.0f} thousand dollars")
# Output: Predicted price for 1200 sqft house: $340 thousand dollars
```

**Key Python & NumPy Mechanics:**
* **f-Strings:** `f"...{variable:.0f}..."` formats floating-point values cleanly (`:.0f` rounds to 0 decimals, `:8.4f` reserves 8 chars with 4 decimals, `:0.2e` uses scientific notation).
* **`.shape` Tuples:** `x_train.shape` returns `(2,)`, so `x_train.shape[0]` gives `m = 2`.
* **0-Based Indexing:** `x_train[0], y_train[0]` correspond to $(x^{(1)}, y^{(1)})$ in 1-based lecture math notation.
* **Pre-allocation (`np.zeros(m)`):** Allocates `[0., 0.]` before looping `for i in range(m):`.
* **Plotting:** `plt.scatter(..., marker='x', c='r')` draws actual data points; `plt.plot(..., c='b')` draws the continuous prediction line.

---

## 3. The Squared Error Cost Function $J(w,b)$

> Interactive Implementation: [C1W1_02_Cost_Function_Intuition.ipynb](./notebooks/C1W1_02_Cost_Function_Intuition.ipynb)

### 3.1 Mathematical Formulation & Purpose of Every Term

To find the best parameters $(w, b)$ systematically, we minimize the **Squared Error Cost Function**:

$$
J(w,b) = \frac{1}{2m} \sum_{i=1}^{m} \left( \hat{y}^{(i)} - y^{(i)} \right)^2 = \frac{1}{2m} \sum_{i=1}^{m} \left( f_{w,b}(x^{(i)}) - y^{(i)} \right)^2 = \frac{1}{2m} \sum_{i=1}^{m} \left( w x^{(i)} + b - y^{(i)} \right)^2
$$

1. **Individual Prediction Error $\left(\hat{y}^{(i)} - y^{(i)}\right)$:** Measures the vertical residual distance between the predicted line and the true target.
2. **Squaring the Error $\left(\hat{y}^{(i)} - y^{(i)}\right)^2$:** Prevents positive and negative errors from canceling out, penalizes large outliers more heavily, and creates a smooth, differentiable, convex (bowl-shaped) surface.
3. **Summing Over All Examples $\sum_{i=1}^{m}$:** Aggregates squared errors across all $m$ rows.
4. **Dividing by $m$:** Computes the mean squared error so $J$ does not grow artificially with larger dataset sizes.
5. **Dividing by $2$ ($\frac{1}{2m}$):** Does not change where the minimum occurs, but cancels the exponent $2$ brought down during calculus differentiation!

Optimization objective:

$$
\min_{w,b} \; J(w,b)
$$

### 3.2 Cost Function Intuition: Simplified 1-Parameter Model ($b = 0$)

Setting $b = 0$ yields $f_w(x^{(i)}) = w x^{(i)}$ and $J(w) = \frac{1}{2m} \sum_{i=1}^{m} \left( w x^{(i)} - y^{(i)} \right)^2$.

| Property | Model Function $f_w(x)$ (Data Space) | Cost Function $J(w)$ (Parameter Space) |
| :--- | :--- | :--- |
| **Function Input & Axes** | For fixed $w$, $f_w(x)$ is a function of feature $x$. Axes: $x$ vs. $y$ (and $\hat{y}$). | For a fixed dataset, $J(w)$ is a function of parameter $w$. Axes: $w$ vs. cost $J(w)$. |
| **Geometric Representation** | Each $w$ draws an entire **straight line** through $(0,0)$. | Each $w$ maps to a **single point** $(w, J(w))$ on a 2D U-shaped parabola. |

#### Worked Numerical Example from Lecture: Dataset $(1,1),\; (2,2),\; (3,3)$

Here $m = 3$, so $\frac{1}{2m} = \frac{1}{6}$:

* **$w = 1.0$:** $f_1(x) = [1, 2, 3] \implies J(1) = \frac{1}{6}\left[(1-1)^2 + (2-2)^2 + (3-3)^2\right] = 0$ (**Global Minimum**)
* **$w = 0.5$:** $f_{0.5}(x) = [0.5, 1.0, 1.5] \implies J(0.5) = \frac{1}{6}\left[(-0.5)^2 + (-1)^2 + (-1.5)^2\right] = \frac{3.5}{6} \approx 0.58$
* **$w = 0.0$:** $f_0(x) = [0, 0, 0] \implies J(0) = \frac{1}{6}\left[1^2 + 2^2 + 3^2\right] = \frac{14}{6} \approx 2.33$
* **$w = -0.5$:** $f_{-0.5}(x) = [-0.5, -1.0, -1.5] \implies J(-0.5) = \frac{1}{6}\left[(-1.5)^2 + (-3)^2 + (-4.5)^2\right] = \frac{31.5}{6} = 5.25$
* **$w = 1.5$:** $f_{1.5}(x) = [1.5, 3.0, 4.5] \implies J(1.5) = \frac{1}{6}\left[0.5^2 + 1^2 + 1.5^2\right] = \frac{3.5}{6} \approx 0.58$

| Slope $w$ | Predictions $[\hat{y}^{(1)}, \hat{y}^{(2)}, \hat{y}^{(3)}]$ | Sum of Squared Errors | Exact Cost $J(w)$ | Quality of Fit |
| :---: | :---: | :---: | :---: | :--- |
| $-0.5$ | $[-0.5,\; -1.0,\; -1.5]$ | $2.25 + 9.00 + 20.25 = 31.5$ | $\frac{31.5}{6} = 5.25$ | Very poor fit (slopes opposite to data) |
| $0.0$ | $[0.0,\; 0.0,\; 0.0]$ | $1.00 + 4.00 + 9.00 = 14.0$ | $\frac{14}{6} \approx 2.33$ | Poor fit (flat horizontal line on $x$-axis) |
| $0.5$ | $[0.5,\; 1.0,\; 1.5]$ | $0.25 + 1.00 + 2.25 = 3.5$ | $\frac{3.5}{6} \approx 0.58$ | Moderate fit (underestimates targets) |
| $1.0$ | $[1.0,\; 2.0,\; 3.0]$ | $0.00 + 0.00 + 0.00 = 0.0$ | $\frac{0}{6} = 0.00$ | **Optimal Global Minimum** ($J(1) = 0$) |
| $1.5$ | $[1.5,\; 3.0,\; 4.5]$ | $0.25 + 1.00 + 2.25 = 3.5$ | $\frac{3.5}{6} \approx 0.58$ | Moderate fit (overestimates symmetrically) |

### 3.3 3D Surface Plots & 2D Contour Plots for $J(w,b)$

* **3D Surface Plot ("Soup Bowl"):** Horizontal axes represent $(w, b)$ and vertical height represents $J(w,b)$. Squaring errors guarantees a smooth convex bowl with one global minimum.
* **2D Contour Plot (Topographical Map Slices):** Horizontal slices of the 3D bowl projected onto the $(w, b)$ plane:
  1. Every $(w, b)$ pair on the **same ellipse** has the **exact same cost $J(w,b)$**, even though each produces a different straight line $f_{w,b}(x)$.
  2. Outer ellipses represent high cost; moving inward toward the bullseye center reduces cost toward $\min_{w,b} J(w,b)$.

### 3.4 Lab 03 Code: Loop-Based & Vectorized `compute_cost`

```python
def compute_cost(x, y, w, b):
    """
    Computes the squared error cost function J(w,b) for linear regression.
    Args:
      x (ndarray (m,)): Data, m examples
      y (ndarray (m,)): target values
      w, b (scalar)   : model parameters
    Returns:
      total_cost (float): The cost J(w,b)
    """
    m = x.shape[0]
    cost_sum = 0.0
    for i in range(m):
        f_wb = w * x[i] + b
        cost = (f_wb - y[i]) ** 2
        cost_sum = cost_sum + cost
    total_cost = (1 / (2 * m)) * cost_sum
    return total_cost

# Vectorized NumPy equivalent (fast, no explicit for-loop needed):
def compute_cost_vectorized(x, y, w, b):
    m = x.shape[0]
    f_wb = w * x + b
    return (1 / (2 * m)) * np.sum((f_wb - y) ** 2)
```

> **Collinear vs. Non-Collinear Datasets:** On the 2-point dataset $(1.0, 300), (2.0, 500)$, $J(200, 100) = 0$. On Lab 03's 6-point dataset (`x = [1.0, 1.7, 2.0, 2.5, 3.0, 3.2]`, `y = [250, 300, 480, 430, 630, 730]`), points are not collinear, so even the optimal fit ($w \approx 209, b \approx 2.4$) has strictly positive cost $J > 0$.

---

## 4. Gradient Descent Algorithm: Theory, Calculus & Implementation

> Interactive Implementation: [C1W1_03_Gradient_Descent_and_Scikit_Learn.ipynb](./notebooks/C1W1_03_Gradient_Descent_and_Scikit_Learn.ipynb)

### 4.1 General Optimization & Why Linear Regression Has No Local Minima

* **Procedure:** Start with an initial guess (typically $w = 0, b = 0$) and repeatedly take small steps in the direction of **steepest descent** until convergence.
* **Walking Downhill Analogy:** Spin $360^\circ$ on a 3D cost surface hill, find the direction pointing downhill fastest, and take a small step.
* **Convexity Guarantee:** Non-convex surfaces (such as neural networks) can have multiple **local minima**. However, the squared error cost function $J(w,b)$ for linear regression is **always convex** (bowl-shaped), meaning it has **only one global minimum** and no suboptimal local valleys.

### 4.2 Update Rule & Simultaneous Parameter Updates

At each iteration, update $w$ and $b$ **simultaneously**:

$$
w = w - \alpha \frac{\partial}{\partial w} J(w,b), \qquad b = b - \alpha \frac{\partial}{\partial b} J(w,b)
$$

| Correct: Simultaneous Update | Incorrect: Non-Simultaneous (Sequential) Update |
| :--- | :--- |
| `temp_w = w - alpha * dJ_dw(w, b)`<br>`temp_b = b - alpha * dJ_db(w, b)` *(uses old `w`)*<br>`w = temp_w`<br>`b = temp_b` | `temp_w = w - alpha * dJ_dw(w, b)`<br>`w = temp_w` *(overwrites `w` too early!)*<br>`temp_b = b - alpha * dJ_db(w, b)` *(uses new `w`!)*<br>`b = temp_b` |

### 4.3 Derivative Sign Intuition & Learning Rate $\alpha$

| Position of $w$ | Tangent Tilt | Slope $\frac{dJ(w)}{dw}$ | Update Rule | Effect on $w$ and Cost $J(w)$ |
| :--- | :--- | :--- | :--- | :--- |
| **Right of Min** | Up & right | **Positive** ($> 0$) | $w - \alpha(+)$ | **$w$ decreases** (steps **left** toward minimum, reducing $J$). |
| **Left of Min** | Down & right | **Negative** ($< 0$) | $w - \alpha(-)$ | **$w$ increases** (steps **right** toward minimum, reducing $J$). |
| **At Minimum** | Flat horizontal | **Zero** ($= 0$) | $w - \alpha(0) = w$ | **$w$ stays unchanged** (locked at minimum!). |

**Choosing the Learning Rate $\alpha$:**
1. **Too Small (e.g., $\alpha = 10^{-7}$):** Decreases $J$, but convergence is painfully slow.
2. **Too Large (e.g., $\alpha = 0.8$ in Lab 04):** Overshoots the minimum onto the opposite wall, causing $J$ to oscillate and **diverge** upward.
3. **Well-Tuned Fixed $\alpha$:** Even with constant $\alpha$, as gradient descent approaches the minimum, the slope $\frac{dJ}{dw} \rightarrow 0$, so step sizes $\alpha \frac{dJ}{dw}$ **automatically shrink**!

### 4.4 Full Calculus Derivation of Linear Regression Gradients

Applying the chain rule to $J(w,b) = \frac{1}{2m} \sum_{i=1}^{m} (wx^{(i)} + b - y^{(i)})^2$:

**Partial Derivative with Respect to Weight $w$:**

$$
\begin{aligned}
\frac{\partial}{\partial w} J(w,b) &= \frac{\partial}{\partial w} \left[ \frac{1}{2m} \sum_{i=1}^{m} \left( w x^{(i)} + b - y^{(i)} \right)^2 \right] \\
&= \frac{1}{2m} \sum_{i=1}^{m} 2 \left( w x^{(i)} + b - y^{(i)} \right) \cdot \frac{\partial}{\partial w}\left( w x^{(i)} + b - y^{(i)} \right) \\
&= \frac{1}{m} \sum_{i=1}^{m} \left( f_{w,b}(x^{(i)}) - y^{(i)} \right) x^{(i)}
\end{aligned}
$$

**Partial Derivative with Respect to Bias $b$:**

$$
\begin{aligned}
\frac{\partial}{\partial b} J(w,b) &= \frac{\partial}{\partial b} \left[ \frac{1}{2m} \sum_{i=1}^{m} \left( w x^{(i)} + b - y^{(i)} \right)^2 \right] \\
&= \frac{1}{2m} \sum_{i=1}^{m} 2 \left( w x^{(i)} + b - y^{(i)} \right) \cdot (1) \\
&= \frac{1}{m} \sum_{i=1}^{m} \left( f_{w,b}(x^{(i)}) - y^{(i)} \right)
\end{aligned}
$$

### 4.5 Complete Batch Gradient Descent Algorithm & Worked First Iteration

**Batch Gradient Descent** (called *"Batch"* because each update sums over all $m$ training examples):

$$
\begin{aligned}
w &= w - \alpha \frac{1}{m} \sum_{i=1}^{m} \left( f_{w,b}(x^{(i)}) - y^{(i)} \right) x^{(i)} \\
b &= b - \alpha \frac{1}{m} \sum_{i=1}^{m} \left( f_{w,b}(x^{(i)}) - y^{(i)} \right)
\end{aligned}
$$

#### Worked First Iteration ($t = 0 \rightarrow 1$) on Lab 04 Dataset

Dataset: $(1.0, 300.0), (2.0, 500.0)$ ($m = 2$), starting at $w_0 = 0, b_0 = 0$ with $\alpha = 0.01$:

1. **Initial Predictions:** $f_{0,0}(1.0) = 0$, $f_{0,0}(2.0) = 0$.
2. **Initial Cost:**

$$
J(0,0) = \frac{1}{2(2)} \left[ (0 - 300)^2 + (0 - 500)^2 \right] = \frac{90{,}000 + 250{,}000}{4} = 85{,}000
$$

3. **Partial Derivatives at $(0, 0)$:**

$$
\frac{\partial J(0,0)}{\partial w} = \frac{1}{2} \left[ (0 - 300)(1.0) + (0 - 500)(2.0) \right] = \frac{-1300}{2} = -650.0
$$

$$
\frac{\partial J(0,0)}{\partial b} = \frac{1}{2} \left[ (0 - 300) + (0 - 500) \right] = \frac{-800}{2} = -400.0
$$

4. **Simultaneous Update ($\alpha = 0.01$):**

$$
w_1 = 0 - 0.01(-650.0) = +6.5, \qquad b_1 = 0 - 0.01(-400.0) = +4.0
$$

5. **New Cost After 1 Step:**

$$
f(1.0) = 10.5,\quad f(2.0) = 17.0 \implies J(6.5, 4.0) = \frac{1}{4}\left[(10.5 - 300)^2 + (17.0 - 500)^2\right] = 79{,}274.8125
$$

Running $10{,}000$ iterations with $\alpha = 0.01$ converges to $(w, b) = (199.9929, 100.0116)$ with $J \approx 6.74 \times 10^{-6}$.

### 4.6 Lab 04 Code & Scikit-Learn Equivalent

```python
import math
import numpy as np
from sklearn.linear_model import LinearRegression

def compute_gradient(x, y, w, b):
    m = x.shape[0]
    dj_dw = 0.0
    dj_db = 0.0
    for i in range(m):
        f_wb = w * x[i] + b
        dj_dw += (f_wb - y[i]) * x[i]
        dj_db += (f_wb - y[i])
    return dj_dw / m, dj_db / m

def gradient_descent(x, y, w_in, b_in, alpha, num_iters, cost_function, gradient_function):
    J_history, p_history = [], []
    w, b = w_in, b_in

    for i in range(num_iters):
        # 1. Calculate partial derivatives at current (w, b) -> ensures simultaneous update
        dj_dw, dj_db = gradient_function(x, y, w, b)
        # 2. Update parameters
        b = b - alpha * dj_db
        w = w - alpha * dj_dw
        # 3. Record history
        if i < 100000:
            J_history.append(cost_function(x, y, w, b))
            p_history.append([w, b])
        if i % math.ceil(num_iters / 10) == 0:
            print(f"Iteration {i:4}: Cost {J_history[-1]:0.2e} "
                  f"dj_dw: {dj_dw: 0.3e}, dj_db: {dj_db: 0.3e}  "
                  f"w: {w: 0.3e}, b:{b: 0.5e}")
    return w, b, J_history, p_history

# Convergent run: alpha = 0.01, 10,000 iterations -> (199.9929, 100.0116)
# Divergent run: alpha = 0.8, 10 iterations -> dj_dw flips sign and Cost explodes to 2.57e+12

# Production equivalent in Scikit-Learn (expects 2D feature matrix X of shape (m, n_features))
x_train = np.array([1.0, 2.0])
y_train = np.array([300.0, 500.0])
X_2d = x_train.reshape(-1, 1)
lr_model = LinearRegression()
lr_model.fit(X_2d, y_train)
print(f"Scikit-Learn w = {lr_model.coef_[0]:.4f}, b = {lr_model.intercept_:.4f}")
print(f"Scikit-Learn 1200 sqft prediction: ${lr_model.predict([[1.2]])[0]:.1f}k")
```

---

## 5. Master Formula & Concept Cheat Sheet

| Concept / Component | Mathematical Formula | Key Intuition & Exam Takeaways |
| :--- | :--- | :--- |
| **Univariate Linear Model** | $\hat{y}^{(i)} = f_{w,b}(x^{(i)}) = wx^{(i)} + b$ | Straight-line mapping from single feature $x$ to continuous prediction $\hat{y}$. $w$ is slope; $b$ is $y$-intercept. |
| **Squared Error Cost Function** | $J(w,b) = \frac{1}{2m} \sum_{i=1}^{m} \left(f_{w,b}(x^{(i)}) - y^{(i)}\right)^2$ | Average squared vertical error. Convex 3D "soup bowl"; factor $\frac{1}{2}$ cancels the $2$ during differentiation. |
| **Gradient w.r.t. Weight $w$** | $\frac{\partial J(w,b)}{\partial w} = \frac{1}{m} \sum_{i=1}^{m} \left(f_{w,b}(x^{(i)}) - y^{(i)}\right) x^{(i)}$ | Slope of $J$ along $w$-axis (`dj_dw`). Multiplies each residual by its input feature $x^{(i)}$. |
| **Gradient w.r.t. Bias $b$** | $\frac{\partial J(w,b)}{\partial b} = \frac{1}{m} \sum_{i=1}^{m} \left(f_{w,b}(x^{(i)}) - y^{(i)}\right)$ | Slope of $J$ along $b$-axis (`dj_db`). Mean raw error across all $m$ examples (no $x^{(i)}$ factor). |
| **Batch Gradient Descent** | $w \leftarrow w - \alpha \frac{\partial J}{\partial w}$, $b \leftarrow b - \alpha \frac{\partial J}{\partial b}$ | Must update $w$ and $b$ **simultaneously** over all $m$ examples. Converges to global minimum on convex $J(w,b)$ for well-chosen $\alpha$. |
