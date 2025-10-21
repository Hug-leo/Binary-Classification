# Binary Classification Algorithms

A collection of Python implementations demonstrating fundamental binary classification algorithms: **Perceptron** and **Support Vector Machine (SVM)**. This project includes both 2D and 3D visualizations to help understand how these algorithms work.

## 📋 Table of Contents

- [Overview](#overview)
- [Algorithms Implemented](#algorithms-implemented)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [File Descriptions](#file-descriptions)
- [Visualizations](#visualizations)
- [Algorithm Details](#algorithm-details)
- [License](#license)

## 🎯 Overview

This project provides educational implementations of two fundamental binary classification algorithms:

1. **Perceptron Algorithm** - A simple linear classifier that iteratively updates weights based on misclassified points
2. **Support Vector Machine (SVM)** - A margin-maximizing classifier that finds the optimal separating hyperplane

Each algorithm is implemented in both 2D and 3D versions with real-time visualization to demonstrate the learning process.

## 🧮 Algorithms Implemented

### Perceptron
- **2D Version** (`Perceptron.py`) - Basic procedural implementation
- <img width="743" height="822" alt="image" src="https://github.com/user-attachments/assets/2d232b4e-5266-45d2-9871-0e0622ca6f19" />

- **2D OOP Version** (`Perceptron_OOP.py`) - Object-oriented implementation
- **3D Version** (`Perceptron_3D.py`) - Extended to three dimensions
<img width="790" height="672" alt="image" src="https://github.com/user-attachments/assets/40ab1e69-b396-4d72-baf5-798cd8c3062f" />

### Support Vector Machine (SVM)
- **2D Version** (`SVM.py`) - Linear SVM with margin visualization
- <img width="743" height="823" alt="image" src="https://github.com/user-attachments/assets/9a174b5f-396d-47cc-8a7c-742e5895cab7" />

- **3D Version** (`SVM_3D.py`) - Linear SVM in three-dimensional space
<img width="988" height="945" alt="image" src="https://github.com/user-attachments/assets/0321aaad-6ee0-490c-98cf-b43aaa775b53" />

## 📦 Requirements

- Python 3.6+
- NumPy
- Matplotlib
- scikit-learn

## 🚀 Installation

1. Clone this repository:
```bash
git clone https://github.com/yourusername/BinaryClassification.git
cd BinaryClassification
```

2. Install required packages:
```bash
pip install numpy matplotlib scikit-learn
```

## 💻 Usage

Run any of the scripts directly:

### Perceptron Examples

```bash
# 2D Perceptron (Procedural)
python Perceptron.py

# 2D Perceptron (OOP)
python Perceptron_OOP.py

# 3D Perceptron
python Perceptron_3D.py
```

### SVM Examples

```bash
# 2D SVM
python SVM.py

# 3D SVM
python SVM_3D.py
```

## 📁 File Descriptions

### `Perceptron.py`
Basic 2D perceptron implementation with real-time visualization. The algorithm iteratively:
- Selects random points from the dataset
- Updates weights when misclassification occurs
- Visualizes the decision boundary evolution

**Features:**
- Interactive matplotlib visualization
- Iteration counter
- Convergence detection

### `Perceptron_OOP.py`
Object-oriented version of the 2D perceptron using static methods in a `Perceptron` class. Functionally equivalent to `Perceptron.py` but demonstrates OOP principles.

### `Perceptron_3D.py`
3D extension of the perceptron algorithm:
- Handles three-dimensional feature space
- Visualizes separating planes in 3D
- Uses `mpl_toolkits.mplot3d` for rendering

**Formula:** `w₀ + w₁x₁ + w₂x₂ + w₃x₃ ≥ 0` for positive class

### `SVM.py`
2D Linear SVM implementation using scikit-learn:
- Finds maximum-margin decision boundary
- Visualizes support vectors
- Shows margin boundaries (w·x + b = ±1)

**Features:**
- Margin calculation
- Support vector highlighting
- Accuracy metrics

### `SVM_3D.py`
3D Linear SVM implementation:
- Extends SVM to three-dimensional space
- Visualizes separating hyperplane as a 3D surface
- Displays margin planes
- Uses random Gaussian-distributed data

**Features:**
- Dual visualization of hyperplane and margin
- Support vector identification in 3D
- Handles degenerate cases (plane parallel to axes)

## 📊 Visualizations

### Perceptron (2D)
- **Red circles**: Positive class (+1)
- **Blue squares**: Negative class (-1)
- **Green line**: Decision boundary
- Updates in real-time showing convergence

### Perceptron (3D)
- **Red circles**: Positive class
- **Blue triangles**: Negative class
- **Colored surface**: Separating plane
- Real-time rotation and updates

### SVM (2D)
- **Red circles**: Positive class
- **Blue squares**: Negative class
- **Green line**: Optimal hyperplane
- **Black dashed lines**: Margin boundaries
- **Black circles**: Support vectors (highlighted)

### SVM (3D)
- **Red points**: Positive class
- **Blue points**: Negative class
- **Green surface**: Optimal hyperplane
- **Gray surfaces**: Margin boundaries
- **Black circles**: Support vectors

## 🔬 Algorithm Details

### Perceptron Learning Rule

The perceptron updates weights using the following rule:

- If a positive point is misclassified (predicted < 0):
  ```
  w₀ = w₀ + 1
  w₁ = w₁ + x₁
  w₂ = w₂ + x₂
  ```

- If a negative point is misclassified (predicted ≥ 0):
  ```
  w₀ = w₀ - 1
  w₁ = w₁ - x₁
  w₂ = w₂ - x₂
  ```

**Convergence:** The perceptron is guaranteed to converge if the data is linearly separable.

### Support Vector Machine

SVM finds the hyperplane that maximizes the margin between classes:

**Objective:** 
```
minimize: ½||w||²
subject to: yᵢ(w·xᵢ + b) ≥ 1 for all i
```

**Margin:** `2/||w||`

The implementation uses scikit-learn's `SVC` with a linear kernel and large C value (C=1000) to approximate hard-margin SVM.

## 📈 Key Concepts

### Perceptron
- **Linear classifier**: Separates classes with a hyperplane
- **Online learning**: Updates weights incrementally
- **Iterative convergence**: Continues until all points are correctly classified or max iterations reached
- **Limitations**: Only works for linearly separable data

### SVM
- **Margin maximization**: Finds the widest possible separation
- **Support vectors**: Only data points on the margin influence the decision boundary
- **Optimal solution**: Unique solution for linearly separable data
- **Regularization**: C parameter controls the trade-off between margin size and classification errors

## 🎓 Educational Value

This project is ideal for:
- Learning basic machine learning algorithms
- Understanding geometric interpretation of linear classifiers
- Visualizing algorithm convergence
- Comparing different classification approaches
- Extending 2D concepts to higher dimensions

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Report bugs
- Suggest new features
- Add new algorithms
- Improve visualizations
- Enhance documentation

## 📝 License

This project is open source and available under the [MIT License](LICENSE).

## 👨‍💻 Author

Your Name - [GitHub Profile](https://github.com/yourusername)

## 🙏 Acknowledgments

- scikit-learn for SVM implementation
- matplotlib for visualization capabilities
- NumPy for numerical computations

---

**Note:** These implementations are designed for educational purposes. For production use, consider using established libraries like scikit-learn with proper cross-validation and hyperparameter tuning.
