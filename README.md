# 🏠 Real Estate Valuation: Baseline vs Optimized

A comprehensive Data Science project focused on building a robust, high-performance regression pipeline for real estate price prediction. This project emphasizes a **Data-Centric Mindset**, prioritizing rigorous preprocessing and systematic workflows over model complexity.

---

## 🎯 Project Overview
This repository contains an end-to-end Machine Learning pipeline that predicts house prices. The core objective was to demonstrate how a disciplined data preprocessing strategy can significantly outperform a default "Baseline" approach while ensuring model reliability and preventing data leakage.

## 🛠️ Key Technical Implementations

### 1. Data Cleaning & Outlier Management
- Conducted statistical distribution analysis to identify and handle outliers.
- Specifically addressed target variable (Price) boundaries to ensure the training set remains representative of real-world scenarios.

### 2. Feature Engineering & Transformation
- **Log Transformation:** Applied to skewed numerical variables to achieve a more normal distribution, improving the performance of linear models.
- **Geospatial Binning:** Converted raw coordinate data (X5, X6) into meaningful categorical features to capture location-based price trends.

### 3. Professional Workflow & Leakage Control
- Implemented a strict pipeline where **Fit/Transform** operations are executed solely on the training set.
- Guaranteed no information from the test set influenced the training process (Zero Data Leakage).

### 4. Comparative Analysis (Baseline vs. Optimized)
- Built a reference "Baseline" model to establish a performance floor.
- Developed an "Optimized" pipeline incorporating engineered features and transformations, showcasing measurable improvements in model metrics.

### 5. Evaluation & Visualization
- Evaluated models using **MAE, RMSE, and R²** metrics.
- Developed visualizations for Actual vs. Predicted values and Residual plots to verify model assumptions and prediction reliability.

---

## 📈 Performance Metrics
The "Optimized" approach demonstrated a significant improvement in the **Coefficient of Determination (R²)** and a reduction in error margins compared to the default baseline model.

## 🚀 How to Use
1. Clone the repository: `git clone https://github.com/your-username/real-estate-valuation.git`
2. Install dependencies: `pip install -r requirements.txt`
3. Run the notebook: `jupyter notebook real_estate_valuation.ipynb`

## 👤 About the Author
I am a Data Science student at **Ho Chi Minh City University of Industry and Trade (HUIT)**, focused on building professional-grade analytical solutions. This project reflects my philosophy of **"Self-centric development"**—building personal value through technical excellence and systematic problem-solving.

---
*Connect with me on [LinkedIn](https://www.linkedin.com/in/dinhhao/) or check out the project on [Kaggle](https://www.kaggle.com/code/honguynphannh/cyclistic-bike-share-project).*
