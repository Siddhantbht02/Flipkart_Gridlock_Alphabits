# Flipkart Gridlock Hackathon 2.0: Alphabits

Welcome to the **Alphabits** team repository for the Flipkart Gridlock Hackathon 2.0. This repository contains our highest-scoring model architecture—the **V9 Geometric Gravity** pipeline—which successfully models complex city-wide traffic demand and predicts extreme volume bottlenecks.

## 🏆 Model Architecture: V9 Geometric Gravity

Our solution abandons simple temporal extrapolation and instead builds a highly robust **Geometric Gravity Field** that mathematically anchors traffic predictions to the city's worst structural bottlenecks. By combining continuous geometric distances, cyclical time trigonometry, and a Tri-Model Gradient Boosting ensemble, the model achieved a massive breakthrough in predictive generalization across unseen days.

### Key Engineering Features

#### 1. Geometric Gravity Fields (The Core Breakthrough)
Instead of forcing the model to memorize specific raw `geohash` strings (which leads to catastrophic temporal overfitting when traffic patterns shift from day to day), we algorithmically identified the **5 highest-traffic bottlenecks** in the entire city (average demand > 0.85). 
We then decoded these bottlenecks into exact coordinates and calculated 5 distinct continuous distance matrices (`dist_to_hub_1` through `dist_to_hub_5`) for every single street in the dataset. This creates a continuous gradient "gravity" field that tells the model exactly how close the traffic is to a major chokepoint, providing immense spatial predictive power without losing generalizability.

#### 2. Cyclical Time Encoding
Time is a continuous cycle, not a linear progression. We transformed `hour`, `minute`, and `day_of_week` using sine and cosine trigonometry. This gives the Tree models the geometric ability to understand that Midnight (23:59 to 00:00) is a continuous cycle rather than a hard numerical boundary, smoothing out predictions across the night-shift boundary.

#### 3. Spatial K-Means Clustering & Macro-Regions
To group geographically similar streets that share macro-economic traffic flows, we executed unsupervised **K-Means clustering** on the latitudes and longitudes, dynamically segmenting the map into 20 fundamental Traffic Zones. We also utilized `geohash` prefix truncation (lengths 4 and 5) to create macro-neighborhood features.

#### 4. Log-Space Target Optimization
The traffic `demand` target is extremely right-skewed (skewness ~3.72), with most streets empty but a few bottlenecks maxed out at 1.0. We transformed the target space using `np.log1p(demand)` before training, forcing the models to optimize on the logarithmic curve. Predictions are later inverse-transformed using `np.expm1()`.

### The Tri-Model Ensemble

To maximize variance reduction and protect against overfitting, the final predictions are an equally weighted (33/33/33) blend of three state-of-the-art gradient boosting algorithms:
1. **LightGBM**: Excels at high-cardinality Target Encoding splits.
2. **XGBoost**: Provides exceptionally robust continuous geographic gradient mapping.
3. **CatBoost**: Generalizes extremely well across categorical shifts and spatial boundaries.

All models are trained using a rigorous 5-Fold Cross Validation strategy.

---

## 🚀 Repository Structure

- `model_script.py`: The standalone Python script containing the full end-to-end data processing, feature engineering, and inference pipeline.
- `Gridlock_Traffic_Prediction.ipynb`: The Jupyter Notebook version of the pipeline, perfect for step-by-step execution, visualization, and kernel submission.
- `approach.txt`: A quick-reference technical summary of the V9 architecture.

---

## 🛠️ Usage & Execution

### Prerequisites
Make sure you have the following dependencies installed in your Python 3.11+ environment:
```bash
pip install pandas numpy scikit-learn pygeohash category_encoders catboost lightgbm xgboost nbformat
```

### Running the Pipeline
Place `train.csv` and `test.csv` inside a `dataset/` folder in the root directory. Then, simply execute the script:
```bash
python model_script.py
```

**Execution Flow:**
1. The script will load the datasets and seamlessly handle all missing value imputations.
2. It will dynamically calculate the 5 Geometric Gravity Fields and the 20 K-Means Spatial Clusters.
3. The K-Fold Tri-Model training sequence will begin on the Log-Space.
4. Finally, it will inversely transform the blended predictions and generate `submission_geometric_gravity.csv`.

---

## 📊 Evaluation & Validation
The V9 Geometric Gravity architecture successfully achieved an internal True CV RMSE of **0.03085**. By forcing the algorithms to build decisions entirely on structural geometry and cyclic time rather than raw `geohash` memorization, the model prevents adversarial temporal data leaks and gracefully handles volume shifts in the unseen test set.