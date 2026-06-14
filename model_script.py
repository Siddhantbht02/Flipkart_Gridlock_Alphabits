import pandas as pd
import numpy as np
import pygeohash as pgh
from catboost import CatBoostRegressor, Pool
import lightgbm as lgb
import xgboost as xgb
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import OrdinalEncoder
from sklearn.cluster import KMeans
from category_encoders import TargetEncoder
import nbformat as nbf
import warnings
warnings.filterwarnings('ignore')

def load_data(train_path, test_path):
    print("Loading data...")
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    return train, test

def preprocess_data(df):
    df = df.copy()
    
    for col in ['RoadType', 'LargeVehicles', 'Landmarks', 'Weather']:
        if col in df.columns:
            df[col] = df[col].fillna('Unknown')
    
    if 'NumberofLanes' in df.columns:
        df['NumberofLanes'] = df['NumberofLanes'].fillna(df['NumberofLanes'].median() if pd.api.types.is_numeric_dtype(df['NumberofLanes']) else 'Unknown')
        if df['NumberofLanes'].dtype == 'object':
             df['NumberofLanes'] = df['NumberofLanes'].astype(str)

    if 'Temperature' in df.columns:
        df['Temperature'] = df['Temperature'].fillna(df['Temperature'].median())
    
    if 'timestamp' in df.columns:
        df['hour'] = df['timestamp'].apply(lambda x: int(str(x).split(':')[0]) if pd.notnull(x) else -1)
        df['minute'] = df['timestamp'].apply(lambda x: int(str(x).split(':')[1]) if pd.notnull(x) and ':' in str(x) else -1)
        
        df['hour_sin'] = np.sin(2 * np.pi * df['hour']/23.0)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour']/23.0)
        
        df['minute_sin'] = np.sin(2 * np.pi * df['minute']/59.0)
        df['minute_cos'] = np.cos(2 * np.pi * df['minute']/59.0)
    
    if 'day' in df.columns:
        df['day_of_week'] = df['day'] % 7
        df['is_weekend'] = df['day_of_week'].apply(lambda x: 1 if x in [0, 6] else 0)
        
        df['day_of_week_sin'] = np.sin(2 * np.pi * df['day_of_week']/6.0)
        df['day_of_week_cos'] = np.cos(2 * np.pi * df['day_of_week']/6.0)
        
    if 'Weather' in df.columns and 'RoadType' in df.columns:
        df['weather_roadtype'] = df['Weather'].astype(str) + "_" + df['RoadType'].astype(str)
        
    if 'hour' in df.columns and 'RoadType' in df.columns:
        df['hour_roadtype'] = df['hour'].astype(str) + "_" + df['RoadType'].astype(str)

    if 'geohash' in df.columns:
        df['geohash_p4'] = df['geohash'].str[:4]
        df['geohash_p5'] = df['geohash'].str[:5]
        
        def decode_geohash(gh):
            try:
                lat, lon = pgh.decode(gh)
                return pd.Series({'latitude': lat, 'longitude': lon})
            except Exception:
                return pd.Series({'latitude': np.nan, 'longitude': np.nan})
                
        coords = df['geohash'].apply(decode_geohash)
        df['latitude'] = coords['latitude']
        df['longitude'] = coords['longitude']
        
        df['latitude'] = df['latitude'].fillna(df['latitude'].median())
        df['longitude'] = df['longitude'].fillna(df['longitude'].median())

    return df

def train_and_predict(train, test):
    print("Preparing features...")
    
    center_lat = train['latitude'].mean()
    center_lon = train['longitude'].mean()
    
    train['dist_to_center'] = np.sqrt((train['latitude'] - center_lat)**2 + (train['longitude'] - center_lon)**2)
    test['dist_to_center'] = np.sqrt((test['latitude'] - center_lat)**2 + (test['longitude'] - center_lon)**2)
    
    # Traffic Hub Gravity Map
    hubs = [
        (-5.353088, 90.818481),
        (-5.287170, 90.818481),
        (-5.342102, 90.840454),
        (-5.358581, 90.818481),
        (-5.364074, 90.818481)
    ]
    
    for i, (h_lat, h_lon) in enumerate(hubs):
        train[f'dist_to_hub_{i+1}'] = np.sqrt((train['latitude'] - h_lat)**2 + (train['longitude'] - h_lon)**2)
        test[f'dist_to_hub_{i+1}'] = np.sqrt((test['latitude'] - h_lat)**2 + (test['longitude'] - h_lon)**2)
    
    kmeans = KMeans(n_clusters=20, random_state=42, n_init=10)
    train['traffic_zone'] = kmeans.fit_predict(train[['latitude', 'longitude']]).astype(str)
    test['traffic_zone'] = kmeans.predict(test[['latitude', 'longitude']]).astype(str)

    target = 'demand'
    test_ids = test['Index']
    features_to_drop = ['Index', 'timestamp']
    
    X = train.drop(columns=features_to_drop + [target], errors='ignore')
    
    y_raw = train[target]
    y = np.log1p(y_raw)
    
    X_test = test.drop(columns=features_to_drop, errors='ignore')
    
    # Reverting `geohash` from the main categoricals back to V7's setup to prevent Temporal Overfitting
    cat_features = ['RoadType', 'NumberofLanes', 'LargeVehicles', 'Landmarks', 'Weather', 
                    'hour_roadtype', 'weather_roadtype', 'geohash_p4', 'geohash_p5', 'traffic_zone']
    
    for c in cat_features:
        if c in X.columns:
            X[c] = X[c].astype(str)
            X_test[c] = X_test[c].astype(str)
            
    encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
    X[cat_features] = encoder.fit_transform(X[cat_features]).astype(int)
    X_test[cat_features] = encoder.transform(X_test[cat_features]).astype(int)
    
    te = TargetEncoder(cols=['geohash'])
    X_test['geohash_encoded'] = te.fit(X, y).transform(X_test)['geohash']

    print(f"Features ({len(X.columns)}): {X.columns.tolist()}")

    n_splits = 5
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    oof_preds_cb = np.zeros(len(X))
    oof_preds_lgb = np.zeros(len(X))
    oof_preds_xgb = np.zeros(len(X))
    
    test_preds_cb = np.zeros(len(X_test))
    test_preds_lgb = np.zeros(len(X_test))
    test_preds_xgb = np.zeros(len(X_test))
    
    # V7 feature splits
    cb_features = [c for c in X.columns if c != 'geohash_encoded']
    cb_cat_features = cat_features + ['geohash']
    boost_features = [c for c in X.columns if c != 'geohash'] + ['geohash_encoded']
    
    print("\\nStarting V9 Geometric Gravity K-Fold training (Log Space)...")
    for fold, (train_idx, val_idx) in enumerate(kf.split(X, y)):
        print(f"\\n--- Fold {fold + 1}/{n_splits} ---")
        X_tr, y_tr = X.iloc[train_idx].copy(), y.iloc[train_idx].copy()
        X_va, y_va = X.iloc[val_idx].copy(), y.iloc[val_idx].copy()
        
        y_raw_va = y_raw.iloc[val_idx].copy()
        
        fold_te = TargetEncoder(cols=['geohash'])
        X_tr['geohash_encoded'] = fold_te.fit_transform(X_tr, y_tr)['geohash']
        X_va['geohash_encoded'] = fold_te.transform(X_va)['geohash']
        
        # --- CATBOOST ---
        print("Training CatBoost...")
        train_pool = Pool(X_tr[cb_features], y_tr, cat_features=cb_cat_features)
        val_pool = Pool(X_va[cb_features], y_va, cat_features=cb_cat_features)
        
        model_cb = CatBoostRegressor(iterations=1500, learning_rate=0.03, depth=6, eval_metric='RMSE', random_seed=42+fold, verbose=0, early_stopping_rounds=100)
        model_cb.fit(train_pool, eval_set=val_pool, use_best_model=True)
        
        val_pred_cb = np.expm1(model_cb.predict(val_pool))
        oof_preds_cb[val_idx] = val_pred_cb
        test_preds_cb += np.expm1(model_cb.predict(Pool(X_test[cb_features], cat_features=cb_cat_features))) / n_splits
        
        # --- LIGHTGBM ---
        print("Training LightGBM...")
        model_lgb = lgb.LGBMRegressor(n_estimators=1500, learning_rate=0.03, max_depth=8, random_state=42+fold, objective='rmse', n_jobs=-1, verbosity=-1)
        model_lgb.fit(X_tr[boost_features], y_tr, eval_set=[(X_va[boost_features], y_va)], categorical_feature=cat_features, callbacks=[lgb.early_stopping(100, verbose=False)])
        
        val_pred_lgb = np.expm1(model_lgb.predict(X_va[boost_features]))
        oof_preds_lgb[val_idx] = val_pred_lgb
        test_preds_lgb += np.expm1(model_lgb.predict(X_test[boost_features])) / n_splits
        
        # --- XGBOOST ---
        print("Training XGBoost...")
        model_xgb = xgb.XGBRegressor(n_estimators=1500, learning_rate=0.03, max_depth=6, random_state=42+fold, objective='reg:squarederror', n_jobs=-1)
        model_xgb.fit(X_tr[boost_features], y_tr, eval_set=[(X_va[boost_features], y_va)], verbose=False)
        
        val_pred_xgb = np.expm1(model_xgb.predict(X_va[boost_features]))
        oof_preds_xgb[val_idx] = val_pred_xgb
        test_preds_xgb += np.expm1(model_xgb.predict(X_test[boost_features])) / n_splits
        
        # Generalizable Weights: 33/33/33 (Best generalized config)
        val_pred_ens = (val_pred_cb + val_pred_lgb + val_pred_xgb) / 3.0
        fold_rmse_ens = np.sqrt(mean_squared_error(y_raw_va, val_pred_ens))
        
        print(f"Fold {fold + 1} Original-Space Ensemble RMSE: {fold_rmse_ens:.5f}")
        print(f"CB: {np.sqrt(mean_squared_error(y_raw_va, val_pred_cb)):.5f} | LGB: {np.sqrt(mean_squared_error(y_raw_va, val_pred_lgb)):.5f} | XGB: {np.sqrt(mean_squared_error(y_raw_va, val_pred_xgb)):.5f}")

    oof_preds_ens = (oof_preds_cb + oof_preds_lgb + oof_preds_xgb) / 3.0
    cv_rmse = np.sqrt(mean_squared_error(y_raw, oof_preds_ens))
    print(f"\\nOverall True CV RMSE (V9 Geometric Gravity): {cv_rmse:.5f}")
    
    test_preds = (test_preds_cb + test_preds_lgb + test_preds_xgb) / 3.0
    test_preds = np.clip(test_preds, 0, None)
    
    submission = pd.DataFrame({'Index': test_ids, 'demand': test_preds})
    submission_path = 'dataset/submission_geometric_gravity.csv'
    submission.to_csv(submission_path, index=False)
    print(f"Predictions saved to {submission_path}")

def generate_notebook():
    print("Generating Jupyter Notebook...")
    with open(__file__, "r") as f:
        code = f.read()
    
    nb = nbf.v4.new_notebook()
    markdown_cell = nbf.v4.new_markdown_cell("# Gridlock Hackathon 2.0: V9 Geometric Gravity Architecture\\n\\nThis notebook reverts the temporal overfitting caused by native geohashes in V8, and instead introduces 5 new Geometric Gravity features (distance to the top 5 traffic hubs) to massively increase spatial predictive power without losing generalizability.")
    code_cell = nbf.v4.new_code_cell(code)
    run_cell = nbf.v4.new_code_cell("train, test = load_data('dataset/train.csv', 'dataset/test.csv')\\ntrain = preprocess_data(train)\\ntest = preprocess_data(test)\\ntrain_and_predict(train, test)")
    
    nb['cells'] = [markdown_cell, code_cell, run_cell]
    with open('Gridlock_Traffic_Prediction.ipynb', 'w') as f:
        nbf.write(nb, f)
    print("Notebook generated: Gridlock_Traffic_Prediction.ipynb")

if __name__ == "__main__":
    train, test = load_data('dataset/train.csv', 'dataset/test.csv')
    train = preprocess_data(train)
    test = preprocess_data(test)
    train_and_predict(train, test)
    generate_notebook()
