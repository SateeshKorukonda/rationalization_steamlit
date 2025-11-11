import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import xgboost as xgb


def prepare_training_data(feature_df, rule_labels, tobit_scores, test_size=0.2, random_state=42):
    print("\nPreparing XGBoost Training Data")
    print("="*50)
    
    # Filter to only RETAIN and REMOVE labels
    trainable = rule_labels[rule_labels['rule_label'] != 'UNCERTAIN'].copy()
    if len(trainable) == 0:
        raise ValueError("No trainable data - all products are UNCERTAIN")
    
    # Defensive: intersect indices
    common_idx = feature_df.index.intersection(trainable.index)
    if len(common_idx) < len(trainable.index):
        missing = len(trainable.index) - len(common_idx)
        print(f"  Warning: {missing} labeled rows missing in feature matrix; dropping them")
    
    print(f"  Feature matrix: {len(feature_df)} products")
    print(f"  Trainable labels: {len(trainable)} products")
    print(f"  Common products: {len(common_idx)} products")
    
    # Create target variable
    y = (trainable.loc[common_idx, 'rule_label'] == 'RETAIN').astype(int).values
    
    # Get features (aligned)
    X = feature_df.loc[common_idx].copy()
    
    # Add Tobit scores (defensive alignment)
    if isinstance(tobit_scores, (pd.Series, pd.DataFrame)):
        tobit_aligned = pd.Series(tobit_scores, index=getattr(tobit_scores, 'index', None)).reindex(common_idx).fillna(0.5)
        X['tobit_ranking_score'] = tobit_aligned.values
    else:
        # Raw array
        if len(tobit_scores) == len(feature_df):
            X['tobit_ranking_score'] = pd.Series(tobit_scores, index=feature_df.index).loc[common_idx].values
        else:
            print("  Warning: tobit_scores length mismatch; using 0.5 default")
            X['tobit_ranking_score'] = 0.5
    
    print(f"\n  Trainable samples: {len(X)}")
    print(f"    RETAIN: {y.sum()} ({y.sum()/len(y)*100:.1f}%)")
    print(f"    REMOVE: {len(y) - y.sum()} ({(len(y) - y.sum())/len(y)*100:.1f}%)")
    
    # Train/test split (NO weights)
    if len(X) > 10 and len(np.unique(y)) > 1:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
            stratify=y
        )
    else:
        X_train = X_test = X
        y_train = y_test = y
    
    print(f"  Train set: {len(X_train)} samples")
    print(f"    RETAIN: {y_train.sum()} ({y_train.sum()/len(y_train)*100:.1f}%)")
    print(f"    REMOVE: {len(y_train) - y_train.sum()} ({(len(y_train) - y_train.sum())/len(y_train)*100:.1f}%)")
    
    print(f"  Test set: {len(X_test)} samples")
    print(f"    RETAIN: {y_test.sum()} ({y_test.sum()/len(y_test)*100:.1f}%)")
    print(f"    REMOVE: {len(y_test) - y_test.sum()} ({(len(y_test) - y_test.sum())/len(y_test)*100:.1f}%)")
    
    return {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'feature_columns': list(X.columns)
    }


def train_xgboost_classifier(X_train, y_train, X_test, y_test):
    print("\nTraining XGBoost Classifier")
    print("="*50)
    
    n_samples = len(y_train)
    n_positive = y_train.sum()
    n_negative = n_samples - n_positive
    
    scale_pos_weight = n_negative / n_positive if n_positive > 0 else 1.0
    
    print(f"  Class distribution:")
    print(f"    Positive (RETAIN): {n_positive} ({n_positive/n_samples*100:.1f}%)")
    print(f"    Negative (REMOVE): {n_negative} ({n_negative/n_samples*100:.1f}%)")
    print(f"    Scale pos weight: {scale_pos_weight:.2f}")
    
    params = {
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'max_depth': 6,
        'learning_rate': 0.1,
        'n_estimators': 100,
        'min_child_weight': 3,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'scale_pos_weight': scale_pos_weight,
        'random_state': 42,
        'n_jobs': -1
    }
    
    model = xgb.XGBClassifier(**params)
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    
    try:
        roc_auc = roc_auc_score(y_test, y_proba)
    except:
        roc_auc = 0.5
    
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc
    }
    
    print(f"\n  Model Performance:")
    print(f"    Accuracy:  {accuracy:.4f}")
    print(f"    Precision: {precision:.4f}")
    print(f"    Recall:    {recall:.4f}")
    print(f"    F1 Score:  {f1:.4f}")
    print(f"    ROC-AUC:   {roc_auc:.4f}")
    
    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(f"\n  Top 10 Important Features:")
    for idx, row in feature_importance.head(10).iterrows():
        print(f"    {row['feature']}: {row['importance']:.4f}")
    
    print(f"\n  XGBoost training complete")
    
    return {
        'model': model,
        'y_pred': y_pred,
        'y_proba': y_proba,
        'metrics': metrics,
        'feature_importance': feature_importance
    }