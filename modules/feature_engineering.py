import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from config import BUSINESS_CONFIG


def create_base_features(df):
    """Create base numerical features"""
    features = {}
    
    numerical_cols = [
        'gross_profit', 'order_count', 'days_listed', 'shop_price',
        'margin_percent', 'shipping_cost', 'gr_contribution_percentage',
        'cumulative_gr_contribution', 'shipping_cost_percentage',
        'nrp', 'lsp'
    ]
    
    for col in numerical_cols:
        if col in df.columns:
            features[col] = df[col].fillna(0).astype(float)
    
    # Safe logarithms
    if 'order_count' in df.columns:
        features['log_order_count'] = np.log1p(df['order_count'].fillna(0).astype(float))
    
    if 'shop_price' in df.columns:
        features['log_shop_price'] = np.log1p(df['shop_price'].fillna(0).astype(float))
    
    # Gross profit transformations
    if 'gross_profit' in df.columns:
        gp = df['gross_profit'].fillna(0).astype(float)
        features['gross_profit_positive'] = np.maximum(gp, 0.0)
        features['has_negative_profit'] = (gp < 0).astype(np.uint8)
    
    return pd.DataFrame(features, index=df.index)


def create_business_rule_features(df):
    """Create features based on business rules"""
    features = {}
    
    # Pareto signals
    if 'market_scope' in df.columns:
        features['is_pareto'] = (df['market_scope'] == 'Pareto').astype(np.uint8)
    
    if 'cumulative_gr_contribution' in df.columns:
        cgc = df['cumulative_gr_contribution'].fillna(1.0)
        features['pareto_rank'] = cgc
        features['top_10_percent'] = (cgc <= 0.10).astype(np.uint8)
        features['top_50_percent'] = (cgc <= 0.50).astype(np.uint8)
    
    # Volume bands
    if 'order_count' in df.columns:
        oc = df['order_count'].fillna(0).astype(float)
        high_th = BUSINESS_CONFIG['transaction_thresholds']['high']
        med_th = BUSINESS_CONFIG['transaction_thresholds']['medium']
        low_th = BUSINESS_CONFIG['transaction_thresholds']['low']
        
        features['high_volume_product'] = (oc >= high_th).astype(np.uint8)
        features['medium_volume_product'] = ((oc >= med_th) & (oc < high_th)).astype(np.uint8)
        features['low_volume_product'] = ((oc >= low_th) & (oc < med_th)).astype(np.uint8)
        features['zero_volume_product'] = (oc == 0).astype(np.uint8)
    
    # Age bands
    if 'days_listed' in df.columns:
        dl = df['days_listed'].fillna(365).astype(float)
        new_days = BUSINESS_CONFIG['listing_date_thresholds']['very_new']
        old_days = BUSINESS_CONFIG['listing_date_thresholds']['mature']
        
        features['new_product'] = (dl <= new_days).astype(np.uint8)
        features['old_product'] = (dl >= old_days).astype(np.uint8)
    
    # Margin flags
    if 'margin_percent' in df.columns:
        mp = df['margin_percent'].fillna(0).astype(float)
        features['high_margin'] = (mp >= 30).astype(np.uint8)
        features['low_margin'] = (mp <= 10).astype(np.uint8)
    
    # Shipping cost flag
    if 'shipping_cost_percentage' in df.columns:
        scp = df['shipping_cost_percentage'].fillna(0).astype(float)
        features['high_shipping_cost'] = (scp >= 0.2).astype(np.uint8)
    
    return pd.DataFrame(features, index=df.index)


def create_interaction_features(df):
    """Create interaction features"""
    features = {}
    
    if 'shop_price' in df.columns and 'order_count' in df.columns:
        features['price_volume_interaction'] = (
            df['shop_price'].fillna(0).astype(float) * 
            df['order_count'].fillna(0).astype(float)
        )
    
    if 'gross_profit' in df.columns and 'order_count' in df.columns:
        features['profit_volume_interaction'] = (
            df['gross_profit'].fillna(0).astype(float) * 
            df['order_count'].fillna(0).astype(float)
        )
    
    if 'days_listed' in df.columns and 'gr_contribution_percentage' in df.columns:
        features['age_performance_interaction'] = (
            df['days_listed'].fillna(0).astype(float) * 
            df['gr_contribution_percentage'].fillna(0).astype(float)
        )
    
    if 'margin_percent' in df.columns and 'shop_price' in df.columns:
        features['margin_price_interaction'] = (
            df['margin_percent'].fillna(0).astype(float) * 
            df['shop_price'].fillna(0).astype(float)
        )
    
    return pd.DataFrame(features, index=df.index)


def create_category_constraint_features(df):
    """Create category-level constraint features"""
    tmp = df.copy()
    
    # Assign category levels if not present
    if 'category_level' not in tmp.columns:
        if 'platform_category_1' in tmp.columns:
            cats = tmp['platform_category_1'].fillna('unknown').astype(str).unique().tolist()
            n = len(cats)
            
            lvl1_cats = set(cats[:max(1, n//5)])
            lvl2_cats = set(cats[max(1, n//5):max(1, n//2)])
            
            def map_level(c):
                if c in lvl1_cats:
                    return 1
                elif c in lvl2_cats:
                    return 2
                else:
                    return 3
            
            tmp['category_level'] = tmp['platform_category_1'].fillna('unknown').astype(str).map(map_level)
        else:
            np.random.seed(42)
            tmp['category_level'] = np.random.choice([1, 2, 3], size=len(tmp), p=[0.2, 0.3, 0.5])
    
    features = pd.DataFrame(index=tmp.index)
    
    for level in [1, 2, 3]:
        features[f'category_level_{level}'] = (tmp['category_level'] == level).astype(np.uint8)
    
    if 'platform_category_1' in tmp.columns:
        for level in [1, 2, 3]:
            mask = (tmp['category_level'] == level)
            counts = tmp.loc[mask, 'platform_category_1'].value_counts()
            size = tmp['platform_category_1'].map(counts).fillna(0).astype(float)
            
            features[f'level_{level}_category_size'] = size
            
            min_req = BUSINESS_CONFIG['category_minimums'][f'level_{level}']
            features[f'level_{level}_below_minimum'] = (size < min_req).astype(np.uint8)
    
    return features


def create_categorical_features_all_levels(df):
    """Create one-hot encoded categorical features for all 3 category levels"""
    fe_config = BUSINESS_CONFIG['feature_engineering']
    
    def one_hot_topk(df, col, top_n, min_freq):
        if col not in df.columns:
            return pd.DataFrame(index=df.index)
        
        s = df[col].astype(str).fillna("unknown")
        freq = s.value_counts(normalize=True)
        keep = set(freq[freq >= min_freq].index[:top_n])
        
        if len(keep) < min(5, top_n):
            keep = set(freq.index[:min(5, top_n)])
        
        s_mapped = s.where(s.isin(keep), other="__other__")
        oh = pd.get_dummies(s_mapped, prefix=col, dtype=np.uint8)
        
        return oh
    
    frames = []
    
    mid_cols = ['market_scope', 'listed_date_category', 'pace_sold_category', 'price_category', 'transacting']
    
    for col in mid_cols:
        if col in df.columns:
            frames.append(one_hot_topk(df, col, top_n=fe_config['top_n_categories_medium'], min_freq=fe_config['min_frequency']))
    
    category_cols = {
        'platform_category_1': {'top_n': 20, 'min_freq': 0.005},
        'platform_category_2': {'top_n': 15, 'min_freq': 0.01},
        'platform_category_3': {'top_n': 10, 'min_freq': 0.02}
    }
    
    for col, params in category_cols.items():
        if col in df.columns:
            n_unique = df[col].nunique()
            print(f"    {col}: {n_unique} unique values → keeping top {params['top_n']}")
            frames.append(one_hot_topk(df, col, top_n=params['top_n'], min_freq=params['min_freq']))
    
    high_card_cols = ['merchant', 'brand']
    
    for col in high_card_cols:
        if col in df.columns:
            frames.append(one_hot_topk(df, col, top_n=fe_config['top_n_categories_small'], min_freq=fe_config['min_frequency']))
    
    if not frames:
        return pd.DataFrame(index=df.index)
    
    return pd.concat(frames, axis=1)


def prune_features_advanced(X):
    """
    Advanced feature pruning (ROW-SAFE)
    Only prunes COLUMNS, never drops ROWS
    """
    fe_config = BUSINESS_CONFIG['feature_engineering']
    
    print(f"\n  Advanced Feature Pruning (row-safe):")
    print(f"    Starting with: {X.shape[1]} features, {X.shape[0]} products")
    
    # Step 1: Remove near-constant features
    vt = VarianceThreshold(threshold=1e-6)
    X_v = vt.fit_transform(X)
    cols_v = X.columns[vt.get_support()]
    X_filtered = pd.DataFrame(X_v, columns=cols_v, index=X.index)
    print(f"    After variance filter: {X_filtered.shape[1]} features, {X_filtered.shape[0]} products")
    
    # Step 2: Remove highly correlated features
    if X_filtered.shape[1] > 1:
        corr = X_filtered.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        drop_cols = [col for col in upper.columns if any(upper[col] > fe_config['correlation_cutoff'])]
        if drop_cols:
            X_filtered = X_filtered.drop(columns=drop_cols)
    print(f"    After correlation filter: {X_filtered.shape[1]} features, {X_filtered.shape[0]} products")
    
    # Step 3: Cap at max features by variance
    if X_filtered.shape[1] > fe_config['max_features']:
        vars_sorted = X_filtered.var().sort_values(ascending=False)
        keep_cols = vars_sorted.index[:fe_config['max_features']]
        X_filtered = X_filtered[keep_cols]
        print(f"    After max cap: {X_filtered.shape[1]} features, {X_filtered.shape[0]} products")
    
    print(f"    Final (pre-ANOVA): {X_filtered.shape[1]} features, {X_filtered.shape[0]} products")
    return X_filtered


def create_feature_matrix(program_data, rule_labels=None):
    """
    Create complete feature matrix (ROW-SAFE)
    - Builds features for ALL rows
    - Prunes columns (variance/correlation/cap)
    - If labels provided, performs ANOVA SelectKBest on LABELED subset,
      then applies selected column mask to ALL rows (no row drops)
    """
    print("\nEngineering Features (WITH ALL 3 CATEGORY LEVELS)")
    print("=" * 50)
    
    # Create all feature groups
    base = create_base_features(program_data)
    print(f"  Base features: {base.shape[1]}")
    
    rule = create_business_rule_features(program_data)
    print(f"  Business rule features: {rule.shape[1]}")
    
    interaction = create_interaction_features(program_data)
    print(f"  Interaction features: {interaction.shape[1]}")
    
    constraint = create_category_constraint_features(program_data)
    print(f"  Category constraint features: {constraint.shape[1]}")
    
    categorical = create_categorical_features_all_levels(program_data)
    print(f"  Categorical features (all 3 levels): {categorical.shape[1]}")
    
    # Combine all features for ALL rows
    feature_df_raw = pd.concat([base, rule, interaction, constraint, categorical], axis=1).fillna(0.0)
    print(f"\n  Raw features: {feature_df_raw.shape[1]} features, {feature_df_raw.shape[0]} products")
    
    # Row-safe pruning (no label use here)
    feature_df = prune_features_advanced(feature_df_raw)
    
    # Optional statistical selection on LABELED subset
    if rule_labels is not None:
        trainable = rule_labels[rule_labels['rule_label'] != 'UNCERTAIN'].copy()
        labeled_idx = feature_df.index.intersection(trainable.index)
        
        if len(labeled_idx) >= 5:
            try:
                y_sub = (trainable.loc[labeled_idx, 'rule_label'] == 'RETAIN').astype(int).values
                X_sub = feature_df.loc[labeled_idx]
                
                if len(np.unique(y_sub)) > 1 and feature_df.shape[1] > 1:
                    k_best = min(200, feature_df.shape[1])
                    selector = SelectKBest(f_classif, k=k_best)
                    selector.fit(X_sub, y_sub)
                    support = selector.get_support()
                    selected_cols = feature_df.columns[support]
                    
                    # Apply selected columns to ALL rows (no row drops)
                    feature_df = feature_df[selected_cols]
                    print(f"  After statistical selection (ANOVA): {feature_df.shape[1]} features, {feature_df.shape[0]} products")
                else:
                    print("  Statistical selection skipped (not enough class variance)")
            except Exception as e:
                print(f"  Statistical selection skipped ({e})")
        else:
            print("  Statistical selection skipped (too few labeled rows)")
    
    print(f"\nFeature matrix created: {feature_df.shape}")
    return feature_df