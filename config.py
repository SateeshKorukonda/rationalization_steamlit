"""
Business Configuration
All thresholds and rules for product rationalization
"""

# Main business configuration
BUSINESS_CONFIG = {
    # Pareto thresholds (percentage of cumulative GR contribution)
    'pareto_threshold_program': 90.5,  # Program level: top 90.5% contributors
    'pareto_threshold_market': 90.5,   # Market level: top 90.5% contributors
    
    # High sales contribution threshold
    'high_sales_contribution_percent_program': 90.5,
    'high_sales_contribution_percent_market': 90.5,
    
    # Price class percentiles (from LOY transaction data)
    'price_class_percentiles': {
        'good': 33,      # 0-33% of GMV
        'better': 66,    # 33-66% of GMV
        'best': 98,      # 66-98% of GMV
        # 98-100% is HALO
    },
    
    # Listing date thresholds (in days)
    'listing_date_thresholds': {
        'very_new': 90,      # Less than 3 months
        'new': 182,          # 3-6 months
        'mature': 365,       # 6-12 months
        # > 365 is "old" (12+ months)
    },
    
    # Pace sold thresholds (order count)
    'pace_sold_thresholds': {
        'low': 2,       # 1-2 orders = "less than 3"
        'medium': 5,    # 3-5 orders = "less than 6"
        # 6+ = "6 or more"
        # 0 = "zero"
    },
    
    # Transaction volume thresholds
    'transaction_thresholds': {
        'high': 6,      # 6+ orders = high volume
        'medium': 3,    # 3-5 orders = medium volume
        'low': 1,       # 1-2 orders = low volume
        # 0 = zero volume
    },
    
    # Category minimum requirements (by level)
    'category_minimums': {
        'level_1': 25,  # Large categories
        'level_2': 15,  # Medium categories
        'level_3': 10,  # Small categories
    },
    
    # Merchant minimum requirement
    'merchant_minimum': 3,  # Each merchant must have at least 3 products
    
    # Uncertain threshold
    'uncertain_threshold_pct': 20.0,  # If >20% uncertain, apply tie-breaker
    
    # Maintain minimum scoring weights (must sum to 1.0)
    'maintain_min_weights': {
        'transaction_history': 0.50,  # Weight for order count
        'price_preference': 0.25,     # Weight for lower prices
        'listing_recency': 0.25,      # Weight for newer products
    },
    
    # Feature engineering configuration
    'feature_engineering': {
        'max_features': 200,              # Maximum features after pruning
        'correlation_cutoff': 0.95,       # Remove features with >0.95 correlation
        'variance_threshold': 1e-6,       # Remove near-constant features
        'top_n_categories_small': 10,     # For high-cardinality categoricals
        'top_n_categories_medium': 15,    # For medium-cardinality categoricals
        'top_n_categories_large': 20,     # For low-cardinality categoricals
        'min_frequency': 0.01,            # Minimum frequency to keep category
    },
    
    # ML model configuration
    'ml_config': {
        'tobit_l2_regularization': 1e-3,
        'tobit_max_iterations': 500,
        'xgboost_max_depth': 6,
        'xgboost_learning_rate': 0.1,
        'xgboost_n_estimators': 100,
        'test_size': 0.2,
        'random_state': 42,
    },
    
    # ML decision thresholds
    'ml_thresholds': {
        'confident_retain': 0.55,   # Prob > 0.55 → RETAIN
        'confident_remove': 0.45,   # Prob < 0.45 → REMOVE
        # 0.45-0.55 → defer to rules
    },
}


def get_config():
    """Get a copy of the business configuration"""
    import copy
    return copy.deepcopy(BUSINESS_CONFIG)


def update_config(new_config):
    """
    Update business configuration
    Used by Streamlit app to apply user changes
    """
    global BUSINESS_CONFIG
    BUSINESS_CONFIG.update(new_config)


def reset_config():
    """Reset to default configuration"""
    global BUSINESS_CONFIG
    BUSINESS_CONFIG = get_default_config()


def get_default_config():
    """Get default configuration (for reset)"""
    return {
        'pareto_threshold_program': 90.5,
        'pareto_threshold_market': 90.5,
        'high_sales_contribution_percent_program': 90.5,
        'high_sales_contribution_percent_market': 90.5,
        'price_class_percentiles': {
            'good': 33,
            'better': 66,
            'best': 98,
        },
        'listing_date_thresholds': {
            'very_new': 90,
            'new': 182,
            'mature': 365,
        },
        'pace_sold_thresholds': {
            'low': 2,
            'medium': 5,
        },
        'transaction_thresholds': {
            'high': 6,
            'medium': 3,
            'low': 1,
        },
        'category_minimums': {
            'level_1': 25,
            'level_2': 15,
            'level_3': 10,
        },
        'merchant_minimum': 3,
        'uncertain_threshold_pct': 20.0,
        'maintain_min_weights': {
            'transaction_history': 0.50,
            'price_preference': 0.25,
            'listing_recency': 0.25,
        },
        'feature_engineering': {
            'max_features': 200,
            'correlation_cutoff': 0.95,
            'variance_threshold': 1e-6,
            'top_n_categories_small': 10,
            'top_n_categories_medium': 15,
            'top_n_categories_large': 20,
            'min_frequency': 0.01,
        },
        'ml_config': {
            'tobit_l2_regularization': 1e-3,
            'tobit_max_iterations': 500,
            'xgboost_max_depth': 6,
            'xgboost_learning_rate': 0.1,
            'xgboost_n_estimators': 100,
            'test_size': 0.2,
            'random_state': 42,
        },
        'ml_thresholds': {
            'confident_retain': 0.55,
            'confident_remove': 0.45,
        },
    }


def validate_config(config):
    """
    Validate configuration values
    Returns (is_valid, error_message)
    """
    # Check maintain_min_weights sum to 1.0
    weights = config.get('maintain_min_weights', {})
    total_weight = sum(weights.values())
    if abs(total_weight - 1.0) > 0.01:
        return False, f"Maintain min weights must sum to 1.0, got {total_weight}"
    
    # Check thresholds are reasonable
    if config['pareto_threshold_program'] < 50 or config['pareto_threshold_program'] > 99:
        return False, "Pareto threshold must be between 50% and 99%"
    
    # Check category minimums are positive
    for level, minimum in config['category_minimums'].items():
        if minimum < 1:
            return False, f"Category minimum for {level} must be >= 1"
    
    return True, ""


if __name__ == "__main__":
    # Print current configuration
    import json
    print("Current Business Configuration:")
    print(json.dumps(BUSINESS_CONFIG, indent=2))