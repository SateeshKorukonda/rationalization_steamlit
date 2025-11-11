import pandas as pd
from pathlib import Path
from datetime import datetime


def generate_all_outputs(data_dict, output_dir, config):
    """
    Generate output files for business users
    
    Args:
        data_dict: Dictionary containing all processed data
        output_dir: Path to output directory
        config: Business configuration
    
    Returns:
        dict with file paths
    """
    print("\nGenerating Output Files")
    print("=" * 50)
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    files_generated = {}
    
    # 1. Calculated Fields
    if 'calculated_data' in data_dict:
        path = output_dir / "01_calculated_fields.csv"
        data_dict['calculated_data']['program'].to_csv(path, index=False)
        files_generated['calculated_fields'] = path
        print(f"  01_calculated_fields.csv")
    
    # Skip 2-6: ML technical outputs not needed for business users
    
    # 7. Final Combined Predictions
    if 'final_predictions' in data_dict:
        path = output_dir / "07_final_combined_predictions.csv"
        data_dict['final_predictions'].to_csv(path, index=False)
        files_generated['combined_predictions'] = path
        print(f"  07_final_combined_predictions.csv")
    
    # 8. Rule vs ML Disagreements
    if 'disagreements' in data_dict:
        path = output_dir / "08_rule_vs_ml_disagreements.csv"
        data_dict['disagreements'].to_csv(path, index=False)
        files_generated['disagreements'] = path
        print(f"  08_rule_vs_ml_disagreements.csv ({len(data_dict['disagreements'])} products)")
    
    # 9. Category Minimum Violations (cleaned)
    if 'constraint_results' in data_dict:
        df = data_dict['constraint_results']['category_violations'].copy()
        df_clean = clean_constraint_output(df, 'category')
        path = output_dir / "09_category_minimum_violations.csv"
        df_clean.to_csv(path, index=False)
        files_generated['category_violations'] = path
        print(f"  09_category_minimum_violations.csv")
    
    # 10. Categories Insufficient in Catalog (cleaned)
    if 'constraint_results' in data_dict:
        df = data_dict['constraint_results']['category_insufficient'].copy()
        df_clean = clean_constraint_output(df, 'category')
        path = output_dir / "10_categories_insufficient_in_catalog.csv"
        df_clean.to_csv(path, index=False)
        files_generated['category_insufficient'] = path
        print(f"  10_categories_insufficient_in_catalog.csv")
    
    # 11. Merchant Minimum Violations (cleaned)
    if 'constraint_results' in data_dict:
        df = data_dict['constraint_results']['merchant_violations'].copy()
        df_clean = clean_constraint_output(df, 'merchant')
        path = output_dir / "11_merchant_minimum_violations.csv"
        df_clean.to_csv(path, index=False)
        files_generated['merchant_violations'] = path
        print(f"  11_merchant_minimum_violations.csv")
    
    # 12. Merchants Insufficient in Catalog (cleaned)
    if 'constraint_results' in data_dict:
        df = data_dict['constraint_results']['merchant_insufficient'].copy()
        df_clean = clean_constraint_output(df, 'merchant')
        path = output_dir / "12_merchants_insufficient_in_catalog.csv"
        df_clean.to_csv(path, index=False)
        files_generated['merchant_insufficient'] = path
        print(f"  12_merchants_insufficient_in_catalog.csv")
    
    # 13. Products Added to Meet Category Minimum (cleaned & renamed)
    if 'constraint_results' in data_dict:
        df = data_dict['constraint_results']['products_added_categories'].copy()
        df_clean = clean_products_added_output(df)
        path = output_dir / "13_products_added_to_meet_min_category.csv"
        df_clean.to_csv(path, index=False)
        files_generated['products_added_categories'] = path
        print(f"  13_products_added_to_meet_min_category.csv")
    
    # 14. Products Added to Meet Merchant Minimum (cleaned & renamed)
    if 'constraint_results' in data_dict:
        df = data_dict['constraint_results']['products_added_merchants'].copy()
        df_clean = clean_products_added_output(df)
        path = output_dir / "14_products_added_to_meet_min_merchant.csv"
        df_clean.to_csv(path, index=False)
        files_generated['products_added_merchants'] = path
        print(f"  14_products_added_to_meet_min_merchant.csv")
    
    # 15. Final Rationalization Results
    if 'final_results' in data_dict:
        path = output_dir / "15_final_rationalization_results.csv"
        data_dict['final_results'].to_csv(path, index=False)
        files_generated['final_results'] = path
        print(f"  15_final_rationalization_results.csv")
    
    # Summary Report
    summary_path = output_dir / "summary_report.txt"
    generate_summary_report(data_dict, summary_path, config)
    files_generated['summary'] = summary_path
    print(f"  summary_report.txt")
    
    # Configuration
    import json
    config_path = output_dir / "config.json"
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    files_generated['config'] = config_path
    print(f"  config.json")
    
    print(f"\nAll files generated in: {output_dir}")
    
    return files_generated


def clean_constraint_output(df, constraint_type):

    if len(df) == 0:
        return df
    
    # Define columns to keep based on constraint type
    if constraint_type == 'category':
        keep_cols = [
            'category',
            'level',
            'category_path',
            'total_in_catalog',
            'after_decisions',
            'required_minimum',
            'shortage',
            'status'
        ]
    else:  # merchant
        keep_cols = [
            'merchant',
            'total_in_catalog',
            'after_decisions',
            'required_minimum',
            'shortage',
            'status'
        ]
    
    # Filter to only existing columns
    keep_cols = [col for col in keep_cols if col in df.columns]
    
    # Remove any technical columns
    drop_cols = ['product_indices', 'has_level3_children', 'level1', 'level2', 'level3']
    for col in drop_cols:
        if col in keep_cols:
            keep_cols.remove(col)
    
    return df[keep_cols]


def clean_products_added_output(df):

    if len(df) == 0:
        return df
    
    # Define business-relevant columns
    keep_cols = [
        'product_code',
        'product_name',
        'group_type',
        'group_name',
        'order_count',
        'shop_price',
        'days_listed',
        'reason'
    ]
    
    # Remove technical columns if they exist
    drop_cols = [
        'maintain_min_score',
        'retention_score',
        'product_index',
        'product_indices',
        'index',
        'normalized_performance',
        'performance_threshold',
        'price_tier',
        'score',
        'level'  # Technical hierarchy level indicator
    ]
    
    # Filter to only existing columns to keep
    available_keep_cols = [col for col in keep_cols if col in df.columns]
    
    # If we have the specific columns we want, use them
    if available_keep_cols:
        return df[available_keep_cols]
    else:
        # Fallback: drop technical columns
        df_clean = df.copy()
        for col in drop_cols:
            if col in df_clean.columns:
                df_clean = df_clean.drop(columns=[col])
        return df_clean


def generate_summary_report(data_dict, output_path, config):
    """Generate text summary report"""
    
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    # Gather statistics
    total_products = len(data_dict.get('calculated_data', {}).get('program', []))
    
    rule_labels = data_dict.get('rule_labels', pd.DataFrame())
    retain_rule = (rule_labels['rule_label'] == 'RETAIN').sum() if len(rule_labels) > 0 else 0
    remove_rule = (rule_labels['rule_label'] == 'REMOVE').sum() if len(rule_labels) > 0 else 0
    uncertain_rule = (rule_labels['rule_label'] == 'UNCERTAIN').sum() if len(rule_labels) > 0 else 0
    
    xgb_metrics = data_dict.get('xgboost_result', {}).get('metrics', {}) if 'xgboost_result' in data_dict else {}
    
    final_results = data_dict.get('final_results', pd.DataFrame())
    final_retain = (final_results['final_decision'] == 'RETAIN').sum() if len(final_results) > 0 else 0
    final_remove = (final_results['final_decision'] == 'REMOVE').sum() if len(final_results) > 0 else 0
    
    constraint_results = data_dict.get('constraint_results', {})
    
    report = f"""
{'='*60}
PRODUCT RATIONALIZATION SUMMARY REPORT
{'='*60}
Generated: {timestamp}

DATA SUMMARY
{'='*60}
Total Products Analyzed: {total_products}

RULE-BASED CLASSIFICATION
{'='*60}
RETAIN:    {retain_rule:5d} ({retain_rule/total_products*100 if total_products > 0 else 0:.1f}%)
REMOVE:    {remove_rule:5d} ({remove_rule/total_products*100 if total_products > 0 else 0:.1f}%)
UNCERTAIN: {uncertain_rule:5d} ({uncertain_rule/total_products*100 if total_products > 0 else 0:.1f}%)

FINAL DECISIONS (After ML & Constraints)
{'='*60}
RETAIN: {final_retain:5d} ({final_retain/total_products*100 if total_products > 0 else 0:.1f}%)
REMOVE: {final_remove:5d} ({final_remove/total_products*100 if total_products > 0 else 0:.1f}%)

CONSTRAINT ADJUSTMENTS
{'='*60}
Category Violations:      {len(constraint_results.get('category_violations', []))}
Categories Insufficient:  {len(constraint_results.get('category_insufficient', []))}
Products Added (Cat):     {len(constraint_results.get('products_added_categories', []))}

Merchant Violations:      {len(constraint_results.get('merchant_violations', []))}
Merchants Insufficient:   {len(constraint_results.get('merchant_insufficient', []))}
Products Added (Merch):   {len(constraint_results.get('products_added_merchants', []))}

CONFIGURATION USED
{'='*60}
Pareto Threshold: {config.get('pareto_threshold_program', 0)}%
Category Minimums:
  Level 1: {config.get('category_minimums', {}).get('level_1', 0)}
  Level 2: {config.get('category_minimums', {}).get('level_2', 0)}
  Level 3: {config.get('category_minimums', {}).get('level_3', 0)}
Merchant Minimum: {config.get('merchant_minimum', 0)}

KEY OUTPUTS FOR REVIEW
{'='*60}
1. 01_calculated_fields.csv - All formula calculations
2. 07_final_combined_predictions.csv - ML + Rule decisions
3. 15_final_rationalization_results.csv - FINAL DECISIONS (Use This!)
4. 09-14 files - Constraint violations and adjustments

{'='*60}
END OF REPORT
{'='*60}
"""
    
    with open(output_path, 'w') as f:
        f.write(report)