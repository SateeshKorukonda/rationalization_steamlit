import pandas as pd
import numpy as np
from config import BUSINESS_CONFIG


def categorize_listing_date(days):
    """Categorize product age by listing days"""
    if pd.isna(days):
        return "unknown"
    
    thresholds = BUSINESS_CONFIG['listing_date_thresholds']
    
    if days <= thresholds['very_new']:
        return "Less than 3 mths"
    elif days <= thresholds['new']:
        return "Between 3 and 6 mths"
    elif days <= thresholds['mature']:
        return "Between 6 and 12 mths"
    else:
        return "12mths+"


def categorize_pace_sold(orders):
    """Categorize sales velocity by order count"""
    if pd.isna(orders):
        return "unknown"
    
    thresholds = BUSINESS_CONFIG['pace_sold_thresholds']
    
    if orders == 0:
        return "zero"
    elif orders <= thresholds['low']:
        return "less than 3"
    elif orders <= thresholds['medium']:
        return "less than 6"
    else:
        return "6 or more"


def calculate_price_thresholds(transaction_data):
    """
    Calculate price category thresholds from LOY transaction data
    Based on cumulative GMV contribution percentiles
    """
    if transaction_data is None or 'gmv' not in transaction_data.columns:
        print("  Using default price thresholds")
        return {
            'good_max': 50,
            'better_max': 100,
            'best_max': 200,
            'halo_min': 200
        }
    
    # Remove nulls and sort by GMV
    valid_gmv = transaction_data['gmv'].dropna()
    
    if len(valid_gmv) == 0:
        print("  No valid GMV data, using defaults")
        return {
            'good_max': 50,
            'better_max': 100,
            'best_max': 200,
            'halo_min': 200
        }
    
    percentiles = BUSINESS_CONFIG['price_class_percentiles']
    
    thresholds = {
        'good_max': valid_gmv.quantile(percentiles['good'] / 100),
        'better_max': valid_gmv.quantile(percentiles['better'] / 100),
        'best_max': valid_gmv.quantile(percentiles['best'] / 100),
        'halo_min': valid_gmv.quantile(percentiles['best'] / 100)
    }
    
    print(" Price category thresholds calculated:")
    print(f"    Good:   CHF 0 - {thresholds['good_max']:.2f}")
    print(f"    Better: CHF {thresholds['good_max']:.2f} - {thresholds['better_max']:.2f}")
    print(f"    Best:   CHF {thresholds['better_max']:.2f} - {thresholds['best_max']:.2f}")
    print(f"    Halo:   CHF {thresholds['halo_min']:.2f}+")
    
    return thresholds


def assign_price_category(price, thresholds):
    """Assign price category based on thresholds"""
    if pd.isna(price):
        return 'unknown'
    
    if price <= thresholds['good_max']:
        return 'good'
    elif price <= thresholds['better_max']:
        return 'better'
    elif price <= thresholds['best_max']:
        return 'best'
    else:
        return 'halo'


def calculate_program_formulas(df):
    """
    Calculate all Excel formulas for Program View
    Corresponds to columns AG-BD in original Excel
    """
    df = df.copy()
    
    print("  Calculating Program View formulas...")
    
    # Column AG: GR Contribution %
    if 'gross_profit' in df.columns:
        total_gp = df['gross_profit'].sum()
        if total_gp > 0:
            if 'gr_contribution_percentage' not in df.columns:
                df['gr_contribution_percentage'] = df['gross_profit'] / total_gp
            
            # Column AH: Cumulative GR Contribution %
            df = df.sort_values('gross_profit', ascending=False)
            if 'cumulative_gr_contribution' not in df.columns:
                df['cumulative_gr_contribution'] = df['gr_contribution_percentage'].cumsum()
            
            # Column AI: Market Scope (Pareto vs In Scope)
            pareto_threshold = BUSINESS_CONFIG['pareto_threshold_program'] / 100
            if 'market_scope' not in df.columns:
                df['market_scope'] = df['cumulative_gr_contribution'].apply(
                    lambda x: 'Pareto' if x < pareto_threshold else 'In Scope'
                )
    
    # Column BB: Transacting
    if 'order_count' in df.columns:
        if 'transacting' not in df.columns:
            df['transacting'] = df['order_count'].apply(lambda x: 'Yes' if x >= 1 else 'No')
        
        # Column BD: Pace Sold
        if 'pace_sold_category' not in df.columns:
            df['pace_sold_category'] = df['order_count'].apply(categorize_pace_sold)
    
    # Column BC: Listed Date Category
    if 'days_listed' in df.columns:
        if 'listed_date_category' not in df.columns:
            df['listed_date_category'] = df['days_listed'].apply(categorize_listing_date)
    
    # Calculate shipping cost percentage
    if 'shop_price' in df.columns and 'shipping_cost' in df.columns:
        if 'shipping_cost_percentage' not in df.columns:
            df['shipping_cost_percentage'] = df['shipping_cost'] / df['shop_price'].replace(0, np.nan)
    
    print(" Program View formulas calculated")
    return df


def calculate_market_formulas(df, market_name):
    """
    Calculate all Excel formulas for Market View
    Corresponds to columns V-AK in original Excel
    """
    df = df.copy()
    
    print(f"  Calculating Market View formulas for {market_name}...")
    
    # Column V: GR Contribution % (at market level)
    if 'gross_profit' in df.columns:
        total_gp = df['gross_profit'].sum()
        if total_gp > 0:
            if 'gr_contribution_percentage' not in df.columns:
                df['gr_contribution_percentage'] = df['gross_profit'] / total_gp
            
            # Column W: Cumulative GR Contribution %
            df = df.sort_values('gross_profit', ascending=False)
            if 'cumulative_gr_contribution' not in df.columns:
                df['cumulative_gr_contribution'] = df['gr_contribution_percentage'].cumsum()
            
            # Column X: Market Scope
            pareto_threshold = BUSINESS_CONFIG['pareto_threshold_market'] / 100
            if 'market_scope' not in df.columns:
                df['market_scope'] = df['cumulative_gr_contribution'].apply(
                    lambda x: 'Pareto' if x < pareto_threshold else 'In Scope'
                )
    
    # Column AG: Pace Sold
    if 'order_count' in df.columns and 'pace_sold_category' not in df.columns:
        df['pace_sold_category'] = df['order_count'].apply(categorize_pace_sold)
    
    # Column AJ: Shipping Cost Percentage
    if 'shop_price' in df.columns and 'shipping_cost' in df.columns:
        if 'shipping_cost_percentage' not in df.columns:
            df['shipping_cost_percentage'] = df['shipping_cost'] / df['shop_price'].replace(0, np.nan)
    
    print(f" Market View formulas calculated for {market_name}")
    return df


def calculate_all_formulas(program_data, market_data_dict, transaction_data):
    """
    Calculate all Excel formulas for all sheets
    
    Returns:
        dict with keys: 'program', 'markets', 'price_thresholds'
    """
    print("\nCalculating Excel Formulas")
    print("=" * 50)
    
    # Calculate price thresholds from transactions first
    price_thresholds = calculate_price_thresholds(transaction_data)
    
    # Process Program View
    program_processed = calculate_program_formulas(program_data)
    
    # Add price categories to program data
    if 'shop_price' in program_processed.columns:
        if 'price_category' not in program_processed.columns:
            program_processed['price_category'] = program_processed['shop_price'].apply(
                lambda x: assign_price_category(x, price_thresholds)
            )
    
    # Process Market Views
    market_processed = {}
    for market_name, market_df in market_data_dict.items():
        market_processed[market_name] = calculate_market_formulas(market_df, market_name)
        
        # Add price categories to market data
        if 'shop_price' in market_processed[market_name].columns:
            if 'price_category' not in market_processed[market_name].columns:
                market_processed[market_name]['price_category'] = market_processed[market_name]['shop_price'].apply(
                    lambda x: assign_price_category(x, price_thresholds)
                )
    
    print("\n All formulas calculated successfully")
    
    return {
        'program': program_processed,
        'markets': market_processed,
        'price_thresholds': price_thresholds
    }