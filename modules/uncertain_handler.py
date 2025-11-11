import pandas as pd
import numpy as np
from config import BUSINESS_CONFIG


def calculate_category_benchmarks(df):
    if 'platform_category_1' not in df.columns or 'order_count' not in df.columns:
        return {}
    
    benchmarks = {}
    
    for category in df['platform_category_1'].dropna().unique():
        category_products = df[df['platform_category_1'] == category]
        
        if len(category_products) == 0:
            continue
        
        # Calculate average order rate per month
        total_orders = category_products['order_count'].sum()
        total_months = (category_products['days_listed'].fillna(365) / 30).sum()
        
        if total_months > 0:
            avg_order_rate = total_orders / total_months
        else:
            avg_order_rate = 0
        
        # Calculate price percentiles for tier classification
        price_25th = category_products['shop_price'].quantile(0.25)
        price_75th = category_products['shop_price'].quantile(0.75)
        
        benchmarks[category] = {
            'avg_order_rate_per_month': avg_order_rate,
            'price_25th': price_25th,
            'price_75th': price_75th,
            'total_products': len(category_products)
        }
    
    return benchmarks


def handle_check_qty_sold_cases(df, category_benchmarks):
    results = []
    
    for idx, row in df.iterrows():
        orders = row.get('order_count', 0)
        days_listed = max(row.get('days_listed', 365), 1)
        shop_price = row.get('shop_price', 0)
        category = row.get('platform_category_1', 'General')
        
        # Calculate order rate per month
        months_listed = days_listed / 30
        order_rate_per_month = orders / months_listed
        
        # Get category benchmark
        if category in category_benchmarks:
            benchmark = category_benchmarks[category]
            category_avg_order_rate = benchmark['avg_order_rate_per_month']
            price_25th = benchmark['price_25th']
            price_75th = benchmark['price_75th']
        else:
            # Fallback: use overall average
            category_avg_order_rate = df['order_count'].sum() / (df['days_listed'].fillna(365).sum() / 30)
            price_25th = df['shop_price'].quantile(0.25)
            price_75th = df['shop_price'].quantile(0.75)
        
        # Normalize performance
        if category_avg_order_rate > 0:
            normalized_performance = order_rate_per_month / category_avg_order_rate
        else:
            normalized_performance = 0
        
        # Determine price tier and threshold
        if shop_price >= price_75th:
            # High price tier - lower threshold acceptable
            performance_threshold = 0.30
            tier = 'high'
        elif shop_price <= price_25th:
            # Low price tier - should meet category average
            performance_threshold = 1.0
            tier = 'low'
        else:
            # Mid price tier
            performance_threshold = 0.60
            tier = 'mid'
        
        # Make decision
        if normalized_performance >= performance_threshold:
            label = 'RETAIN'
            reason = f'{tier.capitalize()}-price tier: order rate {normalized_performance:.2f}x category avg (threshold: {performance_threshold:.2f}x)'
        else:
            label = 'REMOVE'
            reason = f'{tier.capitalize()}-price tier: order rate {normalized_performance:.2f}x category avg, below {performance_threshold:.2f}x threshold'
        
        results.append({
            'index': idx,
            'resolved_label': label,
            'reason': reason,
            'normalized_performance': normalized_performance,
            'performance_threshold': performance_threshold,
            'price_tier': tier
        })
    
    return pd.DataFrame(results)


def handle_other_uncertain_cases(df):
    results = []
    
    for idx, row in df.iterrows():
        # Get signals
        gr_contribution = row.get('gr_contribution_percentage', 0)
        orders = row.get('order_count', 0)
        days_listed = row.get('days_listed', 365)
        transacting = row.get('transacting', 'No')
        gross_profit = row.get('gross_profit', 0)
        
        # Calculate median for comparison
        median_profit = df['gross_profit'].median()
        
        score = 0
        reasons = []
        
        # Signal 1: Gross profit contribution (0-3 points)
        if gr_contribution >= 0.01:  # Top 1%
            score += 3
            reasons.append('High GR contribution (>1%)')
        elif gr_contribution >= 0.005:  # Top 0.5%
            score += 2
            reasons.append('Medium GR contribution (>0.5%)')
        elif gr_contribution >= 0.001:  # Top 0.1%
            score += 1
            reasons.append('Low GR contribution (>0.1%)')
        else:
            reasons.append('Minimal GR contribution (<0.1%)')
        
        # Signal 2: Transaction activity (0-3 points)
        if transacting == 'Yes':
            if days_listed < 90:
                score += 3
                reasons.append('New product with sales')
            elif days_listed < 180:
                score += 2
                reasons.append('Recent product with sales')
            else:
                score += 1
                reasons.append('Has sales history')
        else:
            if days_listed < 90:
                score += 1
                reasons.append('New product (evaluation period)')
            else:
                reasons.append('No sales')
        
        # Signal 3: Profitability (0-2 points)
        if gross_profit > 0:
            if gross_profit > median_profit:
                score += 2
                reasons.append('Above median profit')
            else:
                score += 1
                reasons.append('Profitable')
        else:
            reasons.append('Unprofitable')
        
        # Signal 4: Age penalty
        if days_listed > 365 and orders == 0:
            score -= 2
            reasons.append('Old product with no traction')
        
        # Final decision
        if score >= 5:
            label = 'RETAIN'
        elif score <= 2:
            label = 'REMOVE'
        else:
            label = 'UNCERTAIN'  # Still needs manual review
        
        results.append({
            'index': idx,
            'resolved_label': label,
            'score': score,
            'reason': '; '.join(reasons)
        })
    
    return pd.DataFrame(results)


def resolve_uncertain_labels(program_data, rule_labels):
    """
    Main function to resolve UNCERTAIN labels
    Must be called AFTER feature engineering
    
    Returns:
        Updated rule_labels DataFrame with resolved labels
    """
    print("\nResolving Uncertain Labels")
    print("=" * 50)
    
    uncertain_products = rule_labels[rule_labels['rule_label'] == 'UNCERTAIN'].copy()
    
    if len(uncertain_products) == 0:
        print("No uncertain products to resolve")
        return rule_labels
    
    print(f"Found {len(uncertain_products)} uncertain products ({len(uncertain_products)/len(rule_labels)*100:.1f}%)")
    
    # Calculate category benchmarks
    category_benchmarks = calculate_category_benchmarks(program_data)
    print(f"  Category benchmarks calculated for {len(category_benchmarks)} categories")
    
    # Identify "Check QTY Sold" cases
    check_qty_indices = []
    other_uncertain_indices = []
    
    for idx in uncertain_products.index:
        product_id = uncertain_products.loc[idx, 'product_id']
        product_row = program_data[program_data['product_code'] == product_id]
        
        if len(product_row) > 0:
            market_vs_program = product_row.iloc[0].get('market_vs_program', None)
            decision_factors = uncertain_products.loc[idx, 'decision_factors']
            
            if market_vs_program == 'Check QTY Sold' or 'mismatch' in decision_factors.lower():
                check_qty_indices.append(product_id)
            else:
                other_uncertain_indices.append(product_id)
    
    resolved_labels = []
    
    # Handle "Check QTY Sold" cases
    if len(check_qty_indices) > 0:
        print(f"\n  Resolving {len(check_qty_indices)} 'Check QTY Sold' cases...")
        check_qty_data = program_data[program_data['product_code'].isin(check_qty_indices)]
        check_qty_resolved = handle_check_qty_sold_cases(check_qty_data, category_benchmarks)
        
        for _, resolved_row in check_qty_resolved.iterrows():
            idx = resolved_row['index']
            product_code = program_data.loc[idx, 'product_code']
            resolved_labels.append({
                'product_id': product_code,
                'resolved_label': resolved_row['resolved_label'],
                'resolution_reason': resolved_row['reason']
            })
    
    # Handle other uncertain cases
    if len(other_uncertain_indices) > 0:
        print(f"  Resolving {len(other_uncertain_indices)} other uncertain cases...")
        other_data = program_data[program_data['product_code'].isin(other_uncertain_indices)]
        other_resolved = handle_other_uncertain_cases(other_data)
        
        for _, resolved_row in other_resolved.iterrows():
            idx = resolved_row['index']
            product_code = program_data.loc[idx, 'product_code']
            resolved_labels.append({
                'product_id': product_code,
                'resolved_label': resolved_row['resolved_label'],
                'resolution_reason': resolved_row['reason']
            })
    
    # Update rule_labels
    if resolved_labels:
        resolved_df = pd.DataFrame(resolved_labels)
        
        updated_labels = rule_labels.copy()
        
        for _, res_row in resolved_df.iterrows():
            mask = updated_labels['product_id'] == res_row['product_id']
            
            if res_row['resolved_label'] != 'UNCERTAIN':
                # Update label
                updated_labels.loc[mask, 'rule_label'] = res_row['resolved_label']
                
                # Update decision factors
                original_reason = updated_labels.loc[mask, 'decision_factors'].values[0]
                updated_labels.loc[mask, 'decision_factors'] = f"{original_reason} → RESOLVED: {res_row['resolution_reason']}"
                
                # Adjust confidence
                updated_labels.loc[mask, 'confidence'] = 0.70
        
        # Print results
        still_uncertain = (updated_labels['rule_label'] == 'UNCERTAIN').sum()
        resolved_count = len(uncertain_products) - still_uncertain
        
        print(f"\nResolved {resolved_count} uncertain labels")
        print(f"  Remaining uncertain: {still_uncertain} ({still_uncertain/len(updated_labels)*100:.1f}%)")
        
        return updated_labels
    
    return rule_labels