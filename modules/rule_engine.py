import pandas as pd
import numpy as np
from config import BUSINESS_CONFIG


def apply_business_rules(df):

    print("\nApplying Rules")
    print("=" * 50)
    
    labels = []
    
    for idx, row in df.iterrows():
        decision_factors = []
        confidence = 1.0
        label = 'UNCERTAIN'  # Default
        
        # Get key fields
        product_code = row.get('product_code', idx)
        price_category = row.get('price_category', 'unknown')
        market_scope = row.get('market_scope', 'In Scope')
        program_scope = row.get('program_scope', market_scope)  # Fallback to market if not available
        transacting = row.get('transacting', 'No')
        listed_date = row.get('listed_date_category', 'unknown')
        pace_sold = row.get('pace_sold_category', 'unknown')
        order_count = row.get('order_count', 0)
        gross_profit = row.get('gross_profit', 0)
        gr_contribution = row.get('gr_contribution_percentage', 0)
        market_vs_program = row.get('market_vs_program', None)
        
        # RULE 1: HALO Products - Always RETAIN
        if price_category == 'halo':
            label = 'RETAIN'
            decision_factors.append('HALO product - premium tier')
            confidence = 1.0
        
        # RULE 2: Pareto + Active - RETAIN
        elif market_scope == 'Pareto' and transacting == 'Yes':
            label = 'RETAIN'
            if listed_date == 'Less than 3 mths':
                decision_factors.append('Pareto + New product with sales')
                confidence = 0.95
            elif pace_sold in ['6 or more']:
                decision_factors.append('Pareto + High transaction volume')
                confidence = 0.90
            else:
                decision_factors.append('Pareto contributor with active sales')
                confidence = 0.85
        
        # RULE 3: High Contributor - RETAIN
        elif gr_contribution > 0.01:  # Top 1% contributor
            label = 'RETAIN'
            decision_factors.append('Significant gross profit contributor (>1%)')
            confidence = 0.85
        
        # RULE 4: High Volume - RETAIN
        elif order_count >= BUSINESS_CONFIG['transaction_thresholds']['high']:
            label = 'RETAIN'
            decision_factors.append(f'High transaction volume ({order_count} orders)')
            confidence = 0.80
        
        # RULE 5: New Product Protection - RETAIN
        elif listed_date == 'Less than 3 mths' and order_count > 0:
            label = 'RETAIN'
            decision_factors.append('New product with early traction')
            confidence = 0.75
        
        # RULE 6: Negative Profit - REMOVE
        elif gross_profit < 0:
            label = 'REMOVE'
            decision_factors.append('Negative gross profit')
            confidence = 0.95
        
        # RULE 7: Old Product + No Sales - REMOVE
        elif pace_sold == 'zero' and listed_date == '12mths+':
            label = 'REMOVE'
            decision_factors.append('Zero sales for 12+ months')
            confidence = 0.90
        
        # RULE 8: Low Performer Everywhere - REMOVE
        elif market_scope == 'In Scope' and program_scope == 'In Scope':
            label = 'REMOVE'
            decision_factors.append('Low performer at both market and program level')
            confidence = 0.85
        
        # RULE 9: Low Price + No Traction - REMOVE
        elif price_category == 'good' and order_count == 0 and row.get('days_listed', 0) > 180:
            label = 'REMOVE'
            decision_factors.append('Low price point with no traction after 6 months')
            confidence = 0.80
        
        # RULE 10: Minimal Impact - REMOVE
        elif gr_contribution < 0.0005 and order_count < 3:
            label = 'REMOVE'
            decision_factors.append('Minimal gross profit contribution (<0.05%) and low orders')
            confidence = 0.75
        
        # RULE 11: Market ≠ Program Scope - UNCERTAIN (Check QTY Sold)
        elif market_vs_program == 'Check QTY Sold' or (market_scope != program_scope and program_scope != market_scope):
            label = 'UNCERTAIN'
            decision_factors.append('Market and Program scope mismatch - needs quantity analysis')
            confidence = 0.50
        
        # RULE 12: Mixed Signals - UNCERTAIN
        else:
            label = 'UNCERTAIN'
            decision_factors.append('Mixed performance signals - no clear rule match')
            confidence = 0.40
        
        labels.append({
            'product_id': product_code,
            'rule_label': label,
            'confidence': confidence,
            'decision_factors': '; '.join(decision_factors),
            'applied_rules': str(list(range(1, 13)))  # All rules considered
        })
    
    result_df = pd.DataFrame(labels)
    
    # Print distribution
    print("\nRule-Based Label Distribution:")
    print(result_df['rule_label'].value_counts())
    print(f"\nAverage Confidence: {result_df['confidence'].mean():.3f}")
    
    uncertain_pct = (result_df['rule_label'] == 'UNCERTAIN').sum() / len(result_df) * 100
    print(f"Uncertain Percentage: {uncertain_pct:.1f}%")
    
    return result_df