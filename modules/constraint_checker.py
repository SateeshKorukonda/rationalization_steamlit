"""
Hierarchical Constraint Checker Module
Checks and enforces category/merchant minimums 
"""

import pandas as pd
import numpy as np


def build_category_hierarchy_tree(df):
    
    print("\nBuilding Category Hierarchy Tree")
    print("="*50)
    
    tree = {}
    
    for idx, row in df.iterrows():
        level1 = row.get('platform_category_1')
        level2 = row.get('platform_category_2')
        level3 = row.get('platform_category_3')
        
        # Skip if no category information
        if pd.isna(level1):
            continue
        
        level1 = str(level1).strip()
        
        # Initialize Level 1
        if level1 not in tree:
            tree[level1] = {'products': [], 'children': {}}
        tree[level1]['products'].append(idx)
        
        # Add Level 2 if exists
        if pd.notna(level2):
            level2 = str(level2).strip()
            if level2 not in tree[level1]['children']:
                tree[level1]['children'][level2] = {'products': [], 'children': {}}
            tree[level1]['children'][level2]['products'].append(idx)
            
            # Add Level 3 if exists
            if pd.notna(level3):
                level3 = str(level3).strip()
                if level3 not in tree[level1]['children'][level2]['children']:
                    tree[level1]['children'][level2]['children'][level3] = {'products': []}
                tree[level1]['children'][level2]['children'][level3]['products'].append(idx)
    
    # Print tree statistics
    print(f"  Level 1 categories: {len(tree)}")
    total_level2 = sum(len(v['children']) for v in tree.values())
    print(f"  Level 2 categories: {total_level2}")
    total_level3 = sum(
        len(l2['children']) 
        for l1 in tree.values() 
        for l2 in l1['children'].values()
    )
    print(f"  Level 3 categories: {total_level3}")
    print(f"  Total category paths: {len(tree) + total_level2 + total_level3}")
    
    return tree


def calculate_retention_score(product_row):

    score = 0.0
    
    # Gross profit contribution (most important)
    score += product_row.get('gross_profit', 0) * 100
    
    # ML probability (if available)
    ml_prob = product_row.get('ml_probability')
    if pd.notna(ml_prob):
        score += ml_prob * 50
    
    # Recent orders
    order_count = product_row.get('order_count', 0)
    score += order_count * 5
    
    # Lower shipping cost percentage is better
    shipping_pct = product_row.get('shipping_cost_percentage', 0)
    score -= shipping_pct * 10
    
    # Recently listed products
    days_listed = product_row.get('days_listed', 365)
    if days_listed < 90:
        score += 10
    
    # Higher margin
    margin = product_row.get('margin_percent', 0)
    score += margin * 2
    
    return score


def check_level3_constraints(tree, df, config):

    violations = []
    
    for level1_name, level1_data in tree.items():
        for level2_name, level2_data in level1_data['children'].items():
            for level3_name, level3_data in level2_data['children'].items():
                
                level3_products = level3_data['products']
                level3_retained = sum(
                    1 for idx in level3_products 
                    if df.loc[idx, 'final_decision'] == 'RETAIN'
                )
                
                min_required = config['category_minimums']['level_3']
                
                if level3_retained < min_required:
                    violations.append({
                        'level': 3,
                        'category': level3_name,
                        'level1': level1_name,
                        'level2': level2_name,
                        'level3': level3_name,
                        'category_path': f"{level1_name} > {level2_name} > {level3_name}",
                        'total_in_catalog': len(level3_products),
                        'after_decisions': level3_retained,
                        'required_minimum': min_required,
                        'shortage': min_required - level3_retained,
                        'status': 'Violation - Needs Products Added',
                        'product_indices': level3_products
                    })
    
    return violations


def check_level2_constraints(tree, df, config):

    violations = []
    
    for level1_name, level1_data in tree.items():
        for level2_name, level2_data in level1_data['children'].items():
            
            # All products under this Level 2 (includes all Level 3s)
            level2_all_products = level2_data['products']
            level2_retained = sum(
                1 for idx in level2_all_products 
                if df.loc[idx, 'final_decision'] == 'RETAIN'
            )
            
            min_required = config['category_minimums']['level_2']
            
            if level2_retained < min_required:
                violations.append({
                    'level': 2,
                    'category': level2_name,
                    'level1': level1_name,
                    'level2': level2_name,
                    'category_path': f"{level1_name} > {level2_name}",
                    'total_in_catalog': len(level2_all_products),
                    'after_decisions': level2_retained,
                    'required_minimum': min_required,
                    'shortage': min_required - level2_retained,
                    'status': 'Violation - Needs Products Added',
                    'has_level3_children': len(level2_data['children']) > 0,
                    'product_indices': level2_all_products
                })
    
    return violations


def check_level1_constraints(tree, df, config):

    violations = []
    
    for level1_name, level1_data in tree.items():
        
        # All products under this Level 1
        level1_all_products = level1_data['products']
        level1_retained = sum(
            1 for idx in level1_all_products 
            if df.loc[idx, 'final_decision'] == 'RETAIN'
        )
        
        min_required = config['category_minimums']['level_1']
        
        if level1_retained < min_required:
            violations.append({
                'level': 1,
                'category': level1_name,
                'level1': level1_name,
                'category_path': level1_name,
                'total_in_catalog': len(level1_all_products),
                'after_decisions': level1_retained,
                'required_minimum': min_required,
                'shortage': min_required - level1_retained,
                'status': 'Violation - Needs Products Added',
                'product_indices': level1_all_products
            })
    
    return violations


def add_products_for_category_violations(violations, df):

    products_to_add = []
    
    for violation in violations:
        shortage = violation['shortage']
        candidate_indices = violation['product_indices']
        
        # Filter to REMOVE decisions only
        candidates_removed = [
            idx for idx in candidate_indices 
            if df.loc[idx, 'final_decision'] == 'REMOVE'
        ]
        
        if len(candidates_removed) == 0:
            print(f"  ⚠️  No REMOVE products available in {violation['category_path']}")
            continue
        
        # Score each candidate
        scored_candidates = []
        for idx in candidates_removed:
            score = calculate_retention_score(df.loc[idx])
            scored_candidates.append((idx, score))
        
        # Sort by score (highest first) and take top N
        scored_candidates.sort(key=lambda x: x[1], reverse=True)
        
        # Add shortage amount (or all available if less than shortage)
        num_to_add = min(shortage, len(scored_candidates))
        for i in range(num_to_add):
            idx, score = scored_candidates[i]
            products_to_add.append({
                'product_index': idx,
                'product_code': df.loc[idx, 'product_code'],
                'product_name': df.loc[idx].get('product_name', ''),
                'group_type': 'category',
                'group_name': violation['category_path'],
                'level': violation['level'],
                'order_count': df.loc[idx].get('order_count', 0),
                'shop_price': df.loc[idx].get('shop_price', 0),
                'days_listed': df.loc[idx].get('days_listed', 0),
                'retention_score': score,
                'reason': f"Added to satisfy {violation['category_path']} (Level {violation['level']}) minimum"
            })
    
    return products_to_add


def check_merchant_constraints(df, config):
    """
    Check merchant minimum requirements
    """
    print("\nChecking Merchant Constraints")
    print("="*50)
    
    if 'merchant' not in df.columns:
        print("  No merchant column found, skipping")
        return {
            'violations': [],
            'insufficient': [],
            'compliant': []
        }
    
    min_required = config['merchant_minimum']
    
    violations = []
    insufficient = []
    compliant = []
    
    merchant_groups = df.groupby('merchant')
    
    for merchant, group in merchant_groups:
        if pd.isna(merchant):
            continue
            
        total_products = len(group)
        retained = (group['final_decision'] == 'RETAIN').sum()
        
        if retained < min_required:
            if total_products < min_required:
                # Not enough products in catalog to meet minimum
                insufficient.append({
                    'merchant': merchant,
                    'total_in_catalog': total_products,
                    'after_decisions': retained,
                    'required_minimum': min_required,
                    'shortage': min_required - retained,
                    'status': 'CRITICAL - Insufficient Stock'
                })
            else:
                # Violation - enough products but too many removed
                violations.append({
                    'merchant': merchant,
                    'total_in_catalog': total_products,
                    'after_decisions': retained,
                    'required_minimum': min_required,
                    'shortage': min_required - retained,
                    'status': 'Violation - Needs Products Added',
                    'product_indices': group.index.tolist()
                })
        else:
            compliant.append({
                'merchant': merchant,
                'total_in_catalog': total_products,
                'after_decisions': retained,
                'required_minimum': min_required,
                'status': 'Compliant'
            })
    
    print(f"  Compliant: {len(compliant)} merchants")
    print(f"  Violations: {len(violations)} merchants")
    print(f"  Insufficient: {len(insufficient)} merchants")
    
    return {
        'violations': violations,
        'insufficient': insufficient,
        'compliant': compliant
    }


def add_products_for_merchant_violations(violations, df):

    products_to_add = []
    
    for violation in violations:
        shortage = violation['shortage']
        merchant = violation['merchant']
        candidate_indices = violation['product_indices']
        
        # Only candidates currently marked REMOVE
        candidates_removed = [
            idx for idx in candidate_indices 
            if df.loc[idx, 'final_decision'] == 'REMOVE'
        ]
        
        if len(candidates_removed) == 0:
            print(f"  No REMOVE products available for merchant {merchant}")
            continue
        
        # Score each candidate
        scored_candidates = []
        for idx in candidates_removed:
            score = calculate_retention_score(df.loc[idx])
            scored_candidates.append((idx, score))
        
        scored_candidates.sort(key=lambda x: x[1], reverse=True)
        
        num_to_add = min(shortage, len(scored_candidates))
        for i in range(num_to_add):
            idx, score = scored_candidates[i]
            products_to_add.append({
                'product_index': idx,
                'product_code': df.loc[idx, 'product_code'],
                'product_name': df.loc[idx].get('product_name', ''),
                'group_type': 'merchant',
                'group_name': merchant,
                'order_count': df.loc[idx].get('order_count', 0),
                'shop_price': df.loc[idx].get('shop_price', 0),
                'days_listed': df.loc[idx].get('days_listed', 0),
                'retention_score': score,
                'reason': f"Added to satisfy merchant minimum for {merchant}"
            })
    
    return products_to_add


def check_and_enforce_constraints(df, config):

    print("\n" + "="*60)
    print("CHECKING AND ENFORCING CONSTRAINTS (BOTTOM-UP)")
    print("="*60)
    
    df = df.copy()
    
    # Build category hierarchy tree
    tree = build_category_hierarchy_tree(df)
    
    # BOTTOM-UP: Check Level 3 first
    print("\nChecking Level 3 (Leaf) Category Constraints")
    print("="*50)
    level3_violations = check_level3_constraints(tree, df, config)
    print(f"  Violations: {len(level3_violations)} categories")
    
    level3_additions = []
    if level3_violations:
        print(f"  Adding products back for {len(level3_violations)} Level 3 violations...")
        level3_additions = add_products_for_category_violations(level3_violations, df)
        
        # Update decisions for added products
        for item in level3_additions:
            idx = item['product_index']
            df.loc[idx, 'final_decision'] = 'RETAIN'
            df.loc[idx, 'decision_source'] = 'Constraint (Level 3 minimum)'
        
        print(f"  Added {len(level3_additions)} products for Level 3 categories")
    
    # Check Level 2 (after Level 3 additions cascade up)
    print("\nChecking Level 2 (Mid-Level) Category Constraints")
    print("="*50)
    level2_violations = check_level2_constraints(tree, df, config)
    print(f"  Violations: {len(level2_violations)} categories")
    
    level2_additions = []
    if level2_violations:
        print(f"  Adding products back for {len(level2_violations)} Level 2 violations...")
        level2_additions = add_products_for_category_violations(level2_violations, df)
        
        for item in level2_additions:
            idx = item['product_index']
            df.loc[idx, 'final_decision'] = 'RETAIN'
            df.loc[idx, 'decision_source'] = 'Constraint (Level 2 minimum)'
        
        print(f"  Added {len(level2_additions)} products for Level 2 categories")
    
    # Check Level 1 (after Level 2 and Level 3 additions cascade up)
    print("\nChecking Level 1 (Top-Level) Category Constraints")
    print("="*50)
    level1_violations = check_level1_constraints(tree, df, config)
    print(f"  Violations: {len(level1_violations)} categories")
    
    level1_additions = []
    if level1_violations:
        print(f"  Adding products back for {len(level1_violations)} Level 1 violations...")
        level1_additions = add_products_for_category_violations(level1_violations, df)
        
        for item in level1_additions:
            idx = item['product_index']
            df.loc[idx, 'final_decision'] = 'RETAIN'
            df.loc[idx, 'decision_source'] = 'Constraint (Level 1 minimum)'
        
        print(f"  Added {len(level1_additions)} products for Level 1 categories")
    
    # Check remaining violations after all additions
    print("\nRechecking All Levels After Additions")
    print("="*50)
    final_level3_violations = check_level3_constraints(tree, df, config)
    final_level2_violations = check_level2_constraints(tree, df, config)
    final_level1_violations = check_level1_constraints(tree, df, config)
    
    print(f"  Remaining Level 3 violations: {len(final_level3_violations)}")
    print(f"  Remaining Level 2 violations: {len(final_level2_violations)}")
    print(f"  Remaining Level 1 violations: {len(final_level1_violations)}")
    
    # Check merchant constraints
    merchant_results = check_merchant_constraints(df, config)
    
    # Add products for merchant violations
    merchant_additions = []
    if merchant_results['violations']:
        print(f"\n  Adding products back for {len(merchant_results['violations'])} merchant violations...")
        merchant_additions = add_products_for_merchant_violations(merchant_results['violations'], df)
        
        for item in merchant_additions:
            idx = item['product_index']
            df.loc[idx, 'final_decision'] = 'RETAIN'
            df.loc[idx, 'decision_source'] = 'Constraint (Merchant minimum)'
        
        print(f"  Added {len(merchant_additions)} products for merchants")
    
    # Compile results
    all_category_violations = level3_violations + level2_violations + level1_violations
    all_category_additions = level3_additions + level2_additions + level1_additions
    
    # Calculate categories that don't have enough products in catalog
    insufficient_categories = []
    for violation in (final_level3_violations + final_level2_violations + final_level1_violations):
        if violation['total_in_catalog'] < violation['required_minimum']:
            insufficient_categories.append({
                **violation,
                'status': 'CRITICAL - Insufficient Stock'
            })
    
    # Format violations and insufficient for output
    category_violations_output = []
    for v in all_category_violations:
        category_violations_output.append({
            'category': v['category'],
            'level': v['level'],
            'category_path': v['category_path'],
            'total_in_catalog': v['total_in_catalog'],
            'after_decisions': v['after_decisions'],
            'required_minimum': v['required_minimum'],
            'shortage': v['shortage'],
            'status': v['status']
        })
    
    category_insufficient_output = []
    for v in insufficient_categories:
        category_insufficient_output.append({
            'category': v['category'],
            'level': v['level'],
            'category_path': v['category_path'],
            'total_in_catalog': v['total_in_catalog'],
            'after_decisions': v['after_decisions'],
            'required_minimum': v['required_minimum'],
            'shortage': v['shortage'],
            'status': v['status']
        })
    
    print(f"\n  Summary:")
    print(f"    Total category violations addressed: {len(all_category_violations)}")
    print(f"    Total products added for categories: {len(all_category_additions)}")
    print(f"    Categories insufficient in catalog: {len(insufficient_categories)}")
    print(f"    Total merchant violations addressed: {len(merchant_results['violations'])}")
    print(f"    Total products added for merchants: {len(merchant_additions)}")
    
    return {
        'updated_df': df,
        'category_tree': tree,
        'category_violations': pd.DataFrame(category_violations_output),
        'category_insufficient': pd.DataFrame(category_insufficient_output),
        'products_added_categories': pd.DataFrame(all_category_additions),
        'merchant_violations': pd.DataFrame(merchant_results['violations']),
        'merchant_insufficient': pd.DataFrame(merchant_results['insufficient']),
        'products_added_merchants': pd.DataFrame(merchant_additions)
    }