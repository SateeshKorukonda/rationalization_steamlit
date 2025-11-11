import sys
import pandas as pd
import pickle
import json
import numpy as np
from pathlib import Path
from datetime import datetime

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))

from config import BUSINESS_CONFIG, get_config
from modules.data_loader import load_and_map_sheets
from modules.formula_calculator import calculate_all_formulas
from modules.rule_engine import apply_business_rules
from modules.uncertain_handler import resolve_uncertain_labels
from modules.feature_engineering import create_feature_matrix
from modules.tobit_ranker import train_tobit_ranker
from modules.xgboost_classifier import prepare_training_data, train_xgboost_classifier
from modules.constraint_checker import check_and_enforce_constraints
from modules.output_generator import generate_all_outputs


def train_catalogue_model(excel_path, catalogue_name, sheet_mapping=None, output_base_dir="outputs"):
    print("="*80)
    print(f"TRAINING MODEL FOR CATALOGUE: {catalogue_name}")
    print("="*80)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = Path(output_base_dir) / f"{catalogue_name}_{timestamp}"
    model_dir = Path("models") / catalogue_name
    model_dir.mkdir(parents=True, exist_ok=True)
    
    config = get_config()
    
    data_dict = {
        'catalogue_name': catalogue_name,
        'timestamp': timestamp,
        'config': config
    }
    
    try:
        # ========== STAGE 1: LOAD DATA ==========
        print("\n" + "="*60)
        print("STAGE 1: LOADING DATA")
        print("="*60)
        
        if sheet_mapping:
            data = load_and_map_sheets(excel_path, sheet_mapping=sheet_mapping, interactive=False)
        else:
            data = load_and_map_sheets(excel_path, interactive=True)
        
        data_dict['raw_data'] = data
        
        # ========== STAGE 2: CALCULATE FORMULAS ==========
        print("\n" + "="*60)
        print("STAGE 2: CALCULATING FORMULAS")
        print("="*60)
        
        calculated_data = calculate_all_formulas(
            data['program'],
            data['markets'],
            data['transactions']
        )
        
        data_dict['calculated_data'] = calculated_data
        
        # ========== STAGE 3: APPLY RULES ==========
        print("\n" + "="*60)
        print("STAGE 3: APPLYING BUSINESS RULES")
        print("="*60)
        
        rule_labels = apply_business_rules(calculated_data['program'])
        data_dict['rule_labels'] = rule_labels
        
        # ========== STAGE 4: RESOLVE UNCERTAIN ==========
        print("\n" + "="*60)
        print("STAGE 4: RESOLVING UNCERTAIN LABELS")
        print("="*60)
        
        rule_labels = resolve_uncertain_labels(calculated_data['program'], rule_labels)
        data_dict['rule_labels'] = rule_labels
        
        # ========== STAGE 5: FEATURE ENGINEERING ==========
        print("\n" + "="*60)
        print("STAGE 5: FEATURE ENGINEERING")
        print("="*60)
        
        feature_matrix = create_feature_matrix(calculated_data['program'], rule_labels)
        data_dict['feature_matrix'] = feature_matrix
        
        # Save feature columns for inference
        feature_columns_without_tobit = [col for col in feature_matrix.columns if col != 'tobit_ranking_score']
        
        # ========== STAGE 6: TRAIN TOBIT ==========
        print("\n" + "="*60)
        print("STAGE 6: TRAINING TOBIT RANKER")
        print("="*60)
        
        target_raw = calculated_data['program']['gr_contribution_percentage'].fillna(0)
        target = target_raw.loc[feature_matrix.index]
        
        print(f"  Aligned target size: {len(target)} (matches feature matrix: {len(feature_matrix)})")
        print(f"  Target stats: mean={target.mean():.6f}, std={target.std():.6f}")
        
        # Use only the features (without tobit score)
        X_for_tobit = feature_matrix[feature_columns_without_tobit]
        tobit_result = train_tobit_ranker(X_for_tobit, target)
        data_dict['tobit_result'] = tobit_result
        
        # ========== STAGE 7: TRAIN XGBOOST ==========
        print("\n" + "="*60)
        print("STAGE 7: TRAINING XGBOOST CLASSIFIER")
        print("="*60)
        
        # Add tobit scores to feature matrix
        feature_matrix_with_tobit = feature_matrix.copy()
        feature_matrix_with_tobit['tobit_ranking_score'] = pd.Series(
            tobit_result['scores'], 
            index=feature_matrix.index
        )
        
        training_data = prepare_training_data(
            feature_matrix_with_tobit,
            rule_labels,
            pd.Series(tobit_result['scores'], index=feature_matrix.index)
        )
        data_dict['training_data'] = training_data
        
        xgboost_result = train_xgboost_classifier(
            training_data['X_train'],
            training_data['y_train'],
            training_data['X_test'],
            training_data['y_test']
        )
        data_dict['xgboost_result'] = xgboost_result
        
        # ========== STAGE 8: GENERATE PREDICTIONS (ML-FIRST) ==========
        print("\n" + "="*60)
        print("STAGE 8: GENERATING PREDICTIONS")
        print("="*60)
        
        # Get ML predictions for ALL products
        X_all = feature_matrix_with_tobit.copy()
        
        ml_pred_all = xgboost_result['model'].predict(X_all)
        ml_proba_all = xgboost_result['model'].predict_proba(X_all)[:, 1]
        
        final_predictions = []
        
        for idx, row in calculated_data['program'].iterrows():
            product_code = row['product_code']
            
            rule_row = rule_labels[rule_labels['product_id'] == product_code]
            rule_label = rule_row['rule_label'].values[0] if len(rule_row) > 0 else 'UNCERTAIN'
            
            if idx in X_all.index:
                ml_idx = list(X_all.index).index(idx)
                ml_pred = 'RETAIN' if ml_pred_all[ml_idx] == 1 else 'REMOVE'
                ml_prob = ml_proba_all[ml_idx]
            else:
                ml_pred = None
                ml_prob = None
            
            # ML-FIRST DECISION LOGIC
            if row.get('price_category') == 'halo':
                final_decision = 'RETAIN'
                source = 'Rule (HALO override)'
            elif ml_pred is not None:
                if ml_prob > 0.55:
                    final_decision = 'RETAIN'
                    source = 'ML (confident RETAIN)'
                elif ml_prob < 0.45:
                    final_decision = 'REMOVE'
                    source = 'ML (confident REMOVE)'
                else:
                    final_decision = rule_label if rule_label != 'UNCERTAIN' else ml_pred
                    source = 'Rule (ML uncertain)'
            else:
                final_decision = rule_label if rule_label != 'UNCERTAIN' else 'REMOVE'
                source = 'Rule (no ML)'
            
            final_predictions.append({
                'product_code': product_code,
                'rule_label': rule_label,
                'ml_prediction': ml_pred,
                'ml_probability': ml_prob,
                'final_decision': final_decision,
                'decision_source': source
            })
        
        final_pred_df = pd.DataFrame(final_predictions)
        final_results = calculated_data['program'].merge(final_pred_df, on='product_code', how='left')
        
        data_dict['final_predictions'] = final_pred_df
        data_dict['final_results'] = final_results
        
        # Print decision source breakdown
        print(f"\n  Decision Sources:")
        for source, count in final_pred_df['decision_source'].value_counts().items():
            pct = count / len(final_pred_df) * 100
            print(f"    {source}: {count} ({pct:.1f}%)")
        
        # ========== STAGE 9: DISAGREEMENT ANALYSIS ==========
        print("\n" + "="*60)
        print("STAGE 9: ANALYZING DISAGREEMENTS")
        print("="*60)
        
        disagreements = final_pred_df[
            (final_pred_df['rule_label'] != 'UNCERTAIN') & 
            (final_pred_df['ml_prediction'].notna()) &
            (final_pred_df['rule_label'] != final_pred_df['ml_prediction'])
        ]
        
        print(f"  Total disagreements: {len(disagreements)} ({len(disagreements)/len(final_pred_df)*100:.1f}%)")
        
        data_dict['disagreements'] = disagreements
        
        # ========== STAGE 10: CHECK CONSTRAINTS ==========
        print("\n" + "="*60)
        print("STAGE 10: CHECKING CONSTRAINTS")
        print("="*60)
        
        constraint_results = check_and_enforce_constraints(final_results, config)
        data_dict['constraint_results'] = constraint_results
        data_dict['final_results'] = constraint_results['updated_df']
        
        # ========== STAGE 11: SAVE MODELS & ARTIFACTS ==========
        print("\n" + "="*60)
        print("STAGE 11: SAVING MODELS & ARTIFACTS")
        print("="*60)
        
        # Save Tobit model artifacts
        tobit_artifacts = {
            'success': tobit_result['success'],
            'method': tobit_result['method'],
            'model': tobit_result['model']
        }
        
        with open(model_dir / 'tobit_artifacts.pkl', 'wb') as f:
            pickle.dump(tobit_artifacts, f)
        print(f"  Saved Tobit artifacts (method: {tobit_result['method']})")
        
        # Save XGBoost model
        with open(model_dir / 'xgboost_classifier.pkl', 'wb') as f:
            pickle.dump(xgboost_result['model'], f)
        print(f"  Saved XGBoost model")
        
        # Save feature columns (without tobit score - that's generated at inference)
        with open(model_dir / 'feature_columns.json', 'w') as f:
            json.dump(feature_columns_without_tobit, f)
        print(f"  Saved {len(feature_columns_without_tobit)} feature columns")
        
        # Save metrics
        metrics = {
            'catalogue': catalogue_name,
            'timestamp': timestamp,
            'total_products': len(calculated_data['program']),
            'accuracy': float(xgboost_result['metrics']['accuracy']),
            'precision': float(xgboost_result['metrics']['precision']),
            'recall': float(xgboost_result['metrics']['recall']),
            'f1': float(xgboost_result['metrics']['f1']),
            'roc_auc': float(xgboost_result['metrics']['roc_auc']),
            'tobit_success': tobit_result['success'],
            'tobit_method': tobit_result['method']
        }
        
        with open(model_dir / 'metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f"  Saved metrics")
        
        # Save training metadata
        metadata = {
            'catalogue_name': catalogue_name,
            'trained_date': timestamp,
            'n_products_trained': len(calculated_data['program']),
            'n_features': len(feature_columns_without_tobit),
            'feature_columns': feature_columns_without_tobit,
            'tobit_method': tobit_result['method'],
            'config_used': config
        }
        
        with open(model_dir / 'training_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        print(f"  Saved training metadata")
        
        # ========== STAGE 12: GENERATE OUTPUTS ==========
        print("\n" + "="*60)
        print("STAGE 12: GENERATING OUTPUT FILES")
        print("="*60)
        
        files_generated = generate_all_outputs(data_dict, output_dir, config)
        
        print("\n" + "="*80)
        print(f"TRAINING COMPLETE FOR {catalogue_name}")
        print("="*80)
        print(f"\nOutputs: {output_dir}")
        print(f"Models: {model_dir}")
        print(f"\nPerformance Metrics:")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1 Score:  {metrics['f1']:.4f}")
        print(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
        print(f"\nTobit Method: {tobit_result['method']}")
        
        return {
            'success': True,
            'metrics': metrics,
            'model_dir': str(model_dir),
            'output_dir': str(output_dir),
            'files_generated': files_generated
        }
        
    except Exception as e:
        print("\n" + "="*80)
        print(f"TRAINING FAILED FOR {catalogue_name}")
        print("="*80)
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        
        return {
            'success': False,
            'error': str(e)
        }


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python train_catalogue.py <excel_path> <catalogue_name>")
        print("Example: python train_catalogue.py data/JAL_data.xlsx JAL")
        sys.exit(1)
    
    excel_path = sys.argv[1]
    catalogue_name = sys.argv[2]
    
    
    result = train_catalogue_model(excel_path, catalogue_name)
    
    if result['success']:
        print("\nTraining completed successfully!")
    else:
        print("\nTraining failed!")
        sys.exit(1)