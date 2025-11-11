import pickle
import json
from pathlib import Path
import streamlit as st


class ModelRegistry:
    
    def __init__(self, models_dir="models"):
        self.models_dir = Path(models_dir)
        self.models = {}
        self.load_all_models()
    
    def load_all_models(self):
        if not self.models_dir.exists():
            st.warning(f"Models directory not found: {self.models_dir}. Will create when training.")
            return
        
        for catalogue_dir in self.models_dir.iterdir():
            if not catalogue_dir.is_dir():
                continue
            
            catalogue_name = catalogue_dir.name
            
            try:
                # Load Tobit artifacts (new format with full model)
                tobit_path = catalogue_dir / 'tobit_artifacts.pkl'
                if tobit_path.exists():
                    with open(tobit_path, 'rb') as f:
                        tobit_artifacts = pickle.load(f)
                    print(f"  Loaded Tobit artifacts ({tobit_artifacts['method']}) for {catalogue_name}")
                else:
                    # Fallback to old format for backward compatibility
                    old_tobit_path = catalogue_dir / 'tobit_ranker.pkl'
                    if old_tobit_path.exists():
                        with open(old_tobit_path, 'rb') as f:
                            tobit_model = pickle.load(f)
                        tobit_artifacts = {
                            'success': True,
                            'method': 'tobit',
                            'model': tobit_model
                        }
                        print(f"  Loaded Tobit (old format) for {catalogue_name}")
                    else:
                        tobit_artifacts = None
                        print(f"  No Tobit artifacts for {catalogue_name}")
                
                # Load XGBoost model
                xgb_path = catalogue_dir / 'xgboost_classifier.pkl'
                if not xgb_path.exists():
                    print(f"  Skipping {catalogue_name}: No XGBoost model found")
                    continue
                
                with open(xgb_path, 'rb') as f:
                    xgb_model = pickle.load(f)
                print(f"  Loaded XGBoost for {catalogue_name}")
                
                # Load feature columns
                features_path = catalogue_dir / 'feature_columns.json'
                if features_path.exists():
                    with open(features_path, 'r') as f:
                        feature_columns = json.load(f)
                    print(f"  Loaded {len(feature_columns)} feature columns for {catalogue_name}")
                else:
                    print(f"  Warning: No feature columns file for {catalogue_name}")
                    feature_columns = []
                
                # Load metrics
                metrics_path = catalogue_dir / 'metrics.json'
                if metrics_path.exists():
                    with open(metrics_path, 'r') as f:
                        metrics = json.load(f)
                else:
                    metrics = {}
                
                # Load training metadata
                metadata_path = catalogue_dir / 'training_metadata.json'
                if metadata_path.exists():
                    with open(metadata_path, 'r') as f:
                        metadata = json.load(f)
                else:
                    metadata = {}
                
                # Store in registry
                self.models[catalogue_name] = {
                    'tobit_artifacts': tobit_artifacts,
                    'xgboost': xgb_model,
                    'feature_columns': feature_columns,
                    'metrics': metrics,
                    'metadata': metadata
                }
                
                print(f"✓ Successfully loaded models for {catalogue_name}")
                
            except Exception as e:
                print(f"✗ Failed to load {catalogue_name}: {e}")
                import traceback
                traceback.print_exc()
    
    def get_models(self, catalogue_name):
        if catalogue_name in self.models:
            return self.models[catalogue_name], catalogue_name
        elif 'DEFAULT' in self.models:
            return self.models['DEFAULT'], 'DEFAULT'
        else:
            raise ValueError(
                f"No models found for '{catalogue_name}' and no DEFAULT model available. "
                f"Available models: {list(self.models.keys())}"
            )
    
    def list_available_catalogues(self):
        """Return list of available catalogue names"""
        return [name for name in self.models.keys() if name != 'DEFAULT']
    
    def get_all_catalogues(self):
        """Return all catalogue names including DEFAULT"""
        return list(self.models.keys())
    
    def get_metrics(self, catalogue_name):
        """Get metrics for a specific catalogue"""
        if catalogue_name in self.models:
            return self.models[catalogue_name].get('metrics', {})
        return {}
    
    def get_metadata(self, catalogue_name):
        """Get training metadata for a specific catalogue"""
        if catalogue_name in self.models:
            return self.models[catalogue_name].get('metadata', {})
        return {}


# Initialize registry once (cached by Streamlit)
@st.cache_resource
def get_model_registry():
    """Get cached model registry"""
    print("\n" + "="*60)
    print("LOADING MODEL REGISTRY")
    print("="*60)
    registry = ModelRegistry()
    print(f"\nLoaded {len(registry.models)} catalogue models")
    print("="*60 + "\n")
    return registry