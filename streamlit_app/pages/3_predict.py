# pages/3_PREDICT.py
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import sys
from datetime import datetime
import io
import zipfile

# add project root
sys.path.append(str(Path(__file__).parent.parent.parent))

from modules.formula_calculator import calculate_all_formulas
from modules.rule_engine import apply_business_rules
from modules.uncertain_handler import resolve_uncertain_labels
from modules.feature_engineering import create_feature_matrix
from modules.constraint_checker import check_and_enforce_constraints
from modules.output_generator import generate_all_outputs

# Use your NEW tobit API (artifacts, X) -> scores
from modules.tobit_ranker import predict_tobit_scores

from streamlit_app.utils.model_loader import get_model_registry

st.set_page_config(page_title="Run Predictions", layout="wide")
st.title("Run Predictions")

# --- guards ---
if not st.session_state.get("data_loaded", False):
    st.warning("Please upload data first")
    if st.button("Go to Data Upload"):
        st.switch_page("pages/1_Data_Upload.py")
    st.stop()

if not st.session_state.get("config"):
    st.warning("Please configure settings first")
    if st.button("Go to Configuration"):
        st.switch_page("pages/2_Configuration.py")
    st.stop()

# --- load registry & choose model ---
registry = get_model_registry()
available = getattr(registry, "list_available_catalogues", lambda: registry.get_all_catalogues())()
if not available:
    st.error("No trained models found. Train with: python training/train_catalogue.py <excel> <catalogue>")
    st.stop()

catalogue = st.selectbox("Select Model", options=available, index=0)
st.markdown("---")

if st.button("Run Predictions", type="primary", use_container_width=True):
    try:
        # Load models/artifacts
        models, actual_catalogue = registry.get_models(catalogue)
        xgb_model = models["xgboost"]
        tobit_artifacts = models.get("tobit_artifacts")

        # 0) Get the EXACT feature names the booster expects
        booster = xgb_model.get_booster()
        model_features = booster.feature_names or []
        # If for some reason empty (rare), fallback to saved list
        if not model_features:
            model_features = list(models.get("feature_columns", []))

        expects_tobit = "tobit_ranking_score" in model_features
        base_no_tobit = [f for f in model_features if f != "tobit_ranking_score"]

        # 1) Formulas
        calc = calculate_all_formulas(
            st.session_state.program_data,
            st.session_state.get("market_data", {}),
            st.session_state.get("transaction_data", None),
        )
        program_df = calc["program"]

        # 2) Rules + resolve
        rule_labels = apply_business_rules(program_df)
        rule_labels = resolve_uncertain_labels(program_df, rule_labels)

        # 3) Features
        feat = create_feature_matrix(program_df, rule_labels)

        # Ensure all features that the model needs (except tobit column) exist
        for col in base_no_tobit:
            if col not in feat.columns:
                feat[col] = 0.0

        X_base = feat.reindex(columns=base_no_tobit, fill_value=0.0).fillna(0.0)

        # 4) Tobit ranking score (only if the booster expects it)
        if expects_tobit:
            if tobit_artifacts is not None:
                try:
                    tobit_scores = predict_tobit_scores(tobit_artifacts, X_base)
                    tobit_scores = np.asarray(tobit_scores, dtype=float)
                except Exception:
                    tobit_scores = np.full(len(X_base), 0.5, dtype=float)
            else:
                tobit_scores = np.full(len(X_base), 0.5, dtype=float)

            X_final = X_base.copy()
            X_final["tobit_ranking_score"] = tobit_scores
        else:
            X_final = X_base

        # Final alignment in the *exact* booster order
        for col in model_features:
            if col not in X_final.columns:
                X_final[col] = 0.0
        X_final = X_final.reindex(columns=model_features, fill_value=0.0)

        # 5) XGBoost predictions
        y_pred = xgb_model.predict(X_final)
        try:
            y_proba = xgb_model.predict_proba(X_final)[:, 1]
        except Exception:
            y_proba = np.where(y_pred == 1, 0.6, 0.4).astype(float)

        # 6) Fuse (ML-first; HALO override). Build map that works with product_code or product_id.
        if "product_code" in rule_labels.columns:
            rule_map = dict(zip(rule_labels["product_code"].astype(str), rule_labels["rule_label"]))
        else:
            rule_map = dict(zip(
                rule_labels.get("product_id", pd.Series([], dtype=str)).astype(str),
                rule_labels.get("rule_label", pd.Series([], dtype=str))
            ))

        final_rows = []
        idx_list = list(X_final.index)
        for i, (idx, row) in enumerate(program_df.iterrows()):
            pid = str(row.get("product_code", idx))
            rlabel = rule_map.get(pid, "UNCERTAIN")

            if idx in idx_list:
                j = idx_list.index(idx)
                mp = "RETAIN" if int(y_pred[j]) == 1 else "REMOVE"
                pb = float(y_proba[j])
                tscore = float(X_final.iloc[j]["tobit_ranking_score"]) if expects_tobit else None
            else:
                mp, pb, tscore = None, None, None

            if row.get("price_category") == "halo":
                final_decision, src = "RETAIN", "Rule (HALO override)"
            else:
                if pb is not None and pb > 0.55:
                    final_decision, src = "RETAIN", "ML (confident RETAIN)"
                elif pb is not None and pb < 0.45:
                    final_decision, src = "REMOVE", "ML (confident REMOVE)"
                else:
                    final_decision = rlabel if rlabel != "UNCERTAIN" else (mp or "REMOVE")
                    src = "Rule (ML uncertain)" if mp is not None else "Rule (no ML)"

            final_rows.append({
                "product_code": pid,
                "rule_label": rlabel,
                "ml_prediction": mp,
                "ml_probability": pb,
                "tobit_score": tscore,
                "final_decision": final_decision,
                "decision_source": src,
            })

        final_pred_df = pd.DataFrame(final_rows)
        merged = program_df.merge(final_pred_df, on="product_code", how="left")

        # 7) Constraints
        constraint_results = check_and_enforce_constraints(merged, st.session_state.config)
        updated_df = constraint_results["updated_df"]

        # 8) Outputs
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path("outputs") / f"{actual_catalogue}_{ts}"
        out_dir.mkdir(parents=True, exist_ok=True)

        data_dict = {
            "catalogue_name": actual_catalogue,
            "timestamp": ts,
            "config": st.session_state.config,
            "calculated_data": {"program": program_df, "markets": calc.get("markets", {})},
            "rule_labels": rule_labels,
            "feature_matrix": feat,
            "final_predictions": final_pred_df,
            "final_results": updated_df,
            "disagreements": final_pred_df[
                (final_pred_df["rule_label"] != "UNCERTAIN")
                & (final_pred_df["ml_prediction"].notna())
                & (final_pred_df["rule_label"] != final_pred_df["ml_prediction"])
            ],
            "constraint_results": constraint_results,
            # Safe stubs so output generator never trips on None
            "xgboost_result": {"metrics": {}, "feature_importance": pd.DataFrame(columns=["feature", "importance"])},
            "tobit_result": {"method": ("tobit" if expects_tobit else "none"), "success": expects_tobit},
        }

        files = generate_all_outputs(data_dict, out_dir, st.session_state.config)

        # ZIP up whatever paths were returned
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            iterable = files.values() if isinstance(files, dict) else (files or [])
            for f in iterable:
                try:
                    p = Path(f)
                    if p.exists():
                        zf.write(p, arcname=p.name)
                except Exception:
                    pass
        buf.seek(0)

        st.success("Predictions complete.")
        c1, c2 = st.columns([1, 1])
        with c1:
            st.download_button(
                "Download All Results (ZIP)",
                data=buf.getvalue(),
                file_name=f"{actual_catalogue}_results_{ts}.zip",
                mime="application/zip",
                use_container_width=True,
            )
        with c2:
            st.download_button(
                "Download Final Results CSV",
                data=updated_df.to_csv(index=False),
                file_name=f"{actual_catalogue}_final_{ts}.csv",
                mime="text/csv",
                use_container_width=True,
            )
        st.caption(f"Saved to: {out_dir}")

    except Exception as e:
        st.error(f"Error during prediction: {e}")
        import traceback
        st.code(traceback.format_exc())
        st.stop()
