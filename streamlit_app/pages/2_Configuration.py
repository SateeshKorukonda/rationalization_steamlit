# pages/2_configuration.py
import streamlit as st
import json

st.set_page_config(page_title="Configuration", layout="wide")
st.title("Configuration")

if not st.session_state.get("data_loaded", False):
    st.warning("Please upload data first")
    if st.button("Go to Data Upload"):
        st.switch_page("pages/1_Data_Upload.py")
    st.stop()

# Default config (only if not present)
if "config" not in st.session_state:
    st.session_state.config = {
        "pareto_threshold_program": 90.5,
        "pareto_threshold_market": 90.5,
        "category_minimums": {"level_1": 25, "level_2": 15, "level_3": 10},
        "merchant_minimum": 2,
        "high_shipping_threshold": 20.0,
        "price_percentiles": {"good": 33.0, "better": 66.0, "best": 98.4},
        "listing_thresholds": {
            "less_than_3_months": 90,
            "between_3_6_months": 182,
            "between_6_12_months": 365,
        },
        "pace_sold_thresholds": {"less_than_3": 2, "less_than_6": 5},
    }

config = st.session_state.config

tab1, tab2, tab3 = st.tabs(["Pareto & Price", "Category Constraints", "Time Thresholds"])

with tab1:
    st.header("Pareto Thresholds")
    c1, c2 = st.columns(2)
    with c1:
        config["pareto_threshold_program"] = st.slider(
            "Program Pareto Threshold (%)", 50.0, 99.0, config["pareto_threshold_program"], 0.1
        )
    with c2:
        config["pareto_threshold_market"] = st.slider(
            "Market Pareto Threshold (%)", 50.0, 99.0, config["pareto_threshold_market"], 0.1
        )

    st.divider()
    st.header("Price Class Percentiles")
    c1, c2, c3 = st.columns(3)
    with c1:
        config["price_percentiles"]["good"] = st.slider(
            "Good Price Percentile", 10.0, 50.0, config["price_percentiles"]["good"], 0.1
        )
    with c2:
        config["price_percentiles"]["better"] = st.slider(
            "Better Price Percentile", 50.0, 80.0, config["price_percentiles"]["better"], 0.1
        )
    with c3:
        config["price_percentiles"]["best"] = st.slider(
            "Best Price Percentile", 80.0, 99.9, config["price_percentiles"]["best"], 0.1
        )

    st.divider()
    st.header("Shipping Cost Threshold")
    config["high_shipping_threshold"] = st.slider(
        "High Shipping Cost (%)", 5.0, 50.0, config["high_shipping_threshold"], 0.5
    )

with tab2:
    st.header("Category Minimum Requirements")
    c1, c2, c3 = st.columns(3)
    with c1:
        config["category_minimums"]["level_1"] = st.number_input(
            "Level 1 Minimum", 1, 100, config["category_minimums"]["level_1"]
        )
    with c2:
        config["category_minimums"]["level_2"] = st.number_input(
            "Level 2 Minimum", 1, 100, config["category_minimums"]["level_2"]
        )
    with c3:
        config["category_minimums"]["level_3"] = st.number_input(
            "Level 3 Minimum", 1, 100, config["category_minimums"]["level_3"]
        )

    st.divider()
    st.header("Merchant Diversity")
    config["merchant_minimum"] = st.number_input(
        "Minimum Merchants per Category", 1, 10, config["merchant_minimum"]
    )

with tab3:
    st.header("Product Age Thresholds (Days)")
    c1, c2, c3 = st.columns(3)
    with c1:
        config["listing_thresholds"]["less_than_3_months"] = st.number_input(
            "Less than 3 months", 30, 180, config["listing_thresholds"]["less_than_3_months"]
        )
    with c2:
        config["listing_thresholds"]["between_3_6_months"] = st.number_input(
            "Between 3-6 months", 90, 270, config["listing_thresholds"]["between_3_6_months"]
        )
    with c3:
        config["listing_thresholds"]["between_6_12_months"] = st.number_input(
            "Between 6-12 months", 180, 540, config["listing_thresholds"]["between_6_12_months"]
        )

    st.divider()
    st.header("Pace Sold Thresholds (Order Count)")
    c1, c2 = st.columns(2)
    with c1:
        config["pace_sold_thresholds"]["less_than_3"] = st.number_input(
            "Less than 3 orders", 1, 10, config["pace_sold_thresholds"]["less_than_3"]
        )
    with c2:
        config["pace_sold_thresholds"]["less_than_6"] = st.number_input(
            "Less than 6 orders", 2, 20, config["pace_sold_thresholds"]["less_than_6"]
        )

st.divider()
c1, c2 = st.columns([3, 1])
with c1:
    st.caption("Configuration is saved automatically.")
with c2:
    if st.button("Continue to Predictions", type="primary", use_container_width=True):
        st.session_state.config = config
        st.switch_page("pages/3_predict.py")

st.divider()
st.download_button(
    label="Export Configuration",
    data=json.dumps(config, indent=2),
    file_name="rationalization_config.json",
    mime="application/json",
)
with st.expander("View Current Configuration", expanded=False):
    st.json(config)
