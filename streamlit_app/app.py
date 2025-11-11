import streamlit as st

st.set_page_config(
    page_title="Product Rationalisation",
    layout="wide"
)

st.title("Product Rationalisation")

st.markdown("""
Use the pages in the sidebar to:
- **1. Data Upload** → Upload your Excel file and map sheets
- **2. Configuration** → Adjust thresholds and parameters  
- **3. Predict** → Select a trained model and generate predictions


""")