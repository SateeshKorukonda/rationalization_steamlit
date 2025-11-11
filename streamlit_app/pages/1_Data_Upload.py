# pages/1_Data_Upload.py
import streamlit as st
import pandas as pd
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent.parent))
from modules.data_loader import (
    standardize_program_columns,
    standardize_market_columns,
    standardize_transaction_columns,
)

st.set_page_config(page_title="Data Upload", layout="wide")
st.title("Data Upload & Sheet Mapping")

uploaded_file = st.file_uploader("Upload Excel File", type=["xlsx", "xls"], key="uploader")

if uploaded_file is None:
    st.info("Please upload an Excel file to begin")
    st.stop()

try:
    excel_file = pd.ExcelFile(uploaded_file)
    sheet_names = excel_file.sheet_names

    st.success(f"File uploaded: {uploaded_file.name}")
    st.caption(f"Found {len(sheet_names)} sheet(s)")

    with st.expander("Available Sheets", expanded=False):
        for i, sheet in enumerate(sheet_names, 1):
            st.text(f"{i}. {sheet}")

    st.markdown("---")
    st.subheader("Sheet Mappings")

    c1, c2, c3 = st.columns(3)
    with c1:
        program_sheet = st.selectbox("Program View Sheet", options=[""] + sheet_names, key="program_sheet")
    with c2:
        market_sheets = st.multiselect("Market View Sheets", options=sheet_names, key="market_sheets")
    with c3:
        transaction_sheet = st.selectbox("LOY Transactions Sheet", options=[""] + sheet_names, key="tx_sheet")

    st.markdown("---")

    if st.button("Save and Continue", type="primary", use_container_width=True, key="save_and_continue"):
        if not program_sheet:
            st.error("Please select Program View sheet")
            st.stop()

        progress = st.progress(0)
        status = st.empty()

        # Program
        status.text("Loading Program View…")
        progress.progress(25)
        program_df = pd.read_excel(uploaded_file, sheet_name=program_sheet)
        program_df = standardize_program_columns(program_df)

        # Markets
        status.text("Loading Market Views…")
        progress.progress(50)
        market_data = {}
        if market_sheets:
            for sheet in market_sheets:
                df = pd.read_excel(uploaded_file, sheet_name=sheet)
                df = standardize_market_columns(df)
                market_name = sheet.replace("JAL", "").replace("Market", "").replace("MKT", "").strip() or sheet
                market_data[market_name] = df

        # Transactions
        status.text("Loading Transactions…")
        progress.progress(75)
        if transaction_sheet:
            tx_df = pd.read_excel(uploaded_file, sheet_name=transaction_sheet)
            tx_df = standardize_transaction_columns(tx_df)
        else:
            tx_df = None

        # Persist
        st.session_state.program_data = program_df
        st.session_state.market_data = market_data
        st.session_state.transaction_data = tx_df
        st.session_state.total_products = len(program_df)
        st.session_state.data_loaded = True

        progress.progress(100)
        status.text("Complete")

        st.success("Data loaded successfully.")
        st.write(f"- Program View: {len(program_df)} products")
        for name, df in market_data.items():
            st.write(f"- Market {name}: {len(df)} products")
        if tx_df is not None:
            st.write(f"- Transactions: {len(tx_df)} records")

        # Navigate
        st.switch_page("pages/2_Configuration.py")

except Exception as e:
    st.error(f"Error reading file: {e}")
    import traceback
    st.code(traceback.format_exc())
