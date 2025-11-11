
import pandas as pd
from pathlib import Path


def display_available_sheets(excel_path):
    """Display all sheets in Excel file"""
    try:
        xl_file = pd.ExcelFile(excel_path)
        sheet_names = xl_file.sheet_names
        
        print("Available sheets:")
        for i, sheet_name in enumerate(sheet_names, 1):
            print(f"  {i}. {sheet_name}")
        
        return sheet_names
    except Exception as e:
        print(f"Error reading file: {e}")
        return []


def get_sheet_mapping(excel_path, interactive=True, sheet_mapping=None):
    """
    Get sheet mapping either interactively or programmatically
    
    Args:
        excel_path: Path to Excel file
        interactive: If True, prompt user for input
        sheet_mapping: Dict with sheet names if not interactive
    
    Returns:
        dict with keys: 'program', 'markets', 'transactions'
    """
    sheet_names = display_available_sheets(excel_path)
    
    if not sheet_names:
        return None
    
    if not interactive and sheet_mapping:
        return sheet_mapping
    
    print("\nSheet Mapping:")
    print("-" * 50)
    
    # Program sheet
    program_input = input("Enter sheet number for Program View: ").strip()
    program_sheet = None
    if program_input.isdigit():
        idx = int(program_input) - 1
        if 0 <= idx < len(sheet_names):
            program_sheet = sheet_names[idx]
            print(f"Program: {program_sheet}")
    
    # Market sheets
    market_input = input("Enter sheet numbers for Market Views (comma-separated, or Enter to skip): ").strip()
    market_sheets = []
    if market_input:
        try:
            indices = [int(x.strip()) - 1 for x in market_input.split(',')]
            market_sheets = [sheet_names[idx] for idx in indices if 0 <= idx < len(sheet_names)]
            print(f"Markets: {market_sheets}")
        except:
            print("Invalid input, skipping markets")
    
    # Transaction sheet
    transaction_input = input("Enter sheet number for LOY Transactions (or Enter to skip): ").strip()
    transaction_sheet = None
    if transaction_input.isdigit():
        idx = int(transaction_input) - 1
        if 0 <= idx < len(sheet_names):
            transaction_sheet = sheet_names[idx]
            print(f"Transactions: {transaction_sheet}")
    
    return {
        'program': program_sheet,
        'markets': market_sheets,
        'transactions': transaction_sheet
    }


def standardize_program_columns(df):
    """Standardize Program View column names"""
    column_mapping = {
        'Product Code': 'product_code',
        'Container Product Code': 'container_product_code',
        'Product': 'product_name',
        'Product Status': 'product_status',
        'Merchant Code': 'merchant_code',
        'Merchant': 'merchant',
        'Brand Code': 'brand_code',
        'Brand': 'brand',
        'Platform Category': 'platform_category',
        'Shop Price': 'shop_price',
        'Orders': 'order_count',
        'Gross Profit': 'gross_profit',
        'GR contribution': 'gr_contribution_percentage',
        'Cum GR Cont': 'cumulative_gr_contribution',
        'Scope': 'market_scope',
        'Assigned Days': 'days_listed',
        'Margin %': 'margin_percent',
        'Shipping Cost': 'shipping_cost',
        'NRP': 'nrp',
        'LSP': 'lsp',
        'VAT': 'vat',
        'Other Fee': 'other_fee',
        'Transacting': 'transacting',
        'Listed date': 'listed_date_category',
        'Pace Sold': 'pace_sold_category',
        'Shop Category 1': 'shop_category_1',
        'Platform Category 1': 'platform_category_1',
        'Platform Category 2': 'platform_category_2',
        'Platform Category 3': 'platform_category_3'
    }
    
    existing_mappings = {old: new for old, new in column_mapping.items() if old in df.columns}
    df_renamed = df.rename(columns=existing_mappings)
    
    print(f"  Program columns mapped: {len(existing_mappings)}/{len(column_mapping)}")
    return df_renamed


def standardize_market_columns(df):
    """Standardize Market View column names"""
    column_mapping = {
        'Product Code': 'product_code',
        'Container Product Code': 'container_product_code',
        'Product': 'product_name',
        'Merchant': 'merchant',
        'Brand': 'brand',
        'Platform Category': 'platform_category',
        'Shop Price': 'shop_price',
        'Orders': 'order_count',
        'Gross Profit': 'gross_profit',
        'GR Contrib': 'gr_contribution_percentage',
        'Cum GR contribu': 'cumulative_gr_contribution',
        'Market scope': 'market_scope',
        'MKT vs PRG': 'market_vs_program',
        'Total PRG Scope Check': 'program_scope',
        'Margin %': 'margin_percent',
        'Shipping Cost': 'shipping_cost',
        'NRP': 'nrp',
        'LSP': 'lsp',
        'VAT': 'vat',
        'Other Fee': 'other_fee',
        'Listed Date': 'listed_date_category',
        'Class Price': 'price_category',
        'Pace Sold': 'pace_sold_category',
        'Shipping Cost/Shop': 'shipping_cost_percentage',
        'Platform Category 1': 'platform_category_1'
    }
    
    existing_mappings = {old: new for old, new in column_mapping.items() if old in df.columns}
    df_renamed = df.rename(columns=existing_mappings)
    
    print(f"  Market columns mapped: {len(existing_mappings)}/{len(column_mapping)}")
    return df_renamed


def standardize_transaction_columns(df):
    """Standardize LOY Transactions column names"""
    column_mapping = {
        'Product Code': 'product_code',
        'Product': 'product_name',
        'GMV': 'gmv',
        'Order Date': 'order_date',
        'Shipped Date': 'shipped_date',
        'Program Name': 'program_name',
        'Shipping Country': 'shipping_country',
        'Export Country': 'export_country',
        '% Contribution': 'contribution_percentage',
        'Cumulative Contribution': 'cumulative_contribution',
        'class price': 'price_category',
        'Gross Revenue': 'gross_revenue',
        'Net Revenue': 'net_revenue',
        'Points Redeemed': 'points_redeemed',
        'Qty': 'quantity',
        'Merchant Code': 'merchant_code',
        'Merchant': 'merchant',
        'Brand': 'brand',
        'VAT': 'vat',
        'Shipping Cost': 'shipping_cost',
        'Other Fee': 'other_fee'
    }
    
    existing_mappings = {old: new for old, new in column_mapping.items() if old in df.columns}
    df_renamed = df.rename(columns=existing_mappings)
    
    print(f"  Transaction columns mapped: {len(existing_mappings)}/{len(column_mapping)}")
    return df_renamed


def load_and_map_sheets(excel_path, sheet_mapping=None, interactive=True):
    """
    Load all sheets from Excel file
    
    Returns:
        dict with keys: 'program', 'markets', 'transactions'
    """
    if sheet_mapping is None:
        sheet_mapping = get_sheet_mapping(excel_path, interactive=interactive)
    
    if not sheet_mapping:
        raise ValueError("Failed to get sheet mapping")
    
    data = {}
    
    # Load Program View
    if sheet_mapping['program']:
        print(f"\nLoading Program View: {sheet_mapping['program']}")
        df = pd.read_excel(excel_path, sheet_name=sheet_mapping['program'])
        data['program'] = standardize_program_columns(df)
        print(f" Loaded {len(data['program'])} products")
    else:
        raise ValueError("Program View sheet is required")
    
    # Load Market Views
    data['markets'] = {}
    if sheet_mapping['markets']:
        for sheet_name in sheet_mapping['markets']:
            print(f"\nLoading Market View: {sheet_name}")
            df = pd.read_excel(excel_path, sheet_name=sheet_name)
            market_name = sheet_name.replace('JAL', '').replace('Market', '').replace('MKT', '').strip()
            if not market_name:
                market_name = sheet_name
            
            df = standardize_market_columns(df)
            df['market_name'] = market_name
            data['markets'][market_name] = df
            print(f"Loaded {len(df)} products for {market_name}")
    
    # Load LOY Transactions
    if sheet_mapping['transactions']:
        print(f"\nLoading LOY Transactions: {sheet_mapping['transactions']}")
        df = pd.read_excel(excel_path, sheet_name=sheet_mapping['transactions'])
        data['transactions'] = standardize_transaction_columns(df)
        print(f"Loaded {len(data['transactions'])} transactions")
    else:
        data['transactions'] = None
        print("\nNo transaction data - price categories will use defaults")
    
    return data