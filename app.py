import streamlit as st
import pandas as pd
import numpy as np
from scipy.optimize import linprog

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="切割優化器", layout="wide")

st.title("✂️ 切割優化器")


def clear_results():
    if "optimization_result" in st.session_state:
        st.session_state.optimization_result = None

# --- SIDEBAR: GLOBAL CONFIGURATION ---
with st.sidebar:
    st.header("⚙️ 原料設定")
    MASTER_LENGTH = st.number_input("長度 (m)", value=1000.0, step=50.0, min_value=1.0, on_change=clear_results)
    MASTER_WIDTH = st.number_input("寬度 (mm)", value=1230.0, step=10.0, on_change=clear_results)
    THICKNESS = st.number_input("厚度 (mm)", value=1.0, step=0.1, on_change=clear_results)
    # User inputs kg/m^3, we convert to kg/mm^3 internally
    density_input = st.number_input("密度 (kg/m³)", value=7930.0, step=10.0, on_change=clear_results)
    DENSITY_KG_MM3 = density_input * 1e-9 
    KERF = st.number_input("每次裁切損失寬度 (mm)", value=1.0, step=0.1, on_change=clear_results)

# --- MAIN SECTION: ORDER INPUT ---
st.header("1. 訂單")
st.info("請編輯下方的訂單清單。")

default_data = [
    {"客戶名稱": "張三", "訂單號碼": "Z109984", "編號": "A", "寬度 (mm)": 124.0, "重量 (kg)": 1500},
    {"客戶名稱": "張三", "訂單號碼": "Z109985", "編號": "B", "寬度 (mm)": 77.6,  "重量 (kg)": 2200},
    {"客戶名稱": "李四", "訂單號碼": "Z109986", "編號": "C", "寬度 (mm)": 68.8,  "重量 (kg)": 1800},
    {"客戶名稱": "李四", "訂單號碼": "Z109987", "編號": "D", "寬度 (mm)": 115.0, "重量 (kg)": 2500},
    {"客戶名稱": "李四", "訂單號碼": "Z109988", "編號": "E", "寬度 (mm)": 164.0, "重量 (kg)": 2800},
    {"客戶名稱": "李四", "訂單號碼": "Z109989", "編號": "F", "寬度 (mm)": 55.3,  "重量 (kg)": 4000},
]

df_input = pd.DataFrame(default_data)
edited_df = st.data_editor(
    df_input, 
    num_rows="dynamic", 
    use_container_width=True,
    on_change=clear_results
)

# --- CALCULATION LOGIC ---
def solve_cutting_stock(orders_df):
    # Prepare Data
    widths = orders_df["寬度 (mm)"].values
    weights = orders_df["重量 (kg)"].values
    ids = orders_df["編號"].values
    
    # Validation
    if any(w + KERF > MASTER_WIDTH for w in widths):
        st.error("錯誤: 訂單寬度大於原料寬度!")
        return None

    # Calculate Demands (Length required for each ID)
    demands_length = weights / (widths * THICKNESS * DENSITY_KG_MM3)
    n_items = len(widths)

    # Initial Patterns (Identity Matrix approach)
    patterns = []
    for i in range(n_items):
        pat = [0] * n_items
        max_count = int((MASTER_WIDTH + KERF) / (widths[i] + KERF))
        pat[i] = max_count
        patterns.append(pat)
    
    patterns = np.array(patterns).T

    # --- COLUMN GENERATION LOOP ---
    status_text = st.empty()
    progress_bar = st.progress(0)
    
    iter_count = 0
    max_iter = 100 # Safety break
    
    while iter_count < max_iter:
        iter_count += 1
        status_text.text(f"迭代次數: {iter_count}")
        progress_bar.progress(min(iter_count * 2, 100))
        
        n_patterns = patterns.shape[1]
        
        # 1. Restricted Master Problem
        c = np.ones(n_patterns)
        A_ub = -patterns
        b_ub = -demands_length
        
        # Solve Master LP
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=(0, None), method='highs')
        
        if not res.success:
            st.error("優化失敗，請檢查輸入資料。")
            return None
            
        duals = -res.ineqlin.marginals
        
        # 2. Sub-Problem (Knapsack)
        # Minimize reduced cost: 1 - sum(duals * count)
        # We use MILP to solve the Knapsack problem
        
        capacity_eff = MASTER_WIDTH + KERF
        weights_eff = [w + KERF for w in widths]
        
        sub_c = -duals # Maximize value
        sub_A = [weights_eff]
        sub_b = [capacity_eff]
        
        sub_res = linprog(sub_c, A_ub=sub_A, b_ub=sub_b, bounds=(0, None), integrality=1)
        
        best_pattern = np.round(sub_res.x).astype(int)
        reduced_cost = 1 + sub_res.fun
        
        if reduced_cost >= -1e-5:
            break # Optimal found
            
        # Add new pattern
        patterns = np.column_stack((patterns, best_pattern))

    progress_bar.empty()
    status_text.empty()
    
    return res.x, patterns, demands_length, widths, ids


# --- SESSION STATE INITIALIZATION ---
if "optimization_result" not in st.session_state:
    st.session_state.optimization_result = None
if "processing" not in st.session_state:
    st.session_state.processing = False

def start_optimization():
    st.session_state.processing = True

# --- EXECUTION BUTTON ---
# The button is disabled if 'processing' is True
st.button(
    "🚀 開始優化", 
    disabled=st.session_state.processing, 
    on_click=start_optimization
)

# --- PROCESSING LOGIC ---
if st.session_state.processing:
    if edited_df.empty:
        st.warning("請輸入至少一筆訂單資料。")
        st.session_state.processing = False  # Reset state immediately on error
    else:
        with st.spinner("優化中，請稍候..."):
            # Run the calculation
            result = solve_cutting_stock(edited_df)
            # Store result in session state
            st.session_state.optimization_result = result
        
        # Calculation done: re-enable button and force a rerun to show results
        st.session_state.processing = False
        st.rerun()

# --- DISPLAY RESULTS ---
# Check if a result exists in session state to display
if st.session_state.optimization_result:
    final_run_lengths, final_patterns, demands, item_widths, item_ids = st.session_state.optimization_result
    
    st.divider()
    st.header("2. 優化結果")
    
    st.subheader("切割方案明細")
    results_list = []
    for i, length in enumerate(final_run_lengths):
        if length > 0.1:
            pat_col = final_patterns[:, i]
            mix_str = []
            used_width = 0
            for j, count in enumerate(pat_col):
                if count > 0:
                    mix_str.append(f"{item_ids[j]}: {int(count)}")
                    used_width += count * (item_widths[j] + KERF)
            used_width -= KERF 
            
            results_list.append({
                "長度 (m)": length / 1000,
                "配置內容": ", ".join(mix_str),
                "寬度利用率 (%)": (used_width / MASTER_WIDTH) * 100
            })

    results_df = pd.DataFrame(results_list)
    st.dataframe(
        results_df.style.format({
            "長度 (m)": "{:.2f}", 
            "寬度利用率 (%)": "{:.3f}%"
        }), 
        use_container_width=True
    )

    st.divider()

    # 1. Total Length Needed (mm -> m)
    total_run_mm = sum(final_run_lengths)
    total_run_m = total_run_mm / 1000
    
    # 2. Coil Calculation
    # How many full coils?
    coils_float = total_run_m / MASTER_LENGTH
    coils_needed = int(np.ceil(coils_float))
    
    # Remainder on last coil
    last_coil_usage_m = total_run_m % MASTER_LENGTH
    if last_coil_usage_m == 0 and total_run_m > 0: 
        last_coil_usage_m = MASTER_LENGTH
        
    last_coil_pct = (last_coil_usage_m / MASTER_LENGTH)
    
    # Mass Calculations
    total_used_mass = total_run_mm * MASTER_WIDTH * THICKNESS * DENSITY_KG_MM3
    mass_per_coil = (MASTER_LENGTH * 1000) * MASTER_WIDTH * THICKNESS * DENSITY_KG_MM3
    
    # --- METRICS ROW ---
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("需求原料卷數", f"{coils_needed} 卷")
    c2.metric("總產出長度", f"{total_run_m:,.1f} m")
    c3.metric("總投料重量", f"{total_used_mass:,.0f} kg")
    c4.metric("單卷參考重", f"{mass_per_coil:,.0f} kg")

    # --- COIL VISUALIZATION ---
    st.text(f"前 {coils_needed - 1} 卷為 100% 使用")
    st.text(f"第 {coils_needed} 卷剩餘長度: {MASTER_LENGTH - last_coil_usage_m:.1f} m ({(1-last_coil_pct)*100:.1f}%)")
    
    # Progress bar for the last coil
    st.progress(last_coil_pct)
    if (1 - last_coil_pct) > 0.2:
        st.warning("⚠️ 注意：最後一卷原料卷的剩餘長度較多 (>20%)。建議湊單以填滿原料卷。")
