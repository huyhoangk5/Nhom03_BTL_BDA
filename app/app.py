import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import shap

# Đảm bảo đường dẫn import mô hình chính xác
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

from export_model import DiabetesPreprocessor, encode_features, BINARY_MAP, ORDINAL_MAP, URINE_CATS, FEATURE_GROUPS

# Cấu hình giao diện Streamlit
st.set_page_config(
    page_title="Phân Loại Đa Thể Bệnh Tiểu Đường - XGBoost",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS giao diện trang nhã, nghiêm túc, phong cách y tế học thuật
st.markdown("""
<style>
    .main-title {
        font-size: 2.1rem;
        font-weight: 700;
        color: #1e3a8a;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #4b5563;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 16px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .alert-high {
        background-color: #ecfdf5;
        color: #065f46;
        padding: 12px 16px;
        border-radius: 6px;
        border-left: 5px solid #10b981;
        margin-bottom: 15px;
    }
    .alert-warn {
        background-color: #fffbeb;
        color: #92400e;
        padding: 12px 16px;
        border-radius: 6px;
        border-left: 5px solid #f59e0b;
        margin-bottom: 15px;
    }
    .stButton>button {
        background-color: #2563eb;
        color: white;
        font-weight: 600;
        border-radius: 6px;
        border: none;
        padding: 0.5rem 1.5rem;
    }
    .stButton>button:hover {
        background-color: #1d4ed8;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# 1. Tải Model Bundle và 13 Ca Bệnh Mẫu
@st.cache_resource
def load_assets():
    bundle_path = os.path.join(current_dir, 'model_bundle.pkl')
    samples_path = os.path.join(current_dir, 'sample_cases.json')
    template_path = os.path.join(current_dir, 'template.csv')
    
    if not os.path.exists(bundle_path):
        st.error("Chưa tìm thấy tệp model_bundle.pkl. Vui lòng chạy export_model.py trước.")
        st.stop()
        
    bundle = joblib.load(bundle_path)
    
    sample_cases = {}
    if os.path.exists(samples_path):
        with open(samples_path, 'r', encoding='utf-8') as f:
            sample_cases = json.load(f)
            
    template_df = pd.DataFrame()
    if os.path.exists(template_path):
        template_df = pd.read_csv(template_path)
        
    return bundle, sample_cases, template_df

bundle, sample_cases, template_df = load_assets()
pipeline = bundle['pipeline']
preprocessor = bundle['preprocessor']
classifier = bundle['classifier']
le = bundle['label_encoder']
num_cols = bundle['num_cols']
cat_cols = bundle['cat_cols']
medians_dict = bundle['medians_dict']
modes_dict = bundle['modes_dict']
min_max_dict = bundle['min_max_dict']
options_dict = bundle['options_dict']
shap_explainer = bundle['shap_explainer']
feature_names = bundle['feature_names']

# Giá trị mặc định chuẩn (Baseline Patient)
DEFAULT_VALUES = {
    'Genetic Markers': 'Negative',
    'Autoantibodies': 'Negative',
    'Family History': 'No',
    'Environmental Factors': 'Absent',
    'Insulin Levels': int(medians_dict.get('Insulin Levels', 19)),
    'Age': 35,
    'BMI': 24.5,
    'Physical Activity': 'Moderate',
    'Dietary Habits': 'Healthy',
    'Blood Pressure': 115,
    'Cholesterol Levels': 185,
    'Waist Circumference': 34,
    'Blood Glucose Levels': 105,
    'Ethnicity': 'Low Risk',
    'Socioeconomic Factors': 'Medium',
    'Smoking Status': 'Non-Smoker',
    'Alcohol Consumption': 'Low',
    'Glucose Tolerance Test': 'Normal',
    'History of PCOS': 'No',
    'Previous Gestational Diabetes': 'No',
    'Pregnancy History': 'Normal',
    'Weight Gain During Pregnancy': 0,
    'Pancreatic Health': 50,
    'Pulmonary Function': 75,
    'Cystic Fibrosis Diagnosis': 'No',
    'Steroid Use History': 'No',
    'Genetic Testing': 'Negative',
    'Neurological Assessments': 2,
    'Liver Function Tests': 'Normal',
    'Digestive Enzyme Levels': 50,
    'Urine Test': 'Normal',
    'Birth Weight': 3100,
    'Early Onset Symptoms': 'No'
}

# Khởi tạo session state cho toàn bộ 33 trường
for col, def_val in DEFAULT_VALUES.items():
    if f"field_{col}" not in st.session_state:
        st.session_state[f"field_{col}"] = def_val

# Danh sách các chỉ số cận lâm sàng then chốt (Cơ chế 3)
CRITICAL_LAB_MARKERS = [
    "Blood Glucose Levels", "Glucose Tolerance Test", "Insulin Levels", 
    "Autoantibodies", "Digestive Enzyme Levels", "Pancreatic Health", 
    "Pulmonary Function", "Birth Weight", "Genetic Testing", "Cystic Fibrosis Diagnosis"
]

# Cơ chế 1: Điền khuyết thiếu thông minh bằng Median và Mode
def apply_mechanism_1_impute(df_input):
    df_clean = df_input.copy()
    imputed_count = 0
    missing_cols = []
    
    for col in num_cols:
        if col not in df_clean.columns or pd.isna(df_clean[col].iloc[0]):
            df_clean[col] = medians_dict[col]
            imputed_count += 1
            missing_cols.append(col)
            
    for col in cat_cols:
        if col not in df_clean.columns or pd.isna(df_clean[col].iloc[0]):
            df_clean[col] = modes_dict[col]
            imputed_count += 1
            missing_cols.append(col)
            
    return df_clean, imputed_count, missing_cols

# Cơ chế 3: Đánh giá độ tin cậy lâm sàng dựa trên mức độ hoàn thiện dữ liệu
def evaluate_mechanism_3_confidence(raw_dict, missing_cols):
    total_fields = 33
    missing_count = len(missing_cols)
    provided_count = total_fields - missing_count
    
    missing_critical = [m for m in CRITICAL_LAB_MARKERS if m in missing_cols]
    critical_provided = len(CRITICAL_LAB_MARKERS) - len(missing_critical)
    
    if len(missing_critical) == 0 and provided_count >= 28:
        level = "HIGH"
        msg = f"Độ tin cậy lâm sàng CAO: Hồ sơ cung cấp {provided_count}/33 chỉ số, bao gồm đầy đủ {critical_provided}/{len(CRITICAL_LAB_MARKERS)} dấu ấn sinh học then chốt. Kết quả dự đoán có cơ sở chẩn đoán vững chắc."
    elif len(missing_critical) <= 3 and provided_count >= 18:
        level = "MEDIUM"
        missing_str = ", ".join(missing_critical[:3])
        msg = f"Độ tin cậy TRUNG BÌNH: Đã điền {provided_count}/33 chỉ số. Một số xét nghiệm sinh hóa then chốt chưa có ({missing_str}) đã được hệ thống tự động bù trừ theo mức chuẩn quần thể."
    else:
        level = "LOW"
        missing_str = ", ".join(missing_critical[:4])
        msg = f"Cảnh báo độ tin cậy SƠ BỘ: Bệnh nhân mới cung cấp {provided_count}/33 chỉ số (chủ yếu là thông tin sinh trắc hoặc lối sống cơ bản). Đang thiếu các xét nghiệm chuyên sâu then chốt ({missing_str}). Kết quả mang tính định hướng sàng lọc ban đầu, khuyến nghị bác sĩ chỉ định thêm các xét nghiệm chuyên biệt."
        
    return level, msg, provided_count, missing_critical

# Header ứng dụng (Không icon)
st.markdown('<div class="main-title">HỆ THỐNG DỰ ĐOÁN BỆNH TIỂU ĐƯỜNG</div>', unsafe_allow_html=True)

# 2 Tabs chính (Không icon)
tab1, tab2 = st.tabs([
    "Chẩn đoán ca bệnh đơn lẻ", 
    "Dự đoán hàng loạt từ file"
])

# ==============================================================================
# TAB 1: CHẨN ĐOÁN CA BỆNH ĐƠN LẺ
# ==============================================================================
with tab1:
    st.markdown("### Dữ liệu thử nghiệm")
    
    col_preset, col_btn_load, col_btn_reset = st.columns([4, 2, 2], vertical_alignment="bottom")
    
    sample_options = ["-- Chọn ca bệnh mẫu để thử nghiệm --"] + list(sample_cases.keys())
    selected_sample = col_preset.selectbox("Danh sách 13 thể bệnh mẫu:", sample_options, index=0)
    
    # Nút nạp dữ liệu mẫu
    if col_btn_load.button("Nạp dữ liệu mẫu vào Form", use_container_width=True):
        if selected_sample != "-- Chọn ca bệnh mẫu để thử nghiệm --":
            sample_data = sample_cases[selected_sample]["data"]
            for col, val in sample_data.items():
                if col in num_cols:
                    if col == 'BMI':
                        st.session_state[f"field_{col}"] = float(val)
                    else:
                        st.session_state[f"field_{col}"] = int(val)
                else:
                    if col == 'Neurological Assessments':
                        st.session_state[f"field_{col}"] = int(val)
                    else:
                        st.session_state[f"field_{col}"] = str(val)
            st.success(f"Đã nạp thành công dữ liệu mẫu: {selected_sample}")
            st.rerun()
            
    # Nút đặt lại giá trị mặc định
    if col_btn_reset.button("Đặt lại giá trị mặc định", use_container_width=True):
        for col, def_val in DEFAULT_VALUES.items():
            st.session_state[f"field_{col}"] = def_val
        st.info("Đã đặt lại toàn bộ biểu mẫu về giá trị mặc định chuẩn.")
        st.rerun()

    st.markdown("---")
    st.markdown("### Thông tin và chỉ số lâm sàng")
    
    collected_data = {}
    col_left, col_right = st.columns(2)
    
    with col_left:
        # NHÓM 1: Di truyền và miễn dịch (4 trường)
        with st.expander("1. Nhóm Di truyền và Miễn dịch (4 chỉ số)", expanded=True):
            collected_data['Genetic Markers'] = st.radio(
                "Dấu ấn di truyền (Genetic Markers):",
                options=options_dict['Genetic Markers'],
                horizontal=True, key="field_Genetic Markers"
            )
            collected_data['Autoantibodies'] = st.radio(
                "Tự kháng thể đảo tụy (Autoantibodies):",
                options=options_dict['Autoantibodies'],
                horizontal=True, key="field_Autoantibodies"
            )
            collected_data['Family History'] = st.radio(
                "Tiền sử gia đình mắc tiểu đường:",
                options=options_dict['Family History'],
                horizontal=True, key="field_Family History"
            )
            collected_data['Genetic Testing'] = st.radio(
                "Xét nghiệm gen phát hiện đột biến:",
                options=options_dict['Genetic Testing'],
                horizontal=True, key="field_Genetic Testing"
            )
            
        # NHÓM 2: Xét nghiệm sinh hóa (6 trường)
        with st.expander("2. Nhóm Xét nghiệm Sinh hóa (6 chỉ số)", expanded=True):
            c_sh1, c_sh2 = st.columns(2)
            collected_data['Blood Glucose Levels'] = c_sh1.number_input(
                "Đường huyết lúc đói (mg/dL):",
                min_value=int(min_max_dict['Blood Glucose Levels']['min']),
                max_value=int(min_max_dict['Blood Glucose Levels']['max']),
                step=1, key="field_Blood Glucose Levels"
            )
            collected_data['Insulin Levels'] = c_sh2.number_input(
                "Nồng độ Insulin (µU/mL):",
                min_value=int(min_max_dict['Insulin Levels']['min']),
                max_value=int(min_max_dict['Insulin Levels']['max']),
                step=1, key="field_Insulin Levels"
            )
            collected_data['Digestive Enzyme Levels'] = st.slider(
                "Nồng độ men tiêu hóa tụy (Digestive Enzyme Levels):",
                min_value=int(min_max_dict['Digestive Enzyme Levels']['min']),
                max_value=int(min_max_dict['Digestive Enzyme Levels']['max']),
                step=1, key="field_Digestive Enzyme Levels"
            )
            collected_data['Glucose Tolerance Test'] = st.radio(
                "Nghiệm pháp dung nạp Glucose (GTT):",
                options=options_dict['Glucose Tolerance Test'],
                horizontal=True, key="field_Glucose Tolerance Test"
            )
            collected_data['Liver Function Tests'] = st.radio(
                "Chức năng gan (Liver Function Tests):",
                options=options_dict['Liver Function Tests'],
                horizontal=True, key="field_Liver Function Tests"
            )
            collected_data['Urine Test'] = st.selectbox(
                "Xét nghiệm tổng phân tích nước tiểu:",
                options=options_dict['Urine Test'],
                key="field_Urine Test"
            )
            
        # NHÓM 3: Thể chất & Nội tiết (8 trường)
        with st.expander("3. Nhóm Thể chất và Nội tiết (8 chỉ số)", expanded=True):
            c_tc1, c_tc2 = st.columns(2)
            collected_data['Age'] = c_tc1.number_input(
                "Tuổi bệnh nhân (năm):",
                min_value=int(min_max_dict['Age']['min']),
                max_value=int(min_max_dict['Age']['max']),
                step=1, key="field_Age"
            )
            collected_data['BMI'] = c_tc2.number_input(
                "Chỉ số khối cơ thể (BMI):",
                min_value=float(min_max_dict['BMI']['min']),
                max_value=float(min_max_dict['BMI']['max']),
                step=0.1, key="field_BMI"
            )
            c_tc3, c_tc4 = st.columns(2)
            collected_data['Blood Pressure'] = c_tc3.number_input(
                "Huyết áp tâm thu (mmHg):",
                min_value=int(min_max_dict['Blood Pressure']['min']),
                max_value=int(min_max_dict['Blood Pressure']['max']),
                step=1, key="field_Blood Pressure"
            )
            collected_data['Waist Circumference'] = c_tc4.number_input(
                "Chu vi vòng eo (inches):",
                min_value=int(min_max_dict['Waist Circumference']['min']),
                max_value=int(min_max_dict['Waist Circumference']['max']),
                step=1, key="field_Waist Circumference"
            )
            c_tc5, c_tc6 = st.columns(2)
            collected_data['Cholesterol Levels'] = c_tc5.number_input(
                "Mức Cholesterol toàn phần (mg/dL):",
                min_value=int(min_max_dict['Cholesterol Levels']['min']),
                max_value=int(min_max_dict['Cholesterol Levels']['max']),
                step=1, key="field_Cholesterol Levels"
            )
            collected_data['Birth Weight'] = c_tc6.number_input(
                "Cân nặng khi sinh (Birth Weight - grams):",
                min_value=int(min_max_dict['Birth Weight']['min']),
                max_value=int(min_max_dict['Birth Weight']['max']),
                step=50, key="field_Birth Weight"
            )
            collected_data['Pancreatic Health'] = st.slider(
                "Chỉ số sức khỏe tuyến tụy (Pancreatic Health):",
                min_value=int(min_max_dict['Pancreatic Health']['min']),
                max_value=int(min_max_dict['Pancreatic Health']['max']),
                step=1, key="field_Pancreatic Health"
            )
            collected_data['Pulmonary Function'] = st.slider(
                "Chỉ số chức năng phổi (Pulmonary Function):",
                min_value=int(min_max_dict['Pulmonary Function']['min']),
                max_value=int(min_max_dict['Pulmonary Function']['max']),
                step=1, key="field_Pulmonary Function"
            )

    with col_right:
        # NHÓM 4: Tiền sử sản khoa (4 trường)
        with st.expander("4. Nhóm Tiền sử Sản khoa (4 chỉ số)", expanded=True):
            st.caption("(Lưu ý: Với bệnh nhân nam giới hoặc chưa từng mang thai, giữ nguyên giá trị Normal / No / 0)")
            collected_data['History of PCOS'] = st.radio(
                "Tiền sử hội chứng buồng trứng đa nang (PCOS):",
                options=options_dict['History of PCOS'],
                horizontal=True, key="field_History of PCOS"
            )
            collected_data['Previous Gestational Diabetes'] = st.radio(
                "Từng mắc tiểu đường thai kỳ trước đây:",
                options=options_dict['Previous Gestational Diabetes'],
                horizontal=True, key="field_Previous Gestational Diabetes"
            )
            collected_data['Pregnancy History'] = st.radio(
                "Tiền sử các lần mang thai:",
                options=options_dict['Pregnancy History'],
                horizontal=True, key="field_Pregnancy History"
            )
            collected_data['Weight Gain During Pregnancy'] = st.number_input(
                "Mức tăng cân trong thai kỳ (kg):",
                min_value=int(min_max_dict['Weight Gain During Pregnancy']['min']),
                max_value=int(min_max_dict['Weight Gain During Pregnancy']['max']),
                step=1, key="field_Weight Gain During Pregnancy"
            )
            
        # NHÓM 5: Lối sống & Môi trường (7 trường)
        with st.expander("5. Nhóm Lối sống và Môi trường (7 chỉ số)", expanded=True):
            c_ls1, c_ls2 = st.columns(2)
            collected_data['Smoking Status'] = c_ls1.radio(
                "Tình trạng hút thuốc:",
                options=options_dict['Smoking Status'],
                horizontal=True, key="field_Smoking Status"
            )
            collected_data['Dietary Habits'] = c_ls2.radio(
                "Chế độ ăn uống:",
                options=options_dict['Dietary Habits'],
                horizontal=True, key="field_Dietary Habits"
            )
            c_ls3, c_ls4 = st.columns(2)
            collected_data['Environmental Factors'] = c_ls3.radio(
                "Yếu tố môi trường ô nhiễm/độc hại:",
                options=options_dict['Environmental Factors'],
                horizontal=True, key="field_Environmental Factors"
            )
            collected_data['Ethnicity'] = c_ls4.radio(
                "Chủng tộc nguy cơ (Ethnicity):",
                options=options_dict['Ethnicity'],
                horizontal=True, key="field_Ethnicity"
            )
            collected_data['Physical Activity'] = st.select_slider(
                "Mức độ hoạt động thể lực:",
                options=['Low', 'Moderate', 'High'],
                key="field_Physical Activity"
            )
            collected_data['Alcohol Consumption'] = st.select_slider(
                "Mức độ tiêu thụ đồ uống có cồn:",
                options=['Low', 'Moderate', 'High'],
                key="field_Alcohol Consumption"
            )
            collected_data['Socioeconomic Factors'] = st.select_slider(
                "Điều kiện kinh tế - xã hội:",
                options=['Low', 'Medium', 'High'],
                key="field_Socioeconomic Factors"
            )
            
        # NHÓM 6: Tiền sử bệnh lý (4 trường)
        with st.expander("6. Nhóm Tiền sử Bệnh lý (4 chỉ số)", expanded=True):
            collected_data['Cystic Fibrosis Diagnosis'] = st.radio(
                "Chẩn đoán mắc bệnh Xơ nang (Cystic Fibrosis):",
                options=options_dict['Cystic Fibrosis Diagnosis'],
                horizontal=True, key="field_Cystic Fibrosis Diagnosis"
            )
            collected_data['Steroid Use History'] = st.radio(
                "Tiền sử sử dụng thuốc Corticosteroid kéo dài:",
                options=options_dict['Steroid Use History'],
                horizontal=True, key="field_Steroid Use History"
            )
            collected_data['Early Onset Symptoms'] = st.radio(
                "Triệu chứng khởi phát sớm (ở tuổi sơ sinh/thơ ấu):",
                options=options_dict['Early Onset Symptoms'],
                horizontal=True, key="field_Early Onset Symptoms"
            )
            collected_data['Neurological Assessments'] = st.radio(
                "Đánh giá khiếm khuyết thần kinh (Neurological Score):",
                options=[1, 2, 3],
                horizontal=True, key="field_Neurological Assessments"
            )
            
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Nút chẩn đoán (Không icon)
    btn_predict = st.button("TIẾN HÀNH DỰ ĐOÁN", use_container_width=True)
    
    if btn_predict:
        st.markdown("---")
        st.markdown("## KẾT QUẢ CHẨN ĐOÁN LÂM SÀNG")
        
        # Tạo DataFrame đầu vào
        df_single = pd.DataFrame([collected_data])
        
        # Áp dụng Cơ chế 1: Bù khuyết dữ liệu
        df_imputed, imputed_count, missing_cols = apply_mechanism_1_impute(df_single)
        
        # Áp dụng Cơ chế 3: Đánh giá độ tin cậy lâm sàng
        conf_level, conf_msg, provided_count, missing_critical = evaluate_mechanism_3_confidence(collected_data, missing_cols)
        
        if conf_level == "HIGH":
            st.markdown(f'<div class="alert-high"><strong>{conf_msg}</strong></div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="alert-warn"><strong>{conf_msg}</strong></div>', unsafe_allow_html=True)
            
        # Dự đoán xác suất từ Pipeline XGBoost
        with st.spinner("Mô hình đang phân tích và tính toán phân bổ xác suất 13 thể bệnh..."):
            probs = pipeline.predict_proba(df_imputed)[0]
            pred_idx = int(np.argmax(probs))
            pred_class = le.classes_[pred_idx]
            top_prob = float(probs[pred_idx]) * 100
            
            # Hiển thị kết luận thể bệnh
            col_res1, col_res2 = st.columns([3, 2])
            
            with col_res1:
                st.markdown(f"""
                <div class="metric-card">
                    <h4 style="color: #64748b; margin: 0;">THỂ BỆNH DỰ ĐOÁN CÓ NGUY CƠ CAO NHẤT:</h4>
                    <h2 style="color: #dc2626; margin: 8px 0 12px 0;">{pred_class}</h2>
                    <p style="font-size: 1.15rem; margin: 0;">Độ tin cậy xác suất: <strong style="color: #2563eb; font-size: 1.3rem;">{top_prob:.2f}%</strong></p>
                </div>
                """, unsafe_allow_html=True)
                
            with col_res2:
                sorted_indices = np.argsort(probs)[::-1]
                st.markdown("**Top 3 thể bệnh có xác suất cao nhất:**")
                for rank, idx in enumerate(sorted_indices[:3], start=1):
                    p_val = probs[idx] * 100
                    st.write(f"**{rank}. {le.classes_[idx]}**: `{p_val:.2f}%`")
                    st.progress(float(probs[idx]))

        # Biểu đồ xác suất 13 thể bệnh
        st.markdown("### Biểu đồ phân bổ xác suất trên 13 thể bệnh")
        
        prob_df = pd.DataFrame({
            "Thể bệnh": [le.classes_[i] for i in sorted_indices],
            "Xác suất (%)": [probs[i] * 100 for i in sorted_indices]
        }).sort_values("Xác suất (%)", ascending=True)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        colors = ['#dc2626' if c == pred_class else '#93c5fd' for c in prob_df["Thể bệnh"]]
        bars = ax.barh(prob_df["Thể bệnh"], prob_df["Xác suất (%)"], color=colors, height=0.65)
        ax.set_xlabel("Xác suất (%)", fontsize=11)
        ax.set_xlim(0, max(prob_df["Xác suất (%)"].max() * 1.15, 10))
        ax.grid(axis='x', linestyle='--', alpha=0.3)
        
        for bar in bars:
            w = bar.get_width()
            if w > 0.5:
                ax.text(w + 1.0, bar.get_y() + bar.get_height()/2, f"{w:.1f}%", 
                        va='center', fontsize=9, fontweight='bold', color='#1e293b')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        
        # ----------------------------------------------------------------------
        # GIẢI THÍCH MÔ HÌNH VỚI SHAP
        # ----------------------------------------------------------------------
        st.markdown("### Giải thích quyết định mô hình")
        
        try:
            X_encoded = preprocessor.transform(df_imputed)
            shap_vals = shap_explainer(X_encoded)
            single_shap = shap_vals.values[0, :, pred_idx]
            
            top_shap_idx = np.argsort(np.abs(single_shap))[-10:]
            top_features = [feature_names[i] for i in top_shap_idx]
            top_values = single_shap[top_shap_idx]
            
            fig_shap, ax_shap = plt.subplots(figsize=(10, 5.5))
            shap_colors = ['#ef4444' if v > 0 else '#3b82f6' for v in top_values]
            bars_shap = ax_shap.barh(top_features, top_values, color=shap_colors, height=0.6)
            ax_shap.axvline(0, color='black', linewidth=0.8, linestyle='--')
            ax_shap.set_xlabel("Đóng góp SHAP vào Margin trước Softmax", fontsize=10)
            ax_shap.grid(axis='x', linestyle='--', alpha=0.3)
            
            for bar, val in zip(bars_shap, top_values):
                offset = 0.05 if val >= 0 else -0.05
                align = 'left' if val >= 0 else 'right'
                ax_shap.text(val + offset, bar.get_y() + bar.get_height()/2, f"{val:+.2f}",
                             va='center', ha=align, fontsize=9, fontweight='bold')
                             
            plt.tight_layout()
            st.pyplot(fig_shap)
            plt.close(fig_shap)
            
            top_positive = [feature_names[i] for i in np.argsort(single_shap)[-3:] if single_shap[i] > 0]
            if top_positive:
                factors_str = ", ".join([f"**{f}**" for f in top_positive[::-1]])
                st.markdown(f"Tóm tắt lâm sàng: Yếu tố chính thúc đẩy chẩn đoán thể bệnh **{pred_class}** ở ca này bao gồm: {factors_str}.")
        except Exception as e:
            st.warning(f"Không thể dựng biểu đồ SHAP chi tiết: {e}")

# ==============================================================================
# TAB 2: DỰ ĐOÁN HÀNG LOẠT TỪ FILE
# ==============================================================================
with tab2:
    st.markdown("### Chẩn đoán hàng loạt cho danh sách bệnh nhân")
    st.write("Tải lên danh sách hồ sơ bệnh nhân dạng bảng (CSV hoặc Excel).")
    
    col_upload, col_temp = st.columns([3, 1])
    uploaded_file = col_upload.file_uploader("Chọn tệp dữ liệu bệnh nhân (.csv hoặc .xlsx):", type=["csv", "xlsx"])
    
    with col_temp:
        st.markdown("**Tệp mẫu dữ liệu:**")
        if not template_df.empty:
            csv_bytes = template_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="Tải Template CSV mẫu",
                data=csv_bytes,
                file_name="template_benh_nhan.csv",
                mime="text/csv",
                use_container_width=True
            )
            
    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith('.csv'):
                batch_df = pd.read_csv(uploaded_file)
            else:
                batch_df = pd.read_excel(uploaded_file)
                
            st.success(f"Đã tải lên tệp: {uploaded_file.name} ({len(batch_df)} bệnh nhân)")
            
            with st.expander("Xem trước 5 dòng dữ liệu đầu tiên", expanded=False):
                st.dataframe(batch_df.head())
                
            if st.button("TIẾN HÀNH DỰ ĐOÁN", use_container_width=True):
                with st.spinner("Hệ thống đang tiền xử lý, bù khuyết và chạy phân loại qua mô hình XGBoost..."):
                    results = []
                    
                    for idx, row in batch_df.iterrows():
                        row_df = pd.DataFrame([row.to_dict()])
                        clean_row, imp_count, miss_cols = apply_mechanism_1_impute(row_df)
                        c_level, _, _, _ = evaluate_mechanism_3_confidence(row.to_dict(), miss_cols)
                        
                        probs = pipeline.predict_proba(clean_row)[0]
                        pred_class_id = int(np.argmax(probs))
                        pred_name = le.classes_[pred_class_id]
                        max_prob = float(probs[pred_class_id]) * 100
                        
                        results.append({
                            "STT": idx + 1,
                            "Dự đoán thể bệnh": pred_name,
                            "Xác suất (%)": round(max_prob, 2),
                            "Độ tin cậy dữ liệu": c_level,
                            "Số trường thiếu đã bù": imp_count
                        })
                        
                    res_df = pd.DataFrame(results)
                    merged_df = pd.concat([batch_df.reset_index(drop=True), res_df], axis=1)
                    
                    st.markdown("---")
                    st.markdown("### Tổng hợp kết quả chẩn đoán danh sách:")
                    
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Tổng số bệnh nhân", len(merged_df))
                    m2.metric("Số thể bệnh phát hiện", merged_df["Dự đoán thể bệnh"].nunique())
                    high_conf_pct = (merged_df["Độ tin cậy dữ liệu"] == "HIGH").mean() * 100
                    m3.metric("Tỷ lệ hồ sơ đủ tin cậy (HIGH)", f"{high_conf_pct:.1f}%")
                    
                    fig_dist, ax_dist = plt.subplots(figsize=(10, 4.5))
                    dist_counts = merged_df["Dự đoán thể bệnh"].value_counts()
                    bars_dist = ax_dist.bar(dist_counts.index, dist_counts.values, color='#3b82f6', width=0.6)
                    plt.xticks(rotation=45, ha='right', fontsize=9)
                    ax_dist.set_ylabel("Số lượng ca bệnh", fontsize=10)
                    ax_dist.grid(axis='y', linestyle='--', alpha=0.3)
                    for b in bars_dist:
                        h = b.get_height()
                        ax_dist.text(b.get_x() + b.get_width()/2, h + 0.5, f"{int(h)}", ha='center', fontsize=9, fontweight='bold')
                    plt.tight_layout()
                    st.pyplot(fig_dist)
                    plt.close(fig_dist)
                    
                    st.markdown("### Bảng chi tiết kết quả dự đoán:")
                    st.dataframe(merged_df, use_container_width=True)
                    
                    out_csv = merged_df.to_csv(index=False).encode('utf-8-sig')
                    st.download_button(
                        label="Xuất và Tải xuống kết quả (.csv)",
                        data=out_csv,
                        file_name=f"ket_qua_chan_doan_{uploaded_file.name}.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
        except Exception as e:
            st.error(f"Lỗi xử lý tệp: {e}")
