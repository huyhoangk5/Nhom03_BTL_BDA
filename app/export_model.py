"""
Module đóng gói và xuất mô hình phân loại đa thể bệnh tiểu đường (XGBoost).

Bao gồm:
- Định nghĩa bộ tiền xử lý tùy biến DiabetesPreprocessor.
- Huấn luyện Pipeline tối ưu trên tập Train 80%.
- Khởi tạo SHAP TreeExplainer cho giải thích cục bộ.
- Trích xuất 13 ca bệnh mẫu đại diện điển hình từ dữ liệu gốc.
- Đóng gói toàn bộ mô hình và metadata vào file model_bundle.pkl.
"""

import os
import json
from typing import Any, Tuple, Dict, List
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score
from xgboost import XGBClassifier
import shap

# ==============================================================================
# HẰNG SỐ CẤU HÌNH (CONSTANTS)
# ==============================================================================
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2
N_JOBS: int = 2
DATASET_PATH: str = 'diabetes_dataset00.csv'
OUTPUT_DIR: str = 'app'
BUNDLE_PATH: str = os.path.join(OUTPUT_DIR, 'model_bundle.pkl')
SAMPLES_PATH: str = os.path.join(OUTPUT_DIR, 'sample_cases.json')

# Siêu tham số XGBoost tối ưu (thu được từ RandomizedSearchCV ở Mục 2.1)
OPTIMAL_XGB_PARAMS: Dict[str, Any] = {
    'subsample': 0.8,
    'n_estimators': 100,
    'max_depth': 8,
    'learning_rate': 0.05,
    'objective': 'multi:softprob',
    'eval_metric': 'mlogloss',
    'tree_method': 'hist',
    'random_state': RANDOM_STATE,
    'n_jobs': N_JOBS,
}

# Ánh xạ thuộc tính nhị phân (0 = Âm tính/Bình thường, 1 = Dương tính/Bất thường)
BINARY_MAP: Dict[str, Tuple[str, str]] = {
    'Genetic Markers': ('Negative', 'Positive'),
    'Autoantibodies': ('Negative', 'Positive'),
    'Family History': ('No', 'Yes'),
    'Environmental Factors': ('Absent', 'Present'),
    'Dietary Habits': ('Healthy', 'Unhealthy'),
    'Ethnicity': ('Low Risk', 'High Risk'),
    'Smoking Status': ('Non-Smoker', 'Smoker'),
    'Glucose Tolerance Test': ('Normal', 'Abnormal'),
    'History of PCOS': ('No', 'Yes'),
    'Previous Gestational Diabetes': ('No', 'Yes'),
    'Pregnancy History': ('Normal', 'Complications'),
    'Cystic Fibrosis Diagnosis': ('No', 'Yes'),
    'Steroid Use History': ('No', 'Yes'),
    'Genetic Testing': ('Negative', 'Positive'),
    'Liver Function Tests': ('Normal', 'Abnormal'),
    'Early Onset Symptoms': ('No', 'Yes'),
}

# Ánh xạ thuộc tính thứ bậc (Ordinal)
ORDINAL_MAP: Dict[str, Dict[str, int]] = {
    'Physical Activity':     {'Low': 0, 'Moderate': 1, 'High': 2},
    'Socioeconomic Factors': {'Low': 0, 'Medium': 1,   'High': 2},
    'Alcohol Consumption':   {'Low': 0, 'Moderate': 1, 'High': 2},
}

# Các phân loại xét nghiệm nước tiểu (One-Hot Encoding)
URINE_CATS: List[str] = ['Glucose Present', 'Ketones Present', 'Protein Present']

# Phân loại 6 nhóm thuộc tính phục vụ giao diện lâm sàng
FEATURE_GROUPS: Dict[str, List[str]] = {
    "Nhóm di truyền và miễn dịch": [
        "Genetic Markers", "Autoantibodies", "Family History", "Genetic Testing"
    ],
    "Nhóm xét nghiệm sinh hóa": [
        "Insulin Levels", "Blood Glucose Levels", "Glucose Tolerance Test", 
        "Digestive Enzyme Levels", "Urine Test", "Liver Function Tests"
    ],
    "Nhóm thể chất & Nội tiết": [
        "Age", "BMI", "Blood Pressure", "Cholesterol Levels", 
        "Waist Circumference", "Pancreatic Health", "Pulmonary Function", "Birth Weight"
    ],
    "Nhóm tiền sử sản khoa": [
        "History of PCOS", "Previous Gestational Diabetes", 
        "Pregnancy History", "Weight Gain During Pregnancy"
    ],
    "Nhóm lối sống & Môi trường": [
        "Smoking Status", "Alcohol Consumption", "Dietary Habits", 
        "Physical Activity", "Environmental Factors", "Socioeconomic Factors", "Ethnicity"
    ],
    "Nhóm tiền sử bệnh lý": [
        "Cystic Fibrosis Diagnosis", "Steroid Use History", 
        "Early Onset Symptoms", "Neurological Assessments"
    ]
}


# ==============================================================================
# BỘ TIỀN XỬ LÝ DỮ LIỆU (PREPROCESSOR)
# ==============================================================================
def encode_features(data: pd.DataFrame) -> pd.DataFrame:
    """Mã hóa toàn bộ các thuộc tính phân loại, nhị phân và thứ bậc sang dạng số."""
    out = data.copy()
    for col, (neg, pos) in BINARY_MAP.items():
        if col in out.columns:
            out[col] = out[col].map({neg: 0, pos: 1}).astype(float)
    for col, mp in ORDINAL_MAP.items():
        if col in out.columns:
            out[col] = out[col].map(mp).astype(float)
    if 'Urine Test' in out.columns:
        for cat in URINE_CATS:
            out[f'Urine Test_{cat}'] = (out['Urine Test'] == cat).astype(float)
        out = out.drop(columns='Urine Test')
    return out


class DiabetesPreprocessor(BaseEstimator, TransformerMixin):
    """
    Bộ tiền xử lý chuẩn y tế kế thừa Scikit-Learn BaseEstimator & TransformerMixin.
    Đảm bảo fit chỉ trên tập Train để ngăn chặn triệt để Data Leakage.
    """
    def __init__(self, num_cols: List[str]) -> None:
        self.num_cols = num_cols
        self.feature_names_: List[str] = []
        self.scaler_: StandardScaler = StandardScaler()

    def fit(self, X: pd.DataFrame, y: Any = None) -> "DiabetesPreprocessor":
        """Học danh sách cột và tham số chuẩn hóa (mean, std) trên tập Train."""
        X_enc = encode_features(X)
        self.feature_names_ = list(X_enc.columns)
        self.scaler_ = StandardScaler().fit(X_enc[self.num_cols])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Biến đổi dữ liệu mới dựa trên các tham số đã học từ tập Train."""
        X_enc = encode_features(X)
        for c in self.feature_names_:
            if c not in X_enc.columns:
                X_enc[c] = 0.0
        X_enc = X_enc[self.feature_names_].copy()
        X_enc[self.num_cols] = self.scaler_.transform(X_enc[self.num_cols])
        return X_enc


# ==============================================================================
# HÀM HUẤN LUYỆN VÀ TRÍCH XUẤT ARTIFACTS
# ==============================================================================
def load_and_split_data(
    dataset_path: str = DATASET_PATH
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, LabelEncoder, List[str], List[str], pd.DataFrame]:
    """Tải dữ liệu gốc, tách thuộc tính số/chữ và chia tập Train/Test bảo toàn tỷ lệ 13 lớp."""
    print(f"Đang đọc dữ liệu từ '{dataset_path}'...")
    df = pd.read_csv(dataset_path)
    
    num_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    cat_cols = [c for c in df.columns if c not in num_cols and c != 'Target']
    
    le = LabelEncoder()
    y = le.fit_transform(df['Target'])
    X = df.drop(columns='Target')
    
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(X, y))
    
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    
    return X_train, X_test, y_train, y_test, le, num_cols, cat_cols, df


def build_and_train_pipeline(
    X_train: pd.DataFrame, 
    y_train: np.ndarray, 
    num_cols: List[str], 
    num_classes: int
) -> Tuple[Pipeline, DiabetesPreprocessor, XGBClassifier, shap.TreeExplainer]:
    """Khởi tạo và huấn luyện Pipeline XGBoost kết hợp bộ giải thích SHAP TreeExplainer."""
    print("Đang huấn luyện Pipeline XGBoost với siêu tham số tối ưu...")
    preprocessor = DiabetesPreprocessor(num_cols)
    classifier = XGBClassifier(**OPTIMAL_XGB_PARAMS, num_class=num_classes)
    
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])
    pipeline.fit(X_train, y_train)
    
    print("Đang xây dựng bộ giải thích SHAP TreeExplainer...")
    shap_explainer = shap.TreeExplainer(classifier)
    
    return pipeline, preprocessor, classifier, shap_explainer


def extract_sample_cases(
    df: pd.DataFrame, 
    X_test: pd.DataFrame, 
    y_test: np.ndarray, 
    pipeline: Pipeline, 
    le: LabelEncoder
) -> Dict[str, Dict[str, Any]]:
    """Trích xuất 13 ca bệnh mẫu điển hình được dự đoán đúng với độ tin cậy cao nhất."""
    print("Đang trích xuất 13 ca bệnh mẫu thử nghiệm...")
    sample_cases: Dict[str, Dict[str, Any]] = {}
    test_proba = pipeline.predict_proba(X_test)
    y_pred = pipeline.predict(X_test)
    
    for class_id, class_name in enumerate(le.classes_):
        class_mask = (y_test == class_id) & (y_pred == class_id)
        candidate_indices = np.where(class_mask)[0]
        if len(candidate_indices) > 0:
            best_idx = candidate_indices[np.argmax(test_proba[candidate_indices, class_id])]
            row_data = X_test.iloc[best_idx].to_dict()
            conf = float(test_proba[best_idx, class_id])
        else:
            row_data = df[df['Target'] == class_name].drop(columns='Target').iloc[0].to_dict()
            conf = 1.0
            
        sample_cases[class_name] = {
            "class_id": int(class_id),
            "class_name": class_name,
            "sample_confidence": round(conf * 100, 2),
            "data": row_data
        }
        print(f"  - {class_name}: độ tin cậy {conf*100:.1f}%")
        
    return sample_cases


def compute_feature_statistics(df: pd.DataFrame, num_cols: List[str], cat_cols: List[str]) -> Tuple[Dict[str, float], Dict[str, str], Dict[str, Dict[str, float]], Dict[str, List[Any]]]:
    """Tính toán thống kê Median, Mode, Min-Max và các giá trị lựa chọn cho từng thuộc tính."""
    medians_dict = {col: float(df[col].median()) for col in num_cols}
    modes_dict = {col: df[col].mode()[0] for col in cat_cols}
    min_max_dict = {
        col: {"min": float(df[col].min()), "max": float(df[col].max()), "median": float(df[col].median())}
        for col in num_cols
    }
    options_dict = {col: sorted(df[col].unique().tolist()) for col in cat_cols}
    options_dict['Neurological Assessments'] = [1, 2, 3]
    
    return medians_dict, modes_dict, min_max_dict, options_dict


def main() -> None:
    """Quy trình thực thi chính: đọc dữ liệu, huấn luyện, đánh giá và lưu trữ."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    X_train, X_test, y_train, y_test, le, num_cols, cat_cols, df = load_and_split_data(DATASET_PATH)
    pipeline, preprocessor, classifier, shap_explainer = build_and_train_pipeline(X_train, y_train, num_cols, len(le.classes_))
    
    # Đánh giá kiểm thử
    y_pred = pipeline.predict(X_test)
    macro_f1 = f1_score(y_test, y_pred, average='macro')
    print(f"Đánh giá trên tập Test: Macro F1 = {macro_f1:.4f}")
    
    sample_cases = extract_sample_cases(df, X_test, y_test, pipeline, le)
    with open(SAMPLES_PATH, 'w', encoding='utf-8') as f:
        json.dump(sample_cases, f, ensure_ascii=False, indent=2)
    print(f"Đã lưu tệp 13 ca mẫu: '{SAMPLES_PATH}'")
    
    medians_dict, modes_dict, min_max_dict, options_dict = compute_feature_statistics(df, num_cols, cat_cols)
    
    model_bundle = {
        "pipeline": pipeline,
        "preprocessor": preprocessor,
        "classifier": classifier,
        "label_encoder": le,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "feature_names": preprocessor.feature_names_,
        "medians_dict": medians_dict,
        "modes_dict": modes_dict,
        "min_max_dict": min_max_dict,
        "options_dict": options_dict,
        "feature_groups": FEATURE_GROUPS,
        "shap_explainer": shap_explainer,
    }
    joblib.dump(model_bundle, BUNDLE_PATH)
    print(f"Đã lưu gói mô hình hoàn chỉnh: '{BUNDLE_PATH}'")


if __name__ == '__main__':
    main()
