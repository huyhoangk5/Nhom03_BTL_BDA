import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
import shap

# 1. Định nghĩa cấu trúc cột và ánh xạ
BINARY_MAP = {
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

ORDINAL_MAP = {
    'Physical Activity':     {'Low': 0, 'Moderate': 1, 'High': 2},
    'Socioeconomic Factors': {'Low': 0, 'Medium': 1,   'High': 2},
    'Alcohol Consumption':   {'Low': 0, 'Moderate': 1, 'High': 2},
}

URINE_CATS = ['Glucose Present', 'Ketones Present', 'Protein Present']

# Phân nhóm 6 nhóm thuộc tính theo yêu cầu của người dùng
FEATURE_GROUPS = {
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

def encode_features(data):
    out = data.copy()
    for col, (neg, pos) in BINARY_MAP.items():
        if col in out.columns:
            out[col] = out[col].map({neg: 0, pos: 1})
            out[col] = out[col].astype(float)
    for col, mp in ORDINAL_MAP.items():
        if col in out.columns:
            out[col] = out[col].map(mp)
            out[col] = out[col].astype(float)
    if 'Urine Test' in out.columns:
        for cat in URINE_CATS:
            out[f'Urine Test_{cat}'] = (out['Urine Test'] == cat).astype(float)
        out = out.drop(columns='Urine Test')
    return out

class DiabetesPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self, num_cols):
        self.num_cols = num_cols

    def fit(self, X, y=None):
        X_enc = encode_features(X)
        self.feature_names_ = list(X_enc.columns)
        self.scaler_ = StandardScaler().fit(X_enc[self.num_cols])
        return self

    def transform(self, X):
        X_enc = encode_features(X)
        # Bổ sung các cột thiếu nếu có
        for c in self.feature_names_:
            if c not in X_enc.columns:
                X_enc[c] = 0.0
        X_enc = X_enc[self.feature_names_].copy()
        X_enc[self.num_cols] = self.scaler_.transform(X_enc[self.num_cols])
        return X_enc

def main():
    print("Reading diabetes_dataset00.csv...")
    df = pd.read_csv('diabetes_dataset00.csv')
    
    num_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    cat_cols = [c for c in df.columns if c not in num_cols and c != 'Target']
    
    print(f"Dataset shape: {df.shape}")
    print(f"Num cols ({len(num_cols)}): {num_cols}")
    print(f"Cat cols ({len(cat_cols)}): {cat_cols}")
    
    # 2. Tính toán Medians và Modes để làm Imputer
    medians_dict = {col: float(df[col].median()) for col in num_cols}
    modes_dict = {}
    for col in cat_cols:
        modes_dict[col] = df[col].mode()[0]
    # Cũng tính min, max cho slider/input
    min_max_dict = {
        col: {"min": float(df[col].min()), "max": float(df[col].max()), "median": float(df[col].median())}
        for col in num_cols
    }
    options_dict = {}
    for col in cat_cols:
        options_dict[col] = sorted(df[col].unique().tolist())
    options_dict['Neurological Assessments'] = [1, 2, 3]
    
    # 3. Phân tách Train / Test theo đúng Notebook
    le = LabelEncoder()
    y = le.fit_transform(df['Target'])
    X = df.drop(columns='Target')
    
    RANDOM_STATE = 42
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(X, y))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    
    best_params = {
        'subsample': 0.8,
        'n_estimators': 100,
        'max_depth': 8,
        'learning_rate': 0.05
    }
    
    print("Training XGBoost Pipeline with best params...")
    preprocessor = DiabetesPreprocessor(num_cols)
    classifier = XGBClassifier(
        **best_params,
        objective="multi:softprob",
        num_class=len(le.classes_),
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=2
    )
    
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])
    
    pipeline.fit(X_train, y_train)
    
    y_pred = pipeline.predict(X_test)
    from sklearn.metrics import classification_report, f1_score
    print("Test Macro F1:", f1_score(y_test, y_pred, average='macro'))
    
    # 4. Khởi tạo SHAP Explainer
    print("Building SHAP TreeExplainer...")
    shap_explainer = shap.TreeExplainer(classifier)
    
    # 5. Trích xuất 13 ca test mẫu điển hình (1 ca cho mỗi thể bệnh)
    print("Extracting 13 sample cases...")
    sample_cases = {}
    test_proba = pipeline.predict_proba(X_test)
    
    for class_id, class_name in enumerate(le.classes_):
        # Tìm các mẫu trong X_test thuộc class_id và được dự đoán đúng với xác suất cao nhất
        class_mask = (y_test == class_id) & (y_pred == class_id)
        candidate_indices = np.where(class_mask)[0]
        if len(candidate_indices) > 0:
            best_idx = candidate_indices[np.argmax(test_proba[candidate_indices, class_id])]
            row_data = X_test.iloc[best_idx].to_dict()
            conf = float(test_proba[best_idx, class_id])
        else:
            # Fallback lấy dòng đầu tiên trong df có Target == class_name
            row_data = df[df['Target'] == class_name].drop(columns='Target').iloc[0].to_dict()
            conf = 1.0
            
        sample_cases[class_name] = {
            "class_id": int(class_id),
            "class_name": class_name,
            "sample_confidence": round(conf * 100, 2),
            "data": row_data
        }
        print(f"  + {class_name}: sample confidence {conf*100:.1f}%")
        
    os.makedirs('app', exist_ok=True)
    
    with open('app/sample_cases.json', 'w', encoding='utf-8') as f:
        json.dump(sample_cases, f, ensure_ascii=False, indent=2)
    print("Saved app/sample_cases.json")
    
    bundle = {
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
    
    joblib.dump(bundle, 'app/model_bundle.pkl')
    print("Saved app/model_bundle.pkl successfully!")

if __name__ == '__main__':
    main()
