"""
Module Benchmark Phân loại Phẳng (Flat Classification) toàn diện cho BGA.
So sánh 4 Panels:
1. 5-AISNP (Bộ tối thiểu kinh điển)
2. Kidd-55 (55 AISNPs chuẩn pháp y quốc tế)
3. Seldin-128 (128 AISNPs phân giải hỗn huyết)
4. Combined-170 (170 AISNPs hợp nhất Kidd + Seldin)

Đánh giá trên 2 cấp độ phân loại:
- Cấp độ 1: 5 Siêu quần thể lục địa (AFR, EUR, EAS, SAS, AMR)
- Cấp độ 2: 26 Quần thể chi tiết (Sub-populations)

Thuật toán đánh giá:
- Linear Support Vector Machine (Linear SVM)
- Random Forest Classifier (RF)
- Logistic Regression (LR)

Thước đo: Accuracy, Balanced Accuracy, Macro-F1, Micro-F1, MCC, 5-Fold Stratified CV.
"""

import os
import sys
import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    matthews_corrcoef, confusion_matrix, classification_report
)

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
TABLES_DIR = os.path.join(RESULTS_DIR, "tables")
os.makedirs(TABLES_DIR, exist_ok=True)

def benchmark_single_panel(df, snp_cols, panel_name, target_col="super_population"):
    """
    Huấn luyện và đánh giá trên 1 panel cụ thể với 5-Fold Stratified CV và 80/20 Holdout Test.
    """
    X = df[snp_cols]
    y = df[target_col]
    classes = np.unique(y)
    num_classes = len(classes)
    
    # 80/20 Holdout Split độc lập
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    models = {
        "Linear SVM": SVC(kernel="linear", probability=True, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=250, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42)
    }
    
    panel_summary = []
    
    # Đánh giá Holdout 20%
    for mname, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        
        acc = accuracy_score(y_test, pred)
        bal_acc = balanced_accuracy_score(y_test, pred)
        macro_f1 = f1_score(y_test, pred, average="macro", zero_division=0)
        micro_f1 = f1_score(y_test, pred, average="micro", zero_division=0)
        mcc = matthews_corrcoef(y_test, pred)
        
        # 5-Fold CV
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_accs = []
        cv_macro_f1s = []
        cv_mccs = []
        
        for tr_idx, val_idx in skf.split(X, y):
            m_cv = type(model)(**model.get_params())
            m_cv.fit(X.iloc[tr_idx], y.iloc[tr_idx])
            p_cv = m_cv.predict(X.iloc[val_idx])
            
            cv_accs.append(accuracy_score(y.iloc[val_idx], p_cv))
            cv_macro_f1s.append(f1_score(y.iloc[val_idx], p_cv, average="macro", zero_division=0))
            cv_mccs.append(matthews_corrcoef(y.iloc[val_idx], p_cv))
            
        # Kiểm tra riêng độ nhạy (Recall) của AMR nếu là phân loại 5 đại lục
        amr_recall = np.nan
        if target_col == "super_population" and "AMR" in classes:
            cm = confusion_matrix(y_test, pred, labels=classes)
            amr_idx = list(classes).index("AMR")
            amr_total = cm[amr_idx].sum()
            amr_correct = cm[amr_idx, amr_idx]
            amr_recall = amr_correct / amr_total if amr_total > 0 else 0
            
        panel_summary.append({
            "Panel": panel_name,
            "SNPs": len(snp_cols),
            "Target": f"{num_classes} Classes",
            "Model": mname,
            "Test Acc (%)": acc * 100,
            "Test Bal-Acc (%)": bal_acc * 100,
            "Test Macro-F1 (%)": macro_f1 * 100,
            "Test Micro-F1 (%)": micro_f1 * 100,
            "Test MCC": mcc,
            "CV 5-Fold Acc (%)": np.mean(cv_accs) * 100,
            "CV Acc Std (%)": np.std(cv_accs) * 100,
            "CV Macro-F1 (%)": np.mean(cv_macro_f1s) * 100,
            "CV MCC": np.mean(cv_mccs),
            "AMR Recall (%)": amr_recall * 100 if not np.isnan(amr_recall) else None
        })
        
    return panel_summary

def run_all_benchmarks():
    print(f"\n==================================================================")
    print(f"TIẾN HÀNH TOÀN DIỆN FLAT BENCHMARK TRÊN CÁC PANEL AISNP")
    print(f"==================================================================")
    
    # Danh sách các panel và file dữ liệu tương ứng
    panels_cfg = [
        ("5-AISNP", os.path.join(DATA_DIR, "genotype_matrix_5snp_clean.csv")),
        ("Kidd-55", os.path.join(DATA_DIR, "genotype_matrix_kidd55.csv")),
        ("Seldin-128", os.path.join(DATA_DIR, "genotype_matrix_seldin128.csv")),
        ("Combined-170", os.path.join(DATA_DIR, "genotype_matrix_combined170.csv"))
    ]
    
    all_results = []
    
    for pname, fpath in panels_cfg:
        if not os.path.exists(fpath):
            print(f"[-] Bỏ qua {pname}: chưa có file {fpath}")
            continue
            
        df = pd.read_csv(fpath)
        snp_cols = [c for c in df.columns if c.endswith("_add")]
        print(f"\n[+] Đang xử lý panel: {pname} ({len(snp_cols)} SNPs, {len(df)} mẫu)")
        
        # 1. Phân loại 5 Đại lục
        print(f"    -> Đang benchmark Cấp 1 (5 Đại lục)...")
        res_super = benchmark_single_panel(df, snp_cols, pname, target_col="super_population")
        all_results.extend(res_super)
        
        # 2. Phân loại 26 Quần thể chi tiết
        print(f"    -> Đang benchmark Cấp 2 (26 Quần thể)...")
        res_pop = benchmark_single_panel(df, snp_cols, pname, target_col="population")
        all_results.extend(res_pop)
        
    df_res = pd.DataFrame(all_results)
    out_csv = os.path.join(TABLES_DIR, "flat_benchmark_comparison.csv")
    df_res.to_csv(out_csv, index=False)
    print(f"\n[+] Đã lưu toàn bộ kết quả so sánh tại: {out_csv}")
    
    # In bảng tóm tắt đẹp mắt
    print("\n" + "="*95)
    print(f"{'BẢNG SO SÁNH HIỆU NĂNG PHÂN LOẠI PHẲNG (FLAT CLASSIFICATION)':^95}")
    print("="*95)
    
    summary_cols = ["Panel", "SNPs", "Target", "Model", "Test Acc (%)", "Test Macro-F1 (%)", "Test MCC", "CV 5-Fold Acc (%)", "AMR Recall (%)"]
    df_show = df_res[summary_cols].copy()
    for c in ["Test Acc (%)", "Test Macro-F1 (%)", "CV 5-Fold Acc (%)", "AMR Recall (%)"]:
        df_show[c] = df_show[c].apply(lambda x: f"{x:.2f}%" if pd.notna(x) else "-")
    df_show["Test MCC"] = df_show["Test MCC"].apply(lambda x: f"{x:.4f}")
    
    print(df_show.to_string(index=False))
    print("="*95)
    return df_res

if __name__ == "__main__":
    run_all_benchmarks()
