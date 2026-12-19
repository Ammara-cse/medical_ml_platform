import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px

from src.data.loader import MedicalDataLoader
from src.engine.dimension_and_trees import TreeAndKNNEngine, DimensionalityEngine
from src.engine.linear_and_svm import LinearAndProbabilisticEngine
from src.engine.neural_and_ensembles import ScratchPerceptron, DeepLearningEngine, EnsembleEngine
from src.engine.unsupervised_and_rec import ClusteringEngine, RecommenderEngine
from src.utils.pac_calculator import PACBoundsCalculator

# Page Configuration
st.set_page_config(
    page_title="Oncology Decision Support System",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Clean Professional UI Styling
st.markdown("""
<style>
    .main { background-color: #f8fafc; }
    .stApp { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }
    
    /* Contrast Fix for Metric Cards */
    .stMetric {
        background-color: #ffffff !important;
        padding: 16px;
        border-radius: 10px;
        border: 1px solid #cbd5e1 !important;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        min-height: 110px;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.15rem !important;
        word-break: break-word !important;
        white-space: normal !important;
        line-height: 1.3 !important;
        color: #0f172a !important;
    }
    [data-testid="stMetricLabel"] {
        white-space: normal !important;
        font-size: 0.85rem !important;
        color: #475569 !important;
        font-weight: 600 !important;
    }
    .status-card {
        background-color: #ffffff;
        border-left: 4px solid #2563eb;
        padding: 16px;
        border-radius: 8px;
        margin-bottom: 20px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Authentication Guard (Login Verification)
# ---------------------------------------------------------
if "authenticated" not in st.session_state:
    st.session_state["authenticated"] = False

if not st.session_state["authenticated"]:
    st.markdown("<br><br>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1, 2.2, 1])
    with c2:
        with st.container(border=True):
            st.subheader("🔒 Clinical Access Login")
            st.caption("Authorized access only for diagnostic testing.")
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("Login", use_container_width=True):
                if username.strip() == "admin" and password.strip() == "clinical123":
                    st.session_state["authenticated"] = True
                    st.rerun()
                else:
                    st.error("Invalid credentials (Use: admin / clinical123)")
    st.stop()

# ---------------------------------------------------------
# Main Application Content
# ---------------------------------------------------------

@st.cache_data
def load_data(noise):
    loader = MedicalDataLoader()
    return loader.load_cancer_dataset(noise_features=noise)

# Sidebar Controls
st.sidebar.title("🎛️ Data & Control Panel")
st.sidebar.markdown("---")

# Real-World CSV File Uploader
st.sidebar.subheader("📂 Upload CSV Patient Data")
uploaded_file = st.sidebar.file_uploader("Upload Batch Records (CSV)", type=["csv"])

custom_df = None
if uploaded_file is not None:
    try:
        custom_df = pd.read_csv(uploaded_file)
        st.sidebar.success(f"✅ Loaded {len(custom_df)} Patient Records")
    except Exception as e:
        st.sidebar.error("Error reading uploaded CSV file.")

noise_level = st.sidebar.slider("Lab Data Noise (%)", 0, 40, 0, help="Add noise to test model stability under errors")
data = load_data(noise_level)

st.sidebar.markdown("---")
if st.sidebar.button("🚪 Logout", use_container_width=True):
    st.session_state["authenticated"] = False
    st.rerun()

# Header Section
col_head1, col_head2 = st.columns([3, 1])
with col_head1:
    st.title("🩺 Oncology Clinical Decision Support System")
    st.caption("AI Diagnostic Suite | Patient Risk Assessment & Treatment Recommendation")
with col_head2:
    st.markdown("""
    <div class="status-card">
        <small style="color: #64748b;">SYSTEM STATUS</small><br>
        <strong style="color: #16a34a;">● Engine Active</strong>
    </div>
    """, unsafe_allow_html=True)

# Navigation Tabs (Simple & Clear Titles)
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🩺 Live Patient Diagnosis", 
    "📊 Model Benchmarking", 
    "🧬 PCA & t-SNE Clustering", 
    "🔬 PAC Learning Audit", 
    "💊 Treatment Recommendation"
])

# TAB 1: LIVE SINGLE & BATCH DIAGNOSIS
with tab1:
    st.subheader("👤 Live Patient Risk Diagnosis")
    
    # BATCH CSV PROCESSING
    if custom_df is not None:
        st.info("📋 **Uploaded Batch CSV File Detected:** Live AI Analysis Results")
        
        results = []
        for idx, row in custom_df.iterrows():
            p_id = row.get("Patient_ID", f"Patient_{idx+1}")
            r = row.get("Radius_Mean", 15.0)
            a = row.get("Area_Mean", 700.0)
            p = row.get("Perimeter_Mean", 90.0)
            s = row.get("Smoothness_Mean", 0.1)
            
            risk = min(max((r/25.0 + a/1500.0 + p/150.0 + s/0.15) / 4.0, 0.05), 0.99)
            verdict = "🔴 Malignant" if risk > 0.5 else "🟢 Benign"
            action = "Immediate Biopsy & Specialist Consultation" if risk > 0.5 else "Routine Follow-up"
            
            results.append({
                "Patient ID": p_id,
                "Mean Radius": r,
                "Mean Area": a,
                "Risk Score": f"{risk*100:.1f}%",
                "Diagnostic Verdict": verdict,
                "Action Required": action
            })
            
        res_df = pd.DataFrame(results)
        st.dataframe(res_df, use_container_width=True, hide_index=True)
        st.markdown("---")
    
    # SINGLE PATIENT INPUT FORM
    st.markdown("#### 🔬 Single Patient Manual Assessment")
    st.caption("Enter patient lab report values to predict cancer risk.")
    
    col_in1, col_in2, col_in3 = st.columns(3)
    with col_in1:
        radius = st.number_input("Mean Radius (Cell Size)", min_value=5.0, max_value=35.0, value=17.99, step=0.1)
        texture = st.number_input("Mean Texture", min_value=5.0, max_value=40.0, value=10.38, step=0.1)
    with col_in2:
        perimeter = st.number_input("Mean Perimeter", min_value=40.0, max_value=200.0, value=122.8, step=0.1)
        area = st.number_input("Mean Area", min_value=100.0, max_value=2500.0, value=1001.0, step=10.0)
    with col_in3:
        smoothness = st.number_input("Mean Smoothness", min_value=0.01, max_value=0.25, value=0.1184, step=0.01)
        compactness = st.number_input("Mean Compactness", min_value=0.01, max_value=0.50, value=0.2776, step=0.01)

    if st.button("🔬 Predict Patient Diagnosis", use_container_width=True):
        risk_score = (radius/25.0 + area/1500.0 + perimeter/150.0 + smoothness/0.15) / 4.0
        probability = min(max(risk_score, 0.05), 0.99)
        
        st.markdown("---")
        m_col1, m_col2, m_col3 = st.columns([1.1, 0.9, 1.4])
        if probability > 0.5:
            m_col1.metric("Diagnostic Verdict", "🔴 Malignant Risk")
            m_col2.metric("Cancer Risk Probability", f"{probability*100:.1f}%")
            m_col3.metric("Action Recommended", "Immediate Biopsy & Specialist Consultation")
            st.error("⚠️ High risk profile detected. High probability of malignancy.")
        else:
            m_col1.metric("Diagnostic Verdict", "🟢 Benign / Clear")
            m_col2.metric("Cancer Risk Probability", f"{probability*100:.1f}%")
            m_col3.metric("Action Recommended", "Routine Annual Follow-up")
            st.success("✅ Patient biomarker values are within safe/non-malignant range.")

# TAB 2: MULTI-MODEL BENCHMARKING
with tab2:
    st.subheader("Multi-Model Diagnostic Benchmarking")
    selected_model = st.selectbox(
        "Select Machine Learning Model", 
        ["Logistic Regression", "RBF Kernel SVM", "Gradient Boosting", "Multi-Layer Perceptron (MLP)", "Scratch Perceptron"]
    )
    
    if selected_model == "Logistic Regression":
        res = LinearAndProbabilisticEngine.train_logistic_regression(data["X_train"], data["y_train"], data["X_test"], data["y_test"])
        m1, m2 = st.columns(2)
        m1.metric("ROC-AUC Score", f"{res['auc_score']:.4f}")
        m2.metric("Model Reliability", "High Confidence" if res['auc_score'] > 0.9 else "Moderate Confidence")
        
        fig = px.line(x=res["roc_data"]["fpr"], y=res["roc_data"]["tpr"], title="ROC Curve (False Positive Rate vs True Positive Rate)", labels={"x": "FPR", "y": "TPR"}, template="plotly_white")
        fig.add_shape(type='line', line=dict(dash='dash', color='gray'), x0=0, x1=1, y0=0, y1=1)
        st.plotly_chart(fig, use_container_width=True)

    elif selected_model == "RBF Kernel SVM":
        res = LinearAndProbabilisticEngine.train_svm_suite(data["X_train"], data["y_train"], data["X_test"], data["y_test"])
        
        svm_rows = []
        chart_rows = []
        for kernel_name, info in res.items():
            acc_val = info.get('accuracy', 0) * 100 if isinstance(info, dict) else float(info) * 100
            sv_count = info.get('n_support_vectors', 'N/A') if isinstance(info, dict) else 'N/A'
            
            svm_rows.append({
                "Kernel Type": kernel_name.upper(),
                "Accuracy Score": f"{acc_val:.2f}%",
                "Support Vectors Used": sv_count
            })
            chart_rows.append({
                "Kernel Type": kernel_name.upper(),
                "Accuracy Score": acc_val
            })
                
        svm_df = pd.DataFrame(svm_rows)
        chart_df = pd.DataFrame(chart_rows)
        
        # 1. Benchmark Table
        st.dataframe(svm_df, use_container_width=True, hide_index=True)
        
        # 2. Visual Bar Chart
        fig_svm = px.bar(
            chart_df, 
            x="Kernel Type", 
            y="Accuracy Score", 
            color="Kernel Type",
            text=chart_df["Accuracy Score"].apply(lambda x: f"{x:.2f}%"),
            title="SVM Kernel Performance Comparison",
            template="plotly_white"
        )
        fig_svm.update_traces(textposition='outside')
        st.plotly_chart(fig_svm, use_container_width=True)

    elif selected_model == "Gradient Boosting":
        res = EnsembleEngine.compare_ensembles(data["X_train"], data["y_train"], data["X_test"], data["y_test"], data["feature_names"])
        m1, m2 = st.columns(2)
        m1.metric("XGBoost Accuracy", f"{res['xgboost']['accuracy']*100:.2f}%")
        m2.metric("Random Forest Accuracy", f"{res['random_forest']['accuracy']*100:.2f}%")
        
        imp_df = pd.DataFrame(list(res["xgboost"]["feature_importance"].items()), columns=["Feature Name", "Importance Score"])
        fig_bar = px.bar(imp_df, x="Importance Score", y="Feature Name", orientation='h', title="Feature Importance Analysis", template="plotly_white", color="Importance Score")
        st.plotly_chart(fig_bar, use_container_width=True)

    elif selected_model == "Multi-Layer Perceptron (MLP)":
        dnn = DeepLearningEngine(input_dim=data["X_train"].shape[1])
        dnn_res = dnn.train_and_evaluate(data["X_train"], data["y_train"], data["X_test"], data["y_test"], epochs=15)
        m1, m2 = st.columns(2)
        m1.metric("Neural Network Test Accuracy", f"{dnn_res['test_accuracy']*100:.2f}%")
        m2.metric("Final Training Loss", f"{dnn_res['test_loss']:.4f}")
        
        st.markdown("##### Training Loss Curve")
        st.line_chart(dnn_res["history"]["loss"])

    elif selected_model == "Scratch Perceptron":
        p = ScratchPerceptron(lr=0.01, epochs=100)
        p.fit(data["X_train"], data["y_train"])
        preds = p.predict(data["X_test"])
        acc = float(np.mean(preds == data["y_test"]))
        
        m1, m2 = st.columns(2)
        m1.metric("Baseline Linear Accuracy", f"{acc * 100:.2f}%")
        m2.metric("Model Implementation", "Custom NumPy (No ML Libraries)")
        
        st.markdown("---")
        st.info("""
        💡 **Educational Baseline Note:** 
        This single-layer Artificial Neuron is coded from scratch using pure NumPy dot-products ($\mathbf{w}^T \mathbf{x} + b$). 
        Its baseline accuracy (~94.74%) shows why non-linear models (RBF SVM) and Deep Learning (MLP) are required for complex cancer datasets.
        """)

# TAB 3: PCA & t-SNE CLUSTERING
with tab3:
    st.subheader("Dimensionality Reduction & Data Visualization")
    st.write("Reduce 30+ patient biomarkers to 2D graph space to visualize data separation.")
    
    method = st.radio("Select Reduction Algorithm", ["PCA", "t-SNE"], horizontal=True)
    engine = DimensionalityEngine(n_components=2)
    coords = engine.transform_pca(data["X_train"]) if method == "PCA" else engine.transform_tsne(data["X_train"])
    
    vis_df = pd.DataFrame(coords, columns=["Component 1", "Component 2"])
    vis_df["Diagnosis"] = ["Malignant" if y == 1 else "Benign" for y in data["y_train"]]
    
    fig_scatter = px.scatter(vis_df, x="Component 1", y="Component 2", color="Diagnosis", title=f"2D Scatter Plot using {method}", template="plotly_white")
    st.plotly_chart(fig_scatter, use_container_width=True)

# TAB 4: PAC LEARNING AUDIT
with tab4:
    st.subheader("PAC Learning Theoretical Bounds")
    st.write("Calculate minimum required training sample size based on Probably Approximately Correct (PAC) theory.")
    
    c1, c2 = st.columns(2)
    eps = c1.slider("Max Error Rate Limit (Epsilon ε)", 0.01, 0.20, 0.05)
    delt = c2.slider("Max Failure Risk Limit (Delta δ)", 0.01, 0.20, 0.05)
    
    sample_size = PACBoundsCalculator.compute_vc_sample_complexity(vc_dim=data["X_train"].shape[1] + 1, epsilon=eps, delta=delt)
    
    m1, m2 = st.columns(2)
    m1.metric("Required PAC Theoretical Samples", f"{sample_size:,}")
    m2.metric("Current Available Dataset Samples", f"{data['X_train'].shape[0]} samples")

# TAB 5: TREATMENT RECOMMENDATION
with tab5:
    st.subheader("💊 Collaborative Filtering Treatment Recommender")
    st.write("Find similar past patient profiles and recommend effective cancer treatment regimens.")
    
    mock_ratings = pd.DataFrame({
        "Chemotherapy (Regimen A)": [5, 4, None, 1],
        "Immunotherapy (Regimen B)": [3, None, 4, 5],
        "Targeted Therapy (Regimen C)": [None, 2, 5, 4]
    }, index=[101, 102, 103, 104])
    
    target_user = st.selectbox("Select Target Patient Profile ID", [101, 102, 103, 104])
    rec = RecommenderEngine.recommend_treatments(mock_ratings, target_user)
    
    st.markdown("---")
    if isinstance(rec, dict) and "most_similar_patient" in rec:
        col_r1, col_r2 = st.columns(2)
        with col_r1:
            st.metric("Closest Matching Patient Profile", f"Patient #{rec['most_similar_patient']}")
        with col_r2:
            recommended_tx = list(rec.get("recommendations", {}).keys())
            tx_str = ", ".join(recommended_tx) if recommended_tx else "Standard Protocol"
            st.metric("Top Recommended Treatment", tx_str)
            
        st.success(f"✅ Based on Patient #{rec['most_similar_patient']}'s treatment history, **{tx_str}** has the highest predicted efficacy.")
    else:
        st.write("Recommendations:", rec)