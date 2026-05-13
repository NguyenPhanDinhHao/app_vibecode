"""
Linear Regression App - Streamlit
Thiết kế: Navy & Cyan, tối giản hiện đại
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import io

# ─────────────────────────────────────────────
# PAGE CONFIG & GLOBAL STYLES
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Linear Regression Studio",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
/* ── Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500;600&display=swap');

/* ── Palette ── */
:root {
    --navy:      #0a1628;
    --navy-mid:  #0f2044;
    --navy-soft: #162a52;
    --cyan:      #00d4ff;
    --cyan-dim:  #00a8cc;
    --cyan-glow: rgba(0, 212, 255, 0.15);
    --text:      #e8f4fd;
    --text-dim:  #7da5c4;
    --border:    rgba(0, 212, 255, 0.18);
    --card:      rgba(15, 32, 68, 0.85);
}

/* ── Base ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--navy) !important;
    color: var(--text) !important;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--navy-mid) !important;
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] .stMarkdown h1,
[data-testid="stSidebar"] .stMarkdown h2,
[data-testid="stSidebar"] .stMarkdown h3 {
    color: var(--cyan) !important;
}

/* ── Main header ── */
.main-title {
    font-family: 'DM Mono', monospace;
    font-size: 2.4rem;
    font-weight: 500;
    color: var(--cyan);
    letter-spacing: -0.02em;
    margin-bottom: 0.1rem;
}
.main-sub {
    font-size: 0.95rem;
    color: var(--text-dim);
    margin-bottom: 2rem;
    letter-spacing: 0.04em;
}

/* ── Metric cards ── */
.metric-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 1rem;
    margin: 1.5rem 0;
}
.metric-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    text-align: center;
    backdrop-filter: blur(8px);
    transition: border-color 0.2s;
}
.metric-card:hover { border-color: var(--cyan); }
.metric-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.12em;
    color: var(--text-dim);
    text-transform: uppercase;
    margin-bottom: 0.4rem;
}
.metric-value {
    font-family: 'DM Mono', monospace;
    font-size: 2rem;
    font-weight: 500;
    color: var(--cyan);
}
.metric-desc {
    font-size: 0.72rem;
    color: var(--text-dim);
    margin-top: 0.2rem;
}

/* ── Section divider ── */
.section-title {
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.2em;
    color: var(--cyan-dim);
    text-transform: uppercase;
    margin: 2rem 0 1rem;
    display: flex;
    align-items: center;
    gap: 0.7rem;
}
.section-title::after {
    content: '';
    flex: 1;
    height: 1px;
    background: var(--border);
}

/* ── Prediction box ── */
.pred-box {
    background: linear-gradient(135deg, var(--navy-soft), var(--navy-mid));
    border: 1px solid var(--cyan);
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    box-shadow: 0 0 32px var(--cyan-glow);
}
.pred-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.75rem;
    letter-spacing: 0.18em;
    color: var(--text-dim);
    text-transform: uppercase;
}
.pred-value {
    font-family: 'DM Mono', monospace;
    font-size: 3rem;
    font-weight: 500;
    color: var(--cyan);
    margin: 0.3rem 0;
}

/* ── Streamlit widget overrides ── */
.stSelectbox label, .stMultiSelect label, .stSlider label,
.stNumberInput label, .stTextInput label {
    color: var(--text-dim) !important;
    font-size: 0.8rem !important;
    letter-spacing: 0.05em !important;
}
.stButton > button {
    background: transparent !important;
    border: 1px solid var(--cyan) !important;
    color: var(--cyan) !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 0.8rem !important;
    letter-spacing: 0.1em !important;
    border-radius: 8px !important;
    padding: 0.5rem 1.5rem !important;
    transition: background 0.2s, box-shadow 0.2s !important;
}
.stButton > button:hover {
    background: var(--cyan-glow) !important;
    box-shadow: 0 0 16px var(--cyan-glow) !important;
}
[data-testid="stFileUploader"] {
    background: var(--card) !important;
    border: 1px dashed var(--border) !important;
    border-radius: 10px !important;
}
.stDataFrame { border: 1px solid var(--border) !important; border-radius: 8px; }
div[data-testid="stExpander"] {
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    background: var(--card) !important;
}

/* ── Info / warning ── */
.stAlert { border-radius: 8px !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: var(--navy); }
::-webkit-scrollbar-thumb { background: var(--navy-soft); border-radius: 4px; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# PLOTLY THEME
# ─────────────────────────────────────────────
PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(10,22,40,0)",
    plot_bgcolor="rgba(10,22,40,0)",
    font=dict(family="DM Sans, sans-serif", color="#7da5c4"),
    xaxis=dict(gridcolor="rgba(0,212,255,0.08)", zerolinecolor="rgba(0,212,255,0.15)"),
    yaxis=dict(gridcolor="rgba(0,212,255,0.08)", zerolinecolor="rgba(0,212,255,0.15)"),
    margin=dict(l=40, r=20, t=40, b=40),
)
CYAN = "#00d4ff"
CYAN_DIM = "#00a8cc"
NAVY_SOFT = "#162a52"


# ─────────────────────────────────────────────
# DATA FUNCTIONS
# ─────────────────────────────────────────────
@st.cache_data
def load_file(uploaded) -> pd.DataFrame:
    """Đọc CSV hoặc Excel từ file upload."""
    name = uploaded.name.lower()
    if name.endswith(".csv"):
        # thử nhiều encoding phổ biến
        for enc in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
            try:
                return pd.read_csv(uploaded, encoding=enc)
            except UnicodeDecodeError:
                uploaded.seek(0)
        raise ValueError("Không đọc được file CSV.")
    elif name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded)
    else:
        raise ValueError("Chỉ hỗ trợ .csv, .xlsx, .xls")


def detect_numeric_cols(df: pd.DataFrame) -> list[str]:
    return df.select_dtypes(include=[np.number]).columns.tolist()


def detect_categorical_cols(df: pd.DataFrame) -> list[str]:
    return df.select_dtypes(include=["object", "category"]).columns.tolist()


def preprocess(
    df: pd.DataFrame,
    target: str,
    features: list[str],
) -> tuple[np.ndarray, np.ndarray, StandardScaler, dict[str, LabelEncoder], list[str]]:
    """
    Xử lý dữ liệu:
    - Xóa null
    - Label-encode cột chữ
    - StandardScaler cho features
    Trả về: X_scaled, y, scaler, encoders, feature_cols
    """
    cols = features + [target]
    data = df[cols].dropna().copy()

    encoders: dict[str, LabelEncoder] = {}
    cat_cols = [c for c in features if data[c].dtype == object or str(data[c].dtype) == "category"]

    for col in cat_cols:
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col].astype(str))
        encoders[col] = le

    X = data[features].values
    y = data[target].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, scaler, encoders, features


# ─────────────────────────────────────────────
# MODEL FUNCTIONS
# ─────────────────────────────────────────────
def train_model(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[LinearRegression, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Chia train/test, huấn luyện LinearRegression.
    Trả về: model, X_train, X_test, y_train, y_test
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model, X_train, X_test, y_train, y_test


def compute_metrics(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "y_pred": y_pred}


# ─────────────────────────────────────────────
# CHART FUNCTIONS
# ─────────────────────────────────────────────
def plot_actual_vs_predicted(y_test, y_pred) -> go.Figure:
    fig = go.Figure()
    # scatter points
    fig.add_trace(go.Scatter(
        x=y_test, y=y_pred, mode="markers",
        marker=dict(color=CYAN, size=6, opacity=0.7,
                    line=dict(color=CYAN_DIM, width=0.5)),
        name="Data points",
    ))
    # perfect prediction line
    mn, mx = float(min(y_test.min(), y_pred.min())), float(max(y_test.max(), y_pred.max()))
    fig.add_trace(go.Scatter(
        x=[mn, mx], y=[mn, mx], mode="lines",
        line=dict(color="#ff6b9d", width=1.5, dash="dash"),
        name="Perfect fit",
    ))
    fig.update_layout(
        **PLOT_LAYOUT,
        title=dict(text="Actual vs Predicted", font=dict(color=CYAN, size=14)),
        xaxis_title="Actual",
        yaxis_title="Predicted",
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#7da5c4")),
    )
    return fig


def plot_residuals(y_test, y_pred) -> go.Figure:
    residuals = y_test - y_pred
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=y_pred, y=residuals, mode="markers",
        marker=dict(color=CYAN, size=5, opacity=0.6),
        name="Residual",
    ))
    fig.add_hline(y=0, line_color="#ff6b9d", line_dash="dash", line_width=1.5)
    fig.update_layout(
        **PLOT_LAYOUT,
        title=dict(text="Residuals vs Predicted", font=dict(color=CYAN, size=14)),
        xaxis_title="Predicted",
        yaxis_title="Residual",
    )
    return fig


def plot_feature_importance(model, feature_names) -> go.Figure:
    coefs = model.coef_
    df_coef = pd.DataFrame({"Feature": feature_names, "Coefficient": coefs})
    df_coef["Abs"] = df_coef["Coefficient"].abs()
    df_coef = df_coef.sort_values("Abs", ascending=True)

    colors = [CYAN if c >= 0 else "#ff6b9d" for c in df_coef["Coefficient"]]

    fig = go.Figure(go.Bar(
        x=df_coef["Coefficient"], y=df_coef["Feature"],
        orientation="h",
        marker_color=colors,
        marker_line_width=0,
    ))
    fig.update_layout(
        **PLOT_LAYOUT,
        title=dict(text="Feature Coefficients", font=dict(color=CYAN, size=14)),
        xaxis_title="Coefficient value",
        height=max(250, len(feature_names) * 36),
    )
    return fig


def plot_distribution(y_test, y_pred) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=y_test, name="Actual",
        marker_color=CYAN, opacity=0.6, nbinsx=30,
    ))
    fig.add_trace(go.Histogram(
        x=y_pred, name="Predicted",
        marker_color="#ff6b9d", opacity=0.6, nbinsx=30,
    ))
    fig.update_layout(
        **PLOT_LAYOUT,
        barmode="overlay",
        title=dict(text="Distribution: Actual vs Predicted", font=dict(color=CYAN, size=14)),
        xaxis_title="Value",
        yaxis_title="Count",
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#7da5c4")),
    )
    return fig


# ─────────────────────────────────────────────
# SESSION STATE INIT
# ─────────────────────────────────────────────
for key in ("model", "scaler", "encoders", "feature_cols", "metrics", "y_test", "y_pred"):
    if key not in st.session_state:
        st.session_state[key] = None


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Cấu hình mô hình")
    test_size = st.slider("Tỷ lệ tập test", 0.1, 0.4, 0.2, 0.05,
                          help="Phần trăm dữ liệu dùng để kiểm tra mô hình")
    random_state = st.number_input("Random state", 0, 999, 42, step=1)

    st.markdown("---")
    st.markdown("### 📖 Hướng dẫn")
    st.markdown("""
1. **Upload** file CSV / Excel  
2. **Chọn** cột Target & Features  
3. Nhấn **Huấn luyện**  
4. Xem **chỉ số & biểu đồ**  
5. **Dự đoán** với dữ liệu mới
""")
    st.markdown("---")
    st.caption("Linear Regression Studio · v1.0")


# ─────────────────────────────────────────────
# MAIN HEADER
# ─────────────────────────────────────────────
st.markdown('<p class="main-title">📈 Linear Regression Studio</p>', unsafe_allow_html=True)
st.markdown('<p class="main-sub">UPLOAD · TRAIN · PREDICT</p>', unsafe_allow_html=True)

# ─────────────────────────────────────────────
# STEP 1 — UPLOAD
# ─────────────────────────────────────────────
st.markdown('<div class="section-title">01 — Upload dữ liệu</div>', unsafe_allow_html=True)

uploaded = st.file_uploader(
    "Chọn file CSV hoặc Excel",
    type=["csv", "xlsx", "xls"],
    label_visibility="collapsed",
)

if uploaded:
    try:
        df = load_file(uploaded)
    except Exception as e:
        st.error(f"Lỗi đọc file: {e}")
        st.stop()

    with st.expander(f"📋 Xem trước dữ liệu — {df.shape[0]:,} hàng × {df.shape[1]} cột", expanded=False):
        st.dataframe(df.head(50), use_container_width=True)

    col_info1, col_info2, col_info3 = st.columns(3)
    col_info1.metric("Tổng hàng", f"{df.shape[0]:,}")
    col_info2.metric("Tổng cột", df.shape[1])
    col_info3.metric("Giá trị null", int(df.isnull().sum().sum()))

    # ─────────────────────────────────────────
    # STEP 2 — CHỌN CỘT
    # ─────────────────────────────────────────
    st.markdown('<div class="section-title">02 — Chọn cột</div>', unsafe_allow_html=True)

    num_cols = detect_numeric_cols(df)
    all_cols = df.columns.tolist()

    col_a, col_b = st.columns([1, 2])
    with col_a:
        target = st.selectbox(
            "🎯 Cột mục tiêu (Target)",
            options=num_cols,
            help="Phải là cột số",
        )
    with col_b:
        feature_options = [c for c in all_cols if c != target]
        features = st.multiselect(
            "🔢 Cột đặc trưng (Features)",
            options=feature_options,
            default=[c for c in feature_options if c != target][:min(5, len(feature_options))],
        )

    if not features:
        st.warning("Vui lòng chọn ít nhất 1 cột Features.")
        st.stop()

    # Hiển thị cột chữ sẽ được mã hóa
    cat_in_features = [c for c in features if df[c].dtype == object]
    if cat_in_features:
        st.info(f"🔤 Các cột chữ sẽ được Label-Encode tự động: **{', '.join(cat_in_features)}**")

    # ─────────────────────────────────────────
    # STEP 3 — HUẤN LUYỆN
    # ─────────────────────────────────────────
    st.markdown('<div class="section-title">03 — Huấn luyện</div>', unsafe_allow_html=True)

    if st.button("🚀  Huấn luyện mô hình", use_container_width=False):
        with st.spinner("Đang xử lý & huấn luyện…"):
            try:
                X, y, scaler, encoders, feat_cols = preprocess(df, target, features)
                model, X_train, X_test, y_train, y_test = train_model(
                    X, y, test_size=test_size, random_state=int(random_state)
                )
                metrics = compute_metrics(model, X_test, y_test)

                # lưu vào session
                st.session_state.model        = model
                st.session_state.scaler       = scaler
                st.session_state.encoders     = encoders
                st.session_state.feature_cols = feat_cols
                st.session_state.metrics      = metrics
                st.session_state.y_test       = y_test
                st.session_state.y_pred       = metrics["y_pred"]
                st.success("✅ Huấn luyện thành công!")
            except Exception as e:
                st.error(f"Lỗi: {e}")

    # ─────────────────────────────────────────
    # STEP 4 — KẾT QUẢ
    # ─────────────────────────────────────────
    if st.session_state.model is not None:
        metrics = st.session_state.metrics
        y_test  = st.session_state.y_test
        y_pred  = st.session_state.y_pred
        model   = st.session_state.model

        st.markdown('<div class="section-title">04 — Chỉ số đánh giá</div>', unsafe_allow_html=True)

        st.markdown(f"""
<div class="metric-grid">
  <div class="metric-card">
    <div class="metric-label">MAE</div>
    <div class="metric-value">{metrics['MAE']:.4f}</div>
    <div class="metric-desc">Mean Absolute Error</div>
  </div>
  <div class="metric-card">
    <div class="metric-label">RMSE</div>
    <div class="metric-value">{metrics['RMSE']:.4f}</div>
    <div class="metric-desc">Root Mean Squared Error</div>
  </div>
  <div class="metric-card">
    <div class="metric-label">R²</div>
    <div class="metric-value">{metrics['R2']:.4f}</div>
    <div class="metric-desc">Coefficient of Determination</div>
  </div>
</div>
""", unsafe_allow_html=True)

        # Charts
        st.markdown('<div class="section-title">05 — Biểu đồ trực quan</div>', unsafe_allow_html=True)

        ch1, ch2 = st.columns(2)
        with ch1:
            st.plotly_chart(plot_actual_vs_predicted(y_test, y_pred),
                            use_container_width=True)
        with ch2:
            st.plotly_chart(plot_residuals(y_test, y_pred),
                            use_container_width=True)

        ch3, ch4 = st.columns(2)
        with ch3:
            st.plotly_chart(plot_feature_importance(model, st.session_state.feature_cols),
                            use_container_width=True)
        with ch4:
            st.plotly_chart(plot_distribution(y_test, y_pred),
                            use_container_width=True)

        # Model info
        with st.expander("🔍 Chi tiết mô hình"):
            coef_df = pd.DataFrame({
                "Feature":     st.session_state.feature_cols,
                "Coefficient": model.coef_,
            }).sort_values("Coefficient", key=abs, ascending=False)
            st.dataframe(coef_df, use_container_width=True)
            st.markdown(f"**Intercept:** `{model.intercept_:.6f}`")

        # ─────────────────────────────────────
        # STEP 5 — DỰ ĐOÁN
        # ─────────────────────────────────────
        st.markdown('<div class="section-title">06 — Dự đoán dữ liệu mới</div>', unsafe_allow_html=True)

        feat_cols  = st.session_state.feature_cols
        scaler     = st.session_state.scaler
        encoders   = st.session_state.encoders

        input_vals = {}
        n_cols = min(3, len(feat_cols))
        rows = [feat_cols[i:i+n_cols] for i in range(0, len(feat_cols), n_cols)]

        for row in rows:
            cols_row = st.columns(len(row))
            for col_w, feat in zip(cols_row, row):
                with col_w:
                    if feat in encoders:
                        choices = list(encoders[feat].classes_)
                        val = st.selectbox(f"{feat}", choices, key=f"pred_{feat}")
                        input_vals[feat] = encoders[feat].transform([val])[0]
                    else:
                        col_min = float(df[feat].min())
                        col_max = float(df[feat].max())
                        col_mean = float(df[feat].mean())
                        val = st.number_input(
                            f"{feat}",
                            value=round(col_mean, 4),
                            key=f"pred_{feat}",
                        )
                        input_vals[feat] = val

        if st.button("🎯  Dự đoán", use_container_width=False):
            try:
                input_arr = np.array([[input_vals[f] for f in feat_cols]])
                input_scaled = scaler.transform(input_arr)
                prediction = model.predict(input_scaled)[0]

                st.markdown(f"""
<div class="pred-box">
  <div class="pred-label">Kết quả dự đoán · {target}</div>
  <div class="pred-value">{prediction:.4f}</div>
</div>
""", unsafe_allow_html=True)
            except Exception as e:
                st.error(f"Lỗi dự đoán: {e}")

else:
    # Empty state
    st.markdown("""
<div style="text-align:center; padding: 4rem 2rem; border: 1px dashed rgba(0,212,255,0.2);
     border-radius: 16px; margin-top: 2rem;">
  <div style="font-size:3rem; margin-bottom:1rem;">📂</div>
  <div style="font-family:'DM Mono',monospace; color:#00d4ff; font-size:1rem;">
    Upload file CSV hoặc Excel để bắt đầu
  </div>
  <div style="color:#7da5c4; font-size:0.85rem; margin-top:0.5rem;">
    Hỗ trợ .csv · .xlsx · .xls
  </div>
</div>
""", unsafe_allow_html=True)
