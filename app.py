import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
import streamlit as st
from mlxtend.frequent_patterns import apriori, association_rules
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.tree import DecisionTreeClassifier, export_graphviz

st.set_page_config(
    page_title="관광 소비·패키지 전략 대시보드",
    page_icon="🧭",
    layout="wide",
)

st.markdown(
    """
    <style>
        .block-container {padding-top: 1.5rem; padding-bottom: 2.5rem; max-width: 1200px;}
        div[data-testid="stMetric"] {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 12px 16px;
        }
        .lead-box {
            background: #f8fafc;
            border-left: 4px solid #0f766e;
            padding: 12px 16px;
            border-radius: 6px;
            margin-bottom: 14px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

VIS_LABELS = {
    "vis_1": "자연관광지",
    "vis_2": "역사·유적·종교",
    "vis_3": "문화시설",
    "vis_4": "상업지구",
    "vis_5": "vis_5",
    "vis_6": "vis_6",
    "vis_7": "산책로·둘레길",
    "vis_8": "vis_8",
    "vis_10": "vis_10(코드B 확인)",
    "vis_11": "vis_11(코드B 확인)",
    "vis_12": "vis_12",
    "vis_13": "vis_13",
}

LEAKAGE_COLS = {"local_spend", "high_spend", "high_spend_dyn", "act_spend", "lodge_spend", "adv_spend"}

def fmt_vis_set(items) -> str:
    if isinstance(items, (set, frozenset, list, tuple)):
        names = [VIS_LABELS.get(str(x), str(x)) for x in sorted(items, key=str)]
    else:
        names = [VIS_LABELS.get(str(items), str(items))]
    return " + ".join(names)

def translate_cond(text: str) -> str:
    mapping = {
        "trip_days": "숙박일수",
        "is_stay": "숙박여부",
        "stay_min": "체류시간(분)",
        "visit_cnt": "방문지 수",
        "TRAVEL_COMPANIONS_NUM": "동반인원수",
        "TRAVEL_NUM": "여행횟수",
        "TRAVEL_STATUS_ACCOMPANY_나홀로 여행": "나홀로여행",
        "TRAVEL_STATUS_ACCOMPANY_3인 이상 여행(가족 외)": "3인+동반(가족외)",
    }
    out = text
    for k, v in mapping.items():
        out = out.replace(k, v)
    for k, v in VIS_LABELS.items():
        out = out.replace(k, v)
    return out

@st.cache_data(show_spinner=False)
def load_csv_cached(source) -> pd.DataFrame:
    return pd.read_csv(source)

@st.cache_data(show_spinner=False)
def mine_rules_cached(basket_df: pd.DataFrame, min_support: float, min_lift: float) -> pd.DataFrame:
    if basket_df.empty or basket_df.shape[1] == 0:
        return pd.DataFrame()
    freq = apriori(basket_df, min_support=min_support, use_colnames=True)
    if freq.empty:
        return pd.DataFrame()
    rules = association_rules(freq, metric="lift", min_threshold=min_lift)
    if rules.empty:
        return pd.DataFrame()
    return rules.sort_values(["lift", "confidence", "support"], ascending=[False, False, False]).reset_index(drop=True)

def extract_high_rules(clf: DecisionTreeClassifier, features: list[str], min_samples: int) -> pd.DataFrame:
    tree_ = clf.tree_
    rows = []

    def walk(node: int, conds: list[str]):
        if tree_.feature[node] != -2:
            feat = features[tree_.feature[node]]
            th = tree_.threshold[node]
            walk(tree_.children_left[node], conds + [f"{feat} <= {th:.1f}"])
            walk(tree_.children_right[node], conds + [f"{feat} > {th:.1f}"])
        else:
            vals = tree_.value[node][0]
            total = int(np.sum(vals))
            high = int(vals[1]) if len(vals) > 1 else 0
            if int(np.argmax(vals)) == 1 and total >= min_samples:
                rate = (high / total * 100) if total else 0.0
                cond_str = " & ".join(translate_cond(c) for c in conds) if conds else "전체"
                rows.append({
                    "고소비 타겟 조건": cond_str,
                    "고소비 / 전체": f"{high:,} / {total:,}명",
                    "고소비 비율(%)": round(rate, 1),
                    "_n": total,
                })

    walk(0, [])
    if not rows:
        return pd.DataFrame(columns=["순위", "고소비 타겟 조건", "고소비 / 전체", "고소비 비율(%)"])
    df_r = pd.DataFrame(rows).sort_values(["고소비 비율(%)", "_n"], ascending=[False, False]).drop(columns=["_n"])
    df_r.insert(0, "순위", range(1, len(df_r) + 1))
    return df_r

def resolve_data_path(rel_candidates: list[str]) -> Path | None:
    for p in rel_candidates:
        path = Path(p)
        if path.exists():
            return path
    return None

# ---------------------------------------------------------------------
# [핵심기능 1] 사이드바 전역 제어판
# ---------------------------------------------------------------------
with st.sidebar:
    st.header("분석 조건 제어")
    up_train = st.file_uploader("학습용 CSV 교체 (선택)", type=["csv"])
    up_val = st.file_uploader("검증용 CSV 교체 (선택)", type=["csv"])
    top_pct = st.slider("고소비 기준 (상위 %)", 10, 50, 30, step=5)
    max_depth = st.slider("의사결정나무 깊이", 2, 5, 4)
    min_leaf_n = st.slider("규칙 최소 표본 수", 5, 50, 20, step=5)
    st.divider()
    min_sup = st.slider("최소 지지도 (Support)", 0.05, 0.30, 0.10, step=0.05)
    min_lift = st.slider("최소 향상도 (Lift)", 1.00, 1.50, 1.00, step=0.05)

default_train = resolve_data_path(["data/df_encoded.csv", "df_encoded.csv"])
default_val = resolve_data_path(["data/val_encoded.csv", "val_encoded.csv"])

if up_train is not None:
    train_df = load_csv_cached(up_train)
elif default_train is not None:
    train_df = load_csv_cached(default_train)
else:
    st.error("`df_encoded.csv`가 없습니다. 코랩에서 저장한 뒤 `data/df_encoded.csv` 또는 저장소 루트에 올려주세요.")
    st.stop()

val_df = load_csv_cached(up_val) if up_val is not None else (load_csv_cached(default_val) if default_val is not None else None)

target_col = "local_spend" if "local_spend" in train_df.columns else train_df.select_dtypes("number").columns[-1]
cutoff = float(train_df[target_col].quantile(1 - top_pct / 100.0))
train_df = train_df.copy()
train_df["high_spend_dyn"] = (train_df[target_col] >= cutoff).astype(int)

feature_cols = [
    c for c in train_df.select_dtypes(include="number").columns
    if c not in LEAKAGE_COLS
]
X_train = train_df[feature_cols].fillna(0)
y_reg_train = train_df[target_col].fillna(train_df[target_col].median())
y_clf_train = train_df["high_spend_dyn"]

vis_cols = [c for c in train_df.columns if c.startswith("vis_")]

st.title("고소비 방문객 분석 & 제휴 패키지 대시보드")
st.markdown(
    '<div class="lead-box"><b>흐름:</b> 1. OLS 소비요인 → 2. 의사결정나무 타겟 → 3. Apriori 제휴 패키지 → 4. 가상 방문객 시뮬레이터</div>',
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs([
    "1. OLS 소비요인",
    "2. 의사결정나무 타겟",
    "3. Apriori 패키지",
    "4. 가상 방문객 시뮬레이터",
])

# [핵심기능 2] OLS 다중회귀
ols_model = sm.OLS(y_reg_train, sm.add_constant(X_train, has_constant="add")).fit()
with tab1:
    st.subheader("현지 소비액 영향 요인 (OLS)")
    c1, c2, c3 = st.columns(3)
    c1.metric("학습 R²", f"{ols_model.rsquared:.3f}")
    c2.metric("평균 현지 소비액", f"{y_reg_train.mean():,.0f}원")
    if val_df is not None and target_col in val_df.columns:
        X_val = val_df.reindex(columns=feature_cols, fill_value=0).fillna(0)
        y_val_pred = ols_model.predict(sm.add_constant(X_val, has_constant="add"))
        c3.metric("검증 MAE", f"{mean_absolute_error(val_df[target_col], y_val_pred):,.0f}원")
    else:
        c3.metric("표본 수", f"{len(train_df):,}건")

    coef_df = pd.DataFrame({
        "변수": ols_model.params.index,
        "회귀계수": ols_model.params.values,
        "p-value": ols_model.pvalues.values,
    })
    coef_df = coef_df[coef_df["변수"] != "const"].copy()
    coef_df["유의성"] = np.where(coef_df["p-value"] < 0.05, "유의", "비유의")
    coef_df = coef_df.reindex(coef_df["회귀계수"].abs().sort_values(ascending=False).index)

    lcol, rcol = st.columns([1.2, 1])
    with lcol:
        st.dataframe(coef_df.head(10).round(3), use_container_width=True, hide_index=True)
    with rcol:
        st.bar_chart(coef_df.head(8).set_index("변수")[["회귀계수"]], height=300)

# [핵심기능 3] 의사결정나무
tree_model = DecisionTreeClassifier(max_depth=max_depth, random_state=42).fit(X_train, y_clf_train)
with tab2:
    st.subheader(f"상위 {top_pct}% 고소비 타겟 규칙 (의사결정나무)")
    m1, m2, m3 = st.columns(3)
    m1.metric("고소비 기준선", f"{cutoff:,.0f}원")
    m2.metric("고소비군 비율", f"{y_clf_train.mean()*100:.1f}%")
    if val_df is not None and target_col in val_df.columns:
        X_val = val_df.reindex(columns=feature_cols, fill_value=0).fillna(0)
        y_val_cls = (val_df[target_col] >= cutoff).astype(int)
        m3.metric("검증 정확도", f"{accuracy_score(y_val_cls, tree_model.predict(X_val)):.3f}")
    else:
        m3.metric("나무 깊이", f"{max_depth}")

    tcol, rcol = st.columns([1.15, 1])
    with tcol:
        dot = export_graphviz(
            tree_model,
            out_file=None,
            feature_names=feature_cols,
            class_names=["일반(0)", "고소비(1)"],
            impurity=False,
            filled=True,
        )
        st.graphviz_chart(dot, use_container_width=True)
    with rcol:
        st.markdown("**고소비 규칙 요약 표**")
        st.dataframe(extract_high_rules(tree_model, feature_cols, min_leaf_n), use_container_width=True, hide_index=True)

# [핵심기능 4] Apriori 연관분석 + [추가기능 2] 기획안 다운로드
high_train = train_df[train_df["high_spend_dyn"] == 1]
basket_high = (high_train[vis_cols] > 0) if vis_cols else pd.DataFrame()
rules_all = mine_rules_cached(basket_high, min_sup, min_lift)

with tab3:
    st.subheader("고소비층 제휴 패키지 추천 (Apriori)")
    hub_opts = ["전체"] + [f"{c} ({VIS_LABELS.get(c, c)})" for c in vis_cols]
    hub_sel = st.selectbox("중심 허브 장소 필터", hub_opts)

    if rules_all.empty:
        st.info("현재 슬라이더 조건에 맞는 규칙이 없습니다. 최소 지지도를 낮춰보세요.")
        view_df = pd.DataFrame()
    else:
        view_df = rules_all.copy()
        if hub_sel != "전체":
            hub_code = hub_sel.split(" ")[0]
            view_df = view_df[
                view_df.apply(lambda r: (hub_code in r["antecedents"]) or (hub_code in r["consequents"]), axis=1)
            ]
        view_df["추천 조합"] = (
            view_df["antecedents"].apply(fmt_vis_set) + " → " + view_df["consequents"].apply(fmt_vis_set)
        )
        show_df = view_df[["추천 조합", "support", "confidence", "lift"]].rename(
            columns={"support": "지지도", "confidence": "신뢰도", "lift": "향상도"}
        ).head(15).round(3)
        st.dataframe(show_df, use_container_width=True, hide_index=True)

        st.divider()
        d1, d2 = st.columns(2)
        d1.download_button(
            "추천 패키지 CSV 다운로드",
            data=show_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="recommended_packages.csv",
            mime="text/csv",
            use_container_width=True,
        )
        md_doc = (
            f"# 제휴 패키지 기획안 (상위 {top_pct}% 고소비층)\n"
            f"- 최소 지지도: {min_sup:.2f}, 최소 향상도: {min_lift:.2f}\n\n"
            + show_df.to_markdown(index=False)
        )
        d2.download_button(
            "기획안 Markdown 다운로드",
            data=md_doc.encode("utf-8"),
            file_name="package_proposal.md",
            mime="text/markdown",
            use_container_width=True,
        )

# [추가기능 1] 가상 방문객 시뮬레이터 (선택형 목록 + 자동 추천 폴백)
with tab4:
    st.subheader("가상 방문객 시뮬레이터")
    st.caption("미선택 항목은 학습 데이터 평균값으로 보정됩니다.")

    c1, c2, c3, c4 = st.columns(4)
    stay_choice = c1.selectbox("숙박 유형", ["당일치기", "1박 이상"])
    acc_choice = c2.radio("동반 형태", ["동반 여행", "나홀로 여행"])
    stay_hr = c3.slider("체류 시간 (시간)", 1.0, 16.0, 9.0, step=0.5)
    vis_choice = c4.selectbox(
        "선호 출발 방문지",
        [f"{c} ({VIS_LABELS.get(c, c)})" for c in vis_cols] if vis_cols else ["없음"],
    )

    sim_dict = X_train.mean().to_dict()
    if "trip_days" in sim_dict:
        sim_dict["trip_days"] = 1.0 if stay_choice == "당일치기" else 2.0
    if "is_stay" in sim_dict:
        sim_dict["is_stay"] = 0.0 if stay_choice == "당일치기" else 1.0
    if "stay_min" in sim_dict:
        sim_dict["stay_min"] = stay_hr * 60.0
    solo_col = "TRAVEL_STATUS_ACCOMPANY_나홀로 여행"
    if solo_col in sim_dict:
        sim_dict[solo_col] = 1.0 if acc_choice == "나홀로 여행" else 0.0

    sim_X = pd.DataFrame([sim_dict])[feature_cols].fillna(0)
    pred_amt = float(ols_model.predict(sm.add_constant(sim_X, has_constant="add")).iloc[0])
    high_prob = float(tree_model.predict_proba(sim_X)[0][1]) * 100.0

    s1, s2, s3 = st.columns(3)
    s1.metric("예상 현지 소비액 (OLS)", f"{pred_amt:,.0f}원")
    s2.metric(f"상위 {top_pct}% 고소비 확률", f"{high_prob:.1f}%")

    selected_vis = vis_choice.split(" ")[0]
    matched = pd.DataFrame()
    fallback = False
    if not rules_all.empty:
        matched = rules_all[rules_all["antecedents"].apply(lambda s: selected_vis in s)]
        if matched.empty:
            matched = rules_all.head(1)
            fallback = True

    if not matched.empty:
        top_r = matched.iloc[0]
        pkg_text = f"{fmt_vis_set(top_r['antecedents'])} → {fmt_vis_set(top_r['consequents'])}"
        s3.metric("추천 제휴 패키지", pkg_text)
        if fallback:
            st.info(
                f"`{VIS_LABELS.get(selected_vis, selected_vis)}` 출발 규칙이 없어 "
                f"현재 기준 **전체 고소비층 1순위 패키지**를 자동 추천했습니다. (향상도 {top_r['lift']:.2f})"
            )
        else:
            st.success(
                f"매칭 완료 — 신뢰도 {top_r['confidence']*100:.1f}%, 향상도 {top_r['lift']:.2f}"
            )
    else:
        s3.metric("추천 제휴 패키지", "조건 완화 필요")
        st.warning("현재 지지도/향상도 기준으로는 추천 규칙이 없습니다.")
