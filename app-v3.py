import hmac
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
import streamlit as st
from mlxtend.frequent_patterns import apriori, association_rules
from sklearn.metrics import accuracy_score, mean_absolute_error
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
        .tab-desc {
            color: #475569;
            font-size: 0.96rem;
            margin-top: -0.35rem;
            margin-bottom: 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# 방문지 코드(vis_*) 한글 매핑 (필요 시 tc_codeb_코드B.csv 기준으로 수정 가능)
VIS_LABELS = {
    "vis_1": "자연관광지",
    "vis_2": "역사·유적·종교",
    "vis_3": "문화시설",
    "vis_4": "상업지구",
    "vis_5": "레저·스포츠",
    "vis_6": "체험·관광단지",
    "vis_7": "산책로·둘레길",
    "vis_8": "테마파크·놀이시설",
    "vis_10": "지역축제·행사",
    "vis_11": "식당·카페",
    "vis_12": "쇼핑·전통시장",
    "vis_13": "기타관광지",
}

FEATURE_LABELS = {
    "trip_days": "숙박일수",
    "is_stay": "숙박여부",
    "stay_min": "체류시간(분)",
    "visit_cnt": "방문지 수",
    "TRAVEL_COMPANIONS_NUM": "동반인원수",
    "TRAVEL_NUM": "여행횟수",
    "TRAVEL_STATUS_ACCOMPANY_나홀로 여행": "나홀로여행",
    "TRAVEL_STATUS_ACCOMPANY_3인 이상 여행(가족 외)": "3인+동반(가족외)",
    "avg_sat": "평균만족도",
    "adv_spend": "사전소비액",
}

LEAKAGE_COLS = {"local_spend", "high_spend", "high_spend_dyn", "act_spend", "lodge_spend", "adv_spend"}


def vis_name(code: str) -> str:
    key = str(code).strip()
    return VIS_LABELS.get(key, key)


def feat_name(col: str) -> str:
    key = str(col).strip()
    if key in FEATURE_LABELS:
        return FEATURE_LABELS[key]
    if key in VIS_LABELS:
        return VIS_LABELS[key]
    return key


def fmt_vis_set(items) -> str:
    if isinstance(items, (set, frozenset, list, tuple)):
        names = [vis_name(x) for x in sorted(items, key=lambda v: vis_name(v))]
    else:
        names = [vis_name(items)]
    return " + ".join(names)


def translate_cond(text: str) -> str:
    out = text
    for k, v in FEATURE_LABELS.items():
        out = out.replace(k, v)
    for k, v in VIS_LABELS.items():
        out = out.replace(k, v)
    return out


def df_to_markdown_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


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
            total = int(tree_.n_node_samples[node])
            if np.sum(vals) <= 1.01:
                high = int(round(vals[1] * total)) if len(vals) > 1 else 0
            else:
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
# 비밀번호 인증 게이트 (Streamlit Secrets 또는 기본값 사용)
# ---------------------------------------------------------------------
def check_password() -> bool:
    if st.session_state.get("authenticated", False):
        return True

    expected_pw = None
    try:
        if "app_password" in st.secrets:
            expected_pw = str(st.secrets["app_password"])
    except Exception:
        expected_pw = None
    if not expected_pw:
        expected_pw = "kmis"

    _, mid, _ = st.columns([1, 1.3, 1])
    with mid:
        st.markdown("### 🧭 관광 소비·패키지 대시보드")
        st.caption("발표/시연용 접근 비밀번호를 입력하세요.")
        with st.form("login_form"):
            pw_input = st.text_input("비밀번호", type="password", placeholder="비밀번호 입력")
            submitted = st.form_submit_button("입장하기", use_container_width=True)
        if submitted:
            if hmac.compare_digest(pw_input, expected_pw):
                st.session_state["authenticated"] = True
                st.rerun()
            else:
                st.error("비밀번호가 올바르지 않습니다.")
    return False


if not check_password():
    st.stop()

# ---------------------------------------------------------------------
# [핵심기능 1] 사이드바 전역 제어판
# ---------------------------------------------------------------------
with st.sidebar:
    st.header("분석 조건 제어")
    if st.button("로그아웃", use_container_width=True):
        st.session_state["authenticated"] = False
        st.rerun()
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
display_feature_names = [feat_name(c) for c in feature_cols]

st.title("고소비 방문객 분석 & 제휴 패키지 대시보드")

tab1, tab2, tab3, tab4 = st.tabs([
    "1. OLS 소비요인",
    "2. 의사결정나무 타겟",
    "3. Apriori 패키지",
    "4. 가상 방문객 시뮬레이터",
])

# [핵심기능 2] OLS 다중회귀
ols_model = sm.OLS(y_reg_train, sm.add_constant(X_train, has_constant="add")).fit()
with tab1:
    st.subheader("현지 소비액 영향 요인 (OLS 다중회귀)")
    st.markdown(
        '<div class="tab-desc">여행객 특성과 방문 조건이 현지 소비액(원)을 얼마나 늘리거나 줄이는지 회귀계수와 유의확률로 분석합니다.</div>',
        unsafe_allow_html=True,
    )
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
        "변수": [feat_name(k) for k in ols_model.params.index],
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
    st.markdown(
        '<div class="tab-desc">상위 소비 집단에 속할 가능성이 높은 방문객 조건을 나무 구조와 요약 규칙표로 분류합니다.</div>',
        unsafe_allow_html=True,
    )
    m1, m2, m3 = st.columns(3)
    m1.metric("고소비 기준선", f"{cutoff:,.0f}원")
    m2.metric("고소비군 비율", f"{y_clf_train.mean()*100:.1f}%")
    if val_df is not None and target_col in val_df.columns:
        X_val = val_df.reindex(columns=feature_cols, fill_value=0).fillna(0)
        y_val_cls = (val_df[target_col] >= cutoff).astype(int)
        m3.metric("검증 정확도", f"{accuracy_score(y_val_cls, tree_model.predict(X_val)):.3f}")
    else:
        m3.metric("나무 깊이", f"{max_depth}")

    dot = export_graphviz(
        tree_model,
        out_file=None,
        feature_names=display_feature_names,
        class_names=["일반(0)", "고소비(1)"],
        impurity=False,
        filled=True,
    )
    st.graphviz_chart(dot, use_container_width=True)

    st.markdown("#### 고소비 규칙 요약 표")
    rules_df = extract_high_rules(tree_model, feature_cols, min_leaf_n)
    if rules_df.empty:
        st.info("현재 조건에 맞는 고소비 규칙이 없습니다. 사이드바의 최소 표본 수를 낮춰보세요.")
    else:
        html_table = rules_df.to_html(index=False, escape=True)
        st.markdown(
            f"""
            <style>
                .rule-table table {{
                    width: 100%;
                    border-collapse: collapse;
                    font-size: 0.94rem;
                }}
                .rule-table th, .rule-table td {{
                    border: 1px solid #e2e8f0;
                    padding: 10px 12px;
                    text-align: left;
                    white-space: normal;
                    word-break: keep-all;
                    line-height: 1.5;
                }}
                .rule-table th {{
                    background-color: #f8fafc;
                    font-weight: 700;
                    color: #0f172a;
                }}
                .rule-table td:first-child, .rule-table th:first-child {{
                    width: 60px;
                    text-align: center;
                }}
                .rule-table td:nth-child(3), .rule-table th:nth-child(3),
                .rule-table td:nth-child(4), .rule-table th:nth-child(4) {{
                    width: 130px;
                    text-align: center;
                    white-space: nowrap;
                }}
            </style>
            <div class="rule-table">{html_table}</div>
            """,
            unsafe_allow_html=True,
        )

# [핵심기능 4] Apriori 연관분석 + [추가기능 2] 기획안 다운로드
high_train = train_df[train_df["high_spend_dyn"] == 1]
basket_high = (high_train[vis_cols] > 0) if vis_cols else pd.DataFrame()
rules_all = mine_rules_cached(basket_high, min_sup, min_lift)

with tab3:
    st.subheader("고소비층 제휴 패키지 추천 (Apriori 연관분석)")
    st.markdown(
        '<div class="tab-desc">고소비 방문객이 함께 찾는 관광지 조합을 지지도·신뢰도·향상도 기준으로 뽑고 기획안으로 내려받습니다.</div>',
        unsafe_allow_html=True,
    )
    hub_label_to_code = {"전체": None}
    for c in vis_cols:
        hub_label_to_code[vis_name(c)] = c
    hub_sel = st.selectbox("중심 허브 장소 필터", list(hub_label_to_code.keys()))

    if rules_all.empty:
        st.info("현재 슬라이더 조건에 맞는 규칙이 없습니다. 최소 지지도를 낮춰보세요.")
        view_df = pd.DataFrame()
    else:
        view_df = rules_all.copy()
        hub_code = hub_label_to_code[hub_sel]
        if hub_code is not None:
            view_df = view_df[
                view_df.apply(lambda r: (hub_code in r["antecedents"]) or (hub_code in r["consequents"]), axis=1)
            ]
        if view_df.empty:
            st.info(f"'{hub_sel}'이 포함된 추천 조합이 없습니다. '전체'로 보거나 슬라이더를 조절해 보세요.")
        else:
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
                + df_to_markdown_table(show_df)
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
    st.markdown(
        '<div class="tab-desc">숙박·동반·체류시간·선호 방문지를 선택해 예상 소비액, 고소비 확률, 추천 제휴 패키지를 즉시 확인합니다.</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    stay_choice = c1.selectbox("숙박 유형", ["당일치기", "1박 이상"])
    acc_choice = c2.radio("동반 형태", ["동반 여행", "나홀로 여행"])
    stay_hr = c3.slider("체류 시간 (시간)", 1.0, 16.0, 9.0, step=0.5)
    vis_label_to_code = {vis_name(c): c for c in vis_cols} if vis_cols else {"없음": None}
    vis_choice = c4.selectbox("선호 출발 방문지", list(vis_label_to_code.keys()))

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

    s1, s2 = st.columns(2)
    s1.metric("예상 현지 소비액 (OLS)", f"{pred_amt:,.0f}원")
    s2.metric(f"상위 {top_pct}% 고소비 확률", f"{high_prob:.1f}%")

    selected_vis = vis_label_to_code[vis_choice]
    matched = pd.DataFrame()
    fallback = False
    if not rules_all.empty and selected_vis is not None:
        matched = rules_all[rules_all["antecedents"].apply(lambda s: selected_vis in s)]
        if matched.empty:
            matched = rules_all.head(1)
            fallback = True
    elif not rules_all.empty:
        matched = rules_all.head(1)
        fallback = True

    st.markdown("#### 추천 제휴 패키지")
    if not matched.empty:
        top_r = matched.iloc[0]
        pkg_text = f"{fmt_vis_set(top_r['antecedents'])} → {fmt_vis_set(top_r['consequents'])}"
        st.markdown(
            f"""
            <div style="
                background:#f8fafc;
                border:1px solid #cbd5e1;
                border-left:5px solid #0f766e;
                border-radius:10px;
                padding:14px 18px;
                font-size:1.1rem;
                font-weight:700;
                color:#0f172a;
                line-height:1.5;
                word-break:keep-all;
            ">
                {pkg_text}
            </div>
            """,
            unsafe_allow_html=True,
        )
        if fallback:
            st.info(
                f"**{vis_choice}** 출발 규칙이 없어 현재 기준 **전체 고소비층 1순위 패키지**를 자동 추천했습니다. "
                f"(향상도 {top_r['lift']:.2f})"
            )
        else:
            st.success(
                f"매칭 완료 — 신뢰도 {top_r['confidence']*100:.1f}%, 향상도 {top_r['lift']:.2f}"
            )
    else:
        st.warning("추천 제휴 패키지: 현재 지지도/향상도 기준으로는 추천 규칙이 없습니다.")
