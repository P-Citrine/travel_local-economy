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
