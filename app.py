"""Streamlit app for Multi-Class Arabic Reviews Sentiment Analysis (MARBERTv2)."""

import html
import inspect
import os
import sys
from pathlib import Path
from typing import Dict, Tuple

os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import altair as alt
import pandas as pd
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import CONFIG, SAVED_MODEL_DIR
from src.preprocessing import clean_arabic_text

ARABIC_LABELS: Dict[int, Dict[str, str]] = {
    0: {"ar": "سلبي", "en": "Negative", "color": "#C62828", "bg": "#FFEBEE", "border": "#EF9A9A"},
    1: {"ar": "محايد", "en": "Neutral", "color": "#4527A0", "bg": "#EDE7F6", "border": "#B39DDB"},
    2: {"ar": "إيجابي", "en": "Positive", "color": "#1B5E20", "bg": "#E8F5E9", "border": "#A5D6A7"},
}

QUICK_EXAMPLES: Dict[str, str] = {
    "positive": "رواية رائعة جدا وأسلوب الكاتب مشوق من أول صفحة لآخر صفحة، أنصح بقراءتها بشدة!",
    "neutral": "الكتاب فكرته كويسة ومعلوماته مفيدة لكن الأسلوب كان ممل شوية في بعض الفصول.",
    "negative": "الكتاب مش حلو خالص ومضيعه للوقت، ما انصحش حد يشتريه أبدا.",
}


def has_model_weights(model_dir: Path) -> bool:
    """Verify that both config.json and actual model weights exist locally."""
    if not model_dir.exists() or not (model_dir / "config.json").is_file():
        return False
    return (model_dir / "model.safetensors").is_file() or (model_dir / "pytorch_model.bin").is_file()


@st.cache_resource(show_spinner="جاري تحميل نموذج MARBERTv2...")
def load_model_and_tokenizer() -> Tuple[AutoTokenizer, AutoModelForSequenceClassification, torch.device]:
    """Load the fine-tuned Transformer and tokenizer once from saved_model/."""
    if not has_model_weights(SAVED_MODEL_DIR):
        raise FileNotFoundError(
            f"لم يتم العثور على ملفات أوزان النموذج (model.safetensors أو pytorch_model.bin) في {SAVED_MODEL_DIR}"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(SAVED_MODEL_DIR), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(SAVED_MODEL_DIR), local_files_only=True
    ).to(device)
    model.eval()
    return tokenizer, model, device


def predict_sentiment(
    raw_text: str,
    tokenizer: AutoTokenizer,
    model: AutoModelForSequenceClassification,
    device: torch.device,
) -> Dict[str, object]:
    """Clean Arabic text identically to training and run single-review inference."""
    cleaned_text = clean_arabic_text(raw_text)
    if not cleaned_text:
        return {"cleaned_text": "", "empty": True}

    encoded = tokenizer(
        cleaned_text,
        truncation=True,
        max_length=CONFIG.max_length,
        return_tensors="pt",
    )
    encoded = {k: v.to(device) for k, v in encoded.items()}

    with torch.no_grad():
        logits = model(**encoded).logits
        probs = torch.softmax(logits.float(), dim=-1).squeeze(0).cpu().tolist()

    pred_id = int(max(range(len(probs)), key=lambda i: probs[i]))
    return {
        "empty": False,
        "cleaned_text": cleaned_text,
        "pred_id": pred_id,
        "confidence": float(probs[pred_id]),
        "probs": probs,
    }


def _apply_example(text: str) -> None:
    st.session_state["review_input"] = text
    st.session_state["run_inference"] = True


def _inject_rtl_css() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            direction: rtl;
            text-align: right;
        }
        h1, h2, h3, p, label, .stMarkdown, .stAlert, .stExpander {
            direction: rtl;
            text-align: right;
        }
        .stTextArea textarea {
            direction: rtl;
            text-align: right;
            font-size: 1.05rem;
            line-height: 1.7;
            border: 1.5px solid #4A5568;
        }
        .stButton > button {
            width: 100%;
            font-weight: 600;
            border-radius: 8px;
            padding: 0.55rem 0.9rem;
        }
        .result-card {
            direction: rtl;
            text-align: right;
            padding: 1.1rem 1.3rem;
            border-radius: 10px;
            margin: 0.75rem 0 1rem 0;
        }
        .result-title {
            font-size: 1.35rem;
            font-weight: 700;
            margin-bottom: 0.25rem;
        }
        .result-conf {
            font-size: 1.05rem;
            font-weight: 600;
        }
        .cleaned-box {
            direction: rtl;
            text-align: right;
            background-color: #F7FAFC;
            color: #1A202C;
            border: 1px solid #CBD5E0;
            border-radius: 8px;
            padding: 0.85rem 1rem;
            font-size: 0.98rem;
            line-height: 1.65;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="تحليل مشاعر المراجعات العربية | LABR",
        page_icon="📚",
        layout="centered",
    )
    _inject_rtl_css()

    if "review_input" not in st.session_state:
        st.session_state["review_input"] = ""
    if "run_inference" not in st.session_state:
        st.session_state["run_inference"] = False

    st.title("📚 تحليل مشاعر المراجعات العربية")
    st.caption("تصنيف ثلاثي للمراجعات (سلبي / محايد / إيجابي) باستخدام نموذج MARBERTv2 المدرّب بأوزان الفئات المتوازنة على بيانات LABR.")

    if not has_model_weights(SAVED_MODEL_DIR):
        st.error(
            "⚠️ ملفات أوزان النموذج (`model.safetensors` أو `pytorch_model.bin`) غير موجودة داخل مجلد `saved_model/`. "
            "بما أن ملفات الأوزان الكبيرة مستبعدة من Git، يُرجى تنزيل أوزان النموذج المدرّب ووضعها داخل `saved_model/` "
            "أو تشغيل `notebooks/train_colab.ipynb` على Google Colab لإنتاجها."
        )
        st.stop()

    try:
        tokenizer, model, device = load_model_and_tokenizer()
    except FileNotFoundError:
        st.error(
            "⚠️ تعذّر تحميل أوزان النموذج من `saved_model/`. يُرجى تنزيل الأوزان أو تشغيل `notebooks/train_colab.ipynb`."
        )
        st.stop()

    st.markdown("**أمثلة سريعة للتجربة:**")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.button(
            "مثال إيجابي",
            key="btn_pos",
            on_click=_apply_example,
            args=(QUICK_EXAMPLES["positive"],),
        )
    with col2:
        st.button(
            "مثال محايد / متردد",
            key="btn_neu",
            on_click=_apply_example,
            args=(QUICK_EXAMPLES["neutral"],),
        )
    with col3:
        st.button(
            "مثال سلبي (بالنفي)",
            key="btn_neg",
            on_click=_apply_example,
            args=(QUICK_EXAMPLES["negative"],),
        )

    review_text = st.text_area(
        "أدخل نص المراجعة باللغة العربية:",
        key="review_input",
        height=140,
        placeholder="اكتب مراجعتك هنا... مثال: الرواية ممتازة جداً أو الكتاب مش حلو خالص.",
    )

    if st.button("تحليل المشاعر", type="primary", key="btn_analyze"):
        st.session_state["run_inference"] = True

    if st.session_state["run_inference"] and review_text.strip():
        result = predict_sentiment(review_text, tokenizer, model, device)
        if result["empty"]:
            st.warning("النص فارغ بعد التنظيف (قد يحتوي فقط على روابط أو وسوم HTML). برجاء إدخال نص عربي واضح.")
            return

        pred_id = int(result["pred_id"])
        confidence = float(result["confidence"])
        probs = list(result["probs"])
        meta = ARABIC_LABELS.get(
            pred_id,
            {
                "ar": CONFIG.label_names.get(pred_id, str(pred_id)),
                "en": CONFIG.label_names.get(pred_id, str(pred_id)),
                "color": "#1A202C",
                "bg": "#EDF2F7",
                "border": "#CBD5E0",
            },
        )

        st.markdown(
            f"""
            <div class="result-card" style="background-color:{meta['bg']}; border:1.5px solid {meta['border']}; color:{meta['color']};">
                <div class="result-title">التصنيف المتوقع: {meta['ar']} ({meta['en']})</div>
                <div class="result-conf">نسبة الثقة: {confidence * 100:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("**توزيع الاحتمالات لجميع الفئات:**")
        prob_rows = []
        for idx, prob in enumerate(probs):
            lbl_info = ARABIC_LABELS.get(idx, {"ar": str(idx), "en": str(idx), "color": "#2B6CB0"})
            prob_rows.append(
                {
                    "Class": f"{lbl_info['ar']} ({lbl_info['en']})",
                    "Probability": round(float(prob) * 100.0, 2),
                    "Color": lbl_info["color"],
                }
            )
        prob_df = pd.DataFrame(prob_rows)

        chart = (
            alt.Chart(prob_df)
            .mark_bar(cornerRadiusEnd=6, height=30)
            .encode(
                x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 100]), title="Probability (%)"),
                y=alt.Y("Class:N", sort=None, title=None),
                color=alt.Color("Color:N", scale=None, legend=None),
                tooltip=["Class:N", alt.Tooltip("Probability:Q", format=".2f")],
            )
            .properties(height=160)
        )
        text_labels = chart.mark_text(align="left", baseline="middle", dx=5, fontWeight="bold").encode(
            text=alt.Text("Probability:Q", format=".1f")
        )
        chart_kwargs = (
            {"width": "stretch"}
            if "width" in inspect.signature(st.altair_chart).parameters
            else {"use_container_width": True}
        )
        st.altair_chart(chart + text_labels, **chart_kwargs)

        with st.expander("عرض النص بعد التنظيف الخفيف (clean_arabic_text)"):
            st.markdown(
                f'<div class="cleaned-box">{html.escape(str(result["cleaned_text"]))}</div>',
                unsafe_allow_html=True,
            )
            st.caption(
                f"عدد الكلمات بعد التنظيف: {len(str(result['cleaned_text']).split())} | "
                f"الحد الأقصى للتوكنايزر: {CONFIG.max_length} توكن"
            )
    elif st.session_state["run_inference"] and not review_text.strip():
        st.info("من فضلك اكتب مراجعة عربية أو اختر أحد الأمثلة السريعة بالأعلى.")


if __name__ == "__main__":
    main()
