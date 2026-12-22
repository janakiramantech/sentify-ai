
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

px.defaults.color_discrete_sequence = ["#E43D12", "#D6536D", "#EFB11D", "#9D4771", "#786D5F"]

from pathlib import Path
from src.database import save_prediction, get_history, delete_prediction
try:
    from src.emotion import detect_emotion, EMOTION_COLORS
    EMOTION_IMPORT_ERROR = None
except Exception as error:
    EMOTION_IMPORT_ERROR = str(error)
    EMOTION_COLORS = {}
    def detect_emotion(text):
        raise RuntimeError(EMOTION_IMPORT_ERROR)

try:
    from src.explainability import explain_sentiment
    XAI_IMPORT_ERROR = None
except Exception as error:
    XAI_IMPORT_ERROR = str(error)
    def explain_sentiment(*args, **kwargs):
        raise RuntimeError(XAI_IMPORT_ERROR)

try:
    from src.aspect_analysis import analyze_aspects
    ASPECT_IMPORT_ERROR = None
except Exception as error:
    ASPECT_IMPORT_ERROR = str(error)
    def analyze_aspects(text):
        raise RuntimeError(ASPECT_IMPORT_ERROR)

from src.transformer_sentiment import predict_transformer

from src.predict import (
    predict_sentiment,
    load_model,
    load_metadata
)


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Sentify AI",
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# FILE PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

DATA_PATH = (
    BASE_DIR / "data/processed/cleaned_sentiment.csv"
)

COLORS = {
    "positive": "#47755C",
    "negative": "#D6536D",
    "neutral": "#786D5F"
}


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
:root { --cream:#EBE9E1; --ink:#27251F; --orange:#E43D12; --line:#C9C3B8; }
.stApp { background:#EBE9E1; color:#27251F; }
[data-testid="stHeader"] { background:#EBE9E1; border-bottom:1px solid #C9C3B8; }
[data-testid="stSidebar"] { background:#E3DFD3; border-right:1px solid #C9C3B8; }
[data-testid="stSidebar"] [role="radiogroup"] { gap:0.35rem; }
[data-testid="stSidebar"] [role="radiogroup"] label { padding:7px 5px; }
.block-container { max-width:1440px; padding-top:3.6rem; padding-bottom:2rem; }
h1,h2,h3 { letter-spacing:-0.04em; }
[data-testid="stSidebar"] h1 { color:#B92E0C; font-weight:850; font-size:2rem; }
.editorial-top { display:flex; justify-content:space-between; gap:20px; align-items:center; border-top:1px solid #27251F; border-bottom:1px solid #27251F; padding:12px 0; font-size:.78rem; letter-spacing:.08em; font-weight:700; }
.editorial-hero { padding:clamp(18px,3vw,44px) 0 24px; }
.editorial-hero h1 { font-family:Arial,Helvetica,sans-serif; font-size:clamp(3.2rem,9vw,8.4rem); line-height:.88; font-weight:900; letter-spacing:-.075em; color:#E43D12; margin:0; overflow-wrap:normal; }
.editorial-hero p { max-width:45rem; font-size:1.05rem; line-height:1.55; margin:24px 0 0; color:#514940; }
.palette-strip { display:flex; height:12px; margin:20px 0 10px; }
.palette-strip i { flex:1; }
.sentify-feature { border-top:1px solid #27251F; padding:18px 16px 20px; margin-bottom:12px; min-height:112px; }
.sentify-feature h3 { color:#27251F; font-size:1.1rem; font-weight:750; margin:0 0 10px; }
.sentify-feature p { color:#36312A; font-size:.92rem; margin:0; line-height:1.5; }
.sentify-feature.rose { background:#FFA2B6; }
.sentify-feature.gold { background:#EFB11D; }
.sentify-feature.cream { background:#F9F6F0; }
.sentify-feature.berry { background:#D6536D; }
.sentify-feature.berry h3,.sentify-feature.berry p { color:#251A1D; }
[data-testid="stMetric"] { background:#F9F6F0; padding:18px; border:1px solid #C9C3B8; border-top:3px solid #E43D12; border-radius:0; }
[data-testid="stMetricValue"] { font-size:clamp(1.2rem,2.3vw,2rem); font-weight:750; letter-spacing:-.045em; }
.stButton > button[kind="primary"] { background:#C3320D; color:#FFF; border:1px solid #C3320D; border-radius:0; font-weight:750; }
.stButton > button[kind="primary"]:hover { background:#A72A08; color:#FFF; border-color:#A72A08; }
.stButton > button:focus-visible { outline:2px solid #27251F; outline-offset:3px; }
[data-testid="stPlotlyChart"] { border:1px solid #C9C3B8; border-radius:0; overflow:hidden; background:#F9F6F0; }
[data-testid="stTextArea"] textarea { font-size:1rem; line-height:1.6; }
@media(max-width:640px) { .block-container { padding-left:1rem; padding-right:1rem; } .editorial-hero h1 { font-size:clamp(2.9rem,11vw,4.8rem); } .editorial-top { font-size:.65rem; } }
</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD MODEL AND METADATA
# ==========================================

try:

    model = load_model()

    metadata = load_metadata()

except Exception as error:

    st.error(f"Unable to load trained model: {error}")

    st.info(
        "Run python src/train_model.py "
        "before starting the application."
    )

    st.stop()


# ==========================================
# HELPER FUNCTIONS
# ==========================================


def explanation_chart(contributions, sentiment):
    df = pd.DataFrame(contributions).sort_values("weight")
    fig = go.Figure(go.Bar(
        x=df["weight"], y=df["word"], orientation="h",
        marker_color=["#47755C" if w > 0 else "#D6536D" if w < 0
                      else "#786D5F" for w in df["weight"]],
        text=[f"{w:+.4f}" for w in df["weight"]],
        textposition="auto"
    ))
    fig.add_vline(x=0, line_color="#786D5F")
    fig.update_layout(
        title=f"Word Contributions to {sentiment.capitalize()} Prediction",
        template="plotly_white", font=dict(color="#27251F"), paper_bgcolor="#F9F6F0",
        plot_bgcolor="#F9F6F0", xaxis_title="LIME Contribution Weight",
        yaxis_title="Words", height=450,
        margin=dict(l=10, r=30, t=60, b=20)
    )
    return fig


def emotion_chart(scores):

    emotion_df = pd.DataFrame({

        "Emotion": list(scores.keys()),

        "Confidence": list(scores.values())

    })

    emotion_df = emotion_df.sort_values(
        "Confidence",
        ascending=True
    )

    fig = go.Figure(
        go.Bar(

            x=emotion_df["Confidence"],

            y=[
                emotion.capitalize()
                for emotion in emotion_df["Emotion"]
            ],

            orientation="h",

            marker_color=[
                {"joy":"#47755C", "sadness":"#B55C3E", "anger":"#D6536D", "fear":"#9D4771", "surprise":"#D69617", "disgust":"#70784B", "neutral":"#786D5F"}.get(
                    emotion, "#786D5F"
                )
                for emotion in emotion_df["Emotion"]
            ],

            text=[
                f"{value:.2f}%"
                for value in emotion_df["Confidence"]
            ],

            textposition="auto"

        )
    )

    fig.update_layout(

        title="Emotion Probability Distribution",

        template="plotly_white", font=dict(color="#27251F"),

        paper_bgcolor="#F9F6F0",

        plot_bgcolor="#F9F6F0",

        xaxis_title="Estimated Probability (%)",

        xaxis_range=[0, 100],

        height=380,

        margin=dict(l=10, r=10, t=60, b=10)

    )

    return fig

def probability_chart(probabilities):

    labels = list(probabilities.keys())

    values = list(probabilities.values())

    fig = go.Figure(
        go.Bar(
            x=values,
            y=[label.capitalize() for label in labels],
            orientation="h",
            marker_color=[
                COLORS[label] for label in labels
            ],
            text=[
                f"{value:.2f}%"
                for value in values
            ],
            textposition="auto"
        )
    )

    fig.update_layout(
        title="Sentiment Probability Distribution",
        template="plotly_white", font=dict(color="#27251F"),
        paper_bgcolor="#F9F6F0",
        plot_bgcolor="#F9F6F0",
        xaxis_title="Estimated Probability (%)",
        xaxis_range=[0, 100],
        height=320,
        margin=dict(l=10, r=10, t=60, b=10)
    )

    return fig


def confidence_gauge(confidence, sentiment):

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=confidence,
            number={"suffix": "%"},
            title={"text": "Prediction Confidence"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {
                    "color": COLORS[sentiment]
                },
                "bgcolor": "#D8D2C8",
                "steps": [
                    {
                        "range": [0, 100],
                        "color": "#EBE9E1"
                    }
                ]
            }
        )
    )

    fig.update_layout(
        template="plotly_white", font=dict(color="#27251F"),
        paper_bgcolor="#F9F6F0",
        height=300,
        margin=dict(l=25, r=25, t=70, b=10)
    )

    return fig


def sentiment_pie_chart(data, column, title):

    counts = (
        data[column]
        .value_counts()
        .rename_axis("Sentiment")
        .reset_index(name="Count")
    )

    fig = px.pie(
        counts,
        names="Sentiment",
        values="Count",
        color="Sentiment",
        color_discrete_map=COLORS,
        hole=0.5,
        title=title
    )

    fig.update_layout(
        template="plotly_white", font=dict(color="#27251F"),
        paper_bgcolor="#F9F6F0"
    )

    return fig


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("Sentify AI")

    st.caption("AI-Powered Opinion Intelligence")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Text Analysis",
            "Bulk Analysis",
            "Dataset Analytics",
            "Model Performance",
            "Prediction History",
            "About Project"
        ], key="sentify_navigation"
    )

    st.divider()

    st.success("ML model loaded")

    st.caption("Active Machine Learning Model")

    st.write(metadata["best_model"])

    st.metric(
        "Test Accuracy",
        f"{metadata['accuracy']:.2%}"
    )

    st.caption("Version 1.7 | Internship Project")


# ==========================================
# HOME PAGE
# ==========================================

if page == "Overview":

    st.markdown("""
    <div class="editorial-top"><span>SENTIFY / OPINION INTELLIGENCE</span><span>ML + NLP</span></div>
    <div class="editorial-hero">
      <h1>READ BETWEEN<br>THE LINES.</h1>
      <p>Analyze reviews and comments to uncover sentiment, emotional context, and the opinions behind customer feedback.</p>
    </div>
    """, unsafe_allow_html=True)

    def open_text_analysis():
        st.session_state["sentify_navigation"] = "Text Analysis"

    st.button("Start an analysis", type="primary", on_click=open_text_analysis)
    st.markdown("""
      <div class="palette-strip" aria-hidden="true">
        <i style="background:#E43D12"></i><i style="background:#D6536D"></i>
        <i style="background:#FFA2B6"></i><i style="background:#EFB11D"></i>
      </div>
    """, unsafe_allow_html=True)

    st.subheader("Model overview")
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Model Accuracy",
        f"{metadata['accuracy']:.2%}"
    )

    col2.metric(
        "Macro F1 Score",
        f"{metadata['f1_score']:.2%}"
    )

    col3.metric(
        "Dataset Records",
        f"{metadata['total_records']:,}"
    )

    col4.metric("Trained Models", "3")

    st.divider()

    st.subheader("Explore the AI toolkit")
    features = [
        ("Sentiment Analysis", "Classify reviews into positive, negative and neutral opinions."),
        ("Emotion Detection", "Explore seven emotions using pretrained DistilRoBERTa."),
        ("Explainable AI", "Inspect local word contributions with LIME."),
        ("Aspect Analysis", "Identify opinions about 13 feature categories."),
        ("Transformer Comparison", "Compare traditional ML with pretrained RoBERTa."),
        ("Bulk Analysis", "Analyze CSV reviews and export predictions."),
        ("Model & Dataset Analytics", "Explore evaluation metrics and dataset distributions."),
        ("Prediction History", "Search and manage locally saved predictions.")
    ]
    for i in range(0, len(features), 2):
        columns = st.columns(2)
        for offset, (col, (title, description)) in enumerate(zip(columns, features[i:i+2])):
            with col:
                tone = ["cream", "rose", "gold", "cream", "berry", "cream", "cream", "gold"][(i+offset) % 8]
                st.markdown(f'<div class="sentify-feature {tone}"><h3>{title}</h3><p>{description}</p></div>', unsafe_allow_html=True)

# ==========================================
# TEXT ANALYSIS PAGE
# ==========================================

elif page == "Text Analysis":

    st.title("Text Sentiment Analysis")

    st.caption(
        "Analyze the sentiment of a review or comment."
    )

    examples = {

        "Custom Input": "",

        "Positive Review":
            "I absolutely love this product! "
            "Amazing quality.",

        "Negative Review":
            "Worst experience ever. "
            "Very disappointing.",

        "Neutral Review":
            "The flight departs at 10 AM.",

        "Mixed Review":
            "The camera is great but "
            "the battery is terrible.",

        "Emoji Review":
            "Excellent service! I love it 😍",

        "Negation Review":
            "I do not like this service."

    }

    selected_example = st.selectbox(
        "Choose a sample review",
        list(examples.keys())
    )

    review = st.text_area(
        "Enter your review or comment",
        value=examples[selected_example],
        height=180,
        placeholder="Type your review here...",
        key=f"review_{selected_example}"
    )

    st.caption(
        f"Characters: {len(review)} | "
        f"Words: {len(review.split())}"
    )
    enable_emotion = st.checkbox(
        "Enable AI Emotion Detection",
        value=True,
        help="Analyze emotions using DistilRoBERTa"
    )
    enable_explanation = st.checkbox(
        "Enable Explainable AI (LIME)", value=True,
        help="Understand which words influenced the prediction."
    )
    enable_aspects = st.checkbox(
        "Enable Aspect-Based Sentiment Analysis", value=True,
        help="Identify known aspects and classify their review clauses."
    )
    enable_transformer = st.checkbox(
        "Compare with RoBERTa Transformer", value=False,
        help="First use downloads an additional model; CPU inference may be slow."
    )
    save_history = st.checkbox(
        "Save prediction to local history", value=False,
        help="Stores the original review and ML prediction on this computer. Disable for private text."
    )
    if st.button(
        "Analyze Sentiment",
        type="primary"
    ):

        try:

            result = predict_sentiment(review)

            sentiment = result["sentiment"]

            confidence = result["confidence"]

            if save_history:
                try:
                    save_prediction(review, sentiment, confidence, metadata["best_model"])
                    st.caption("Prediction saved to local history.")
                except Exception as db_error:
                    st.warning(f"Could not save prediction: {db_error}")

            st.divider()

            st.subheader("AI Analysis Results")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Predicted Sentiment",

                f"{sentiment.capitalize()}"
            )

            col2.metric(
                "Confidence",
                f"{confidence:.2f}%"
            )

            col3.metric(
                "Active Model",
                metadata["best_model"]
            )

            if sentiment == "positive":

                st.success(
                    "Positive sentiment detected."
                )

            elif sentiment == "negative":

                st.error(
                    "Negative sentiment detected."
                )

            else:

                st.info(
                    "Neutral sentiment detected."
                )

            if confidence < 60:

                st.warning(
                    "Low confidence prediction. "
                    "The review may be ambiguous, "
                    "mixed or outside the training domain."
                )

            col1, col2 = st.columns(2)

            with col1:

                st.plotly_chart(
                    confidence_gauge(
                        confidence,
                        sentiment
                    ),
                    theme=None, use_container_width=True
                )

            with col2:

                st.plotly_chart(
                    probability_chart(
                        result["probabilities"]
                    ),
                    theme=None, use_container_width=True
                )
            
            # ==================================
            # AI EMOTION DETECTION
            # ==================================

            if enable_emotion:

                st.divider()

                st.subheader("AI Emotion Analysis")

                try:

                    with st.spinner(
                        "Analyzing emotional context..."
                    ):

                        emotion_result = detect_emotion(
                            review
                        )

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Dominant Emotion",

                        f"{emotion_result['emotion'].capitalize()}"
                    )

                    col2.metric(
                        "Emotion Confidence",
                        f"{emotion_result['confidence']:.2f}%"
                    )

                    col3.metric(
                        "Deep Learning Model",
                        "DistilRoBERTa"
                    )

                    st.plotly_chart(
                        emotion_chart(
                            emotion_result["scores"]
                        ),
                        theme=None, use_container_width=True
                    )

                    if emotion_result["confidence"] < 60:

                        st.warning(
                            "The emotional context "
                            "may be ambiguous."
                        )

                    with st.expander(
                        "View All Emotion Scores"
                    ):

                        st.json(
                            emotion_result["scores"]
                        )

                    st.caption(
                        "Emotion predictions are "
                        "generated by a pretrained "
                        "DistilRoBERTa Transformer."
                    )

                except Exception as emotion_error:

                    st.warning(
                        "Emotion detection is unavailable."
                    )

                    st.caption(str(emotion_error))

            if enable_explanation:
                st.divider()
                st.subheader("Explainable AI - Why This Prediction?")
                try:
                    with st.spinner("Generating AI explanation..."):
                        explanation = explain_sentiment(
                            review, num_features=10, num_samples=1000
                        )
                    contributions = explanation["word_contributions"]
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Explained Sentiment", explanation["predicted_sentiment"].capitalize())
                    col2.metric("Words Explained", len(contributions))
                    col3.metric("Explanation Method", "LIME")
                    if contributions:
                        st.plotly_chart(explanation_chart(contributions, explanation["predicted_sentiment"]), theme=None, use_container_width=True)
                    else:
                        st.info("No word contributions available.")
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown("### Supporting Words")
                        st.write(", ".join(explanation["supporting_words"]) or "None")
                    with col2:
                        st.markdown("### Opposing Words")
                        st.write(", ".join(explanation["opposing_words"]) or "None")
                    with st.expander("View Detailed Word Contributions"):
                        st.dataframe(pd.DataFrame(contributions), hide_index=True, use_container_width=True)
                        st.write("Local Explanation Score:", round(explanation["explanation_score"], 4))
                        st.write("Perturbation Samples:", explanation["num_samples"])
                    st.info("Green bars support the predicted class; red bars oppose it.")
                    st.caption("LIME provides an approximate local explanation, not proof of model reasoning or model accuracy.")
                except Exception as explanation_error:
                    st.warning("Explainable AI is unavailable for this input.")
                    st.caption(str(explanation_error))

            if enable_aspects:
                st.divider()
                st.subheader("Aspect-Based Sentiment Analysis")
                try:
                    with st.spinner("Analyzing review aspects..."):
                        aspects = analyze_aspects(review)
                    if not aspects:
                        st.info("No known aspects detected in this review.")
                    else:
                        aspect_df = pd.DataFrame(aspects)
                        st.metric("Unique Aspects Detected", aspect_df["Aspect"].nunique())
                        st.dataframe(aspect_df, hide_index=True, use_container_width=True)
                        valid = aspect_df[aspect_df["Sentiment"].isin(COLORS)]
                        if not valid.empty:
                            counts = valid.groupby(["Aspect", "Sentiment"]).size().reset_index(name="Count")
                            fig = px.bar(counts, x="Aspect", y="Count", color="Sentiment",
                                         color_discrete_map=COLORS, barmode="group",
                                         title="Sentiment by Aspect")
                            fig.update_layout(template="plotly_white", font=dict(color="#27251F"), paper_bgcolor="#F9F6F0",
                                              plot_bgcolor="#F9F6F0")
                            st.plotly_chart(fig, theme=None, use_container_width=True)
                    st.caption("Keyword-based aspect extraction and clause-level ML predictions. Multiple aspects in one clause may share a prediction.")
                except Exception as aspect_error:
                    st.warning("Aspect analysis is unavailable for this input.")
                    st.caption(str(aspect_error))

            if enable_transformer:
                st.divider()
                st.subheader("Traditional ML vs RoBERTa")
                try:
                    with st.spinner("Loading or running RoBERTa..."):
                        deep = predict_transformer(review)
                    col1, col2 = st.columns(2)
                    col1.metric(metadata["best_model"], sentiment.capitalize())
                    col1.metric("ML confidence", f"{confidence:.2f}%")
                    col2.metric("RoBERTa", deep["sentiment"].capitalize())
                    col2.metric("RoBERTa confidence", f"{deep['confidence']:.2f}%")
                    if sentiment == deep["sentiment"]:
                        st.success("Both models agree on the sentiment.")
                    else:
                        st.warning("The models disagree on the sentiment.")
                    comparison_rows = [
                        {"Sentiment": label.capitalize(), "Model": name,
                         "Probability (%)": scores[label]}
                        for name, scores in [("Traditional ML", result["probabilities"]),
                                             ("RoBERTa", deep["probabilities"])]
                        for label in COLORS
                    ]
                    fig = px.bar(pd.DataFrame(comparison_rows), x="Sentiment",
                                 y="Probability (%)", color="Model", barmode="group",
                                 title="Sentiment Probability Comparison")
                    fig.update_layout(template="plotly_white", font=dict(color="#27251F"), paper_bgcolor="#F9F6F0",
                                      plot_bgcolor="#F9F6F0", yaxis_range=[0, 100])
                    st.plotly_chart(fig, theme=None, use_container_width=True)
                    st.caption(f"RoBERTa inference: {deep['inference_seconds']:.3f} seconds (excludes model loading).")
                    st.caption("Agreement and confidence are not accuracy measurements. LIME and aspect analysis still use the traditional ML classifier.")
                except Exception as transformer_error:
                    st.warning("RoBERTa comparison is unavailable.")
                    st.caption(str(transformer_error))

            with st.expander(
                "View NLP Preprocessing Details"
            ):

                st.write("Original Text")

                st.code(
                    result["original_text"],
                    language=None
                )

                st.write("Processed Text")

                st.code(
                    result["cleaned_text"],
                    language=None
                )

                st.write("Class Probabilities")

                st.json(result["probabilities"])

            st.caption(
                "Confidence is a model probability "
                "estimate, not a guarantee of correctness."
            )

        except ValueError as error:

            st.warning(str(error))

        except Exception as error:

            st.error(f"Prediction failed: {error}")


# ==========================================
# BULK ANALYSIS PAGE
# ==========================================

elif page == "Bulk Analysis":

    st.title("Bulk Sentiment Analysis")

    st.write(
        "Upload a CSV file containing reviews "
        "to analyze multiple records."
    )

    sample_data = pd.DataFrame({

        "text": [

            "I love this amazing product.",

            "The service was terrible.",

            "The flight departs at 10 AM.",

            "Excellent customer support!",

            "I am very disappointed."

        ]

    })

    st.download_button(
        "⬇Download Sample CSV",
        data=sample_data.to_csv(index=False),
        file_name="sample_reviews.csv",
        mime="text/csv"
    )

    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            df = pd.read_csv(uploaded_file)

            if df.empty:

                st.warning("The uploaded CSV is empty.")

                st.stop()

            st.success("CSV uploaded successfully!")

            st.metric("Total Records", len(df))

            st.dataframe(
                df.head(10),
                use_container_width=True
            )

            columns = df.columns.tolist()

            default_index = (
                columns.index("text")
                if "text" in columns
                else 0
            )

            text_column = st.selectbox(
                "Select the review text column",
                columns,
                index=default_index
            )

            if st.button(
                "Analyze All Reviews",
                type="primary"
            ):

                results = []

                progress_bar = st.progress(0)

                status = st.empty()

                for index, text in enumerate(
                    df[text_column]
                ):

                    try:

                        if pd.isna(text):

                            raise ValueError(
                                "Missing review text"
                            )

                        result = predict_sentiment(
                            str(text)
                        )

                        results.append({

                            "Predicted Sentiment":
                                result["sentiment"],

                            "Confidence (%)":
                                result["confidence"],

                            "Positive (%)":
                                result["probabilities"]
                                .get("positive", 0),

                            "Negative (%)":
                                result["probabilities"]
                                .get("negative", 0),

                            "Neutral (%)":
                                result["probabilities"]
                                .get("neutral", 0),

                            "Error": ""

                        })

                    except Exception as error:

                        results.append({

                            "Predicted Sentiment":
                                "unavailable",

                            "Confidence (%)": None,

                            "Positive (%)": None,

                            "Negative (%)": None,

                            "Neutral (%)": None,

                            "Error": str(error)

                        })

                    progress_bar.progress(
                        (index + 1) / len(df)
                    )

                    status.text(
                        f"Analyzing {index + 1} "
                        f"of {len(df)} reviews..."
                    )

                results_df = pd.concat(
                    [
                        df.reset_index(drop=True),
                        pd.DataFrame(results)
                    ],
                    axis=1
                )

                st.session_state["bulk_results"] = (
                    results_df
                )

                st.session_state["bulk_source"] = (
                    uploaded_file.getvalue(),
                    text_column
                )

                status.success(
                    "Bulk analysis completed!"
                )

            source = (
                uploaded_file.getvalue(),
                text_column
            )

            if (
                "bulk_results" in st.session_state
                and st.session_state.get(
                    "bulk_source"
                ) == source
            ):

                results_df = (
                    st.session_state["bulk_results"]
                )

                st.divider()

                st.subheader("Bulk Analysis Results")

                valid_results = results_df[
                    results_df[
                        "Predicted Sentiment"
                    ].isin(COLORS.keys())
                ]

                counts = valid_results[
                    "Predicted Sentiment"
                ].value_counts()

                col1, col2, col3, col4 = st.columns(4)

                col1.metric(
                    "Total Reviews",
                    len(results_df)
                )

                col2.metric(
                    "Positive",
                    int(counts.get("positive", 0))
                )

                col3.metric(
                    "Negative",
                    int(counts.get("negative", 0))
                )

                col4.metric(
                    "Neutral",
                    int(counts.get("neutral", 0))
                )

                failed_count = (
                    len(results_df) - len(valid_results)
                )

                if failed_count:

                    st.warning(
                        f"{failed_count} reviews "
                        "could not be analyzed."
                    )

                if not valid_results.empty:

                    col1, col2 = st.columns(2)

                    with col1:

                        st.plotly_chart(
                            sentiment_pie_chart(
                                valid_results,
                                "Predicted Sentiment",
                                "Sentiment Distribution"
                            ),
                            theme=None, use_container_width=True
                        )

                    with col2:

                        count_df = (
                            counts.rename_axis(
                                "Sentiment"
                            )
                            .reset_index(name="Count")
                        )

                        fig = px.bar(
                            count_df,
                            x="Sentiment",
                            y="Count",
                            color="Sentiment",
                            color_discrete_map=COLORS,
                            text="Count",
                            title="Sentiment Counts"
                        )

                        fig.update_layout(
                            template="plotly_white", font=dict(color="#27251F"),
                            paper_bgcolor="#F9F6F0"
                        )

                        st.plotly_chart(
                            fig,
                            theme=None, use_container_width=True
                        )

                st.dataframe(
                    results_df,
                    use_container_width=True
                )

                st.download_button(
                    "⬇Download Analysis Results",
                    data=results_df.to_csv(
                        index=False
                    ).encode("utf-8-sig"),
                    file_name=(
                        "sentify_analysis_results.csv"
                    ),
                    mime="text/csv"
                )

        except Exception as error:

            st.error(f"CSV analysis failed: {error}")


# ==========================================
# DATASET ANALYTICS PAGE
# ==========================================

elif page == "Dataset Analytics":

    st.title("Dataset Analytics")

    st.caption(
        "Explore the dataset used for model development."
    )

    if DATA_PATH.exists():

        df = pd.read_csv(DATA_PATH)

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Reviews", len(df))

        col2.metric(
            "Positive",
            int((df["sentiment"] == "positive").sum())
        )

        col3.metric(
            "Negative",
            int((df["sentiment"] == "negative").sum())
        )

        col4.metric(
            "Neutral",
            int((df["sentiment"] == "neutral").sum())
        )

        st.divider()

        col1, col2 = st.columns(2)

        with col1:

            st.plotly_chart(
                sentiment_pie_chart(
                    df,
                    "sentiment",
                    "Dataset Sentiment Distribution"
                ),
                theme=None, use_container_width=True
            )

        with col2:

            counts = (
                df["sentiment"]
                .value_counts()
                .rename_axis("Sentiment")
                .reset_index(name="Count")
            )

            fig = px.bar(
                counts,
                x="Sentiment",
                y="Count",
                color="Sentiment",
                color_discrete_map=COLORS,
                text="Count",
                title="Sentiment Class Counts"
            )

            fig.update_layout(
                template="plotly_white", font=dict(color="#27251F"),
                paper_bgcolor="#F9F6F0"
            )

            st.plotly_chart(
                fig,
                theme=None, use_container_width=True
            )

        df["word_count"] = (
            df["cleaned_text"]
            .fillna("")
            .str.split()
            .str.len()
        )

        fig = px.histogram(
            df,
            x="word_count",
            color="sentiment",
            color_discrete_map=COLORS,
            nbins=40,
            title="Review Length Distribution",
            barmode="overlay",
            opacity=0.7
        )

        fig.update_layout(
            template="plotly_white", font=dict(color="#27251F"),
            paper_bgcolor="#F9F6F0"
        )

        st.plotly_chart(
            fig,
            theme=None, use_container_width=True
        )

        st.subheader("Dataset Preview")

        st.dataframe(
            df.head(20),
            use_container_width=True
        )

    else:

        st.warning("Cleaned dataset not found.")


# ==========================================
# MODEL PERFORMANCE PAGE
# ==========================================

elif page == "Model Performance":

    st.title("Machine Learning Model Performance")

    st.success(
        f"Selected Model: {metadata['best_model']}"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Accuracy",
        f"{metadata['accuracy']:.2%}"
    )

    col2.metric(
        "Macro Precision",
        f"{metadata['precision']:.2%}"
    )

    col3.metric(
        "Macro Recall",
        f"{metadata['recall']:.2%}"
    )

    col4.metric(
        "Macro F1 Score",
        f"{metadata['f1_score']:.2%}"
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Training Records",
        metadata["training_records"]
    )

    col2.metric(
        "Testing Records",
        metadata["testing_records"]
    )

    col3.metric(
        "CV Macro F1",
        f"{metadata['cv_macro_f1']:.2%}"
    )

    comparison_path = (
        REPORT_DIR / "model_comparison.csv"
    )

    if comparison_path.exists():

        comparison = pd.read_csv(
            comparison_path
        )

        st.subheader("Model Comparison Table")

        st.dataframe(
            comparison.round(4),
            use_container_width=True
        )

        metrics = [

            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "CV Macro F1"

        ]

        comparison_long = comparison.melt(
            id_vars=["Model"],
            value_vars=metrics,
            var_name="Metric",
            value_name="Score"
        )

        fig = px.bar(
            comparison_long,
            x="Model",
            y="Score",
            color="Metric",
            barmode="group",
            title="Machine Learning Model Comparison"
        )

        fig.update_layout(
            template="plotly_white", font=dict(color="#27251F"),
            paper_bgcolor="#F9F6F0",
            yaxis_tickformat=".0%",
            yaxis_range=[0, 1.05]
        )

        st.plotly_chart(
            fig,
            theme=None, use_container_width=True
        )

        st.subheader("Confusion Matrix")

        selected_model = st.selectbox(
            "Select Machine Learning Model",
            comparison["Model"].tolist()
        )

        safe_name = (
            selected_model.lower()
            .replace(" ", "_")
        )

        matrix_path = (
            REPORT_DIR /
            f"{safe_name}_confusion_matrix.png"
        )

        if matrix_path.exists():

            st.image(
                str(matrix_path),
                caption=(
                    f"{selected_model} Confusion Matrix"
                )
            )

        report_path = (
            REPORT_DIR /
            f"{safe_name}_classification_report.txt"
        )

        if report_path.exists():

            with st.expander(
                "View Classification Report"
            ):

                st.code(
                    report_path.read_text(
                        encoding="utf-8"
                    ),
                    language=None
                )

        st.download_button(
            "⬇Download Model Comparison Report",
            data=comparison.to_csv(index=False),
            file_name="model_comparison.csv",
            mime="text/csv"
        )

    st.info(
        "The best model was selected using "
        "cross-validation Macro F1, not test accuracy."
    )


# ==========================================
# ABOUT PROJECT PAGE
# ==========================================

elif page == "Prediction History":
    st.title("Prediction History")
    st.caption("Saved individual ML predictions · timestamps in UTC")
    st.info("Reviews are stored locally in plain text. Avoid saving sensitive information.")
    try:
        records = get_history()
    except Exception as error:
        st.error(f"Unable to read history: {error}")
        records = []
    if not records:
        st.info("No saved predictions yet. Analyze a review with history enabled.")
    else:
        history = pd.DataFrame(records)
        counts = history["sentiment"].value_counts()
        cols = st.columns(4)
        cols[0].metric("Saved predictions", len(history))
        for col, label in zip(cols[1:], ["positive", "negative", "neutral"]):
            col.metric(label.capitalize(), int(counts.get(label, 0)))
        st.plotly_chart(sentiment_pie_chart(history, "sentiment", "Saved Sentiment Distribution"), theme=None, use_container_width=True)
        query = st.text_input("Search reviews")
        selected = st.selectbox("Filter by sentiment", ["All", "positive", "negative", "neutral"])
        filtered = history[history["review"].str.contains(query, case=False, regex=False, na=False)]
        if selected != "All":
            filtered = filtered[filtered["sentiment"] == selected]
        st.caption(f"Showing {len(filtered)} of {len(history)} records")
        st.dataframe(filtered, hide_index=True, use_container_width=True)
        st.download_button("Download filtered history", filtered.to_csv(index=False).encode("utf-8-sig"), "prediction_history.csv", "text/csv")
        st.subheader("Delete a saved prediction")
        record_id = st.selectbox("Record ID", history["id"].tolist())
        confirm = st.checkbox("Confirm permanent deletion of selected record", key=f"delete_confirm_{record_id}")
        if st.button("Delete selected record", disabled=not confirm):
            try:
                delete_prediction(record_id)
                st.rerun()
            except Exception as error:
                st.error(f"Deletion failed: {error}")


elif page == "About Project":

    st.title("About Sentify AI")

    st.subheader("Project Objective")

    st.write(
        "To develop an AI-based system that "
        "automatically classifies English reviews "
        "and comments as positive, negative or neutral "
        "using Machine Learning and NLP."
    )

    st.subheader("Technology Stack")

    technologies = pd.DataFrame({

        "Technology": [

            "Python",
            "Pandas",
            "Scikit-learn",
            "Streamlit",
            "Plotly",
            "Joblib",
            "Emoji"

        ],

        "Purpose": [

            "Programming Language",
            "Data Processing",
            "Machine Learning",
            "Web Application",
            "Interactive Visualization",
            "Model Serialization",
            "Emoji Processing"

        ]

    })

    st.dataframe(
        technologies,
        use_container_width=True
    )

    st.subheader("Dataset")

    st.write(
        "Twitter US Airline Sentiment Dataset"
    )

    st.markdown(
        "[Original Kaggle Dataset]"
        "(https://www.kaggle.com/datasets/"
        "crowdflower/twitter-airline-sentiment)"
    )

    st.subheader("Machine Learning Algorithms")

    st.write("1. Logistic Regression")

    st.write("2. Multinomial Naive Bayes")

    st.write("3. Calibrated Linear SVM")

    st.subheader("Limitations")

    st.write(
        "- The model is trained primarily on "
        "English airline-related tweets.\n"
        "- Sarcasm and mixed sentiments can be "
        "difficult to classify.\n"
        "- Predictions may be less reliable for "
        "unfamiliar topics or languages.\n"
        "- Confidence scores do not guarantee "
        "prediction correctness."
    )

    st.subheader("Emotion Detection")
    st.write("Optional seven-class emotion analysis using pretrained DistilRoBERTa.")

    st.subheader("Explainable AI")
    st.write("Optional LIME word contributions for the trained sentiment classifier.")

    st.subheader("Aspect-Based Sentiment Analysis")
    st.write("Keyword-based aspect extraction with clause-level sentiment classification.")

    st.subheader("Transformer-Based Sentiment Analysis")
    st.write("Optional pretrained RoBERTa comparison for individual reviews.")

    st.subheader("Prediction History")
    st.write("Local SQLite storage for individual ML predictions, with search, filters, CSV export and deletion.")

    st.subheader("Future Enhancements")

    st.write(
        "- Multilingual Support"
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Sentify AI | AI & ML Internship Project | "
    "Version 1.7 | Powered by Python, Machine Learning and NLP"
)
