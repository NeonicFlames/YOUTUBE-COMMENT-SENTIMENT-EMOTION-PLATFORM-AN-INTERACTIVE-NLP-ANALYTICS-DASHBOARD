import streamlit as st
import re
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from googleapiclient.discovery import build
import googleapiclient.errors
from transformers import pipeline
from langdetect import detect
import time
import os
import json
from collections import Counter

# ==============================================================================
# MODULE 1: CONFIGURATION & CONSTANTS
# ==============================================================================

# Set up Streamlit page configurations
st.set_page_config(
    page_title="Live YouTube Comment Sentiment & Emotion Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)



# HuggingFace Transformer Model Constants
# CardiffNLP RoBERTa: Optimized for social media / tweets (3 classes: Negative, Neutral, Positive)
SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
# Hartmann DistilRoBERTa: Optimized for English text (7 classes: anger, disgust, fear, joy, neutral, sadness, surprise)
EMOTION_MODEL = "j-hartmann/emotion-english-distilroberta-base"

# Sentiment mapping helper to translate raw model output labels
SENTIMENT_MAP = {
    "LABEL_0": "Negative",
    "LABEL_1": "Neutral",
    "LABEL_2": "Positive",
    "negative": "Negative",
    "neutral": "Neutral",
    "positive": "Positive"
}

# Dark-themed visualization color schemes
COLOR_PALETTE_SENTIMENT = {
    "Positive": "#00f0ff",   # Cyan
    "Neutral": "#a49fc6",    # Muted Slate
    "Negative": "#ff0055"    # Magenta
}

COLOR_PALETTE_EMOTION = {
    "Joy": "#00f0ff",        # Cyan
    "Surprise": "#ffe600",    # Yellow
    "Neutral": "#a49fc6",     # Muted Slate
    "Sadness": "#0066ff",     # Blue
    "Anger": "#ff0055",       # Red
    "Disgust": "#a259ff",     # Purple
    "Fear": "#ff7b00"         # Orange
}


# ==============================================================================
# MODULE 2: URL PARSING
# ==============================================================================

def extract_video_id(url: str) -> str:
    """
    Extracts the 11-character YouTube Video ID from standard, shortened, shorts,
    and embedded YouTube URLs using strict regular expressions.
    
    Args:
        url (str): The raw YouTube link input.
        
    Returns:
        str: 11-character Video ID, or None if matching fails.
    """
    if not url:
        return None
        
    # Pattern to cover standard watch, mobile, sharing links, embed paths, shorts, and raw IDs
    pattern = (
        r'(?:https?://)?(?:www\.|m\.)?'
        r'(?:youtube\.com|youtu\.be|youtube-nocookie\.com)'
        r'(?:/watch\?v=|/embed/|/v/|/shorts/|/)?'
        r'([a-zA-Z0-9_-]{11})'
    )
    
    match = re.search(pattern, url.strip())
    if match:
        return match.group(1)
        
    # Return string directly if it is exactly a standard 11-char alphanumeric ID
    if len(url.strip()) == 11 and re.match(r'^[a-zA-Z0-9_-]{11}$', url.strip()):
        return url.strip()
        
    return None


# ==============================================================================
# MODULE 3: YOUTUBE API COMMENT FETCHING
# ==============================================================================

@st.cache_data(show_spinner=False, ttl=600)
def fetch_video_metadata(video_id: str, api_key: str) -> dict:
    """
    Fetches key video metadata (title, channel, views, likes, thumbnail, and publication date)
    using the YouTube Data API v3.
    """
    if not api_key or api_key.strip() == "" or api_key == "YOUR_API_KEY_HERE":
        return None
        
    if not api_key.strip().startswith("AIzaSy"):
        return None
        
    try:
        youtube = build('youtube', 'v3', developerKey=api_key.strip())
        request = youtube.videos().list(
            part="snippet,statistics",
            id=video_id
        )
        response = request.execute()
        items = response.get("items", [])
        
        if items:
            snippet = items[0]["snippet"]
            stats = items[0]["statistics"]
            return {
                "title": snippet.get("title", "Unknown Video Title"),
                "channel": snippet.get("channelTitle", "Unknown Channel"),
                "thumbnail": snippet.get("thumbnails", {}).get("medium", {}).get("url", ""),
                "views": int(stats.get("viewCount", 0)),
                "likes": int(stats.get("likeCount", 0)),
                "published_at": snippet.get("publishedAt", "")
            }
    except Exception:
        # Silently fail so core app functions remain operational
        pass
    return None


@st.cache_data(show_spinner=False, ttl=600)
def fetch_youtube_comments(video_id: str, api_key: str, max_comments: int = 200) -> list:
    """
    Queries YouTube commentThreads list endpoint with pagination to fetch top-level comments.
    
    Args:
        video_id (str): Valid YouTube Video ID.
        api_key (str): YouTube Data API v3 Key.
        max_comments (int): Threshold of comments to scrape.
        
    Returns:
        list: List of dictionaries containing raw comment records.
    """
    if not api_key or api_key.strip() == "" or api_key == "YOUR_API_KEY_HERE":
        raise ValueError("YouTube Data API Key is missing. Please configure secrets.toml or input it via sidebar.")
        
    api_key_clean = api_key.strip()
    if not api_key_clean.startswith("AIzaSy"):
        raise ValueError(
            f"Invalid API Key format: The provided key begins with '{api_key_clean[:5]}' instead of the standard "
            f"Google Cloud API Key prefix 'AIzaSy'. Please verify that you have created and copied the correct "
            f"API Key (not an OAuth client ID or service account token) from Google Cloud Console "
            f"(APIs & Services > Credentials) and that the YouTube Data API v3 is enabled."
        )
        
    youtube = build('youtube', 'v3', developerKey=api_key_clean)
    comments = []
    next_page_token = None
    
    while len(comments) < max_comments:
        limit = min(100, max_comments - len(comments))
        try:
            request = youtube.commentThreads().list(
                part="snippet",
                videoId=video_id,
                maxResults=limit,
                textFormat="plainText",
                pageToken=next_page_token
            )
            response = request.execute()
        except googleapiclient.errors.HttpError as e:
            error_details = e.content.decode('utf-8') if hasattr(e, 'content') else str(e)
            
            # Catch specific YouTube exception signatures gracefully
            if "commentsDisabled" in error_details:
                raise ValueError("Comments have been disabled for this YouTube video.")
            elif "quotaExceeded" in error_details:
                raise ValueError("YouTube Data API quota exceeded. Try configuring a custom API key in the sidebar.")
            elif "videoNotFound" in error_details:
                raise ValueError("Video not found. Double check the Video ID or URL.")
            elif "API keys are not supported by this API" in error_details or "Expected OAuth2" in error_details:
                raise ValueError(
                    "Google Cloud API Key format error: The YouTube API rejected your key because it is not in the correct "
                    "API key format (standard Google keys start with 'AIzaSy'). Please ensure you created a standard API Key "
                    "under APIs & Services > Credentials in Google Cloud Console, rather than a Service Account or OAuth client."
                )
            else:
                raise Exception(f"YouTube Data API returns HTTP error: {e.reason if hasattr(e, 'reason') else str(e)}")
        except Exception as e:
            raise Exception(f"Failed to connect to YouTube Service: {str(e)}")
            
        items = response.get("items", [])
        if not items:
            break
            
        for item in items:
            snippet = item["snippet"]["topLevelComment"]["snippet"]
            comments.append({
                "author": snippet.get("authorDisplayName", "Anonymous"),
                "text": snippet.get("textDisplay", ""),
                "published_at": snippet.get("publishedAt", ""),
                "like_count": int(snippet.get("likeCount", 0))
            })
            
        next_page_token = response.get("nextPageToken")
        if not next_page_token:
            break
            
    return comments


# ==============================================================================
# MODULE 4: TEXT PREPROCESSING & LANGUAGE FILTERING
# ==============================================================================

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "and", "but", "if", "or", "because", "as", 
    "until", "while", "of", "at", "by", "for", "with", "about", "against", "between", "into", 
    "through", "during", "before", "after", "above", "below", "to", "from", "up", "down", "in", 
    "out", "on", "off", "over", "under", "again", "further", "then", "once", "here", "there", 
    "when", "where", "why", "how", "all", "any", "both", "each", "few", "more", "most", "other", 
    "some", "such", "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very", "s", 
    "t", "can", "will", "just", "don", "should", "now", "i", "me", "my", "myself", "we", "our", 
    "ours", "ourselves", "you", "your", "yours", "yourself", "yourselves", "he", "him", "his", 
    "himself", "she", "her", "hers", "herself", "it", "its", "itself", "they", "them", "their", 
    "theirs", "themselves", "this", "that", "these", "those", "am", "been", "have", "has", "had", 
    "having", "do", "does", "did", "doing", "would", "should", "could", "ought", "i'm", "you're", 
    "he's", "she's", "it's", "we're", "they're", "i've", "you've", "we've", "they've", "i'd", 
    "you'd", "he'd", "she'd", "we'd", "they'd", "i'll", "you'll", "he'll", "she'll", "we'll", 
    "they'll", "isn't", "aren't", "wasn't", "weren't", "hasn't", "haven't", "hadn't", "doesn't", 
    "don't", "didn't", "won't", "wouldn't", "shan't", "shouldn't", "can't", "cannot", "couldn't", 
    "mustn't", "let's", "that's", "who's", "what's", "here's", "there's", "when's", "where's", 
    "why's", "how's", "d", "ll", "m", "o", "re", "ve", "y"
}

def tokenize_text(text: str) -> list:
    """Tokenizes text into lowercase words, stripping punctuation."""
    return re.findall(r'\b\w+\b', text.lower())

def remove_stopwords(tokens: list) -> list:
    """Filters out common English stopwords from a token list."""
    return [t for t in tokens if t not in STOPWORDS]

def simple_stem(word: str) -> str:
    """Applies simple porter-like stemmer rules for suffix stripping."""
    word = word.lower()
    if len(word) <= 3:
        return word
    if word.endswith("ing"):
        return word[:-3]
    if word.endswith("ly"):
        return word[:-2]
    if word.endswith("ment"):
        return word[:-4]
    if word.endswith("ness"):
        return word[:-4]
    if word.endswith("ed"):
        stem = word[:-2]
        if len(stem) > 3 and stem[-1] == stem[-2] and stem[-1] not in 'aeiou':
            return stem[:-1]
        return stem
    if word.endswith("es"):
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word

def compute_word_frequency(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Computes stopword-removed word frequencies from the comments."""
    all_tokens = []
    for text in df['cleaned_text']:
        tokens = tokenize_text(text)
        filtered = remove_stopwords(tokens)
        all_tokens.extend(filtered)
        
    counts = Counter(all_tokens)
    common = counts.most_common(top_n)
    
    freq_df = pd.DataFrame(common, columns=['Word', 'Frequency'])
    return freq_df

def plot_word_frequency(freq_df: pd.DataFrame):
    """Renders a horizontal bar chart of top words using Plotly."""
    freq_df = freq_df.sort_values(by='Frequency', ascending=True)
    fig = px.bar(
        freq_df,
        x='Frequency',
        y='Word',
        orientation='h',
        title='Most Frequently Used Terms (Stopwords Removed)',
        color='Frequency',
        color_continuous_scale='Purples'
    )
    fig.update_layout(
        font=dict(size=13),
        margin=dict(t=50, b=10, l=10, r=10),
        coloraxis_showscale=False
    )
    return fig

def clean_comment_text(text: str) -> str:
    """
    Cleans raw comment string by stripping URLs, removing raw HTML tags, and normalizing spacing.
    Preserves casing and punctuation (crucial context for modern Transformer architectures).
    """
    if not text:
        return ""
    # Strip web links / URL patterns
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    # Remove standard HTML tags
    text = re.sub(r'<.*?>', '', text)
    # Re-align double spaces and whitespace boundaries
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def is_english(text: str) -> bool:
    """
    Detects if a string is English using langdetect. Falls back safely if text is short
    or non-alphabetical (preventing pipeline crashes).
    """
    if not text or len(text.strip()) < 3:
        return True # Retain short comments (e.g. abbreviations) by default
        
    # Strip punctuation and numbers to verify if words exist
    clean_alpha = re.sub(r'[^a-zA-Z\s]', '', text).strip()
    if len(clean_alpha) < 3:
        return True # Allow short emotional tokens or alphanumeric responses
        
    try:
        return detect(text) == 'en'
    except Exception:
        return True # Fallback: keep on exception to minimize false exclusions


# ==============================================================================
# MODULE 5: NLP MODEL INFERENCE & PROCESSING
# ==============================================================================

@st.cache_resource(show_spinner=False)
def load_sentiment_pipeline():
    """
    Caches and initializes the Twitter-RoBERTa Sentiment Pipeline.
    """
    try:
        return pipeline(
            "sentiment-analysis",
            model=SENTIMENT_MODEL,
            tokenizer=SENTIMENT_MODEL,
            truncation=True,
            max_length=512
        )
    except Exception as e:
        raise RuntimeError(f"Error loading RoBERTa sentiment model: {str(e)}")


@st.cache_resource(show_spinner=False)
def load_emotion_pipeline():
    """
    Caches and initializes the DistilRoBERTa Emotion Detection Pipeline.
    """
    try:
        return pipeline(
            "sentiment-analysis",
            model=EMOTION_MODEL,
            tokenizer=EMOTION_MODEL,
            truncation=True,
            max_length=512
        )
    except Exception as e:
        raise RuntimeError(f"Error loading DistilRoBERTa emotion model: {str(e)}")


def run_nlp_inference(df: pd.DataFrame, filter_eng: bool) -> pd.DataFrame:
    """
    Preprocesses dataset, runs batch-inference across Sentiment & Emotion pipelines,
    and returns a formatted DataFrame.
    """
    # 1. Clean comment texts
    df['cleaned_text'] = df['text'].apply(clean_comment_text)
    
    # Drop rows with empty cleaned text
    df = df[df['cleaned_text'] != ""].copy()
    
    # 2. English filtering (if enabled)
    if filter_eng:
        is_eng_mask = df['cleaned_text'].apply(is_english)
        before_count = len(df)
        df = df[is_eng_mask].copy()
        after_count = len(df)
        filtered_diff = before_count - after_count
        if filtered_diff > 0:
            st.info(f"Filtered out {filtered_diff} non-English comment(s) to optimize NLP performance.")
            
    if df.empty:
        raise ValueError("No valid text remaining after cleaning and language filtering.")
        
    # Load model resources
    sentiment_pipe = load_sentiment_pipeline()
    emotion_pipe = load_emotion_pipeline()
    
    texts = df['cleaned_text'].tolist()
    
    # Perform batched inference to optimize computational latency
    # Runs inference efficiently in chunks of 16 comments
    with st.spinner("Initializing model prediction vectors and computing labels..."):
        try:
            sentiment_outputs = sentiment_pipe(texts, batch_size=16)
        except Exception as e:
            st.warning("Sentiment analyzer failed; using fallback mapping.")
            sentiment_outputs = [{"label": "neutral", "score": 1.0}] * len(texts)
            
        try:
            emotion_outputs = emotion_pipe(texts, batch_size=16)
        except Exception as e:
            st.warning("Emotion analyzer failed; using fallback mapping.")
            emotion_outputs = [{"label": "neutral", "score": 1.0}] * len(texts)
            
    # Extract outcomes and confidence vectors
    sentiments = []
    sentiment_scores = []
    emotions = []
    emotion_scores = []
    
    for s_out, e_out in zip(sentiment_outputs, emotion_outputs):
        # Map sentiment predictions
        raw_s_lbl = s_out.get('label', 'neutral')
        mapped_s_lbl = SENTIMENT_MAP.get(raw_s_lbl, "Neutral")
        sentiments.append(mapped_s_lbl)
        sentiment_scores.append(round(s_out.get('score', 0.0), 4))
        
        # Capitalize emotion label
        raw_e_lbl = e_out.get('label', 'neutral').capitalize()
        emotions.append(raw_e_lbl)
        emotion_scores.append(round(e_out.get('score', 0.0), 4))
        
    # Append back to pandas DataFrame
    df['sentiment'] = sentiments
    df['sentiment_confidence'] = sentiment_scores
    df['emotion'] = emotions
    df['emotion_confidence'] = emotion_scores
    
    return df


# ==============================================================================
# MODULE 6: PLOTLY VISUALIZATIONS
# ==============================================================================

def plot_sentiment_donut(df: pd.DataFrame):
    """
    Renders a donut chart illustrating the breakdown of comment sentiments.
    """
    counts = df['sentiment'].value_counts().reset_index()
    counts.columns = ['Sentiment', 'Count']
    
    fig = px.pie(
        counts,
        values='Count',
        names='Sentiment',
        hole=0.45,
        color='Sentiment',
        color_discrete_map=COLOR_PALETTE_SENTIMENT,
        title='Overall Sentiment Polarity Breakdown'
    )
    
    fig.update_layout(
        font=dict(size=13),
        margin=dict(t=50, b=10, l=10, r=10),
        legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5)
    )
    fig.update_traces(textposition='inside', textinfo='percent+label')
    return fig


def plot_emotion_bar(df: pd.DataFrame):
    """
    Renders a horizontal bar chart depicting the frequency of detected emotions.
    """
    counts = df['emotion'].value_counts().reset_index()
    counts.columns = ['Emotion', 'Count']
    counts = counts.sort_values(by='Count', ascending=True)
    
    fig = px.bar(
        counts,
        x='Count',
        y='Emotion',
        orientation='h',
        color='Emotion',
        color_discrete_map=COLOR_PALETTE_EMOTION,
        title='Detected Emotion Frequency Distribution'
    )
    
    fig.update_layout(
        font=dict(size=13),
        margin=dict(t=50, b=10, l=10, r=10),
        showlegend=False
    )
    fig.update_xaxes(showgrid=True, title_text='Number of Comments')
    fig.update_yaxes(showgrid=False, title_text='')
    return fig


def plot_sentiment_emotion_heatmap(df: pd.DataFrame):
    """
    Creates a density heatmap (cross-tabulation matrix) between Sentiment and Emotion.
    """
    cross_tab = pd.crosstab(df['emotion'], df['sentiment'])
    
    # Match structural completeness
    for sentiment in ['Negative', 'Neutral', 'Positive']:
        if sentiment not in cross_tab.columns:
            cross_tab[sentiment] = 0
            
    cross_tab = cross_tab[['Negative', 'Neutral', 'Positive']]
    
    fig = go.Figure(data=go.Heatmap(
        z=cross_tab.values,
        x=cross_tab.columns,
        y=cross_tab.index,
        colorscale='Purples',
        text=cross_tab.values,
        texttemplate="%{text}",
        hoverongaps=False
    ))
    
    fig.update_layout(
        title='Sentiment and Emotion Correlation Matrix',
        font=dict(size=13),
        xaxis_title="Sentiment Polarity",
        yaxis_title="Detected Emotion",
        margin=dict(t=50, b=30, l=10, r=10)
    )
    return fig



def plot_timeline_analysis(df: pd.DataFrame):
    """
    Traces the frequency of sentiment categories over the video comment submission timeline.
    """
    timeline_df = df.copy()
    try:
        timeline_df['published_at'] = pd.to_datetime(timeline_df['published_at'])
        timeline_df = timeline_df.sort_values(by='published_at')
        timeline_df['date'] = timeline_df['published_at'].dt.date
        
        grouped = timeline_df.groupby(['date', 'sentiment']).size().reset_index(name='count')
        
        fig = px.line(
            grouped,
            x='date',
            y='count',
            color='sentiment',
            color_discrete_map=COLOR_PALETTE_SENTIMENT,
            title='Sentiment Trend Over Time',
            markers=True
        )
        
        fig.update_layout(
            font=dict(size=13),
            xaxis_title='Date Published',
            yaxis_title='Comment Count',
            margin=dict(t=50, b=10, l=10, r=10),
            legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5)
        )
        fig.update_xaxes(showgrid=True)
        fig.update_yaxes(showgrid=True)
        return fig
    except Exception:
        # Return none to prevent app breaks on unparseable timeline formats
        return None


# ==============================================================================
# MODULE 7: STREAMLIT UI & DASHBOARD ASSEMBLY
# ==============================================================================

def main():
    # Header Section
    st.title("Live YouTube Comment Sentiment & Emotion Platform")

    # Read secrets configuration, fall back to manual text input
    configured_key = ""
    try:
        configured_key = st.secrets["YOUTUBE_API_KEY"]
    except Exception:
        # Fall back to environment variable if secrets file is absent
        configured_key = os.environ.get("YOUTUBE_API_KEY", "")
        
    api_key_input = st.sidebar.text_input(
        "YouTube API Key",
        value=configured_key if configured_key != "YOUR_API_KEY_HERE" else "",
        type="password"
    )
    
    # If the user inputted an API key, use that. Otherwise use the default.
    final_api_key = api_key_input if api_key_input else configured_key
    
    max_comments = st.sidebar.slider(
        "Maximum Comments",
        min_value=20,
        max_value=500,
        value=200,
        step=10
    )
    
    filter_english = st.sidebar.checkbox(
        "Filter English Comments Only",
        value=True
    )
    
    # Create the 3 main tabs
    tab_dashboard, tab_preprocessing, tab_evaluation = st.tabs([
        "Sentiment & Emotion Dashboard",
        "NLP Preprocessing Insights",
        "Model Performance & Evaluation"
    ])
    
    # ==========================================
    # TAB 1: CORE SENTIMENT & EMOTION DASHBOARD
    # ==========================================
    with tab_dashboard:
        # Application Input Controls
        st.subheader("Enter YouTube Link")
        
        url_input = st.text_input(
            "Paste YouTube video URL here:",
            placeholder="e.g. https://www.youtube.com/watch?v=ID",
            label_visibility="collapsed",
            key="dash_url_input"
        )
        
        # Process inputs when user provides a URL
        if url_input:
            video_id = extract_video_id(url_input)
            
            if not video_id:
                st.error("Invalid YouTube URL format detected. Please make sure the link is correctly formed.")
            else:
                st.success(f"Extracted YouTube Video ID: {video_id}")
                
                # Display Video Info Card if API key is active
                video_metadata = fetch_video_metadata(video_id, final_api_key)
                if video_metadata:
                    st.write("### Video Information")
                    col_thumb, col_meta = st.columns([1, 3])
                    with col_thumb:
                        st.image(video_metadata['thumbnail'], width=200)
                    with col_meta:
                        st.write(f"**Title:** {video_metadata['title']}")
                        st.write(f"**Channel:** {video_metadata['channel']}")
                        st.write(f"**Views:** {video_metadata['views']:,} | **Likes:** {video_metadata['likes']:,}")
                    st.write("---")
                    
                # Analysis phase trigger
                with st.status("Processing Dashboard Analysis...", expanded=True) as status:
                    try:
                        # Step 1: Scrape
                        status.write("Connecting to YouTube Data API v3...")
                        raw_comments = fetch_youtube_comments(video_id, final_api_key, max_comments)
                        
                        if not raw_comments:
                            raise ValueError("No comments could be retrieved. Ensure the video is public and has comments.")
                            
                        status.write(f"Retrieved {len(raw_comments)} comments. Launching NLP pipelines...")
                        df_raw = pd.DataFrame(raw_comments)
                        
                        # Step 2: NLP inference
                        start_time = time.time()
                        df_results = run_nlp_inference(df_raw, filter_english)
                        elapsed_time = time.time() - start_time
                        
                        status.write(f"NLP Inference finished in {elapsed_time:.2f} seconds!")
                        status.update(label="Analysis complete!", state="complete")
                        
                    except Exception as e:
                        status.update(label="Analysis failed!", state="error")
                        st.error(f"Error during analysis: {str(e)}")
                        df_results = pd.DataFrame()
                        
                if not df_results.empty:
                    # ==================== RENDER DASHBOARD RESULTS ====================
                    
                    # Calculate dashboard KPIs
                    total_comments = len(df_results)
                    sentiment_pct = df_results['sentiment'].value_counts(normalize=True) * 100
                    pos_pct = round(sentiment_pct.get('Positive', 0), 1)
                    neg_pct = round(sentiment_pct.get('Negative', 0), 1)
                    
                    # Calculate dominant emotion
                    dominant_emotion = df_results['emotion'].value_counts().index[0]
                    
                    # KPI Row
                    st.subheader("Dashboard Overview Metrics")
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric(label="Parsed Comments", value=total_comments)
                    with col2:
                        st.metric(label="Positive Sentiment", value=f"{pos_pct}%")
                    with col3:
                        st.metric(label="Negative Sentiment", value=f"{neg_pct}%")
                    with col4:
                        st.metric(label="Dominant Emotion", value=dominant_emotion)
                        
                    # Chart Rows
                    st.subheader("Graphical Analytics")
                    chart_col1, chart_col2 = st.columns(2)
                    
                    with chart_col1:
                        st.plotly_chart(plot_sentiment_donut(df_results), use_container_width=True)
                        
                    with chart_col2:
                        st.plotly_chart(plot_emotion_bar(df_results), use_container_width=True)
                        
                    # Secondary chart layouts
                    col_heat, col_vocab = st.columns(2)
                    with col_heat:
                        st.plotly_chart(plot_sentiment_emotion_heatmap(df_results), use_container_width=True)
                    with col_vocab:
                        freq_df = compute_word_frequency(df_results)
                        st.plotly_chart(plot_word_frequency(freq_df), use_container_width=True)
                        
                    timeline_fig = plot_timeline_analysis(df_results)
                    if timeline_fig:
                        st.plotly_chart(timeline_fig, use_container_width=True)
                        
                    # Raw Data View & CSV Download
                    st.subheader("Classified Comments Feed")
                    
                    # Format columns for display
                    display_df = df_results[['author', 'text', 'sentiment', 'sentiment_confidence', 'emotion', 'emotion_confidence', 'like_count']].copy()
                    display_df.columns = ['Author', 'Comment Text', 'Sentiment Polarity', 'Sentiment Confidence', 'Emotion Label', 'Emotion Confidence', 'Likes']
                    
                    # Display table
                    st.dataframe(
                        display_df.style.format({
                            'Sentiment Confidence': '{:.2%}',
                            'Emotion Confidence': '{:.2%}'
                        }),
                        use_container_width=True
                    )
                    
                    # Export option
                    csv_data = df_results.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="Download Classified Comments (CSV)",
                        data=csv_data,
                        file_name=f"youtube_comments_{video_id}.csv",
                        mime="text/csv",
                        key="dash_csv_btn"
                    )

    # ==========================================
    # TAB 2: NLP PREPROCESSING INSIGHTS PLAYGROUND
    # ==========================================
    with tab_preprocessing:
        st.header("NLP Preprocessing Showcase & Playground")
        st.write(
            "In Natural Language Processing, text preprocessing is critical. Raw comments must be cleaned, "
            "tokenized, filtered for stopwords, and stemmed before models can perform accurate classification. "
            "This playground demonstrates each step of that pipeline in real-time."
        )
        
        default_comment = (
            "I am absolutely loving this new video! The explanation of deep learning transformers was amazing, "
            "and the animations were so helpful. Check this out: http://youtube.com/info <p>Thank you!!!</p>"
        )
        sample_text = st.text_area(
            "Input a custom comment to test the preprocessing pipeline:",
            value=default_comment,
            height=120,
            key="prep_playground_text"
        )
        
        if sample_text:
            cleaned = clean_comment_text(sample_text)
            tokens = tokenize_text(cleaned)
            filtered = remove_stopwords(tokens)
            stemmed = [simple_stem(t) for t in filtered]
            
            st.write("### 1. Raw text vs. Cleaned Text (HTML & URL Removal)")
            col_raw, col_clean = st.columns(2)
            with col_raw:
                st.info(f"**Raw Input:**\n\n{sample_text}")
            with col_clean:
                st.success(f"**Cleaned Text:**\n\n{cleaned}")
                
            st.write("### 2. Sentence Tokenization")
            st.write("Splitting the sentence into individual word units (tokens) and normalizing casing:")
            token_pills = " ".join([f"`{t}`" for t in tokens])
            st.write(token_pills if token_pills else "*No tokens generated*")
            
            st.write("### 3. Stopword Removal")
            st.write("Filtering out high-frequency words that carry little semantic weight (e.g. *the, of, is, or*):")
            removed_stopwords = [t for t in tokens if t in STOPWORDS]
            
            col_filtered, col_removed = st.columns(2)
            with col_filtered:
                st.write(f"**Tokens Remaining ({len(filtered)}):**")
                st.write(" ".join([f"`{t}`" for t in filtered]) if filtered else "*No tokens remaining*")
            with col_removed:
                st.write(f"**Stopwords Removed ({len(removed_stopwords)}):**")
                st.write(" ".join([f"`{t}`" for t in sorted(list(set(removed_stopwords)))]) if removed_stopwords else "*No stopwords removed*")
                
            st.write("### 4. Stemming / Suffix Stripping")
            st.write("Reducing words to their base form to align morphologically similar terms:")
            if filtered:
                stem_pairs = [{"Cleaned Word": w, "Stemmed Word": simple_stem(w)} for w in filtered]
                stem_df = pd.DataFrame(stem_pairs).drop_duplicates().reset_index(drop=True)
                st.dataframe(stem_df, use_container_width=True)
            else:
                st.write("*No words remaining to stem.*")

    # ==========================================
    # TAB 3: MODEL PERFORMANCE & VALIDATION
    # ==========================================
    with tab_evaluation:
        st.header("Model Performance & Scientific Validation")
        st.write(
            "To evaluate classification performance objectively, we benchmarked our sentiment classifier "
            "on CardiffNLP's **tweet_eval** sentiment test split (which features negative, neutral, and positive classes)."
        )
        
        eval_file = "evaluation_results.json"
        if not os.path.exists(eval_file):
            st.warning(
                "No evaluation data file (`evaluation_results.json`) found. "
                "Please run `python evaluate.py` in your terminal to benchmark the models and generate the metrics."
            )
        else:
            try:
                with open(eval_file, "r", encoding="utf-8") as f:
                    eval_data = json.load(f)
                
                accuracy = eval_data.get("accuracy", 0.0)
                report = eval_data.get("classification_report", {})
                cm = eval_data.get("confusion_matrix", [])
                target_names = eval_data.get("target_names", ["Negative", "Neutral", "Positive"])
                
                # Metric Cards
                st.subheader("Baseline Metrics on tweet_eval (Sentiment)")
                col_acc, col_prec, col_rec, col_f1 = st.columns(4)
                with col_acc:
                    st.metric("Overall Accuracy", f"{accuracy:.2%}")
                with col_prec:
                    st.metric("Macro Precision", f"{report.get('macro avg', {}).get('precision', 0.0):.2%}")
                with col_rec:
                    st.metric("Macro Recall", f"{report.get('macro avg', {}).get('recall', 0.0):.2%}")
                with col_f1:
                    st.metric("Macro F1-Score", f"{report.get('macro avg', {}).get('f1-score', 0.0):.2%}")
                
                # Side-by-side Table and Matrix
                col_table, col_matrix = st.columns([4, 5])
                
                with col_table:
                    st.subheader("Classification Report Detail")
                    report_rows = []
                    for label in target_names + ["macro avg", "weighted avg"]:
                        # Look for lowercased keys if matching standard scikit classification_report
                        key_to_check = label
                        if key_to_check not in report and key_to_check.lower() in report:
                            key_to_check = key_to_check.lower()
                            
                        if key_to_check in report:
                            row = report[key_to_check]
                            report_rows.append({
                                "Metric/Class": label.capitalize() if label not in ["macro avg", "weighted avg"] else label,
                                "Precision": f"{row.get('precision', 0.0):.2%}",
                                "Recall": f"{row.get('recall', 0.0):.2%}",
                                "F1-Score": f"{row.get('f1-score', 0.0):.2%}",
                                "Support": int(row.get('support', 0))
                            })
                    report_df = pd.DataFrame(report_rows)
                    st.dataframe(report_df, use_container_width=True, hide_index=True)
                    
                with col_matrix:
                    st.subheader("Confusion Matrix Heatmap")
                    # Plot Confusion Matrix using plotly go
                    fig_cm = go.Figure(data=go.Heatmap(
                        z=cm,
                        x=target_names,
                        y=target_names,
                        colorscale='Purples',
                        text=cm,
                        texttemplate="%{text}",
                        hoverongaps=False
                    ))
                    fig_cm.update_layout(
                        xaxis_title="Predicted Label",
                        yaxis_title="True Label",
                        margin=dict(t=10, b=10, l=10, r=10),
                        height=280
                    )
                    st.plotly_chart(fig_cm, use_container_width=True)
                    

            except Exception as e:
                st.error(f"Failed to parse evaluation results: {str(e)}")


if __name__ == "__main__":
    main()
