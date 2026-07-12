# Live YouTube Comment Sentiment & Emotion Dashboard

This project is a Streamlit web application that analyzes the sentiment and emotion of YouTube comments in real-time. By simply pasting a YouTube video URL, the application fetches the top comments, filters out non-English text, and utilizes powerful HuggingFace transformer models to provide deep insights into audience reactions.

## Features

- **Real-Time Comment Fetching**: Retrieves top-level comments from any public YouTube video using the YouTube Data API v3.
- **Sentiment Analysis**: Classifies comments into Positive, Neutral, or Negative sentiments using the `cardiffnlp/twitter-roberta-base-sentiment-latest` model.
- **Emotion Recognition**: Detects 7 granular emotions (Joy, Surprise, Neutral, Sadness, Anger, Disgust, Fear) utilizing the `j-hartmann/emotion-english-distilroberta-base` model.
- **Language Detection**: Automatically filters out non-English comments to ensure analysis accuracy, using `langdetect`.
- **Interactive Visualizations**: Presents results dynamically through beautiful, dark-themed Plotly charts.
- **Model Evaluation Script**: Includes an `evaluate.py` script to test and benchmark the sentiment model against the standard `tweet_eval` dataset.

## Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/NeonicFlames/YOUTUBE-COMMENT-SENTIMENT-EMOTION-PLATFORM-AN-INTERACTIVE-NLP-ANALYTICS-DASHBOARD.git
   cd YOUTUBE-COMMENT-SENTIMENT-EMOTION-PLATFORM-AN-INTERACTIVE-NLP-ANALYTICS-DASHBOARD
   ```

2. **Create a virtual environment (Optional but recommended):**
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Configuration

To run the application, you will need a **YouTube Data API v3 Key**.

1. Go to the [Google Cloud Console](https://console.cloud.google.com/).
2. Create a new project or select an existing one.
3. Enable the "YouTube Data API v3" for your project.
4. Generate an API key under "Credentials".

You can provide the API key directly in the Streamlit application sidebar when running the app.

## Usage

### Running the Web Application

To start the Streamlit dashboard:

```bash
streamlit run app.py
```

This will open a local web server (typically at `http://localhost:8501`). Enter your YouTube API Key in the sidebar, paste a YouTube video URL, and click "Analyze Dashboard" to view the sentiment and emotional breakdown of the video's audience.

### Running the Evaluation Script

To evaluate the default sentiment model (`cardiffnlp/twitter-roberta-base-sentiment-latest`) on the `tweet_eval` dataset:

```bash
python evaluate.py --sample_size 500 --batch_size 32
```

**Arguments:**
- `--model`: HuggingFace model identifier to evaluate.
- `--sample_size`: Number of samples from the test set to evaluate (default: 500).
- `--batch_size`: Inference batch size (default: 32).

The script will output accuracy metrics, a detailed classification report, and export the results to an `evaluation_results.json` file.

## Core Dependencies

- `streamlit>=1.36.0`
- `google-api-python-client>=2.130.0`
- `transformers>=4.41.0`
- `torch>=2.3.0`
- `pandas>=2.2.0`
- `plotly>=5.22.0`
- `langdetect>=1.0.9`
- `datasets>=2.19.0`
- `scikit-learn>=1.4.0`
