import argparse
from datasets import load_dataset
from transformers import pipeline
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import pandas as pd
import time
import sys
import json

# Model constant matching the Streamlit application
DEFAULT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"

# Mapping model string output labels to tweet_eval integer labels
# tweet_eval sentiment mapping: 0 -> negative, 1 -> neutral, 2 -> positive
LABEL_MAP = {
    "negative": 0,
    "neutral": 1,
    "positive": 2,
    "LABEL_0": 0,
    "LABEL_1": 1,
    "LABEL_2": 2
}

def parse_args():
    """Parses command line arguments."""
    parser = argparse.ArgumentParser(description="Evaluate HuggingFace Sentiment Analysis Pipeline.")
    parser.add_argument(
        "--model", 
        type=str, 
        default=DEFAULT_MODEL,
        help=f"HuggingFace model identifier (default: {DEFAULT_MODEL})"
    )
    parser.add_argument(
        "--sample_size", 
        type=int, 
        default=500,
        help="Number of samples to evaluate from the test split (default: 500)"
    )
    parser.add_argument(
        "--batch_size", 
        type=int, 
        default=32,
        help="Inference batch size (default: 32)"
    )
    return parser.parse_args()

def load_evaluation_data(sample_size):
    """
    Loads a subset of the standard tweet_eval sentiment dataset.
    This dataset contains 3 classes: negative (0), neutral (1), and positive (2).
    """
    print(f"Loading tweet_eval (sentiment configuration) test split...")
    try:
        # Load the test split
        dataset = load_dataset("cardiffnlp/tweet_eval", "sentiment", split="test")
        
        # Limit dataset to the requested sample size
        total_samples = len(dataset)
        actual_sample_size = min(sample_size, total_samples)
        
        print(f"Dataset loaded. Selecting first {actual_sample_size} rows out of {total_samples} total test samples.")
        subset = dataset.select(range(actual_sample_size))
        return subset
    except Exception as e:
        print(f"Error loading dataset: {e}", file=sys.stderr)
        print("Please check your internet connection or HuggingFace hub access.", file=sys.stderr)
        sys.exit(1)

def run_evaluation(model_name, dataset, batch_size):
    """
    Runs model inference on the dataset and maps predictions.
    """
    print(f"Initializing HuggingFace sentiment pipeline for: {model_name}")
    try:
        classifier = pipeline(
            "sentiment-analysis", 
            model=model_name, 
            tokenizer=model_name,
            truncation=True, 
            max_length=512
        )
    except Exception as e:
        print(f"Error initializing model pipeline: {e}", file=sys.stderr)
        sys.exit(1)

    texts = list(dataset["text"])
    true_labels = list(dataset["label"])
    
    print(f"Running inference on {len(texts)} samples (Batch size: {batch_size})...")
    start_time = time.time()
    
    # Process texts in batches for faster execution
    predictions = classifier(texts, batch_size=batch_size)
    
    elapsed_time = time.time() - start_time
    print(f"Inference completed in {elapsed_time:.2f} seconds.")

    # Map text labels returned by the model to numeric indices
    pred_labels = []
    unmapped_count = 0
    
    for pred in predictions:
        label_str = pred["label"]
        if label_str in LABEL_MAP:
            pred_labels.append(LABEL_MAP[label_str])
        else:
            # Handle unexpected labels gracefully by defaulting to neutral (1)
            pred_labels.append(1)
            unmapped_count += 1
            
    if unmapped_count > 0:
        print(f"Warning: {unmapped_count} prediction labels could not be mapped and were defaulted to Neutral.")
        
    return true_labels, pred_labels

def print_metrics(y_true, y_pred):
    """
    Computes and displays classification metrics.
    """
    accuracy = accuracy_score(y_true, y_pred)
    print("\n" + "=" * 60)
    print("                      EVALUATION RESULTS                      ")
    print("=" * 60)
    print(f"Overall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print("-" * 60)
    
    # Generate formal scikit-learn classification report
    target_names = ["Negative (0)", "Neutral (1)", "Positive (2)"]
    report = classification_report(
        y_true, 
        y_pred, 
        target_names=target_names, 
        digits=4
    )
    print(report)
    print("=" * 60)

def export_metrics(y_true, y_pred, output_path):
    """
    Computes classification report and confusion matrix, then saves to a JSON file.
    """
    accuracy = accuracy_score(y_true, y_pred)
    target_names = ["Negative", "Neutral", "Positive"]
    report_dict = classification_report(
        y_true, 
        y_pred, 
        target_names=target_names, 
        output_dict=True
    )
    
    # Calculate confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    cm_list = cm.tolist()
    
    export_data = {
        "accuracy": accuracy,
        "classification_report": report_dict,
        "confusion_matrix": cm_list,
        "target_names": target_names
    }
    
    print(f"Exporting evaluation metrics to {output_path}...")
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=4)
        print("Export successful!")
    except Exception as e:
        print(f"Error exporting metrics: {e}", file=sys.stderr)

def main():
    args = parse_args()
    
    # Step 1: Load testing data
    dataset = load_evaluation_data(args.sample_size)
    
    # Step 2: Run inference
    y_true, y_pred = run_evaluation(args.model, dataset, args.batch_size)
    
    # Step 3: Print classification report
    print_metrics(y_true, y_pred)
    
    # Step 4: Export metrics to JSON
    export_metrics(y_true, y_pred, "evaluation_results.json")

if __name__ == "__main__":
    main()
