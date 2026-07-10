import pandas as pd
import csv
import os
import json
from datetime import datetime
LOG_FILE = "interactions.csv"
def init_logger(log_dir="."):
    """Initializes the CSV log file with headers if it doesn't exist."""
    log_path = os.path.join(log_dir, LOG_FILE)
    if not os.path.exists(log_path):
        headers = [
            "Timestamp", "TextInput", "ModelType", 
            "Bored", "Confident", "Confused", "Curious", "Frustrated", 
            "PrimaryEmotion", "Confidence", "LatencyMs", "HasGeminiResponse"
        ]
        with open(log_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
    return log_path
def log_interaction(text_input, model_type, emotion_scores, primary_emotion, latency_ms, has_gemini, log_dir="."):
    """Logs an interaction to the CSV file."""
    log_path = init_logger(log_dir)
    
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    row = [
        timestamp,
        text_input.replace("\n", " ").replace("\r", " "),
        model_type,
        emotion_scores.get("Bored", 0.0),
        emotion_scores.get("Confident", 0.0),
        emotion_scores.get("Confused", 0.0),
        emotion_scores.get("Curious", 0.0),
        emotion_scores.get("Frustrated", 0.0),
        primary_emotion,
        emotion_scores.get(primary_emotion, 0.0),
        round(latency_ms, 2),
        1 if has_gemini else 0
    ]
    
    with open(log_path, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(row)
def get_logs(log_dir="."):
    """Reads logs and returns a pandas DataFrame. Returns empty DataFrame with columns if file missing."""
    log_path = os.path.join(log_dir, LOG_FILE)
    if not os.path.exists(log_path):
        init_logger(log_dir)
        
    try:
        df = pd.read_csv(log_path, encoding="utf-8")
        # Ensure timestamp is datetime
        if not df.empty:
            df["Timestamp"] = pd.to_datetime(df["Timestamp"])
        return df
    except Exception as e:
        print(f"Error reading log file: {e}")
        return pd.DataFrame()
def clear_logs(log_dir="."):
    """Deletes the logs file."""
    log_path = os.path.join(log_dir, LOG_FILE)
    if os.path.exists(log_path):
        os.remove(log_path)
    init_logger(log_dir)
def generate_mock_logs(log_dir=".", num_records=25):
    """Generates mock records for display on first load if log is empty."""
    import random
    from datetime import timedelta
    
    log_path = init_logger(log_dir)
    df = get_logs(log_dir)
    if not df.empty and len(df) > 5:
        return # already has logs
        
    mock_inputs = {
        "Bored": [
            "this is boring", "why do we study this?", "so dry", 
            "losing interest completely", "falling asleep during lecture"
        ],
        "Confident": [
            "I understand perfectly", "this makes perfect sense", "easy quiz",
            "solved on first try", "ready for exam"
        ],
        "Confused": [
            "stuck on recursion", "how does this pointer work", "vague tutorial instructions",
            "what is the difference here?", "completely lost"
        ],
        "Curious": [
            "wondering how this compiles", "explore library code", "optimize sql queries",
            "what happens if we change this parameter", "fascinating machine learning"
        ],
        "Frustrated": [
            "stupid bug in my code", "server keeps crashing", "hate this compiler error",
            "waste of time", "about to give up"
        ]
    }
    
    models = ["BiLSTM", "Transformer", "Hybrid"]
    
    now = datetime.now()
    
    # Write mock rows
    with open(log_path, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for i in range(num_records):
            primary = random.choice(list(mock_inputs.keys()))
            text = random.choice(mock_inputs[primary])
            model = random.choice(models)
            
            # Generate simulated probability scores
            scores = {e: 0.05 for e in mock_inputs.keys()}
            scores[primary] = random.uniform(0.6, 0.85)
            # Normalize
            total = sum(scores.values())
            scores = {k: round(v/total, 4) for k, v in scores.items()}
            
            # Simulated timestamp spreading back over last 5 days
            time_offset = timedelta(days=random.randint(0, 5), hours=random.randint(0, 23), minutes=random.randint(0, 59))
            timestamp = (now - time_offset).strftime("%Y-%m-%d %H:%M:%S")
            
            row = [
                timestamp,
                text,
                model,
                scores["Bored"],
                scores["Confident"],
                scores["Confused"],
                scores["Curious"],
                scores["Frustrated"],
                primary,
                scores[primary],
                round(random.uniform(5.0, 45.0), 2),
                random.choice([0, 1])
            ]
            writer.writerow(row)
            
    print(f"Generated {num_records} mock interaction records.")
