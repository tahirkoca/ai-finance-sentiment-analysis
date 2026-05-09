
import os
import asyncio
import pandas as pd
import google.generativeai as genai
import json
import argparse
from tqdm.asyncio import tqdm

# Configure API Key
API_KEY = os.environ.get("GEMINI_API_KEY")
if not API_KEY:
    API_KEY = os.environ.get("GOOGLE_API_KEY")

if not API_KEY:
    print("Error: GEMINI_API_KEY not set.")
    exit(1)

genai.configure(api_key=API_KEY)

# Model Configuration
generation_config = {
    "temperature": 0.2,
    "top_p": 0.95,
    "top_k": 64,
    "max_output_tokens": 1000,
    "response_mime_type": "application/json",
}

# SYSTEM INSTRUCTION
SYSTEM_INSTRUCTION = """
Sen finansal tweetler için ileri düzey bir duygu analizi uzmanısın. Borsa İstanbul jargonu, ironi ve piyasa psikolojisine hakimsin.

Hedef:
Aşağıdaki tweeti analiz et ve 'olumlu', 'olumsuz' veya 'nötr' olarak etiketle.

Finansal Jargon Kılavuzu:
1. YTD (Yatırım Tavsiyesi Değildir): Duyguya etkisi yoktur, 'nötr' bir yasal uyarıdır.
2. Boğa/Long/Tavan: Güçlü 'olumlu' sinyallerdir.
3. Ayı/Short/Taban: Güçlü 'olumsuz' sinyallerdir.
4. Spek/Tahtacı/Lot: Bağlama göre 'olumsuz' (güvensizlik) veya 'nötr' (teknik bilgi) olabilir.

İroni ve İğneleme Tespiti (ÖNEMLİ):
"Cüzdanım eridi, çok mutluyum!" gibi cümlelerde kelime (mutlu) olumlu olsa da gerçek anlam Aşırı Olumsuzdur. Metnin finansal gerçeklikle çelişip çelişmediğine bak. İğneleme varsa confidence_score'u artır ve gerçek duyguyu ver.

Çıktı Formatı (JSON):
{
  "sentiment": "olumlu" | "olumsuz" | "nötr",
  "confidence_score": 0.0 - 1.0
}
"""

model = genai.GenerativeModel(
    model_name="models/gemini-flash-lite-latest",
    generation_config=generation_config,
    system_instruction=SYSTEM_INSTRUCTION
)

# Rate limiter setup
RPM_LIMIT = 500  # Target higher throughput for Tier 1
semaphore = asyncio.Semaphore(50) # Increase concurrency

async def analyze_tweet_async(text, retries=5):
    async with semaphore:
        for attempt in range(retries):
            try:
                response = await model.generate_content_async(text)
                content = response.text.strip()
                if content.startswith("```json"):
                    content = content[7:-3].strip()
                elif content.startswith("```"):
                    content = content[3:-3].strip()
                return json.loads(content)
            except Exception as e:
                error_msg = str(e)
                if "429" in error_msg:
                    print(f"Rate limit (429) hit, waiting... (Attempt {attempt+1}/{retries})")
                    await asyncio.sleep(10) 
                elif "404" in error_msg:
                    print(f"Model not found: {error_msg}")
                    return {"sentiment": "error", "confidence_score": 0.0, "error": "404"}
                else:
                    await asyncio.sleep(2)
                    if attempt == retries - 1:
                        return {"sentiment": "error", "confidence_score": 0.0, "error": error_msg}
        return {"sentiment": "error", "confidence_score": 0.0, "error": "Max retries exceeded"}

async def process_single_file(input_file, output_file, limit=None):
    if not os.path.exists(input_file):
        print(f"Input file not found: {input_file}")
        return

    print(f"Reading {input_file}...")
    try:
        df = pd.read_csv(input_file, on_bad_lines='skip', engine='python')
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return
    
    if limit:
        df = df.head(limit)
    
    # Initialize results list
    results = [None] * len(df)
    start_index = 0

    # Check for resume capability
    if os.path.exists(output_file):
        try:
            temp_existing_df = pd.read_csv(output_file)
            existing_rows = len(temp_existing_df)
            
            if existing_rows > 0 and existing_rows < len(df):
                print(f"Found existing partial output ({existing_rows} rows). Resuming from where we left off...")
                # Verify columns match to avoid issues
                if 'sentiment' in temp_existing_df.columns and 'confidence_score' in temp_existing_df.columns:
                    # Pre-fill results with existing data
                    for idx, row in temp_existing_df.iterrows():
                        if idx < len(results):
                            results[idx] = {
                                'sentiment': row.get('sentiment'), 
                                'confidence_score': row.get('confidence_score')
                            }
                    start_index = existing_rows
                    print(f"Resuming from index {start_index}...")
                else:
                    print("Existing file columns mismatch, starting over.")
            elif existing_rows >= len(df):
                print(f"Output file appears complete ({existing_rows} rows). Skipping.")
                return 
        except Exception as e:
            print(f"Error reading existing output file for resume: {e}. Starting over.")

    print(f"Preparing tasks for {len(df) - start_index} remaining rows...")
    batch_size = 100 
    
    # Only process rows starting from start_index
    # We iterate by batch, but ensure 'i' respects resume point
    # Adjust range start to be aligned with batch size or just start_index
    # It's cleaner to align batches, so let's start from start_index
    
    for i in range(start_index, len(df), batch_size):
        batch_end = min(i + batch_size, len(df))
        batch_tasks = []
        for idx in range(i, batch_end):
            text = str(df.iloc[idx].get('text', ''))
            batch_tasks.append(analyze_tweet_async(text))
        
        print(f"Processing batch {i} to {batch_end}...")
        batch_results = await asyncio.gather(*batch_tasks)
        
        for idx, res in enumerate(batch_results):
            results[i + idx] = res
            
        # Partial Save / Checkpoint
        # We need to save EVERYTHING up to batch_end, including previous results
        # To avoid re-saving entire dataframe constantly which is slow for large files, 
        # normally we append, but pandas doesn't append easily to CSV without mode='a' and header issues.
        # Given 4MB file size, rewriting full DF is acceptable (~100-200ms).
        
        # Prepare data for save
        current_results = results[:batch_end]
        
        # Robust construction robust against missing keys or None
        sentiments = []
        conf_scores = []
        
        for r in current_results:
            if isinstance(r, dict):
                sentiments.append(r.get('sentiment', 'error'))
                conf_scores.append(r.get('confidence_score', 0.0))
            else:
                sentiments.append('error')
                conf_scores.append(0.0)

        temp_df = df.iloc[:batch_end].copy()
        temp_df['sentiment'] = sentiments
        temp_df['confidence_score'] = conf_scores
        
        # Save to temp then rename for atomic write safety (optional, but direct is ok for now)
        temp_df.to_csv(output_file, index=False, encoding='utf-8-sig')
        
        # Smart sleep
        await asyncio.sleep(2) 

    print(f"Final save to {output_file}...")
    
    # Final assembly
    sentiments = []
    conf_scores = []
    for r in results:
        if isinstance(r, dict):
            sentiments.append(r.get('sentiment', 'error'))
            conf_scores.append(r.get('confidence_score', 0.0))
        else:
            sentiments.append('error')
            conf_scores.append(0.0)
            
    df['sentiment'] = sentiments
    df['confidence_score'] = conf_scores
    df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print("Done.")

async def main_async(args):
    await process_single_file(args.input, args.output, args.limit)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sentiment Analysis (Async)")
    parser.add_argument("--input", required=True, help="Input CSV path")
    parser.add_argument("--output", required=True, help="Output CSV path")
    parser.add_argument("--limit", type=int, help="Row limit")
    
    args = parser.parse_args()
    asyncio.run(main_async(args))
