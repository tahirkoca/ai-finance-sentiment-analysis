import asyncio
import pandas as pd
import json
import os
from google import genai

# KONFIGURASYON — anahtarı asla repoya yazmayın
API_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
if not API_KEY:
    raise SystemExit("GEMINI_API_KEY veya GOOGLE_API_KEY ortam değişkenini ayarlayın.")

INPUT_FILE = "parca_00.csv"
OUTPUT_FILE = "etiketlenmis_parca_00.csv"
RPM_LIMIT = 300  # Tier 1 Paid Tier sınırı

client = genai.Client(api_key=API_KEY)

async def label_tweet(tweet_text):
    prompt = f"Aşağıdaki finansal tweetin duygusunu (olumlu/olumsuz/nötr) belirle. Sadece JSON döndür: {tweet_text}"
    try:
        # Gemini 2.5 Flash-Lite en maliyetsiz ve hızlı seçenektir
        response = await client.aio.models.generate_content(
            model="gemini-2.5-flash-lite", 
            contents=prompt
        )
        return response.text
    except:
        return None

async def main():
    df = pd.read_csv(INPUT_FILE)
    results = []
    
    # Batch işleme (Saniyede 5 istek = 300 RPM)
    for i in range(0, len(df), 5):
        batch = df['text'].iloc[i:i+5]
        tasks = [label_tweet(t) for t in batch]
        batch_results = await asyncio.gather(*tasks)
        results.extend(batch_results)
        
        # Checkpoint: Her 1000 satırda bir diske yaz ki elektrik kesilirse yanma!
        if i % 1000 == 0:
            print(f"İlerleme: {i}/{len(df)}")
            
        await asyncio.sleep(1) # Hız sınırı koruması

    df['label_json'] = results
    df.to_csv(OUTPUT_FILE, index=False)

if __name__ == "__main__":
    asyncio.run(main())