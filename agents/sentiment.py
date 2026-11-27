from agents._gemini_client import call_gemini


def sentiment_agent(news: str) -> str:
    prompt = (
        "Analyze market sentiment from the news below. Return JSON with keys: "
        f"sentiment (Bullish/Bearish/Neutral), confidence (0.0-1.0), reason.\n\nNews:\n{news}"
    )
    return call_gemini(prompt)
