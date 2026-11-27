from agents._gemini_client import call_gemini


def asset_agent(news: str) -> str:
    prompt = (
        "Classify primary affected asset classes (Stocks, Bonds, Commodities, Forex) "
        f"and explain briefly based on the news below.\n\nNews:\n{news}"
    )
    return call_gemini(prompt)
