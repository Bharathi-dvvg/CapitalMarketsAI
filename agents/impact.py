from agents._gemini_client import call_gemini


def impact_agent(news: str) -> str:
    prompt = (
        "Assess market impact severity (High, Medium, Low) and key catalysts "
        f"from the news below.\n\nNews:\n{news}"
    )
    return call_gemini(prompt)
