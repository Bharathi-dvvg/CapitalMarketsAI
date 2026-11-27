from agents._gemini_client import call_gemini


def entity_agent(news: str) -> str:
    prompt = (
        "Extract key financial entities (company, ticker, regulator/central bank, country) "
        f"from the news below as clean JSON.\n\nNews:\n{news}"
    )
    return call_gemini(prompt)
