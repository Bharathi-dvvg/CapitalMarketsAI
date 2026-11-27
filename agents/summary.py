from agents._gemini_client import call_gemini


def summary_agent(news: str) -> str:
    prompt = (
        "Provide a concise executive brief with Key Risks, Opportunities, and Outlook "
        f"based strictly on the news below.\n\nNews:\n{news}"
    )
    return call_gemini(prompt)
