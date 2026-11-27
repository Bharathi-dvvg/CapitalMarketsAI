from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from agents.asset import asset_agent
from agents.entity import entity_agent
from agents.impact import impact_agent
from agents.sentiment import sentiment_agent
from agents.summary import summary_agent


class MarketState(TypedDict, total=False):
    news: str
    entities: str
    sentiment: str
    asset: str
    impact: str
    summary: str


def _entity_node(state: MarketState) -> MarketState:
    return {"entities": entity_agent(state["news"])}


def _sentiment_node(state: MarketState) -> MarketState:
    return {"sentiment": sentiment_agent(state["news"])}


def _asset_node(state: MarketState) -> MarketState:
    return {"asset": asset_agent(state["news"])}


def _impact_node(state: MarketState) -> MarketState:
    return {"impact": impact_agent(state["news"])}


def _summary_node(state: MarketState) -> MarketState:
    return {"summary": summary_agent(state["news"])}


builder = StateGraph(MarketState)
builder.add_node("entity", _entity_node)
builder.add_node("sentiment", _sentiment_node)
builder.add_node("asset", _asset_node)
builder.add_node("impact", _impact_node)
builder.add_node("summary", _summary_node)

builder.add_edge(START, "entity")
builder.add_edge("entity", "sentiment")
builder.add_edge("sentiment", "asset")
builder.add_edge("asset", "impact")
builder.add_edge("impact", "summary")
builder.add_edge("summary", END)

graph = builder.compile()
