"""The agentic research loop (ARCHITECTURE §7): ``ResearchAgent.run(request) -> ResearchResponse``.

Imports ``retrieval``, ``graph``, ``analysis``, ``llm``, ``store``, ``sources`` and ``domain`` only.
It never imports ``config``: the composition root (``casescout.composition``) builds the
collaborators from settings and decides whether any remote search exists at all.
"""

from casescout.agent.agent import ResearchAgent
from casescout.agent.budget import BudgetLedger, BudgetLimits, LLMReservation, Resource
from casescout.agent.ports import CaseFetcher
from casescout.agent.state import AgentRun, ResearchRequest, ResearchState, StepEvent

__all__ = [
    "AgentRun",
    "BudgetLedger",
    "BudgetLimits",
    "CaseFetcher",
    "LLMReservation",
    "ResearchAgent",
    "ResearchRequest",
    "ResearchState",
    "Resource",
    "StepEvent",
]
