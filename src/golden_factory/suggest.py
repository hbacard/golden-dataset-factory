"""Propose who asks and about what, from a few passages."""

from .models import LLM, DomainProfile, Passage
from .text import parse_json


def suggest_profile(llm: LLM, passages: list[Passage], language: str) -> DomainProfile:
    """A first draft for the person to correct: they know their users, not the model."""
    extracts = "".join(
        f"[{p.source} > {p.section}]\n{p.text[:400]}\n\n" for p in passages
    )
    reply = parse_json(
        llm(
            "[PROFILE] Here are extracts of a knowledge base.\n"
            f"{extracts}"
            "1. about: what it covers, in at most 15 words, with the names of the "
            "products or organisations.\n"
            "2. personas: 3 different people who would need it at work, each one in at "
            "most 12 words with the situation they are in ('an engineer debugging an "
            "agent in production'), never 'a user' or 'a reader'.\n"
            f"Write in {language}. Reply with JSON only: "
            '{"about": "...", "personas": ["...", "...", "..."]}'
        )
    )
    personas = tuple(str(p).strip() for p in reply["personas"] if str(p).strip())
    return DomainProfile(str(reply["about"]).strip(), personas[:5], language)
