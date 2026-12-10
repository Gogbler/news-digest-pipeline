from __future__ import annotations

import re

from src.models import LLMExtractionResult, SectionType, StoryCluster


def _extract_numbers(text: str) -> set[str]:
    return set(re.findall(r"\$?\d+(?:\.\d+)?(?:\s?[MBK]|%|million|billion)?", text, re.I))


def verify_grounding(
    cluster: StoryCluster,
    extraction: LLMExtractionResult,
) -> tuple[bool, list[str]]:
    """Verify extracted entities and numbers appear in the source text.

    Returns (needs_review, grounding_notes).
    """
    notes: list[str] = []
    source_lower = f"{cluster.canonical_title} {cluster.combined_text}".lower()

    if extraction.confidence < 0.7:
        notes.append(f"Low LLM confidence ({extraction.confidence:.2f} < 0.70)")

    if extraction.section == SectionType.FUNDRAISING and extraction.fundraising:
        data = extraction.fundraising
        if data.company and data.company.lower() not in source_lower:
            notes.append(f"Company '{data.company}' not found verbatim in source text")
        if data.amount and data.amount.lower() != "undisclosed":
            # Check numeric core (e.g., "15" from "$15M")
            nums = re.findall(r"\d+(?:\.\d+)?", data.amount)
            if nums and not any(n in source_lower for n in nums):
                notes.append(f"Amount '{data.amount}' not grounded in source text")
        for inv in data.investors:
            if inv.lower() not in source_lower:
                notes.append(f"Investor '{inv}' not found in source text")

    elif extraction.section == SectionType.TALENT_MOVES and extraction.talent_moves:
        data = extraction.talent_moves
        if data.person and data.person.lower() not in source_lower:
            notes.append(f"Person '{data.person}' not found verbatim in source text")

    elif extraction.section == SectionType.STARTUPS_HIRING and extraction.startups_hiring:
        data = extraction.startups_hiring
        if data.company and data.company.lower() not in source_lower:
            notes.append(f"Company '{data.company}' not found verbatim in source text")

    elif extraction.section == SectionType.COMPANY_SPOTLIGHT and extraction.company_spotlight:
        data = extraction.company_spotlight
        if data.company and data.company.lower() not in source_lower:
            notes.append(f"Company '{data.company}' not found verbatim in source text")

    return (len(notes) > 0), notes
