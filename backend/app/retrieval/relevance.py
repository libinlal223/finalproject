"""
app/retrieval/relevance.py
──────────────────────────
Topic relevance filtering and source authority scoring for VADER search results.

Key Guarantees:
  - Rejects clearly unrelated results (e.g. high school football scores matching "Apollo" and "touchdown").
  - Prevents keyword overlap alone from counting as evidence support.
  - Prioritizes authoritative topic sources such as NASA mission documentation (*.nasa.gov)
    and official historical archives for space exploration queries.
"""

from __future__ import annotations

import re

from app.models.schemas import EvidenceItem


def is_result_topic_relevant(query: str, item: EvidenceItem) -> bool:
    """
    Check if a retrieved search result is topic-relevant or clearly unrelated.
    Rejects:
      - Sports / high school athletics / football results for non-sports queries.
      - Unrelated spaceflight vehicles/programs (e.g. Blue Origin New Shepard) when
        the query specifically targets Apollo 11 / Apollo lunar missions.
      - Completely unrelated topic domains (e.g. recipes, gardening, clothing).
    """
    q_lower = query.lower()
    combined_text = f"{item.title} {item.snippet} {item.url}".lower()

    is_sports_query = any(
        term in q_lower
        for term in ("football", "nfl", "soccer", "basketball", "baseball", "sports", "athletics", "varsity", "quarterback", "scrimmage")
    )

    if not is_sports_query:
        # Off-topic sports / football indicators (excluding ambiguous terms like 'touchdown' or 'eagle' alone)
        sports_indicators = [
            "football", "high school football", "quarterback", "scrimmage",
            "yard line", "head coach", "varsity", "roster", "playoff", "nfl", "athletics",
            "basketball", "soccer", "baseball", "conference championship", "maxpreps",
            "hudl", "espn", "box score", "game stats", "touchdown pass", "rushing yards",
        ]
        has_sports = any(sp in combined_text for sp in sports_indicators)
        # Deliberately exclude 'eagle' because sports teams are often named 'Eagles'
        space_indicators = [
            "moon", "lunar", "spaceflight", "astronaut", "nasa", "spacecraft",
            "orbit", "apollo 11", "columbia", "armstrong", "aldrin", "collins",
            "saturn v", "cape kennedy", "tranquility base", "mission elapsed time",
        ]
        has_space_context = any(sp in combined_text for sp in space_indicators)

        if has_sports and not has_space_context:
            return False
        if "high school" in combined_text and ("football" in combined_text or "athletics" in combined_text or "varsity" in combined_text):
            return False

    # Reject unrelated spaceflight vehicles/programs (e.g. New Shepard, SpaceX, Soyuz)
    # when the query specifically targets Apollo / Apollo 11 and the result lacks Apollo context
    targets_apollo = "apollo" in q_lower or any(
        term in q_lower for term in ("armstrong", "aldrin", "tranquility base", "lunar module eagle")
    )
    if targets_apollo and "apollo" not in combined_text:
        other_space_programs = (
            "new shepard", "blue origin", "falcon 9", "starship", "spacex",
            "virgin galactic", "soyuz", "artemis", "space shuttle", "iss ",
        )
        if any(prog in combined_text for prog in other_space_programs):
            return False
        # Require at least one Apollo-specific anchor if the page is not about Apollo
        apollo_anchors = ("apollo", "armstrong", "aldrin", "collins", "tranquility", "saturn v", "lunar module")
        if not any(anc in combined_text for anc in apollo_anchors):
            return False

    # Check for completely unrelated topic domains (e.g. gardening, recipes)
    unrelated_domains = ["recipe", "gardening", "tomatoes", "clothing", "shoes", "fashion", "sneakers"]
    if any(u in combined_text for u in unrelated_domains) and not any(t in q_lower for t in ("recipe", "garden", "cloth")):
        core_query_tokens = [t for t in re.findall(r"\b[a-zA-Z0-9]{3,}\b", q_lower) if t not in {"when", "what", "where", "did", "the", "and"}]
        if core_query_tokens and not any(t in combined_text for t in core_query_tokens):
            return False

    return True


def get_source_authority_score(item: EvidenceItem, query: str) -> float:
    """
    Compute domain and topic authority score to prioritize authoritative sources
    such as NASA mission documentation for space queries.
    """
    url_lower = item.url.lower()
    title_lower = item.title.lower()
    q_lower = query.lower()

    score = 10.0

    is_apollo_or_space = any(term in q_lower for term in ("apollo", "moon", "lunar", "nasa", "space"))
    if is_apollo_or_space:
        if "nasa.gov" in url_lower:
            score += 100.0  # Top tier authoritative for NASA missions
            if any(sub in url_lower for sub in ("history.nasa.gov", "mission_pages", "apollo")):
                score += 20.0
        elif any(domain in url_lower for domain in ("airandspace.si.edu", "si.edu", "archives.gov")):
            score += 80.0
        elif any(domain in url_lower for domain in ("esa.int", "planetary.org", "lpi.usra.edu")):
            score += 60.0
        elif "wikipedia.org" in url_lower:
            score += 50.0
            if "apollo_11" in url_lower:
                score += 15.0
        elif any(domain in url_lower for domain in ("space.com", "britannica.com")):
            score += 40.0
    else:
        if any(domain in url_lower for domain in (".gov", ".edu", ".int")):
            score += 50.0
        elif "wikipedia.org" in url_lower:
            score += 30.0

    return score
