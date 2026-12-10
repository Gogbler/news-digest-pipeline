from __future__ import annotations

from pathlib import Path

from src.models import (
    CompanySpotlightData,
    DigestEdition,
    DigestItem,
    FundraisingData,
    StartupsHiringData,
    TalentMoveData,
)


def _format_sources(urls: list[str]) -> str:
    return " | ".join(f"[Source {i + 1}]({u})" for i, u in enumerate(urls))


def _render_item(item: DigestItem) -> list[str]:
    badge = " ⚠️ `[Needs Review]`" if item.needs_review else ""
    lines: list[str] = []
    data = item.data

    if isinstance(data, FundraisingData):
        investors = ", ".join(data.investors) if data.investors else "Undisclosed"
        lines.append(f"### {data.company} — {data.round} ({data.amount}){badge}")
        lines.append(f"- **Investors:** {investors}")
        lines.append(f"- **Summary:** {data.summary}")
    elif isinstance(data, TalentMoveData):
        lines.append(f"### {data.person} → {data.new_role}{badge}")
        lines.append(f"- **Previous Role:** {data.previous_role}")
        lines.append(f"- **Summary:** {data.summary}")
    elif isinstance(data, StartupsHiringData):
        roles = ", ".join(data.notable_roles) if data.notable_roles else "Various roles"
        lines.append(f"### {data.company} ({data.stage}){badge}")
        lines.append(f"- **Notable Roles:** {roles}")
        lines.append(f"- **Apply / Info:** {data.apply_or_source_url}")
    elif isinstance(data, CompanySpotlightData):
        lines.append(f"### {data.company}{badge}")
        lines.append(f"- **What they do:** {data.what_they_do}")
        lines.append(f"- **Why it matters:** {data.why_it_matters}")

    lines.append(f"- **Sources:** {_format_sources(item.source_urls)}")
    if item.grounding_notes:
        lines.append(f"- **Grounding Notes:** {'; '.join(item.grounding_notes)}")
    lines.append("")
    return lines


def build_markdown(edition: DigestEdition) -> str:
    """Compile a DigestEdition into a clean, readable newsletter markdown document."""
    s = edition.stats
    lines = [
        f"# Tech & Startup News Digest — `{edition.edition_id}`",
        f"*Generated at {edition.generated_at.isoformat()}*",
        "",
        "## Run Summary",
        f"- **Items Fetched:** {s.items_fetched}",
        f"- **Duplicates Merged:** {s.duplicates_merged}",
        f"- **Items Published:** {s.items_published}",
        f"- **Needs Review:** {s.items_needing_review}",
        f"- **LLM Tokens:** {s.llm_tokens_used} (~${s.llm_cost_estimate_usd:.4f})",
        "",
    ]

    sections = [
        ("Fundraising", edition.fundraising),
        ("Talent & Leadership Moves", edition.talent_moves),
        ("Startups Hiring", edition.startups_hiring),
        ("Company Spotlight", edition.company_spotlight),
    ]

    for heading, items in sections:
        lines.append(f"## {heading}")
        lines.append("")
        if not items:
            lines.append("*No items in this section for this edition.*")
            lines.append("")
        else:
            for item in items:
                lines.extend(_render_item(item))

    return "\n".join(lines).strip() + "\n"


def build_json(edition: DigestEdition) -> str:
    """Compile a DigestEdition into a formatted JSON string for frontend/CMS consumption."""
    return edition.model_dump_json(indent=2)


def write_edition_files(edition: DigestEdition, output_dir: str | Path) -> tuple[Path, Path]:
    """Write edition.md and edition.json to output_dir."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    md_path = out / "edition.md"
    json_path = out / "edition.json"
    md_path.write_text(build_markdown(edition), encoding="utf-8")
    json_path.write_text(build_json(edition), encoding="utf-8")
    return md_path, json_path
