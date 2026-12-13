import re
from collections import Counter
from typing import Iterable

from src.schemas import Posting


ALIASES = {
    "postgresql": "PostgreSQL",
    "postgres": "PostgreSQL",
    "javascript": "JavaScript",
    "js": "JavaScript",
    "amazon web services": "AWS",
    "aws": "AWS",
    "machine learning": "Machine Learning",
    "ml": "Machine Learning",
    "microsoft excel": "Excel",
    "ms excel": "Excel",
    "google analytics": "Google Analytics",
    "power bi": "Power BI",
}

SKILL_TERMS = [
    "Python", "SQL", "PostgreSQL", "Postgres", "JavaScript", "TypeScript",
    "Java", "AWS", "Amazon Web Services", "Azure", "GCP", "Excel",
    "Tableau", "Power BI", "R", "Spark", "Hadoop", "Docker", "Kubernetes",
    "Git", "Linux", "Machine Learning", "ML", "Statistics", "Data Analysis",
    "Data Visualization", "Google Analytics", "Salesforce", "React", "Node.js",
]


def canonical_skill(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9.+# ]", " ", value.lower()).strip()
    return ALIASES.get(cleaned, value.strip())


def extract_skills(posting: Posting) -> set[str]:
    """Extract known skills once per posting using case-insensitive boundaries."""
    text = f"{posting.title}\n{posting.description}".lower()
    found = set()

    for term in SKILL_TERMS:
        pattern = r"(?<![a-z0-9])" + re.escape(term.lower()) + r"(?![a-z0-9])"
        if re.search(pattern, text):
            found.add(canonical_skill(term))

    return found


def count_skills(postings: Iterable[Posting]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    seen_ids: set[str] = set()

    for posting in postings:
        if posting.id in seen_ids:
            continue
        seen_ids.add(posting.id)
        counts.update(extract_skills(posting))

    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0].lower())))
