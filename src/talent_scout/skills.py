"""Skill-name normalisation: merge spelling variants, keep genuinely different skills apart.

Claude extracts skill names; this module decides which names are the SAME skill. It is
deliberately conservative, in two layers:

  1. Formatting only: case, spaces, dots, hyphens and underscores are ignored, so "node.js",
     "Node JS" and "NODEJS" are one skill. Nothing else is guessed.
  2. A short alias table of well-known pairs ("Postgres" is PostgreSQL, "ReactJS" is React).

Names that merely look similar stay separate: SQL, MySQL, T-SQL and PL/SQL are different skills;
so are Angular and AngularJS, Node and Node.js, Java and JavaScript, Spark and PySpark. When in
doubt a name is NOT in the table. The list is easy to extend and every entry is a statement
someone can check.
"""

import re
from collections import Counter

MAX_SKILL_LENGTH = 60

# canonical name -> variants that mean exactly the same thing
_ALIASES: dict[str, list[str]] = {
    "PostgreSQL": ["Postgres", "Postgre SQL"],
    "MySQL": ["My SQL"],
    "Microsoft SQL Server": ["MSSQL", "MS SQL Server", "SQL Server"],
    "MongoDB": ["Mongo"],
    "Elasticsearch": ["Elastic Search"],
    "React": ["ReactJS", "React.js"],
    "Vue.js": ["Vue", "VueJS"],
    "Next.js": ["NextJS"],
    "Express.js": ["ExpressJS"],
    "Node.js": ["NodeJS"],
    "JavaScript": ["Java Script"],
    "Python": ["Python3", "Python 3"],
    "Go": ["Golang"],
    "C#": ["C Sharp", "CSharp"],
    ".NET": ["dotnet", "dot net"],
    "Kubernetes": ["K8s"],
    "AWS": ["Amazon Web Services"],
    "Google Cloud Platform": ["GCP", "Google Cloud"],
    "Azure": ["Microsoft Azure"],
    "Microsoft Excel": ["Excel", "MS Excel"],
    "Microsoft Office": ["MS Office"],
    "Power BI": ["PowerBI", "Microsoft Power BI", "MS Power BI"],
    "scikit-learn": ["sklearn", "scikit learn"],
    "CI/CD": ["CICD", "CI CD"],
    "REST APIs": ["REST API", "RESTful API", "RESTful APIs"],
    "HTML": ["HTML5"],
    "CSS": ["CSS3"],
    "Apache Spark": ["Spark"],
    "Apache Kafka": ["Kafka"],
    "Apache Airflow": ["Airflow"],
}

_SQUASH = re.compile(r"[\s._\-]+")
_EDGE_PUNCTUATION = " \t\"'`.,;:()[]{}*•–—-"


def squash(text: str) -> str:
    """Lower-case with spaces, dots, hyphens and underscores removed (the comparison form)."""
    return _SQUASH.sub("", text.lower())


_KEY_TO_CANONICAL: dict[str, str] = {}
for _canonical, _variants in _ALIASES.items():
    for _name in (_canonical, *_variants):
        _KEY_TO_CANONICAL[squash(_name)] = _canonical
_CANONICAL_BY_KEY: dict[str, str] = {squash(name): name for name in _ALIASES}


def clean_skill(raw: object) -> str | None:
    """Tidy one extracted name, or None if it is not a usable skill name."""
    if not isinstance(raw, str):
        return None
    text = " ".join(raw.split()).strip(_EDGE_PUNCTUATION)
    if not text or len(text) > MAX_SKILL_LENGTH or not any(ch.isalnum() for ch in text):
        return None
    return text


def skill_key(cleaned: str) -> str:
    """Identity of a skill: two names with the same key are the same skill."""
    canonical = _KEY_TO_CANONICAL.get(squash(cleaned))
    return squash(canonical) if canonical else squash(cleaned)


def unique_skills(raw_skills: object) -> dict[str, str]:
    """Distinct skills in one posting's list: ``{key: first spelling seen}``.

    This is what makes "count each skill at most once per posting" true however many times,
    and in however many spellings, the model listed it.
    """
    found: dict[str, str] = {}
    if not isinstance(raw_skills, (list, tuple)):
        return found
    for raw in raw_skills:
        cleaned = clean_skill(raw)
        if cleaned is not None:
            found.setdefault(skill_key(cleaned), cleaned)
    return found


def display_name(key: str, spellings: Counter[str]) -> str:
    """The name to show for a skill: the canonical form if we know it, else the commonest spelling."""
    if key in _CANONICAL_BY_KEY:
        return _CANONICAL_BY_KEY[key]
    return spellings.most_common(1)[0][0] if spellings else key
