"""Skill-name normalisation: merge variants of one skill, never merge different skills."""

from collections import Counter

import pytest

from talent_scout.skills import MAX_SKILL_LENGTH, clean_skill, display_name, skill_key, unique_skills


def same(*names):
    return len({skill_key(clean_skill(n)) for n in names}) == 1


# ------------------------------------------------------- variants that ARE the same skill


@pytest.mark.parametrize(
    "names, canonical",
    [
        (["Postgres", "PostgreSQL", "postgresql", "Postgre SQL", "POSTGRES"], "PostgreSQL"),
        (["ReactJS", "React.js", "react js", "React", "REACTJS"], "React"),
        (["NodeJS", "Node.js", "node js", "Node.JS", "nodejs"], "Node.js"),
        (["Golang", "Go"], "Go"),
        (["K8s", "Kubernetes"], "Kubernetes"),
        (["Excel", "MS Excel", "Microsoft Excel"], "Microsoft Excel"),
        (["PowerBI", "Power BI", "Microsoft Power BI"], "Power BI"),
        (["Python3", "Python 3", "python"], "Python"),
        (["sklearn", "scikit-learn", "Scikit Learn"], "scikit-learn"),
        ([".NET", "dotnet", "dot net"], ".NET"),
        (["C#", "C Sharp", "csharp"], "C#"),
        (["CI/CD", "CICD", "ci cd"], "CI/CD"),
        (["Amazon Web Services", "AWS"], "AWS"),
        (["GCP", "Google Cloud", "Google Cloud Platform"], "Google Cloud Platform"),
        (["MSSQL", "SQL Server", "Microsoft SQL Server"], "Microsoft SQL Server"),
        (["Mongo", "MongoDB"], "MongoDB"),
    ],
)
def test_variants_of_one_skill_share_a_key_and_a_canonical_name(names, canonical):
    assert same(*names)
    key = skill_key(clean_skill(names[0]))
    assert display_name(key, Counter(names)) == canonical


def test_the_three_examples_from_the_requirements():
    assert display_name(skill_key("Postgres"), Counter(["Postgres"])) == "PostgreSQL"
    assert display_name(skill_key("ReactJS"), Counter(["ReactJS"])) == "React"
    assert display_name(skill_key("NodeJS"), Counter(["NodeJS"])) == "Node.js"


# ------------------------------------------------------- different skills stay different


@pytest.mark.parametrize(
    "a, b",
    [
        ("SQL", "MySQL"),
        ("SQL", "PostgreSQL"),
        ("SQL", "T-SQL"),
        ("SQL", "PL/SQL"),
        ("SQL", "NoSQL"),
        ("SQL", "Microsoft SQL Server"),
        ("Angular", "AngularJS"),
        ("Node", "Node.js"),
        ("Java", "JavaScript"),
        ("C", "C++"),
        ("C", "C#"),
        ("C++", "C#"),
        ("Spark", "PySpark"),
        ("React", "React Native"),
        ("Git", "GitHub"),
        ("Machine Learning", "Deep Learning"),
        ("Excel", "Power BI"),
    ],
)
def test_genuinely_different_skills_are_never_merged(a, b):
    assert not same(a, b)


def test_only_formatting_differences_merge_skills_that_are_not_in_the_alias_table():
    assert same("Tableau", "TABLEAU", "tableau", " Tableau ")
    assert same("Looker Studio", "looker  studio", "Looker-Studio")
    assert not same("Looker Studio", "Looker")


def test_the_commonest_spelling_is_shown_for_unlisted_skills():
    key = skill_key("tableau")
    assert display_name(key, Counter({"Tableau": 5, "tableau": 2, "TABLEAU": 1})) == "Tableau"
    assert display_name("x", Counter()) == "x"  # defensive: nothing seen


# ---------------------------------------------------------------- cleaning


@pytest.mark.parametrize(
    "raw, expected",
    [("  SQL  ", "SQL"), ("(SQL),", "SQL"), ('"Python"', "Python"), ("• Docker", "Docker"), ("A/B  testing", "A/B testing"), (".NET", "NET")],
)
def test_clean_skill_tidies_without_changing_the_skill(raw, expected):
    assert clean_skill(raw) == expected


@pytest.mark.parametrize("raw", [None, 5, [], "", "   ", "--", "...", "x" * (MAX_SKILL_LENGTH + 1)])
def test_unusable_names_are_rejected(raw):
    assert clean_skill(raw) is None


# --------------------------------------------------------- once per posting


def test_a_skill_listed_many_ways_counts_once_for_a_posting():
    found = unique_skills(["SQL", "sql", "SQL ", "Postgres", "PostgreSQL", "postgresql", "Python", "Python 3"])
    assert set(found.values()) == {"SQL", "Postgres", "Python"}  # first spelling of each distinct skill
    assert len(found) == 3


def test_unique_skills_ignores_junk_and_non_lists():
    assert unique_skills(["SQL", None, 3, "", "   "]) == {"sql": "SQL"}
    assert unique_skills(None) == {} and unique_skills("SQL") == {} and unique_skills({"a": 1}) == {}
