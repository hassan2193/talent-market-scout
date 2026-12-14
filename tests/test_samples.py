"""Guards around the real sample reports, which are withheld from the public repository.

The author's real, live-generated reports contain Adzuna-derived material (vacancy counts, employer
names, job IDs, aggregated analysis). They are kept locally in samples/clear_request/ and
samples/ambiguous_request/, excluded from Git through .git/info/exclude, until Adzuna's written
permission to publish them is obtained. These tests therefore:

  * run everywhere: the documentation exists, contains no credential and says the samples are
    withheld; neither sample folder has any tracked file; the scanning logic itself works (checked
    on clearly synthetic data);
  * check a sample ONLY where it exists locally (the author's machine); in a public clone both
    folders are absent and those tests skip. That covers the local exclusion rule, the integrity of
    the first sample, and the leak scan: none of a sample's job IDs, employer names or match counts
    may appear in any file that could be committed;
  * hold no Adzuna-derived value. What to look for is read at run time from each sample's own
    metadata.json and the report it names;
  * never print private data. Anything that touches sample contents fails through ``check`` or
    ``pytest.fail(..., pytrace=False)`` with file paths and categories only, never values, so a
    failing run cannot leak a vacancy count, an employer name or a job ID into a log.

If permission is obtained and a sample is published, delete that sample from SAMPLE_NAMES and remove
its local exclusion; the "not tracked" and "excluded" tests exist to stop accidental publication.
"""

import hashlib
import json
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from talent_scout import skills as skill_vocabulary
from talent_scout.render import brief_to_json, brief_to_markdown
from talent_scout.schemas import MarketBrief

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_ROOT = ROOT / "samples"
SAMPLE_NAMES = ("clear_request", "ambiguous_request")
SAMPLE = SAMPLE_ROOT / "clear_request"  # the first sample, used by the integrity tests below
HAS_SAMPLE = (SAMPLE / "metadata.json").is_file()
needs_sample = pytest.mark.skipif(not HAS_SAMPLE, reason="the real Adzuna sample is withheld locally and is not part of public clones")

CREDENTIAL_SHAPES = re.compile(
    r"AIza[0-9A-Za-z_\-]{30,}|sk-ant-[A-Za-z0-9_\-]{10,}|app_key=[0-9A-Za-z]{16,}|app_id=[0-9A-Za-z]{6,}|GOOGLE_API_KEY\s*=\s*[^\s<`]{20,}"
)
FIXED_COMMITTABLE = [
    ROOT / "README.md",
    ROOT / ".env.example",
    ROOT / "samples" / "README.md",
    ROOT / "cli.py",
    *sorted((ROOT / "docs").rglob("*.md")),
    *sorted((ROOT / "tests").glob("*.py")),
    *sorted((ROOT / "src").rglob("*.py")),
]
TEXT_SUFFIXES = {"", ".py", ".md", ".toml", ".txt", ".yml", ".yaml", ".cfg", ".ini", ".example", ".json"}
# Names that cannot be attributed to a sample, so an employer with such a name is not scanned for:
#   * the vendors this project integrates (they are named throughout its documentation);
#   * the project's OWN technical vocabulary, read at run time from its skill-alias table (an
#     employer named after a cloud platform also appears inside the aliases of that platform's skill);
#   * all-caps single words, which cannot be told apart from a Python constant.
# Documented limit: an employer that falls under one of these rules would not be caught if it leaked.
PUBLIC_VENDOR_WORDS = {"anthropic", "adzuna", "langchain", "langgraph"}  # (cloud and platform vendors come from the skill vocabulary)
MIN_COUNT_TO_CHECK = 100  # smaller numbers appear everywhere and prove nothing


def _technical_vocabulary() -> set[str]:
    phrases = {p for name, aliases in skill_vocabulary._ALIASES.items() for p in (name, *aliases)}
    words = {w for p in phrases for w in re.split(r"[^A-Za-z0-9]+", p) if len(w) >= 3}
    return {p.lower() for p in phrases} | {w.lower() for w in words}


TECHNICAL_VOCABULARY = _technical_vocabulary()


def relative(path: Path) -> str:
    return str(path.relative_to(ROOT))


def check(condition: bool, message: str) -> None:
    """Fail with ``message`` only. Unlike a bare ``assert`` this never prints the operands, which may be private."""
    if not condition:
        pytest.fail(message, pytrace=False)


def git_exe() -> str | None:
    return shutil.which("git") if (ROOT / ".git").exists() else None


def run_git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([git_exe() or "git", *args], cwd=ROOT, capture_output=True, text=True, check=False)


# =============================================================== the scanning logic (pure)


@dataclass
class PrivateTerms:
    """What must never appear in a committable file, for ONE sample."""

    ids: set[str] = field(default_factory=set)
    employers: set[str] = field(default_factory=set)
    counts: set[int] = field(default_factory=set)

    def kinds_present(self) -> bool:
        return bool(self.ids and self.employers and self.counts)


def distinctive_employers(names) -> set[str]:
    keep = set()
    for raw in names:
        name = (raw or "").strip()
        if len(name) < 5 or name.lower() in PUBLIC_VENDOR_WORDS or name.lower() in TECHNICAL_VOCABULARY or re.fullmatch(r"[A-Z0-9_]+", name):
            continue
        keep.add(name)
    return keep


def _int_values(*values) -> set[int]:
    return {v for v in values if isinstance(v, int) and not isinstance(v, bool) and v >= MIN_COUNT_TO_CHECK}


def load_private_terms(folder: Path) -> PrivateTerms | None:
    """Read what to look for from a sample's metadata.json and the report it names. None if the sample is absent."""
    meta_path = folder / "metadata.json"
    if not meta_path.is_file():
        return None
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    named = (metadata.get("files") or {}).get("json", {}).get("name")
    report_path = folder / named if named else next((p for p in sorted(folder.glob("*.json")) if p.name != "metadata.json"), None)
    check(report_path is not None and report_path.is_file(), f"the local sample '{folder.name}' has no readable report named in its metadata.json")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    analysis = report.get("analysis") or {}
    activity = report.get("search_activity") or {}
    terms = PrivateTerms()
    terms.ids = {
        str(i)
        for source in [*(report.get("insights") or []), *(analysis.get("top_skills") or [])]
        for i in source.get("evidence_posting_ids", [])
        if len(str(i)) >= 6
    }
    terms.employers = distinctive_employers(e.get("employer") for e in analysis.get("top_employers", []))
    terms.counts = _int_values(
        (analysis.get("demand") or {}).get("total_matching_postings"),
        activity.get("api_total_matching_postings"),
        *(s.get("api_total_count") for s in activity.get("searches", [])),
        *(v for k, v in metadata.items() if "total_matching" in k),
    )
    return terms


def scan_text(text: str, terms: PrivateTerms) -> set[str]:
    """Which KINDS of private value appear in ``text`` (never the values themselves)."""
    found = set()
    if any(re.search(rf"(?<!\d){re.escape(i)}(?!\d)", text) for i in terms.ids):
        found.add("job id")
    if any(re.search(rf"(?<![A-Za-z0-9]){re.escape(e)}(?![A-Za-z0-9])", text) for e in terms.employers):
        found.add("employer name")
    for count in terms.counts:
        for shown in (str(count), f"{count:,}"):
            # not part of a longer number: "1,7777", "1.7777", "77771", "7777,123" and "7777.5" are different numbers,
            # while a trailing comma or full stop ("about 7777, then", "count=7777.") still counts as the value
            if re.search(rf"(?<![\d.])(?<!\d,){re.escape(shown)}(?!\d)(?!,\d)(?!\.\d)", text):
                found.add("match count")
    return found


def committable_files() -> list[Path]:
    """Every text file that a commit could contain: the known project files plus whatever Git would add."""
    paths = {p for p in FIXED_COMMITTABLE if p.is_file()}
    if git_exe():
        for args in (("ls-files",), ("ls-files", "--others", "--exclude-standard")):
            done = run_git(*args)
            if done.returncode == 0:
                paths |= {ROOT / line for line in done.stdout.splitlines() if line}
    return sorted(p for p in paths if p.is_file() and p.suffix in TEXT_SUFFIXES and p.name != "test_samples.py")


def describe_leaks(name: str, leaks: set[tuple[str, str]]) -> str:
    where = "; ".join(f"{path} [{kind}]" for path, kind in sorted(leaks))
    return f"private data from the '{name}' sample appears in committable files (values withheld from this message): {where}"


def exclude_rule_present(exclude_text: str, name: str) -> bool:
    wanted = {f"/samples/{name}/", f"/samples/{name}", f"samples/{name}/", f"samples/{name}"}
    return any(line.strip() in wanted for line in exclude_text.splitlines() if not line.strip().startswith("#"))


# =================================================================== runs in every clone


def test_the_documentation_exists():
    for name in ("README.md", "docs/architecture_writeup.md", "docs/demo_walkthrough.md", "samples/README.md", ".env.example"):
        check((ROOT / name).is_file(), f"{name} is missing")


@pytest.mark.parametrize("path", [p for p in [ROOT / "README.md", ROOT / "samples" / "README.md", *sorted((ROOT / "docs").rglob("*"))] if p.is_file()], ids=relative)
def test_no_credential_appears_in_the_documentation(path):
    check(not CREDENTIAL_SHAPES.search(path.read_text(encoding="utf-8", errors="replace")), f"{relative(path)} contains something that looks like a credential")


def test_the_documentation_says_plainly_that_the_real_sample_is_withheld():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    check("does not include a real sample report" in readme, "README.md must say the real sample report is not included")
    check("permission has not been obtained" in readme, "README.md must say Adzuna's permission has not been obtained")
    samples = (ROOT / "samples" / "README.md").read_text(encoding="utf-8")
    check("does not include a real sample report" in samples and "not published here" in samples, "samples/README.md must say the real sample is not published")
    check("no synthetic or invented report" in samples.lower(), "samples/README.md must say nothing synthetic is offered as live output")  # nothing fabricated


@pytest.mark.parametrize("name", SAMPLE_NAMES)
def test_the_withheld_sample_folder_is_not_tracked_by_git(name):
    if git_exe() is None:
        pytest.skip("not a git checkout")
    done = run_git("ls-files", "--", f"samples/{name}")
    if done.returncode != 0:
        pytest.skip("git could not list files here")
    check(done.stdout.strip() == "", f"files under samples/{name}/ are tracked by git: unstage them (git rm --cached) before committing")


# ----------------------------------- the scanning logic itself, on clearly synthetic data


def test_the_scanner_finds_each_kind_of_private_value_and_reports_only_the_kind():
    terms = PrivateTerms(ids={"900000001"}, employers={"Synthetic Widgets Ltd"}, counts={7777})
    check(scan_text("see job 900000001 here", terms) == {"job id"}, "a planted job id was not detected")
    check(scan_text("hiring at Synthetic Widgets Ltd today", terms) == {"employer name"}, "a planted employer name was not detected")
    check(scan_text("about 7777 postings", terms) == {"match count"} and scan_text("about 7,777 postings", terms) == {"match count"}, "a planted match count was not detected")
    check(scan_text("job 900000001, Synthetic Widgets Ltd and 7777", terms) == {"job id", "employer name", "match count"}, "a combination was not detected")
    check(scan_text("nothing private here", terms) == set(), "clean text was flagged")


def test_the_scanner_respects_word_and_number_boundaries():
    terms = PrivateTerms(ids={"900000001"}, employers={"Synthetic Widgets Ltd"}, counts={7777})
    # a longer id, a longer or prefixed name, and numbers that merely contain the count are NOT the private value
    for harmless in ("job 9000000012", "job 1900000001", "Synthetic Widgets Ltdx", "xSynthetic Widgets Ltd", "17777", "77771", "version 1.7777", "1,7777", "7777,123", "7777.5"):
        check(scan_text(harmless, terms) == set(), f"a boundary case was wrongly flagged: {harmless!r}")
    # while the real thing is still found when punctuation surrounds it
    for harmful in ("(900000001)", "Synthetic Widgets Ltd.", "'Synthetic Widgets Ltd'", "count=7777.", "7777,", "(7,777)", "7,777 matches"):
        check(scan_text(harmful, terms) != set(), f"a boundary case was missed: {harmful!r}")


def test_the_employer_filter_skips_vendors_constants_and_short_names_but_keeps_real_looking_ones():
    names = ["Anthropic", "ANTHROPIC", "SYNTHETICCONST", "ABC_DEF", "Acme", "Kubernetes", "Postgres", "Synthetic Widgets Ltd", None, "", "Another Co."]
    kept = distinctive_employers(names)  # vendors, constants, short names and the project's own skill vocabulary are dropped
    check(kept == {"Synthetic Widgets Ltd", "Another Co."}, "the employer filter kept or dropped the wrong names")
    check({"kubernetes", "postgres", "google"} <= TECHNICAL_VOCABULARY, "the technical vocabulary was not read from the skill-alias table")


def test_the_leak_message_never_contains_the_private_values():
    terms = PrivateTerms(ids={"900000001"}, employers={"Synthetic Widgets Ltd"}, counts={7777})
    leaks = {("README.md", kind) for kind in scan_text("900000001 Synthetic Widgets Ltd 7777", terms)}
    message = describe_leaks("example_sample", leaks)
    check("README.md [job id]" in message and "[employer name]" in message and "[match count]" in message, "the leak message lost its file or category")
    check(not any(value in message for value in ("900000001", "Synthetic Widgets Ltd", "7777")), "the leak message exposed a private value")


def test_check_fails_without_exposing_the_values_it_was_given():
    secret = "SYNTHETIC-PRIVATE-VALUE-123"
    with pytest.raises(pytest.fail.Exception) as raised:
        check(secret == "something else", "a generic message")
    check(secret not in str(raised.value) and "generic message" in str(raised.value), "check() leaked an operand")


def test_private_terms_are_read_dynamically_from_a_samples_metadata(tmp_path):
    folder = tmp_path / "some_sample"
    folder.mkdir()
    report = {
        "insights": [{"evidence_posting_ids": ["800000001", "800000002", "12"]}],
        "analysis": {
            "top_skills": [{"evidence_posting_ids": ["800000003"]}],
            "top_employers": [{"employer": "Synthetic Widgets Ltd"}, {"employer": "SYNTH"}, {"employer": "Kubernetes"}],
            "demand": {"total_matching_postings": 4321},
        },
        "search_activity": {"api_total_matching_postings": 4321, "searches": [{"api_total_count": 4321}, {"api_total_count": 150}, {"api_total_count": 42}]},
    }
    (folder / "report.json").write_text(json.dumps(report), encoding="utf-8")
    (folder / "metadata.json").write_text(json.dumps({"files": {"json": {"name": "report.json"}}, "adzuna_total_matching_postings_lower_bound": 4321}), encoding="utf-8")
    terms = load_private_terms(folder)
    check(terms.ids == {"800000001", "800000002", "800000003"}, "ids were not read from the report")
    check(terms.employers == {"Synthetic Widgets Ltd"}, "employers were not filtered correctly")
    check(terms.counts == {4321, 150}, "counts were not read (or small ones were not skipped)")
    check(terms.kinds_present(), "kinds_present() should be true for a populated sample")
    check(load_private_terms(tmp_path / "no_such_sample") is None, "an absent sample must give None")


def test_the_exclude_rule_parser_accepts_the_expected_forms_and_ignores_comments():
    text = "# comment\n/samples/clear_request/\n#/samples/ambiguous_request/\n\nsamples/other\n"
    check(exclude_rule_present(text, "clear_request") and exclude_rule_present(text, "other"), "an existing rule was not recognised")
    check(not exclude_rule_present(text, "ambiguous_request"), "a commented-out rule was counted")
    check(not exclude_rule_present("", "clear_request"), "an empty file cannot hold a rule")


# ======================================== each local sample: excluded, and its data does not leak


@pytest.mark.parametrize("name", SAMPLE_NAMES)
def test_each_local_sample_folder_is_excluded_through_git_info_exclude(name):
    folder = SAMPLE_ROOT / name
    if not folder.is_dir():
        pytest.skip(f"samples/{name}/ is not present here (a public clone), so there is nothing to exclude")
    if git_exe() is None:
        pytest.skip("not a git checkout")
    exclude_path = run_git("rev-parse", "--git-path", "info/exclude")
    if exclude_path.returncode != 0:
        pytest.skip("git could not locate info/exclude")
    exclude_file = ROOT / exclude_path.stdout.strip()
    rule = exclude_file.read_text(encoding="utf-8") if exclude_file.is_file() else ""
    check(exclude_rule_present(rule, name), f"the rule '/samples/{name}/' is missing from .git/info/exclude")
    # and Git itself agrees, naming info/exclude (not a shared .gitignore) as the source of the rule
    done = run_git("check-ignore", "-v", "--", f"samples/{name}/metadata.json")
    check(done.returncode == 0, f"git does not ignore samples/{name}/")
    source = done.stdout.split(":", 1)[0].replace("\\", "/")
    check(source.endswith("info/exclude"), f"samples/{name}/ is ignored by a rule outside .git/info/exclude")


@pytest.mark.parametrize("name", SAMPLE_NAMES)
def test_nothing_from_the_withheld_sample_appears_in_any_committable_file(name):
    terms = load_private_terms(SAMPLE_ROOT / name)
    if terms is None:
        pytest.skip(f"samples/{name}/ is not present here (a public clone), so there is nothing to leak")
    check(terms.kinds_present(), f"the guard for '{name}' found no job ids, employers or counts to look for")  # it has something to look for
    leaks = set()
    for path in committable_files():
        for kind in scan_text(path.read_text(encoding="utf-8", errors="ignore"), terms):
            leaks.add((relative(path), kind))
    if leaks:
        pytest.fail(describe_leaks(name, leaks), pytrace=False)


# ============================================ only where the first sample exists: its integrity


@pytest.fixture(scope="module")
def metadata() -> dict:
    return json.loads((SAMPLE / "metadata.json").read_text(encoding="utf-8"))


def read_bytes(name: str) -> bytes:
    return (SAMPLE / name).read_bytes().replace(b"\r\n", b"\n")  # robust to a checkout that converted line endings


@pytest.fixture(scope="module")
def brief(metadata) -> MarketBrief:
    return MarketBrief.model_validate_json(read_bytes(metadata["files"]["json"]["name"]))


@needs_sample
def test_the_sample_files_are_the_ones_the_metadata_describes(metadata):
    for kind in ("json", "markdown"):
        info = metadata["files"][kind]
        data = read_bytes(info["name"])
        check(hashlib.sha256(data).hexdigest() == info["sha256"], f"the {kind} sample was edited after the run")
        check(len(data) == info["bytes"], f"the {kind} sample has a different size from the one recorded")


@needs_sample
def test_the_sample_json_is_a_valid_market_brief(brief):
    check(brief.request is not None and brief.analysis is not None, "the sample report lacks its request or analysis")
    check(bool(brief.insights) and all(i.evidence_posting_ids for i in brief.insights), "a sample finding has no evidence")


@needs_sample
def test_the_sample_markdown_is_exactly_what_the_renderer_produces_from_its_json(metadata, brief):
    saved = read_bytes(metadata["files"]["markdown"]["name"]).decode("utf-8")
    check(brief_to_markdown(brief) == saved, "the sample Markdown no longer matches what the renderer produces from its JSON")
    saved_json = json.loads(read_bytes(metadata["files"]["json"]["name"]))
    regenerated = json.loads(brief_to_json(brief))
    # A report written before the Search activity feature has no such key; today's renderer adds it as null.
    if not metadata["search_activity_section_present"]:
        check(regenerated.pop("search_activity") is None and "search_activity" not in saved_json, "the sample JSON gained an unexpected search_activity")
    check(regenerated == saved_json, "the sample JSON no longer round-trips through the schema")


@needs_sample
def test_the_sample_metadata_matches_what_the_report_itself_states(metadata, brief):
    check(metadata["live_execution"] is True and metadata["data_source"] == "Adzuna", "the metadata no longer says live Adzuna output")
    check(metadata["original_request"].lower().startswith(brief.request.role.lower()), "the metadata request does not match the report")
    check(metadata["clarification_required"] is (len(brief.run_notes.questions_asked) > 0), "clarification_required disagrees with the report")
    check(metadata["clarification_questions_asked"] == len(brief.run_notes.questions_asked), "the question count disagrees with the report")
    check(metadata["postings_analysed"] == brief.analysis.demand.postings_analysed, "postings_analysed disagrees with the report")
    check(metadata["adzuna_total_matching_postings_lower_bound"] == brief.analysis.demand.total_matching_postings, "the match count disagrees with the report")
    used, budget = metadata["adzuna_http_requests_used"], metadata["adzuna_request_budget_configured"]
    check(1 <= used <= budget <= 8, "the recorded request count or budget is out of range")
    if used == budget:  # the budget limitation is only written when the budget was spent
        check(any(f"{used} of {budget} HTTP requests used" in lim for lim in brief.run_notes.limitations), "the report does not state that the budget was spent")
    check(re.match(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d", metadata["report_generated"]) is not None, "report_generated is not a timestamp")
    check((brief.search_activity is not None) is metadata["search_activity_section_present"], "search_activity_section_present disagrees with the report")


@needs_sample
def test_salary_is_unavailable_in_the_sample(brief):
    check(brief.recommendations.suggested_salary_band is None, "the sample shows a salary band")
    comp = brief.analysis.compensation
    check(comp.sample_size == 0 and comp.median is None and comp.currency is None and comp.disclosed_share is None, "the sample shows salary statistics")


@needs_sample
@pytest.mark.parametrize("path", [p for p in sorted(SAMPLE.glob("*")) if p.is_file()], ids=lambda p: p.name)
def test_no_credential_appears_in_the_local_sample_files(path):
    check(not CREDENTIAL_SHAPES.search(path.read_text(encoding="utf-8", errors="replace")), f"{path.name} contains something that looks like a credential")
