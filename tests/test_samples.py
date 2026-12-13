"""Guards around the real sample report, which is withheld from the public repository.

The author's real, live-generated report contains Adzuna-derived material and is kept locally in
samples/clear_request/ (excluded from Git through .git/info/exclude) until Adzuna's written
permission to publish it is obtained. These tests therefore:

  * run everywhere: the documentation exists, contains no credential, says the sample is withheld,
    and the withheld folder is not tracked by Git;
  * check the sample's integrity ONLY where it exists (the author's machine). In a public clone the
    folder is absent and those tests are skipped. They contain no Adzuna-derived figures: every
    expectation is read from the sample's own metadata.json;
  * guard against a leak: when the sample is present, none of its employer names, job IDs or its
    total match count may appear in any file that could be committed.

If permission is obtained and the sample is published, delete the "not tracked" test below.
"""

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from talent_scout.render import brief_to_json, brief_to_markdown
from talent_scout.schemas import MarketBrief

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "samples" / "clear_request"
HAS_SAMPLE = (SAMPLE / "metadata.json").is_file()
needs_sample = pytest.mark.skipif(not HAS_SAMPLE, reason="the real Adzuna sample is withheld locally and is not part of public clones")

CREDENTIAL_SHAPES = re.compile(
    r"AIza[0-9A-Za-z_\-]{30,}|sk-ant-[A-Za-z0-9_\-]{10,}|app_key=[0-9A-Za-z]{16,}|app_id=[0-9A-Za-z]{6,}|GOOGLE_API_KEY\s*=\s*[^\s<`]{20,}"
)
COMMITTABLE_TEXT = [
    ROOT / "README.md",
    ROOT / ".env.example",
    ROOT / "samples" / "README.md",
    *sorted((ROOT / "docs").rglob("*.md")),
    *sorted((ROOT / "tests").glob("*.py")),
    *sorted((ROOT / "src").rglob("*.py")),
    ROOT / "cli.py",
]
NOT_DISTINCTIVE = {"google"}  # an employer name that is also a legitimate public term here (the model vendor)


def relative(path: Path) -> str:
    return str(path.relative_to(ROOT))


# =================================================================== runs in every clone


def test_the_documentation_exists():
    for name in ("README.md", "docs/architecture_writeup.md", "docs/demo_walkthrough.md", "samples/README.md", ".env.example"):
        assert (ROOT / name).is_file(), name


@pytest.mark.parametrize("path", [p for p in [ROOT / "README.md", ROOT / "samples" / "README.md", *sorted((ROOT / "docs").rglob("*"))] if p.is_file()], ids=relative)
def test_no_credential_appears_in_the_documentation(path):
    assert not CREDENTIAL_SHAPES.search(path.read_text(encoding="utf-8", errors="replace")), relative(path)


def test_the_documentation_says_plainly_that_the_real_sample_is_withheld():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "does not include a real sample report" in readme
    assert "permission has not been obtained" in readme
    samples = (ROOT / "samples" / "README.md").read_text(encoding="utf-8")
    assert "does not include a real sample report" in samples and "not published here" in samples
    assert "no synthetic or invented report" in samples.lower()  # nothing fabricated is offered as live output


def test_the_withheld_sample_folder_is_not_tracked_by_git():
    git = shutil.which("git")
    if git is None or not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    done = subprocess.run([git, "ls-files", "--", "samples/clear_request"], cwd=ROOT, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        pytest.skip("git could not list files here")
    assert done.stdout.strip() == "", "the withheld Adzuna sample is tracked by git: unstage it (git rm --cached) before committing"


# ============================================================ only where the sample exists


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
        assert hashlib.sha256(data).hexdigest() == info["sha256"], f"{info['name']} was edited after the run"
        assert len(data) == info["bytes"]


@needs_sample
def test_the_sample_json_is_a_valid_market_brief(brief):
    assert brief.request is not None and brief.analysis is not None
    assert brief.insights and all(i.evidence_posting_ids for i in brief.insights)


@needs_sample
def test_the_sample_markdown_is_exactly_what_the_renderer_produces_from_its_json(metadata, brief):
    saved = read_bytes(metadata["files"]["markdown"]["name"]).decode("utf-8")
    assert brief_to_markdown(brief) == saved  # so the two files cannot have drifted apart or been hand-edited
    saved_json = json.loads(read_bytes(metadata["files"]["json"]["name"]))
    regenerated = json.loads(brief_to_json(brief))
    # A report written before the Search activity feature has no such key; today's renderer adds it as null.
    if not metadata["search_activity_section_present"]:
        assert regenerated.pop("search_activity") is None and "search_activity" not in saved_json
    assert regenerated == saved_json


@needs_sample
def test_the_sample_metadata_matches_what_the_report_itself_states(metadata, brief):
    assert metadata["live_execution"] is True and metadata["data_source"] == "Adzuna"
    assert metadata["original_request"].lower().startswith(brief.request.role.lower())
    assert metadata["clarification_required"] is (len(brief.run_notes.questions_asked) > 0)
    assert metadata["clarification_questions_asked"] == len(brief.run_notes.questions_asked)
    assert metadata["postings_analysed"] == brief.analysis.demand.postings_analysed
    assert metadata["adzuna_total_matching_postings_lower_bound"] == brief.analysis.demand.total_matching_postings
    used, budget = metadata["adzuna_http_requests_used"], metadata["adzuna_request_budget_configured"]
    assert 1 <= used <= budget <= 8
    if used == budget:  # the budget limitation is only written when the budget was spent
        assert any(f"{used} of {budget} HTTP requests used" in lim for lim in brief.run_notes.limitations)
    assert re.match(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d", metadata["report_generated"])
    assert (brief.search_activity is not None) is metadata["search_activity_section_present"]


@needs_sample
def test_salary_is_unavailable_in_the_sample(brief):
    assert brief.recommendations.suggested_salary_band is None
    comp = brief.analysis.compensation
    assert comp.sample_size == 0 and comp.median is None and comp.currency is None and comp.disclosed_share is None


@needs_sample
@pytest.mark.parametrize("path", [p for p in sorted(SAMPLE.glob("*")) if p.is_file()], ids=lambda p: p.name)
def test_no_credential_appears_in_the_local_sample_files(path):
    assert not CREDENTIAL_SHAPES.search(path.read_text(encoding="utf-8", errors="replace")), path.name


@needs_sample
def test_nothing_from_the_withheld_sample_appears_in_any_committable_file(brief):
    demand = brief.analysis.demand
    ids = {e for i in brief.insights for e in i.evidence_posting_ids} | {e for s in brief.analysis.top_skills for e in s.evidence_posting_ids}
    employers = {e.employer for e in brief.analysis.top_employers if e.employer.lower() not in NOT_DISTINCTIVE and len(e.employer) >= 5}
    total = str(demand.total_matching_postings) if demand.total_matching_postings and demand.total_matching_postings >= 100 else None
    assert ids and employers  # the guard has something to look for

    leaks = []
    for path in COMMITTABLE_TEXT:
        if not path.is_file() or path.name == "test_samples.py":
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        leaks += [(relative(path), "job id") for i in ids if i in text]
        leaks += [(relative(path), "employer") for e in employers if e in text]
        if total and re.search(rf"(?<![\d,.]){total}(?![\d,])", text):
            leaks.append((relative(path), "total match count"))
    assert not leaks, f"Adzuna-derived data from the withheld sample appears in committable files: {leaks}"
