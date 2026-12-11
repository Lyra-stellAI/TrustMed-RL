"""GiGPO 2.0 searches every database: PubMed, StatPearls, the textbooks and Wikipedia.

StatPearls and the textbooks exist only in the private Hugging Face dataset, so setting a box up needs a token that
reads it, and a launch is refused when the search server at SEARCH_URL serves anything else.
"""
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

PACK = Path(__file__).resolve().parents[1]


def find_bash():
    candidates = [shutil.which("bash")]
    if os.name == "nt":                            # plain `bash` on Windows may be WSL, which cannot see these paths
        candidates = [os.path.join(os.environ.get("EXEPATH", ""), "bash.exe"),
                      os.path.join(os.environ.get("ProgramFiles", ""), "Git", "bin", "bash.exe"), *candidates]
    for candidate in candidates:
        if candidate and os.path.isfile(candidate) and "system32" not in candidate.lower():
            return candidate
    return None


def write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode())                # bytes: bash needs LF line ends




ALL = ["pubmed_local", "statpearls_local", "textbooks_local", "wikipedia_local"]
PUBLIC = "Lyra-stellAI/trustmed-medical-retrieval-2026-07"      # PubMed and Wikipedia
PRIVATE = "Lyra-stellAI/trustmed-local-corpus-2026-07"          # StatPearls and the textbooks
CONTRACT = PACK / "search/search_contract_4src.json"
# What the search server of a test-set box answered on /health, recorded 2026-11-25
# (Eval/runs/staged_course_1023/logs/box/search_health.json).
RECORDED = json.loads((Path(__file__).parent / "data/search_health_four_databases.json").read_text(encoding="utf-8"))
# Settings of the caller's shell that would change what the scripts under test do.
CLEARED = {"SEARCH_URL", "SEARCH_CONTRACT", "SEARCH_SOURCES", "SOURCES", "CORPUS", "CORPUS_SOURCES", "PORT", "HOST",
           "MEDICAL_SEARCH_LOCAL_ROOT", "HF_TOKEN", "HF_TOKEN_RL", "HF_HUB_ENABLE_HF_TRANSFER", "HF_TRANSFER", "VERIFY",
           "PUBLIC_REPO", "PRIVATE_REPO", "PYTHON", "PYTHONPATH", "CASE_ENVIRONMENT", "INTEGRITY_CHECK", "RUN_DIR",
           "RESUME_FROM", "GRPO_HOME", "A4_SOURCE", "A4_DATA", "A4_HOME", "A4_CATALOG", "PACK_MANIFEST", "PROFILES",
           "POOL", "VAL_POOL", "VAL_POOL_B", "VAL_ONLY", "IMAGES_DIR", "PANEL_ASSETS", "PANEL_ASSETS_DIR", "PANEL_POLICY",
           "REQUIRED_TEST_RUBRICS", "KEY_EVIDENCE_VERSION", "PATIENT_MODEL", "MAX_ITEMS_PER_ACTION",
           "GIGPO_V2_POLICY_SHA", "WORKSPACE", "GH_REPO", "GH_BRANCH", "CODE_DIR", "CODE_FOLDER", "CODE_ONLY", "PACK_DIR",
           "PACK_REPO", "SFT_REPO", "SFT_CKPT", "SEED_IDX", "SKIP_SFT", "SKIP_CORPUS", "SKIP_SETUP", "FORCE_SETUP"}


def run_script(tmp_path: Path, script: Path, first_on_path: Path | None = None, **settings):
    """A launch script run by bash, where `python3` is this interpreter unless a stand-in comes first on the path."""
    bash = find_bash()
    if bash is None:
        pytest.skip("no bash to run the launch scripts with")
    write(tmp_path / "bin/python3", f'#!/bin/sh\nexec "{Path(sys.executable).as_posix()}" -X utf8 "$@"\n')
    os.chmod(tmp_path / "bin/python3", 0o755)
    env = {k: v for k, v in os.environ.items() if k not in CLEARED}
    first = [str(first_on_path)] if first_on_path else []
    env["PATH"] = os.pathsep.join([*first, str(tmp_path / "bin"), env["PATH"]])
    env.update(settings)
    return subprocess.run([bash, script.as_posix()], cwd=tmp_path, env=env, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=300)


def run_lines(tmp_path: Path, name: str, lines: str, **settings):
    write(tmp_path / name, lines)
    return run_script(tmp_path, tmp_path / name, **settings)


# ---- which databases a run asks for ----------------------------------------------------------------------------

def contract_of(tmp_path: Path, **settings) -> str:
    """The search contract launch/case_environment.sh hands to the launcher."""
    case_pack = tmp_path / "case_pack"
    write(case_pack / "a4_training/manifest.json", "{}")
    (case_pack / "media").mkdir(exist_ok=True)
    done = run_lines(tmp_path, "environment.sh",
                     'set -euo pipefail\nsource "$GRPO_HOME/launch/case_environment.sh"\n'
                     'echo "contract=${SEARCH_CONTRACT:-}"\n',
                     GRPO_HOME=PACK.as_posix(), RUN_DIR=(tmp_path / "run").as_posix(), A4_SOURCE=case_pack.as_posix(),
                     **settings)
    assert done.returncode == 0, done.stdout + done.stderr
    return re.search(r"^contract=(.*)$", done.stdout, re.M).group(1)


@pytest.mark.parametrize("environment", ["gigpo_v2_fixed", "gigpo_v2_adaptive", "testset_a4"])
def test_a_new_run_asks_for_every_database(tmp_path, environment):
    assert contract_of(tmp_path, CASE_ENVIRONMENT=environment) == CONTRACT.as_posix()
    assert json.loads(CONTRACT.read_text(encoding="utf-8"))["sources"] == ALL


def test_a_run_recorded_with_the_integrity_check_keeps_its_search_as_it_was(tmp_path):
    assert contract_of(tmp_path, CASE_ENVIRONMENT="legacy", INTEGRITY_CHECK="1") == ""


def test_a_contract_named_by_the_operator_is_kept(tmp_path):
    assert contract_of(tmp_path, CASE_ENVIRONMENT="gigpo_v2_fixed", SEARCH_CONTRACT="/somewhere/else.json") \
        == "/somewhere/else.json"


def load_contract_tool():
    spec = importlib.util.spec_from_file_location("search_contract", PACK / "search/search_contract.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


def test_the_four_database_contract_is_the_paper_contract_plus_wikipedia():
    paper = json.loads((PACK / "search/search_contract.json").read_text(encoding="utf-8"))
    four = json.loads(CONTRACT.read_text(encoding="utf-8"))
    assert four["sources"] == paper["sources"] + ["wikipedia_local"] == ALL
    for key in ("schema", "reranker", "rewriter", "bm25_backend", "encoder_device", "package_sha256", "client", "serve_env"):
        assert four[key] == paper[key], key
    assert {name: four["local"][name] for name in paper["local"]} == paper["local"]
    assert set(four["local"]) == set(ALL)
    tool = load_contract_tool()
    # The search code in this folder is the code the contract names: its own server passes its own gate.
    assert tool.package_sha256(PACK / "search/medical_search") == four["package_sha256"]
    # The server of a test-set box answered exactly this contract: training searches what the test runs searched.
    assert tool.check(RECORDED, four) == []


# ---- the launcher's gate ---------------------------------------------------------------------------------------

def health_of(names, **changed) -> dict:
    """What a server of these corpora answers: the recorded answer cut down to them."""
    health = json.loads(json.dumps(RECORDED))
    serving = health["serve_contract"]
    health["sources"] = serving["sources"] = list(names)
    serving["local"] = {name: {**serving["local"][name], **changed.get(name, {})} for name in names}
    health["local_corpora"] = {name: health["local_corpora"][name] for name in names}
    return health


@pytest.fixture
def server():
    """A stand-in search server that answers /health with whatever the test puts in server['health']."""
    state = {"health": RECORDED}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps(state["health"]).encode()
            self.send_response(200 if self.path == "/health" else 404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    state["url"] = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield state
    httpd.shutdown()
    httpd.server_close()


def gate(tmp_path: Path, url: str, **settings):
    """The search lines of launch/run_rl.sh as they stand, run under the launcher's own shell options."""
    launcher = (PACK / "launch/run_rl.sh").read_text(encoding="utf-8")
    begin, end = "# >>> search databases preflight", "# <<< search databases preflight"
    assert begin in launcher and end in launcher, "launch/run_rl.sh does not check which databases the server serves"
    assert launcher.index(end) < launcher.index("python3 -m verl.trainer.main_ppo"), "checked before the trainer starts"
    lines = launcher.split(begin, 1)[1].split(end, 1)[0]
    settings.setdefault("CASE_ENVIRONMENT", "gigpo_v2_fixed")
    return run_lines(tmp_path, "gate.sh", "set -euo pipefail\n" + lines
                     + '\necho "the launch goes on: sources=${SEARCH_SOURCES:-none}"\n',
                     SEARCH_URL=url, GRPO_HOME=PACK.as_posix(), **settings)


def test_a_launch_goes_on_when_the_server_serves_every_database(tmp_path, server):
    done = gate(tmp_path, server["url"], SEARCH_CONTRACT=CONTRACT.as_posix())
    assert done.returncode == 0, done.stdout + done.stderr
    assert "the launch goes on: sources=" + ",".join(ALL) in done.stdout


@pytest.mark.parametrize("served, changed, named", [
    (["pubmed_local", "wikipedia_local"], {}, ["statpearls_local", "textbooks_local"]),     # the public dataset alone
    (ALL[:3], {}, ["wikipedia_local"]),                                                      # the paper's three
    (ALL, {"statpearls_local": {"sort": "bm25_only"}}, ["local.statpearls_local.sort"]),     # one without its dense index
])
def test_a_launch_is_refused_when_the_server_does_not_serve_every_database(tmp_path, server, served, changed, named):
    server["health"] = health_of(served, **changed)
    done = gate(tmp_path, server["url"], SEARCH_CONTRACT=CONTRACT.as_posix())
    said = done.stdout + done.stderr
    assert done.returncode != 0 and "the launch goes on" not in said, said
    for name in named:
        assert name in said, said
    assert PRIVATE in said and "HF_TOKEN" in said, said        # where the missing ones come from, and with what


def test_a_launch_is_refused_when_its_contract_file_is_missing(tmp_path, server):
    done = gate(tmp_path, server["url"], SEARCH_CONTRACT=(tmp_path / "no_such_contract.json").as_posix())
    assert done.returncode != 0 and "the launch goes on" not in done.stdout, done.stdout + done.stderr


def test_a_run_without_a_contract_is_launched_as_before(tmp_path, server):
    server["health"] = health_of(ALL[:3])
    done = gate(tmp_path, server["url"], CASE_ENVIRONMENT="legacy")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "not checked" in done.stdout and "the launch goes on: sources=none" in done.stdout


# ---- the server and the box set-up -----------------------------------------------------------------------------

def test_the_search_server_serves_every_database_unless_told_otherwise(tmp_path):
    corpus = tmp_path / "corpus"
    for name in ALL:
        write(corpus / name.removesuffix("_local") / "manifest.json", "{}")
    write(tmp_path / "stand_in/python3", '#!/bin/sh\necho "server started: $*"\n')
    os.chmod(tmp_path / "stand_in/python3", 0o755)

    def serve():
        return run_script(tmp_path, PACK / "search/serve_search.sh", first_on_path=tmp_path / "stand_in",
                          MEDICAL_SEARCH_LOCAL_ROOT=corpus.as_posix())

    done = serve()
    assert done.returncode == 0, done.stdout + done.stderr
    assert re.search(r"^server started: .*--sources " + ",".join(ALL) + r"( |$)", done.stdout, re.M), done.stdout
    (corpus / "wikipedia/manifest.json").unlink()
    done = serve()
    assert done.returncode != 0 and "wikipedia" in done.stdout + done.stderr and "server started" not in done.stdout


STAND_IN_HUB = '''"""Stand-in for huggingface_hub: writes down what was asked of it and downloads nothing."""
import os
from pathlib import Path


class RepositoryNotFoundError(Exception):
    pass


def get_token():
    return os.environ.get("HF_TOKEN") or None


def _asked(what, repo):
    with open(os.environ["STAND_IN_HUB_LOG"], "a", encoding="utf-8") as log:
        log.write(f"{what} {repo} {'token' if get_token() else 'no-token'}\\n")
    private = "local-corpus" in repo
    if private and (not get_token() or os.environ.get("STAND_IN_PRIVATE_DENIED") == "1"):
        raise RepositoryNotFoundError(repo)


class HfApi:
    def __init__(self, *args, **kwargs):
        pass

    def dataset_info(self, repo, **kwargs):
        _asked("dataset_info", repo)


def snapshot_download(repo, repo_type=None, allow_patterns=None, local_dir=None, **kwargs):
    _asked("snapshot_download " + ",".join(sorted(allow_patterns or [])), repo)
    for pattern in allow_patterns or []:
        folder = Path(local_dir) / pattern.split("/")[0]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "manifest.json").write_text("{}", encoding="utf-8")
    return local_dir
'''


def stand_in_hub(tmp_path: Path) -> dict:
    write(tmp_path / "stand_in_hub/huggingface_hub/__init__.py", STAND_IN_HUB)
    return {"PYTHON": Path(sys.executable).as_posix(), "PYTHONPATH": str(tmp_path / "stand_in_hub"),
            "STAND_IN_HUB_LOG": str(tmp_path / "hub.log"), "HF_TRANSFER": "0", "VERIFY": "0"}


def asked_of_the_hub(tmp_path: Path) -> list[str]:
    log = tmp_path / "hub.log"
    return log.read_text(encoding="utf-8").splitlines() if log.exists() else []


def test_a_token_that_cannot_read_the_private_dataset_stops_the_pull_before_any_download(tmp_path):
    done = run_script(tmp_path, PACK / "search/pull_prebuilt.sh", **stand_in_hub(tmp_path), HF_TOKEN="stand-in",
                      STAND_IN_PRIVATE_DENIED="1", MEDICAL_SEARCH_LOCAL_ROOT=(tmp_path / "corpus").as_posix())
    said = done.stdout + done.stderr
    assert done.returncode == 3, said                           # 3 = Hugging Face access, as the box set-up documents
    assert PRIVATE in said and "HF_TOKEN" in said, said
    assert not [line for line in asked_of_the_hub(tmp_path) if line.startswith("snapshot_download")], \
        "nothing is downloaded before the token is known to read every dataset (PubMed alone is 117 GiB)"


def test_setting_a_box_up_pulls_every_database_with_the_token(tmp_path):
    git = shutil.which("git")
    if git is None:
        pytest.skip("needs git")
    write(tmp_path / "gitconfig", "[safe]\n\tdirectory = *\n")
    git_settings = {"GIT_CONFIG_GLOBAL": str(tmp_path / "gitconfig"), "GIT_CONFIG_NOSYSTEM": "1"}
    code = tmp_path / "remote/GiGPO_v2"                         # a repository that holds what the set-up reads
    for rel in ("launch/bootstrap_box.sh", "search/pull_prebuilt.sh"):
        (code / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PACK / rel, code / rel)
    shutil.copytree(PACK / "core/verl_integration", code / "core/verl_integration",
                    ignore=shutil.ignore_patterns("__pycache__"))
    write(code / "train.sh", "")
    write(code / "reward/.keep", "")
    for args in (["init", "-q", "-b", "main"], ["add", "."], ["commit", "-q", "-m", "the training code"]):
        subprocess.run([git, "-C", str(tmp_path / "remote"), "-c", "user.name=test", "-c", "user.email=test@localhost",
                        *args], env=dict(os.environ, **git_settings), check=True, capture_output=True)
    box = tmp_path / "box"                                      # the image pack is already there and verified
    for name in ("full_images_v4.tar", "ontology_local.db"):
        write(box / "pack" / name, "stand-in")
        write(box / "pack" / f"{name}.sha256", f"0abc  {name}\n")
        write(box / "pack" / f".verified.{name}", "")
    write(box / "images/.extracted.0abc", "")

    done = run_script(tmp_path, PACK / "launch/bootstrap_box.sh", **stand_in_hub(tmp_path), **git_settings,
                      WORKSPACE=box.as_posix(), GH_REPO=(tmp_path / "remote").as_posix(), GH_BRANCH="main",
                      SKIP_SFT="1", SKIP_SETUP="1", HF_TOKEN_RL="stand-in")
    said = done.stdout + done.stderr
    assert done.returncode == 0, said
    asked = asked_of_the_hub(tmp_path)
    assert f"snapshot_download pubmed/**,wikipedia/** {PUBLIC} token" in asked, asked
    assert f"snapshot_download statpearls/**,textbooks/** {PRIVATE} token" in asked, asked
    first_download = min(i for i, line in enumerate(asked) if line.startswith("snapshot_download"))
    assert asked.index(f"dataset_info {PRIVATE} token") < first_download, asked
    for name in ALL:
        assert (box / "corpus/local_corpus" / name.removesuffix("_local") / "manifest.json").is_file(), name
    assert "SOURCES=" + ",".join(ALL) in done.stdout, done.stdout      # the serve line it tells the operator


def test_the_set_up_script_run_by_hand_stages_every_database():
    text = (PACK / "core/verl_integration/setup_rl_box.sh").read_text(encoding="utf-8")
    default = re.search(r'^CORPUS_SOURCES="\$\{CORPUS_SOURCES:-([a-z,]+)\}"', text, re.M).group(1)
    assert [name + "_local" for name in default.split(",")] == ALL


# ---- what the doctor is shown ----------------------------------------------------------------------------------

def test_search_results_are_shown_without_code_from_outside_this_folder(tmp_path):
    """The server sends the text of the results. When an answer holds documents and no text, the doctor's prompt
    code writes it, with this folder's own search package."""
    here = tmp_path / "alone/GiGPO_v2"
    here.mkdir(parents=True)
    for name in ("__init__.py", "policy.py"):
        shutil.copyfile(PACK / name, here / name)
    shutil.copytree(PACK / "search/medical_search", here / "search/medical_search",
                    ignore=shutil.ignore_patterns("__pycache__", "tests"))
    program = ("import sys; sys.path.insert(0, sys.argv[1]); from GiGPO_v2.policy import PublicPolicy; "
               "print(PublicPolicy.search_feedback({'evidence': [{'database': 'StatPearls', 'id': 'NBK1', "
               "'title': 'Brugada syndrome', 'content': 'Coved ST elevation.', 'url': 'u'}]}))")
    done = subprocess.run([sys.executable, "-I", "-X", "utf8", "-c", program, str(tmp_path / "alone")], cwd=tmp_path,
                          capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("<information>") and "StatPearls NBK1] Brugada syndrome" in done.stdout
