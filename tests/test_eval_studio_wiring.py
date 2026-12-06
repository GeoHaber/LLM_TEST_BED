"""Eval Studio and Skill Lab reach the stored data they were built on.

Backend routes are called over HTTP. The page's own functions run in node
against the same live backend, so a shape the backend never sends shows up
as an empty panel here, as it did in the browser.
"""

import io
import json
import re
import subprocess
import urllib.error
import urllib.request
import uuid
import zipfile

from conftest import SUITE_URL
from test_frontend_xss import APP_JS, HTML, NODE, _js_function, _read

import skill_optimizer as so
import zen_eval


def _call(method, path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        SUITE_URL + path, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as r:  # nosec B310 - local test server
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def _json(method, path, payload=None):
    status, body = _call(method, path, payload)
    return status, json.loads(body)


def _uid(prefix):
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


# ── page functions, run in node against the live backend ────────────────────

_FAKE_DOM = """
const els = {};
function el(id) {
  if (!els[id]) els[id] = {id, value: '', innerHTML: '', textContent: '',
    classList: {add(){}, remove(){}}};
  return els[id];
}
const document = {getElementById: el};
const toasts = [];
function toast(m, t) { toasts.push([t, m]); }
"""


def _page(call: str, values: dict) -> dict:
    """Run *call* (an async page function) and return the fake DOM and toasts."""
    assert NODE, "node is required for the frontend tests"
    app, html = _read(APP_JS), _read(HTML)
    script = (
        f"const BACKEND = {json.dumps(SUITE_URL)};\n"
        + _FAKE_DOM
        + _js_function(app, "escHtml")
        + _js_function(app, "jsArg")
        + "".join(
            _js_function(html, n)
            for n in (
                "_evalRefreshPrompts",
                "_evalLoadPromptVersions",
                "_evalRegisterPrompt",
                "_evalRefreshFeedback",
                "_evalRecordFeedback",
                "_evalJudgeConversation",
                "_evalLoadConversation",
            )
        )
        + f"\nfor (const [k, v] of Object.entries({json.dumps(values)})) el(k).value = v;\n"
        + f"({call}).then(() => process.stdout.write(JSON.stringify({{els, toasts}})));"
    )
    out = subprocess.run([NODE, "-e", script], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


# ── prompt aliases (list_aliases) ───────────────────────────────────────────


def test_aliases_route_lists_a_prompts_aliases():
    name = _uid("p")
    zen_eval.register_prompt(name=name, template="t1")
    zen_eval.register_prompt(name=name, template="t2")
    zen_eval.set_alias(name, "prod", 1)
    status, body = _json("GET", f"/__prompts/aliases?name={name}")
    assert status == 200
    assert [(a["alias"], a["version"]) for a in body] == [("prod", 1)]


def test_aliases_route_needs_a_name():
    assert _json("GET", "/__prompts/aliases")[0] == 400


def test_prompt_panel_shows_prompts_versions_and_aliases():
    name = _uid("p")
    zen_eval.register_prompt(name=name, template="first <b>")
    zen_eval.register_prompt(name=name, template="second")
    zen_eval.set_alias(name, "prod", 2)
    listing = _page("_evalRefreshPrompts()", {})["els"]["evalPromptsList"]["innerHTML"]
    assert name in listing and "No prompts yet" not in listing
    detail = _page(f"_evalLoadPromptVersions({json.dumps(name)})", {})
    html = detail["els"]["evalPromptsList"]["innerHTML"]
    assert "v1" in html and "v2" in html and "first &lt;b&gt;" in html
    assert "prod" in html and "&rarr; v2" in html


def test_registering_a_prompt_reports_success():
    name = _uid("p")
    page = _page(
        "_evalRegisterPrompt()",
        {
            "evalPromptName": name,
            "evalPromptTemplate": "hi",
            "evalPromptSystem": "",
            "evalPromptCommit": "",
        },
    )
    assert ["success", f"Registered {name} v1"] in page["toasts"]


# ── judge calibration (calibrate_score) ─────────────────────────────────────


def test_feedback_history_carries_the_calibrated_score():
    judge = _uid("j")
    zen_eval.record_feedback(judge, "p", "r", auto_score=8.0, human_score=6.0)
    zen_eval.record_feedback(judge, "p", "r", auto_score=7.0, human_score=5.0)
    zen_eval.record_feedback(judge, "p", "r", auto_score=9.0)  # not rated yet
    status, rows = _json("GET", f"/__feedback?judge={judge}")
    assert status == 200
    by_auto = {r["auto_score"]: r["calibrated_score"] for r in rows}
    assert by_auto == {8.0: 6.0, 7.0: 5.0, 9.0: 7.0}  # the judge scores 2 points high


def test_no_calibration_without_human_scores():
    judge = _uid("j")
    zen_eval.record_feedback(judge, "p", "r", auto_score=8.0)
    rows = _json("GET", f"/__feedback?judge={judge}")[1]
    assert rows[0]["calibrated_score"] is None  # nothing measured: not the raw score again


def test_calibrate_score_accepts_stats_already_fetched():
    judge = _uid("j")
    zen_eval.record_feedback(judge, "p", "r", auto_score=8.0, human_score=7.0)
    stats = zen_eval.get_alignment_stats(judge)
    assert zen_eval.calibrate_score(judge, 5.0, stats=stats) == zen_eval.calibrate_score(judge, 5.0)
    assert zen_eval.calibrate_score(judge, 5.0) == 4.0


def test_alignment_panel_shows_stats_and_calibrated_rows():
    judge = _uid("j")
    zen_eval.record_feedback(judge, "my prompt", "r", auto_score=8.0, human_score=6.0)
    page = _page("_evalRefreshFeedback()", {"evalFeedbackJudge": judge})
    stats = page["els"]["evalAlignmentStats"]["innerHTML"]
    rows = page["els"]["evalFeedbackList"]["innerHTML"]
    assert "-2.00" in stats  # calibration offset
    assert "my prompt" in rows and 'text-emerald-400 font-bold">6</span>' in rows


def test_cal_is_shown_only_where_no_human_has_scored():
    # on a rated row "cal." would just echo that row's own human score back
    judge = _uid("j")
    zen_eval.record_feedback(judge, "rated", "r", auto_score=8.0, human_score=6.0)
    zen_eval.record_feedback(judge, "unrated", "r", auto_score=9.0)
    rows = _page("_evalRefreshFeedback()", {"evalFeedbackJudge": judge})["els"]["evalFeedbackList"][
        "innerHTML"
    ]
    assert rows.count("cal.") == 1 and "cal. 7<" in rows


def test_correlation_is_not_shown_when_it_is_undefined():
    judge = _uid("j")
    for auto in (5.0, 7.0, 9.0):  # every human score the same: no variance, no correlation
        zen_eval.record_feedback(judge, "p", "r", auto_score=auto, human_score=6.0)
    assert zen_eval.get_alignment_stats(judge)["correlation"] is None
    stats = _page("_evalRefreshFeedback()", {"evalFeedbackJudge": judge})["els"][
        "evalAlignmentStats"
    ]["innerHTML"]
    assert "0.00" not in stats and "---" in stats


def test_a_long_prompt_is_cut_before_escaping():
    judge = _uid("j")
    zen_eval.record_feedback(judge, "a" * 38 + "&b", "r", auto_score=5.0)
    rows = _page("_evalRefreshFeedback()", {"evalFeedbackJudge": judge})["els"]["evalFeedbackList"][
        "innerHTML"
    ]
    assert "a" * 38 + "&amp;b<" in rows  # escaping first, then cutting, leaves "&a"


def test_a_human_score_of_zero_is_recorded():
    judge = _uid("j")
    _page(
        "_evalRecordFeedback()",
        {
            "evalFeedbackJudge": judge,
            "evalAutoScore": "7",
            "evalHumanScore": "0",
            "evalFeedbackPrompt": "q",
            "evalFeedbackResponse": "a",
            "evalFeedbackNote": "",
        },
    )
    assert zen_eval.get_feedback_history(judge)[0]["human_score"] == 0.0


def test_recording_feedback_reports_success():
    page = _page(
        "_evalRecordFeedback()",
        {
            "evalFeedbackJudge": _uid("j"),
            "evalAutoScore": "7",
            "evalHumanScore": "",
            "evalFeedbackPrompt": "q",
            "evalFeedbackResponse": "a",
            "evalFeedbackNote": "",
        },
    )
    assert ["success", "Feedback recorded"] in page["toasts"]


# ── saved conversations (load_conversation) ─────────────────────────────────

TURNS = [
    {"role": "user", "content": "My name is Alice"},
    {"role": "assistant", "content": "Hi Alice!"},
    {"role": "user", "content": "What is my name?"},
    {"role": "assistant", "content": "Your name is Alice."},
]


def test_a_saved_conversation_can_be_read_back():
    cid = _uid("c")
    status, _ = _json(
        "POST", "/__judge/conversation", {"conversation_id": cid, "turns": TURNS, "save": True}
    )
    assert status == 200
    status, body = _json("GET", f"/__judge/conversation/{cid}")
    assert status == 200
    assert body["conversation_id"] == cid
    assert [(t["role"], t["content"]) for t in body["turns"]] == [
        (t["role"], t["content"]) for t in TURNS
    ]


def test_saving_again_replaces_the_turns_instead_of_appending():
    cid = _uid("c")
    for _ in range(2):
        _json(
            "POST", "/__judge/conversation", {"conversation_id": cid, "turns": TURNS, "save": True}
        )
    assert len(_json("GET", f"/__judge/conversation/{cid}")[1]["turns"]) == len(TURNS)


def test_judge_routes_answer_with_the_grade_as_text():
    # asdict() keeps the Grade enum, which json.dumps cannot write
    status, body = _json("POST", "/__judge/conversation", {"turns": TURNS})
    assert status == 200
    assert isinstance(body["results"]["KnowledgeRetention"]["grade"], str)
    status, body = _json(
        "POST",
        "/__judge/toolcall",
        {"actual_calls": [{"name": "search"}], "expected_calls": [{"name": "search"}]},
    )
    assert status == 200
    assert isinstance(body["results"]["ToolCallCorrectness"]["grade"], str)


def test_an_unknown_conversation_is_404():
    assert _json("GET", f"/__judge/conversation/{_uid('missing')}")[0] == 404


def _judge_in_page(turns, conv_id=""):
    page = _page(
        "_evalJudgeConversation()",
        {"evalConvJudge": "retention", "evalConvTurns": json.dumps(turns), "evalConvId": conv_id},
    )
    result = page["els"]["evalConvResult"]["innerHTML"]
    assert "Score" in result
    return re.search(r"saved as ([^)<]+)\)", result).group(1)


def test_conversation_panel_judges_saves_and_loads():
    cid = _judge_in_page(TURNS)
    loaded = _page("_evalLoadConversation()", {"evalConvId": cid})
    assert json.loads(loaded["els"]["evalConvTurns"]["value"]) == TURNS


def test_judging_again_never_overwrites_a_saved_conversation():
    first = _judge_in_page(TURNS)
    other = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]
    second = _judge_in_page(other, conv_id=first)  # the id box still holds the first id
    assert second != first
    assert len(_json("GET", f"/__judge/conversation/{first}")[1]["turns"]) == len(TURNS)


def test_judging_a_loaded_conversation_keeps_the_original():
    cid = _uid("c")
    zen_eval.save_conversation(
        zen_eval.ConversationContext(
            conversation_id=cid,
            model_name="gemma-26b",
            turns=[
                zen_eval.TurnData(role=t["role"], content=t["content"], turn_num=i)
                for i, t in enumerate(TURNS)
            ],
            metadata={"run": 7},
        )
    )
    _judge_in_page(TURNS, conv_id=cid)
    body = _json("GET", f"/__judge/conversation/{cid}")[1]
    assert body["model_name"] == "gemma-26b" and body["metadata"] == {"run": 7}


# ── Skill Lab training data (export_training_data) ──────────────────────────


def test_the_skill_download_includes_the_training_data():
    sid = so.create_skill_session({"SKILL.md": "# s"}, ["SKILL.md"])["session_id"]
    so.get_skill_session(sid).update(
        current_skill_content="# s FIXED",
        final_result={
            "changelog": [],
            "dpo_pairs": [{"chosen": "good", "rejected": "bad", "margin": 1.0}],
            "sft_examples": [{"instruction": "i", "input": "x", "output": "y"}],
        },
    )
    status, body = _call("GET", f"/__skill-lab/download/{sid}")
    assert status == 200
    zf = zipfile.ZipFile(io.BytesIO(body))
    assert json.loads(zf.read("training/dpo.jsonl"))["chosen"] == "good"
    assert json.loads(zf.read("training/sft.jsonl"))["output"] == "y"


def test_each_sft_example_names_the_skill_that_produced_it(monkeypatch):
    # round 1's mutation ties the baseline (rejected); its passing output came from SKILL_B
    def model(system, prompt):
        if system == so.MUTATOR_SYSTEM:
            return json.dumps({"description": "b", "new_skill_content": "# SKILL_B"})
        if system == so.ANALYST_SYSTEM:
            return json.dumps({"diagnosis": "d", "mutation_strategy": "add_example"})
        if prompt.startswith("Execute this skill"):
            skill = "SKILL_B" if "SKILL_B" in prompt else "SKILL_A"
            return ("OUTPASS " if "first" in prompt else "OUTFAIL ") + skill
        if prompt.startswith("Evaluate"):
            return json.dumps({"results": [{"eval_id": 1, "passed": "OUTPASS" in prompt}]})
        return "{}"

    opt = so.SkillOptimizer(model_path="unused.gguf")
    monkeypatch.setattr(opt, "_chat", model)
    result = opt.optimize(
        {"SKILL.md": "# SKILL_A"},
        [{"id": 1, "name": "a", "input": "first"}, {"id": 2, "name": "b", "input": "second"}],
        [{"id": 1, "name": "e", "question": "ok?"}],
        max_rounds=1,
        patience=1,
        callback=None,
    )
    assert result["final_score"] == result["baseline_score"]  # the mutation was rejected
    sft = result["sft_examples"]
    assert {ex["output"].split()[1] for ex in sft} == {"SKILL_A", "SKILL_B"}
    for ex in sft:
        assert ex["output"].split()[1] in ex["instruction"]


def test_no_training_files_when_the_run_collected_none():
    sid = so.create_skill_session({"SKILL.md": "# s"}, ["SKILL.md"])["session_id"]
    so.get_skill_session(sid).update(current_skill_content="# s", final_result={"changelog": []})
    zf = zipfile.ZipFile(io.BytesIO(_call("GET", f"/__skill-lab/download/{sid}")[1]))
    assert not [n for n in zf.namelist() if n.startswith("training/")]
