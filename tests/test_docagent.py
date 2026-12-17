import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from architect.common.config import DATA_DIR
from architect.common.llm import LLMError
from architect.common.retrieval import SearchIndex, load_chunks
from architect.docagent import agent as module
from architect.docagent.agent import AgentReply, DocumentAgent, open_memory
from architect.docagent.evaluate import evaluate, find_problems
from architect.docagent.tools import evaluate as calculate
from architect.docagent.tools import make_search_tool

DOCUMENT = DATA_DIR / "expense_policy.md"


def call_tool(name, **args):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"call-{name}"}])


@pytest.fixture
def make_agent(fake_model):
    def _make(responder, checkpointer=None):
        model = fake_model(responder)
        return DocumentAgent(model, DOCUMENT, checkpointer or InMemorySaver()), model

    return _make


@pytest.mark.parametrize(
    ("expression", "value"),
    [
        ("3 * 85 + 260", 515),
        ("-(2 ** 3) / 4", -2),
        ("17% * 2,340", 397.8),
        ("1,200 * (1 + 15%)", 1380),
    ],
)
def test_calculator(expression, value):
    assert calculate(expression) == pytest.approx(value)


@pytest.mark.parametrize(
    "expression",
    ["__import__('os')", "1/0", "9**9**9", "7 % 4", "2 +", "a + 1", "'a' * 3", "(-8) ** 0.5"],
)
def test_calculator_rejects_unsafe_or_invalid_input(expression):
    with pytest.raises(ValueError):
        calculate(expression)


def test_search_shows_section_titles_to_guide_the_model():
    search = make_search_tool(SearchIndex(load_chunks(DOCUMENT)))
    assert "Ground transport" in search.description
    assert "Ground transport" in search.invoke({"query": "taxi"})


def test_agent_chains_search_and_calculator(make_agent):
    def respond(messages, kwargs):
        tool_results = [m for m in messages if isinstance(m, ToolMessage)]
        if not tool_results:
            return call_tool("search_document", query="meals international trips")
        if len(tool_results) == 1:
            assert "$85 per day" in tool_results[0].text
            return call_tool("calculator", expression="3 * 85")
        return f"Result: {tool_results[-1].text}"

    agent, _ = make_agent(respond)
    assert agent.ask("Meals for 3 days abroad?", "t").text == "Result: 3 * 85 = 255"


def test_agent_can_answer_without_tools(make_agent):
    agent, model = make_agent(lambda m, k: "Hello!")
    assert agent.ask("Hi", "t").text == "Hello!"
    assert len(model.calls) == 1


def test_memory_survives_a_restart_and_is_separate_per_thread(make_agent, tmp_path):
    def respond(messages, kwargs):
        return "Li Wei" if any("I am Li Wei" in m.text for m in messages) else "unknown"

    first = open_memory(tmp_path / "memory.db")
    make_agent(respond, first)[0].ask("I am Li Wei", "a")
    first.conn.close()

    second = open_memory(tmp_path / "memory.db")
    agent, _ = make_agent(respond, second)
    assert agent.ask("Who am I?", "a").text == "Li Wei"
    assert agent.ask("Who am I?", "b").text == "unknown"
    second.conn.close()


def test_long_conversations_are_compacted_without_losing_facts(make_agent):
    def respond(messages, kwargs):
        if messages[0].text.startswith("Update the running summary"):
            return "The user is called Li Wei."
        return "ok"

    agent, model = make_agent(respond)
    agent.ask("I am Li Wei", "t")
    for i in range(30):
        agent.ask(f"message {i}", "t")
    last = [call for call in model.calls if "tools" in call][-1]["messages"]
    assert len(last) <= module.SUMMARIZE_AFTER + 2
    assert "Li Wei" in last[0].text


def test_tool_loops_are_stopped(make_agent):
    def respond(messages, kwargs):
        return call_tool("calculator", expression="1+1") if "tools" in kwargs else "Stopped."

    agent, model = make_agent(respond)
    assert agent.ask("loop", "t").text == "Stopped."
    assert len(model.calls) == module.MAX_TOOL_ROUNDS + 1


def test_conversation_continues_after_a_model_failure(make_agent):
    outcomes = iter([LLMError("down"), "Back."])

    def respond(messages, kwargs):
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    agent, _ = make_agent(respond)
    with pytest.raises(LLMError):
        agent.ask("one", "t")
    assert agent.ask("two", "t").text == "Back."


def test_unanswered_tool_calls_are_not_sent_to_the_api():
    messages = [HumanMessage("a"), call_tool("calculator", expression="1"), HumanMessage("b")]
    assert module._drop_unanswered_tool_calls(messages) == [messages[0], messages[2]]


def test_evaluation_checks_answer_and_tools():
    case = {"tools": ["calculator"], "contains": ["1040"]}
    assert find_problems(AgentReply("It is $1,040.", ["calculator"]), case) == []
    assert len(find_problems(AgentReply("It is $900.", ["search_document"]), case)) == 2


def test_evaluation_reports_failures(make_agent):
    agent, _ = make_agent(lambda m, k: "Hello!")
    cases = [
        {"id": "good", "turns": ["Hi"], "tools": [], "contains": ["hello"]},
        {"id": "bad", "turns": ["Hi"], "contains": ["bye"]},
    ]
    report = evaluate(agent, cases)
    assert report["passed"] == 1 and report["failures"][0]["id"] == "bad"
