"""The official OpenAI and Anthropic libraries against a running Buriti (ROADMAP 131 d). CI only: .github/workflows/validate-doors.yml.

Environment: DOORS_BASE (http://127.0.0.1:<port>), DOORS_KEY, DOORS_MODEL. The words of an answer are never judged, only that the library accepted
what the server sent. One line per check, PASS or FAIL; exit status 1 when one failed."""
import json
import os
import sys

import anthropic
import openai

BASE, KEY, MODEL = os.environ["DOORS_BASE"], os.environ["DOORS_KEY"], os.environ["DOORS_MODEL"]
if not BASE.startswith("http://127.0.0.1:"):
    sys.exit("refused: only a Buriti on this machine")
O = openai.OpenAI(base_url=BASE + "/v1", api_key=KEY, max_retries=0, timeout=300)
A = anthropic.Anthropic(base_url=BASE, api_key=KEY, max_retries=0, timeout=300)
ASK = [{"role": "user", "content": "Say the names of three colors."}]
SCHEMA = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
failed = 0


def check(name, fn):
    global failed
    try:
        fn()
        print("PASS", name, flush=True)
    except Exception as e:  # every failure is a result, none stops the others
        failed += 1
        print("FAIL", name, "|", type(e).__name__, str(e)[:300].replace("\n", " "), flush=True)


def need(ok, what):
    if not ok:
        raise AssertionError(what)


def raises(kind, fn):
    try:
        fn()
    except kind:
        return
    raise AssertionError("expected " + kind.__name__)


def o_models():
    need(MODEL in [m.id for m in O.models.list()], "the loaded model is not in the list")


def o_chat():
    r = O.chat.completions.create(model=MODEL, messages=ASK, max_tokens=24, temperature=0)
    need(r.choices[0].message.content, "no text")
    need(r.usage.prompt_tokens > 0 and r.usage.completion_tokens > 0, "no usage")
    return r.choices[0].message.content


def o_stream():
    text, usage = "", None
    for c in O.chat.completions.create(model=MODEL, messages=ASK, max_tokens=24, temperature=0, stream=True, stream_options={"include_usage": True}):
        usage = c.usage or usage
        text += (c.choices[0].delta.content or "") if c.choices else ""
    need(text == o_chat(), "the stream and the whole answer differ")
    need(usage and usage.total_tokens > 0, "no usage at the end of the stream")


def o_tool():
    tools = [{"type": "function", "function": {"name": "get_weather", "description": "The weather of a city", "parameters": SCHEMA}}]
    r = O.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": "What is the weather in Paris?"}], tools=tools, tool_choice="required", max_tokens=80, temperature=0)
    call = r.choices[0].message.tool_calls[0]
    need(call.function.name == "get_weather" and "city" in json.loads(call.function.arguments), "not the call that was forced")
    more = [{"role": "user", "content": "What is the weather in Paris?"}, r.choices[0].message.model_dump(exclude_none=True), {"role": "tool", "tool_call_id": call.id, "content": "18 degrees"}]
    need(O.chat.completions.create(model=MODEL, messages=more, tools=tools, max_tokens=24, temperature=0).choices[0].message, "no answer after the result of the tool")


def o_json():
    r = O.chat.completions.create(model=MODEL, messages=ASK, max_tokens=120, temperature=0, response_format={"type": "json_schema", "json_schema": {"name": "x", "schema": SCHEMA}})
    need("city" in json.loads(r.choices[0].message.content), "not the JSON of the schema")


def o_responses():
    r = O.responses.create(model=MODEL, input="Say hello.", max_output_tokens=16, temperature=0, store=False)
    need(r.output_text, "no text")
    done = [e.type for e in O.responses.create(model=MODEL, input="Say hello.", max_output_tokens=16, temperature=0, store=False, stream=True)]
    need(done[-1] in ("response.completed", "response.incomplete"), "the stream ended with " + done[-1])


def o_errors():
    raises(openai.AuthenticationError, lambda: openai.OpenAI(base_url=BASE + "/v1", api_key="wrong", max_retries=0).models.list())
    raises(openai.NotFoundError, lambda: O.chat.completions.create(model="no-such-model", messages=ASK, max_tokens=4))
    raises(openai.BadRequestError, lambda: O.chat.completions.create(model=MODEL, messages=ASK, max_tokens=4, temperature=-5))


def a_message():
    r = A.messages.create(model=MODEL, messages=ASK, max_tokens=24, extra_body={"temperature": 0}, system="You are brief.")
    need(r.content[0].text and r.usage.input_tokens > 0, "no text or no usage")
    return r.content[0].text


def a_stream():
    with A.messages.stream(model=MODEL, messages=ASK, max_tokens=24, extra_body={"temperature": 0}, system="You are brief.") as s:
        text = "".join(s.text_stream)
        last = s.get_final_message()
    need(text == a_message() == last.content[0].text, "the stream and the whole answer differ")
    need(last.usage.output_tokens > 0 and last.stop_reason, "no usage or no reason at the end")


def a_tool():
    tools = [{"name": "get_weather", "description": "The weather of a city", "input_schema": SCHEMA}]
    r = A.messages.create(model=MODEL, messages=[{"role": "user", "content": "What is the weather in Paris?"}], tools=tools, tool_choice={"type": "any"}, max_tokens=80, extra_body={"temperature": 0})
    use = [b for b in r.content if b.type == "tool_use"][0]
    need(use.name == "get_weather" and "city" in use.input and r.stop_reason == "tool_use", "not the call that was forced")
    more = [{"role": "user", "content": "What is the weather in Paris?"}, {"role": "assistant", "content": [b.model_dump(exclude_none=True) for b in r.content]}, {"role": "user", "content": [{"type": "tool_result", "tool_use_id": use.id, "content": "18 degrees"}]}]
    need(A.messages.create(model=MODEL, messages=more, tools=tools, max_tokens=24, extra_body={"temperature": 0}).content is not None, "no answer after the result of the tool")


def a_count():
    need(A.messages.count_tokens(model=MODEL, messages=ASK).input_tokens > 0, "no count")


def a_errors():
    raises(anthropic.AuthenticationError, lambda: anthropic.Anthropic(base_url=BASE, api_key="wrong", max_retries=0).messages.create(model=MODEL, messages=ASK, max_tokens=4))
    raises(anthropic.BadRequestError, lambda: A.messages.create(model=MODEL, messages=ASK, max_tokens=4, extra_body={"temperature": -5}))


print("openai", openai.__version__, "anthropic", anthropic.__version__, "python", sys.version.split()[0])
for n, f in [("openai: list of models", o_models), ("openai: chat", o_chat), ("openai: chat in a stream", o_stream), ("openai: a tool and its result", o_tool), ("openai: JSON schema", o_json), ("openai: responses", o_responses), ("openai: errors", o_errors), ("anthropic: message", a_message), ("anthropic: message in a stream", a_stream), ("anthropic: a tool and its result", a_tool), ("anthropic: count of tokens", a_count), ("anthropic: errors", a_errors)]:
    check(n, f)
print("clients:", "all passed" if not failed else str(failed) + " failed")
sys.exit(1 if failed else 0)
