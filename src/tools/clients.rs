//! Small helpers that exist because of how agent clients (OpenClaw, Continue, Cline, Open WebUI, ...) talk to `/v1/chat/completions`
//! with `tools` (D-CLIENTS, `docs/AGENT-CLIENTS.md`). Kept apart from `tools.rs` so that the shared file only needs tiny hunks.

/// Planted bugs for the tests (principle 3 of CLAUDE.md): `BURITI_PLANT_CLIENTS=<n>` makes the code wrong in one known way.
/// 31: `answer_start` ignores `</think>`; 32: `needs_keepalive` never asks for a comment line.
/// Compiled to `false` outside tests.
#[cfg(test)]
pub(crate) fn plant(n: u8) -> bool {
    std::env::var("BURITI_PLANT_CLIENTS").map(|v| v == n.to_string()).unwrap_or(false)
}
#[cfg(not(test))]
pub(crate) fn plant(_: u8) -> bool {
    false
}

const THINK_END: &str = "</think>";

/// Where the answer starts in a generated text: right after the LAST `</think>` (0 when there is none). A model that thinks aloud
/// may write the text of an opener (`<tool_call>`, `<function=NAME>`) inside its reasoning ("I should write <tool_call> now");
/// that is not a call, and taking it as the first opener made the whole answer, including the real call after the reasoning, come
/// back as plain text with an error. Only the XML formats use it (`xml::find_open`).
pub(crate) fn answer_start(text: &str) -> usize {
    if plant(31) {
        return 0;
    }
    text.rfind(THINK_END).map_or(0, |i| i + THINK_END.len())
}

/// A comment line of the event stream (ignored by every SSE parser, and OpenAI-compatible clients skip lines that start with `:`).
/// A tool call is buffered until the model finishes it (the call goes out whole, never in fragments), so on a slow CPU a long
/// call (a file written by the model) can take minutes with nothing on the wire: a client or a proxy with an idle timeout would
/// close the connection. One comment line per engine event that produced no chunk keeps the connection alive.
pub(crate) const KEEPALIVE: &[u8] = b": buffering a tool call\n\n";

/// `emitted`: how many data lines the event produced. Nothing produced: send the comment line instead.
pub(crate) fn needs_keepalive(emitted: usize) -> bool {
    emitted == 0 && !plant(32)
}
