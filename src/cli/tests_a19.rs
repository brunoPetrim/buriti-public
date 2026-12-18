//! Tests of the A19 round (0.8.6, item 12): word moves, Tab completion, reverse search and the repaint of lines wider than the terminal.
//! No terminal and no network: the decoder reads bytes, the editor is fed keys, the output is a buffer.
//!
//! Planted bugs (\`BURITI_PLANT_A19_CLI=<n>\`, read by \`lineedit::planted_a19\` in a test build; run the test executable with the variable set
//! and the named tests must FAIL):
//!   1 word_left does not skip separators            -> word_functions, kill_word_back_deletes_the_previous_word
//!   2 word_right goes to the end of the line        -> word_functions
//!   3 a single completion gets no trailing space    -> tab_completes_one_match_with_a_space
//!   4 the common beginning is the first candidate   -> completion_of_models_and_common_prefix
//!   5 the candidates are not filtered by the word   -> completion_of_commands_options_and_values
//!   6 Ctrl+R again stays on the same match          -> reverse_search_walks_older_matches_and_cancels
//!   7 Esc / Ctrl+G do not give the typed line back  -> reverse_search_walks_older_matches_and_cancels, reverse_search_through_run_edit
//!   8 wide characters count as one column           -> columns_and_layout
//!   9 a full row does not wrap                      -> columns_and_layout
//!  10 the repaint does not go back up               -> painter_bytes_for_wrapped_lines
//!  11 the first Tab lists                           -> tab_lists_on_the_second_press
//!  14 Ctrl+Left is decoded as Ctrl+Right            -> decoder_reads_word_moves_tab_and_search_keys

use super::{
    complete::{complete, CompleteCtx, Kind},
    lineedit::{self, word_left, word_right, Act, Decoder, EditEnv, Editor, Key, KeyReader, Outcome},
    linewidth::{char_cols, columns_text, layout, rows_of, Painter, Pos},
    registry, termraw,
};

fn ch(s: &str) -> Vec<char> {
    s.chars().collect()
}

fn keys_of(chunks: &[&[u8]]) -> Vec<Key> {
    let mut d = Decoder::default();
    chunks.iter().flat_map(|c| d.feed(c)).collect()
}

fn strs(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

/// A reader that gives one chunk per read (a terminal sends a lone Esc in a read of its own).
struct Chunked(std::collections::VecDeque<Vec<u8>>);

impl std::io::Read for Chunked {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self.0.pop_front() {
            None => Ok(0),
            Some(c) => {
                buf[..c.len()].copy_from_slice(&c);
                Ok(c.len())
            }
        }
    }
}

fn chunked(chunks: &[&[u8]]) -> KeyReader<Chunked> {
    KeyReader::new(Chunked(chunks.iter().map(|c| c.to_vec()).collect()))
}

/// Types text into an editor and applies keys.
fn typed(ed: &mut Editor, s: &str) {
    for c in s.chars() {
        ed.apply(Key::Char(c));
    }
}

// ------------------------------------------------------------------------------------------------ keys

#[test]
fn decoder_reads_word_moves_tab_and_search_keys() {
    // Ctrl+Left / Ctrl+Right in the forms terminals send, Alt+Left / Alt+Right, the rxvt form, macOS Option+arrows (ESC b, ESC f)
    assert_eq!(keys_of(&[b"\x1b[1;5D\x1b[1;5C"]), vec![Key::WordLeft, Key::WordRight]);
    assert_eq!(keys_of(&[b"\x1b[1;3D\x1b[1;3C"]), vec![Key::WordLeft, Key::WordRight]);
    assert_eq!(keys_of(&[b"\x1b[5D\x1b[5C"]), vec![Key::WordLeft, Key::WordRight]);
    assert_eq!(keys_of(&[b"\x1bOd\x1bOc"]), vec![Key::WordLeft, Key::WordRight]);
    assert_eq!(keys_of(&[b"\x1bb\x1bf"]), vec![Key::WordLeft, Key::WordRight]);
    // Shift+Right and a modified Up are not ours; the plain arrows are unchanged
    assert_eq!(keys_of(&[b"\x1b[1;2C\x1b[1;5A"]), vec![Key::Other, Key::Other]);
    assert_eq!(keys_of(&[b"\x1b[C\x1b[D"]), vec![Key::Right, Key::Left]);
    // Alt+Backspace; Tab; Ctrl+R; Ctrl+G
    assert_eq!(keys_of(&[b"\x1b\x7f\t\x12\x07"]), vec![Key::KillWordBack, Key::Tab, Key::ReverseSearch, Key::Cancel]);
    // the byte 8 is Backspace, except where the reader says it is Ctrl+Backspace (the Windows console)
    assert_eq!(keys_of(&[b"\x08\x7f"]), vec![Key::Backspace, Key::Backspace]);
    let mut d = Decoder::default();
    d.ctrl_backspace = true;
    assert_eq!(d.feed(b"\x08\x7f"), vec![Key::KillWordBack, Key::Backspace]);
    // a lone Esc waits for the rest of its code, unless a reverse search is open
    let mut d = Decoder::default();
    assert!(d.feed(b"\x1b").is_empty());
    assert_eq!(d.feed(b"[D"), vec![Key::Left]);
    let mut d = Decoder::default();
    d.lone_esc = true;
    assert_eq!(d.feed(b"\x1b"), vec![Key::Esc]);
    assert_eq!(d.feed(b"\x1b[A"), vec![Key::Up], "an arrow still decodes while the search is open");
}

#[test]
fn word_functions() {
    let b = ch("one two");
    assert_eq!(word_left(&b, 7), 4);
    assert_eq!(word_left(&b, 4), 0);
    assert_eq!(word_left(&b, 0), 0);
    assert_eq!(word_left(&ch("ab  "), 4), 0, "separators before the cursor are skipped, then the word");
    assert_eq!(word_right(&b, 0), 3);
    assert_eq!(word_right(&b, 3), 7);
    assert_eq!(word_right(&b, 7), 7);
    assert_eq!(word_right(&ch("a--b"), 1), 4, "a hyphen separates words");
    assert_eq!(word_left(&ch("--format"), 8), 2);
    assert_eq!(word_left(&ch("ação x"), 4), 0, "accented letters are word characters");
}

#[test]
fn word_keys_move_the_cursor_and_the_line_repaints() {
    let mut ed = Editor::new(vec![]);
    typed(&mut ed, "hello big world");
    assert_eq!(ed.apply(Key::WordLeft), Act::Redraw);
    assert_eq!(ed.cur, 10);
    ed.apply(Key::WordLeft);
    assert_eq!(ed.cur, 6);
    ed.apply(Key::WordRight);
    assert_eq!(ed.cur, 9);
    ed.apply(Key::Home);
    assert_eq!(ed.apply(Key::WordLeft), Act::Nothing, "at the start there is nowhere to go");
    ed.apply(Key::End);
    assert_eq!(ed.apply(Key::WordRight), Act::Nothing);
}

#[test]
fn kill_word_back_deletes_the_previous_word() {
    let mut ed = Editor::new(vec![]);
    typed(&mut ed, "aa bb  ");
    assert_eq!(ed.apply(Key::KillWordBack), Act::Redraw);
    assert_eq!(ed.text(), "aa ", "the spaces and the word are deleted");
    assert_eq!(ed.cur, 3);
    ed.apply(Key::KillWordBack);
    assert_eq!(ed.text(), "");
    assert_eq!(ed.apply(Key::KillWordBack), Act::Nothing);
    // in the middle of a line only what is before the cursor goes
    let mut ed = Editor::new(vec![]);
    typed(&mut ed, "one two three");
    ed.apply(Key::WordLeft);
    ed.apply(Key::KillWordBack);
    assert_eq!(ed.text(), "one three");
}

// ------------------------------------------------------------------------------------------------ Tab

fn cc<'a>(kind: Kind, models: &'a [String]) -> CompleteCtx<'a> {
    CompleteCtx { kind, models }
}

fn cands(line: &str, kind: Kind, models: &[String]) -> Vec<String> {
    let l = ch(line);
    complete(&l, l.len(), &cc(kind, models)).candidates
}

#[test]
fn completion_of_commands_options_and_values() {
    let none: Vec<String> = vec![];
    let l = ch("li");
    let c = complete(&l, 2, &cc(Kind::Command, &none));
    assert_eq!((c.start, c.end, c.candidates.clone(), c.common.clone()), (0, 2, strs(&["list"]), "list".to_string()));
    let p = cands("p", Kind::Command, &none);
    assert!(p.contains(&"pull".to_string()) && p.contains(&"ps".to_string()), "{p:?}");
    assert!(p.iter().all(|c| c.starts_with('p')), "only what starts with the word: {p:?}");
    assert_eq!(cands("pu", Kind::Command, &none), strs(&["pull"]));
    // every command that can be typed at the prompt is offered on an empty line, and serve and cli (which fail inside the prompt) are not
    let all = cands("", Kind::Command, &none);
    let want: Vec<String> = {
        let mut v: Vec<String> = registry::COMMANDS.iter().filter(|c| c.name != "serve" && c.name != "cli").map(|c| c.name.to_string()).collect();
        v.sort();
        v
    };
    assert_eq!(all, want);
    // options of the command and the global ones
    assert_eq!(cands("pull --fo", Kind::Command, &none), strs(&["--format"]));
    let o = cands("list --", Kind::Command, &none);
    assert!(o.contains(&"--json".to_string()) && o.contains(&"--port".to_string()), "{o:?}");
    assert_eq!(cands("search x --f", Kind::Command, &none), strs(&["--format"]));
    // the value of an option with a short list, and the words of config and engine, and help
    assert_eq!(cands("pull --format ", Kind::Command, &none), strs(&["gguf", "mlx", "safetensors"]));
    assert_eq!(cands("pull --format m", Kind::Command, &none), strs(&["mlx"]));
    assert_eq!(cands("transcribe a.wav --format s", Kind::Command, &none), strs(&["srt"]));
    assert_eq!(cands("engine install --backend v", Kind::Command, &none), strs(&["vulkan"]));
    assert_eq!(cands("config s", Kind::Command, &none), strs(&["set"]));
    assert_eq!(cands("engine ", Kind::Command, &none), strs(&["install", "status"]));
    assert_eq!(cands("help pu", Kind::Command, &none), strs(&["pull"]));
    assert_eq!(cands("? pu", Kind::Command, &none), strs(&["pull"]), "? is help");
    // nothing to offer: a free text value, a command without positional words, an unknown command, a quote
    assert!(cands("run m.gguf --system ", Kind::Command, &none).is_empty());
    assert!(cands("list x", Kind::Command, &none).is_empty());
    assert!(cands("nosuch ", Kind::Command, &none).is_empty());
    assert!(cands("run \"qw", Kind::Command, &strs(&["qwen.gguf"])).is_empty());
    assert!(complete(&ch("x"), 1, &cc(Kind::None, &none)).candidates.is_empty(), "a yes/no question completes nothing");
}

#[test]
fn completion_of_models_and_common_prefix() {
    let models = strs(&["qwen2.5-0.5b-q4.gguf", "qwen2.5-1.5b-q4.gguf", "llama.gguf", "mlx/some-model", "with space.gguf"]);
    let c = complete(&ch("run qw"), 6, &cc(Kind::Command, &models));
    assert_eq!(c.candidates, strs(&["qwen2.5-0.5b-q4.gguf", "qwen2.5-1.5b-q4.gguf"]));
    assert_eq!(c.common, "qwen2.5-", "the longest text that both start with");
    assert_eq!((c.start, c.end), (4, 6));
    // each command that takes a model
    for cmd in ["run", "chat", "show", "rm", "quantize"] {
        assert_eq!(cands(&format!("{cmd} ll"), Kind::Command, &models), strs(&["llama.gguf"]), "{cmd}");
    }
    assert_eq!(cands("rm mlx/", Kind::Command, &models), strs(&["mlx/some-model"]));
    // a name with a space cannot be typed without quotes: not offered
    assert!(cands("run with", Kind::Command, &models).is_empty());
    // the model is the first word that is not an option or the value of one
    assert_eq!(cands("run --system hi ll", Kind::Command, &models), strs(&["llama.gguf"]));
    // the second word of run is the prompt, not a model
    assert!(cands("run llama.gguf ll", Kind::Command, &models).is_empty());
    // the cursor in the middle of the line completes the word before it
    let l = ch("ru x");
    let c = complete(&l, 2, &cc(Kind::Command, &models));
    assert_eq!((c.start, c.end, c.candidates), (0, 2, strs(&["run"])));
    // the commands that take a model exist
    for cmd in super::complete::MODEL_COMMANDS {
        assert!(registry::find(cmd).is_some(), "{cmd}");
    }
}

#[test]
fn completion_in_a_chat_only_touches_slash_commands() {
    let none: Vec<String> = vec![];
    assert_eq!(cands("/s", Kind::Chat, &none), strs(&["/set", "/show"]));
    assert_eq!(cands("/b", Kind::Chat, &none), strs(&["/bye"]));
    assert_eq!(cands("/set t", Kind::Chat, &none), strs(&["temperature"]));
    assert_eq!(cands("/set ", Kind::Chat, &none), strs(&["max_tokens", "system", "temperature"]));
    assert!(cands("hello /s", Kind::Chat, &none).is_empty(), "text sent to the model is never touched");
    assert!(cands("", Kind::Chat, &none).is_empty());
    assert!(cands("hel", Kind::Chat, &none).is_empty());
    assert!(cands("/set temperature 1 ", Kind::Chat, &none).is_empty());
}

#[test]
fn tab_completes_one_match_with_a_space() {
    let none: Vec<String> = vec![];
    let mut ed = Editor::new(vec![]);
    typed(&mut ed, "li");
    assert_eq!(ed.apply_tab(&cc(Kind::Command, &none)), Act::Redraw);
    assert_eq!(ed.text(), "list ");
    assert_eq!(ed.cur, 5);
    // a word that is followed by a space already does not get a second one
    let mut ed = Editor::new(vec![]);
    typed(&mut ed, "li x");
    ed.cur = 2;
    ed.apply_tab(&cc(Kind::Command, &none));
    assert_eq!(ed.text(), "list x");
    // nothing matches: nothing happens
    let mut ed = Editor::new(vec![]);
    typed(&mut ed, "zz");
    assert_eq!(ed.apply_tab(&cc(Kind::Command, &none)), Act::Nothing);
    assert_eq!(ed.text(), "zz");
}

#[test]
fn tab_lists_on_the_second_press() {
    let none: Vec<String> = vec![];
    let mut ed = Editor::new(vec![]);
    typed(&mut ed, "p");
    // several candidates and nothing more to complete: the first Tab does nothing, the second lists
    assert_eq!(ed.apply_tab(&cc(Kind::Command, &none)), Act::Nothing);
    match ed.apply_tab(&cc(Kind::Command, &none)) {
        Act::List(v) => assert!(v.contains(&"pull".to_string()) && v.contains(&"ps".to_string()), "{v:?}"),
        other => panic!("the second Tab must list, got {other:?}"),
    }
    assert_eq!(ed.text(), "p", "listing does not change the line");
    // another key in between starts over
    let mut ed = Editor::new(vec![]);
    typed(&mut ed, "p");
    assert_eq!(ed.apply_tab(&cc(Kind::Command, &none)), Act::Nothing);
    ed.apply(Key::Left);
    ed.apply(Key::Right);
    assert_eq!(ed.apply_tab(&cc(Kind::Command, &none)), Act::Nothing, "the key in between disarmed it");
    // a Tab that completed a common beginning arms the next one
    let models = strs(&["qwen-a.gguf", "qwen-b.gguf"]);
    let mut ed = Editor::new(vec![]);
    typed(&mut ed, "run q");
    assert_eq!(ed.apply_tab(&cc(Kind::Command, &models)), Act::Redraw);
    assert_eq!(ed.text(), "run qwen-");
    assert_eq!(ed.apply_tab(&cc(Kind::Command, &models)), Act::List(models.clone()));
}

#[test]
fn the_list_of_candidates_fits_the_width() {
    let items = strs(&["alpha", "beta", "gamma", "delta", "epsilon"]);
    assert_eq!(columns_text(&items, Some(24)), "alpha    beta\r\ngamma    delta\r\nepsilon");
    assert_eq!(columns_text(&items, Some(80)), "alpha    beta     gamma    delta    epsilon");
    assert_eq!(columns_text(&strs(&["x"]), None), "x");
}

// ------------------------------------------------------------------------------------------------ Ctrl+R

#[test]
fn reverse_search_walks_older_matches_and_cancels() {
    let hist = strs(&["list", "pull qwen", "ps", "pull llama"]);
    let mut ed = Editor::new(hist.clone());
    typed(&mut ed, "dra");
    assert_eq!(ed.apply(Key::ReverseSearch), Act::Redraw);
    assert!(ed.searching());
    assert_eq!(ed.search_prompt().unwrap(), "(reverse-i-search)`': ");
    typed(&mut ed, "pu");
    assert_eq!(ed.text(), "pull llama", "the newest line that contains the text");
    assert_eq!(ed.search_prompt().unwrap(), "(reverse-i-search)`pu': ");
    ed.apply(Key::ReverseSearch);
    assert_eq!(ed.text(), "pull qwen", "Ctrl+R again: the next older match");
    ed.apply(Key::ReverseSearch);
    assert_eq!(ed.text(), "pull qwen", "no older match: the line stays");
    assert!(ed.search_prompt().unwrap().starts_with("(failed reverse-i-search)"));
    // narrowing again with Backspace restarts from the newest
    ed.apply(Key::Backspace);
    assert_eq!(ed.text(), "pull llama");
    assert_eq!(ed.search_prompt().unwrap(), "(reverse-i-search)`p': ");
    // text that is nowhere: failed, the line stays
    ed.apply(Key::Char('z'));
    assert!(ed.search_prompt().unwrap().starts_with("(failed"));
    assert_eq!(ed.text(), "pull llama");
    // Esc gives back what was typed before; so does Ctrl+G
    assert_eq!(ed.apply(Key::Esc), Act::Redraw);
    assert!(!ed.searching());
    assert_eq!(ed.text(), "dra", "the typed line comes back");
    assert_eq!(ed.cur, 3);
    ed.apply(Key::ReverseSearch);
    typed(&mut ed, "ps");
    assert_eq!(ed.text(), "ps");
    ed.apply(Key::Cancel);
    assert_eq!(ed.text(), "dra");
    // Enter runs the found line
    ed.apply(Key::ReverseSearch);
    typed(&mut ed, "qw");
    assert_eq!(ed.apply(Key::Enter), Act::Submit("pull qwen".into()));
    assert!(!ed.searching());
    // Enter with nothing found only closes the search
    let mut ed = Editor::new(hist.clone());
    typed(&mut ed, "keep");
    ed.apply(Key::ReverseSearch);
    typed(&mut ed, "zzz");
    assert_eq!(ed.apply(Key::Enter), Act::Redraw);
    assert_eq!(ed.text(), "keep");
    // any other key leaves the search with the found line and does its job: Left moves the cursor in it
    let mut ed = Editor::new(hist.clone());
    ed.apply(Key::ReverseSearch);
    typed(&mut ed, "qw");
    ed.apply(Key::Left);
    assert!(!ed.searching());
    assert_eq!((ed.text().as_str(), ed.cur), ("pull qwen", 8));
    // Ctrl+R with no text does nothing, and with an empty history nothing is found
    let mut ed = Editor::new(vec![]);
    ed.apply(Key::ReverseSearch);
    assert_eq!(ed.apply(Key::ReverseSearch), Act::Nothing);
    typed(&mut ed, "a");
    assert!(ed.search_prompt().unwrap().starts_with("(failed"));
}

fn run(prompt: &str, hist: &[&str], reader: &mut KeyReader<Chunked>, env: &EditEnv) -> (Outcome, String) {
    let mut out: Vec<u8> = Vec::new();
    let r = lineedit::run_edit_env(prompt, hist.iter().map(|h| h.to_string()).collect(), reader, &mut out, env).unwrap();
    (r, String::from_utf8(out).unwrap())
}

fn env(width: Option<usize>, kind: Kind, models: Vec<String>) -> EditEnv {
    EditEnv { width: Box::new(move || width), kind, models: Box::new(move || models.clone()) }
}

#[test]
fn reverse_search_through_run_edit() {
    let hist = ["list", "pull x"];
    // Enter on a found line: the search prompt is drawn while searching, the normal prompt and the line are drawn before the newline
    let mut r = chunked(&[b"\x12pu", b"\r"]);
    let (o, shown) = run("> ", &hist, &mut r, &env(None, Kind::Command, vec![]));
    assert_eq!(o, Outcome::Line("pull x".into()));
    assert!(shown.contains("\r(reverse-i-search)`pu': pull x\x1b[K"), "{shown:?}");
    assert!(shown.ends_with("\r> pull x\x1b[K\r\n"), "{shown:?}");
    // Esc in a read of its own cancels and gives the typed line back
    let mut r = chunked(&[b"ab\x12li", b"\x1b", b"\r"]);
    let (o, _) = run("> ", &hist, &mut r, &env(None, Kind::Command, vec![]));
    assert_eq!(o, Outcome::Line("ab".into()), "Esc cancelled the search");
    // Ctrl+G does the same in the same read
    let mut r = chunked(&[b"ab\x12li\x07\r"]);
    let (o, _) = run("> ", &hist, &mut r, &env(None, Kind::Command, vec![]));
    assert_eq!(o, Outcome::Line("ab".into()));
    // an arrow sent as one piece while the search is open is an arrow, not Esc
    let mut r = chunked(&[b"\x12li", b"\x1b[D", b"\r"]);
    let (o, _) = run("> ", &hist, &mut r, &env(None, Kind::Command, vec![]));
    assert_eq!(o, Outcome::Line("list".into()));
}

#[test]
fn tab_through_run_edit_completes_and_lists() {
    let models = strs(&["qwen-a.gguf"]);
    let mut r = chunked(&[b"run qw\t\r"]);
    let (o, _) = run("> ", &[], &mut r, &env(None, Kind::Command, models.clone()));
    assert_eq!(o, Outcome::Line("run qwen-a.gguf ".into()));
    // in a chat the models are not offered, the slash commands are
    let mut r = chunked(&[b"/sh\t\r"]);
    let (o, _) = run(">>> ", &[], &mut r, &env(None, Kind::Chat, models));
    assert_eq!(o, Outcome::Line("/show ".into()));
    // two Tabs: the candidates are printed on their own rows and the prompt comes back under them
    let mut r = chunked(&[b"p\t\t\r"]);
    let (o, shown) = run("> ", &[], &mut r, &env(Some(80), Kind::Command, vec![]));
    assert_eq!(o, Outcome::Line("p".into()));
    assert!(shown.contains("\r\n") && shown.contains("pull") && shown.contains("ps"), "{shown:?}");
    assert!(shown.matches("\r> p\x1b[K").count() >= 2, "the prompt is painted again under the list: {shown:?}");
}

// ------------------------------------------------------------------------------------------------ columns, layout and the repaint

#[test]
fn columns_and_layout() {
    assert_eq!(char_cols('a'), 1);
    assert_eq!(char_cols('é'), 1);
    assert_eq!(char_cols('\u{301}'), 0, "a combining accent takes no column");
    assert_eq!(char_cols('日'), 2);
    assert_eq!(char_cols('한'), 2);
    // ASCII: the prompt and 8 characters fill a row of 10 exactly, the next position is the start of the next row
    let l = layout("> ", &ch("abcdefgh"), 8, Some(10));
    assert_eq!((l.end, l.cur), (Pos { row: 1, col: 0 }, Pos { row: 1, col: 0 }));
    let l = layout("> ", &ch("abcdefg"), 7, Some(10));
    assert_eq!(l.end, Pos { row: 0, col: 9 });
    // the cursor in the middle of a long line, the end on the second row
    let l = layout("> ", &ch("abcdefghij"), 3, Some(10));
    assert_eq!((l.cur, l.end), (Pos { row: 0, col: 5 }, Pos { row: 1, col: 2 }));
    // accents are one column each
    assert_eq!(rows_of("> ", &ch("ééééééééé"), 10), strs(&["> éééééééé", "é"]));
    // CJK: two columns each. "> " + 4 wide characters = 10 columns (a full row), the fifth starts the next row
    let l = layout("> ", &ch("日本語日本"), 5, Some(10));
    assert_eq!(l.end, Pos { row: 1, col: 2 });
    assert_eq!(rows_of("> ", &ch("日本語日本"), 10), strs(&["> 日本語日", "本"]));
    // a wide character that does not fit in the last column moves to the next row
    let l = layout("> ", &ch("abcdefg日"), 8, Some(10));
    assert_eq!(l.end, Pos { row: 1, col: 2 });
    assert_eq!(rows_of("> ", &ch("abcdefg日"), 10), strs(&["> abcdefg", "日"]));
    // a width of 10 and nothing to wrap: one row; no width: never wraps
    assert_eq!(layout("> ", &ch("ab"), 1, Some(10)).end, Pos { row: 0, col: 4 });
    assert_eq!(layout("> ", &ch("日".repeat(100).as_str()), 100, None).end, Pos { row: 0, col: 202 });
}

#[test]
fn painter_bytes_for_wrapped_lines() {
    // one row: the bytes of the old editor, with the cursor moved back by COLUMNS (a wide character is two)
    let mut p = Painter::new();
    assert_eq!(p.paint("> ", &ch("ab"), 1, Some(10)), "\r> ab\x1b[K\x1b[1D");
    assert_eq!(p.paint("> ", &ch("日b"), 1, Some(10)), "\r> 日b\x1b[K\x1b[1D", "back over 'b' only");
    assert_eq!(p.paint("> ", &ch("a日"), 1, Some(10)), "\r> a日\x1b[K\x1b[2D", "back over the wide character: two columns");
    // a line of 12 characters in 10 columns: the cursor at the end, on the second row
    let mut p = Painter::new();
    let line = ch("abcdefghijkl");
    assert_eq!(p.paint("> ", &line, 12, Some(10)), "\r> abcdefghijkl\x1b[J\r\x1b[4C");
    // Left x7: the cursor is on the first row; the repaint goes back up first
    assert_eq!(p.paint("> ", &line, 5, Some(10)), "\x1b[1A\r> abcdefghijkl\x1b[J\x1b[1A\r\x1b[7C");
    // the cursor goes back to the end (second row), then the line shrinks to one row: up first, the old second row is cleared
    assert_eq!(p.paint("> ", &line, 12, Some(10)), "\r> abcdefghijkl\x1b[J\r\x1b[4C");
    assert_eq!(p.paint("> ", &ch("ab"), 2, Some(10)), "\x1b[1A\r> ab\x1b[J\r\x1b[4C");
    // exactly one row: a blank is written so that the terminal really moves down, and it is cleared
    let mut p = Painter::new();
    assert_eq!(p.paint("> ", &ch("abcdefgh"), 8, Some(10)), "\r> abcdefgh \r\x1b[J\r");
    assert_eq!(p.to_end(), "", "the cursor is already on the last row");
    // before a newline the cursor goes down to the last row
    let mut p = Painter::new();
    p.paint("> ", &line, 0, Some(10));
    assert_eq!(p.to_end(), "\x1b[1B");
    assert_eq!(p.to_end(), "", "and it stays there");
    p.reset();
    assert_eq!(p.paint("> ", &[], 0, Some(10)), "\r> \x1b[K", "after a newline the first paint is the old one");
}

#[test]
fn a_long_line_through_run_edit_is_repainted_over_its_rows() {
    // 12 characters in a width of 10, Home, Enter: the cursor goes down to the last row before the newline
    let mut r = chunked(&[b"abcdefghijkl\x1b[H\r"]);
    let (o, shown) = run("> ", &[], &mut r, &env(Some(10), Kind::Command, vec![]));
    assert_eq!(o, Outcome::Line("abcdefghijkl".into()));
    assert!(shown.contains("\x1b[1A\r> abcdefghijkl\x1b[J"), "a repaint goes back up over the wrapped row: {shown:?}");
    assert!(shown.ends_with("\x1b[1B\r\n"), "{shown:?}");
    // a width that is not known: the old behaviour, no moves up
    let mut r = chunked(&[b"abcdefghijkl\r"]);
    let (_, shown) = run("> ", &[], &mut r, &env(None, Kind::Command, vec![]));
    assert!(!shown.contains("\x1b[1A") && !shown.contains("\x1b[J"), "{shown:?}");
}

#[test]
fn the_registry_documents_the_keys_and_the_terminal_calls_do_not_fail() {
    let j = registry::reference_json();
    assert_eq!(j["keys"].as_array().unwrap().len(), registry::KEYS.len());
    let text = registry::KEYS.iter().map(|(k, t)| format!("{k} {t}")).collect::<Vec<_>>().join("\n");
    for needle in ["Ctrl+Left", "Alt+B", "Tab", "Ctrl+R", "Ctrl+Backspace"] {
        assert!(text.contains(needle), "the keys list does not mention {needle}");
    }
    assert!(registry::render_overview(true).contains("Ctrl+R"), "the help of the prompt lists the keys");
    assert!(!registry::render_overview(false).contains("Ctrl+R"), "the help outside the prompt does not");
    // the width is known or not (a test run has no terminal); it is never nonsense
    assert!(termraw::width().map_or(true, |w| (2..=10_000).contains(&w)));
    // a data folder without models completes nothing and does not fail
    let dir = std::env::temp_dir().join(format!("buriti-a19-empty-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    assert!(lineedit::installed_models(&dir).is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}
