//! What a file written by the agent should be called, and whether it has anything in it (A70, ROADMAP 141).
//!
//! Two results of real small models passed without a word: a file under another name than the one of the task, and a file whose only content was its own
//! name. The rules are plain text rules, so they work in every language of the task; where they cannot be sure they say nothing.

use super::files::WRITE_EXT;

/// Scripts that are written without spaces between words: a name next to them cannot be told from the sentence, so it ends there.
fn unspaced(c: char) -> bool {
    matches!(c as u32, 0x0E00..=0x0EFF | 0x1000..=0x109F | 0x1780..=0x17FF | 0x2E80..=0x9FFF | 0xAC00..=0xD7FF | 0xF900..=0xFAFF | 0xFF00..=0xFFEF | 0x20000..=0x3FFFF)
}

fn in_name(c: char) -> bool {
    (c.is_alphanumeric() && !unspaced(c)) || "_-./\\".contains(c)
}

/// The last part of a relative name, in lower case.
fn last_part(name: &str) -> String {
    name.trim().rsplit(['/', '\\']).next().unwrap_or("").to_lowercase()
}

/// The files that a task names (only the kinds that the agent may write), without their folder, each once, in the order of the text.
pub fn named(goal: &str) -> Vec<String> {
    let c: Vec<char> = goal.chars().collect();
    let mut out: Vec<String> = Vec::new();
    for dot in (0..c.len()).filter(|&i| c[i] == '.') {
        let mut end = dot + 1;
        while end < c.len() && c[end].is_ascii_alphanumeric() {
            end += 1;
        }
        let ext = c[dot + 1..end].iter().collect::<String>().to_ascii_lowercase();
        // `a.txt.gz`, `a.txt_old`: not the end of the name
        let goes_on = c.get(end).is_some_and(|x| "._-/\\".contains(*x)) && c.get(end + 1).is_some_and(|x| x.is_ascii_alphanumeric());
        if goes_on || !WRITE_EXT.contains(&ext.as_str()) {
            continue;
        }
        let mut from = dot;
        while from > 0 && in_name(c[from - 1]) {
            from -= 1;
        }
        let whole: String = c[from..end].iter().collect();
        // an address, not a file of the folder
        if whole.contains("//") {
            continue;
        }
        let name = whole.rsplit(['/', '\\']).next().unwrap_or("").trim_start_matches(['.', '-']).to_string();
        let stem = name.rsplit_once('.').map_or(0, |(s, _)| s.chars().count());
        if stem > 0 && !out.iter().any(|o| last_part(o) == last_part(&name)) {
            out.push(name);
        }
    }
    out
}

/// Whether the file `real` is the one that the task calls `name`. A name with spaces in it is only known by its last word: `my list.txt` is `list.txt`.
pub fn same(real: &str, name: &str) -> bool {
    let (r, n) = (last_part(real), last_part(name));
    match r.strip_suffix(n.as_str()) {
        Some("") => !n.is_empty(),
        Some(before) => !n.is_empty() && !before.ends_with(in_name),
        None => false,
    }
}

/// Nothing in it, or nothing but the name of the file.
pub fn hollow(name: &str, content: &str) -> bool {
    let bare = |s: &str| last_part(s.trim_matches(|c: char| !c.is_alphanumeric()));
    let name = bare(name);
    content.trim().is_empty() || bare(content) == name || content.split_whitespace().all(|w| bare(w) == name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a70_the_files_of_a_task_are_found_in_any_sentence() {
        let list = |g: &str| named(g).join("|");
        assert_eq!(list("Write a file open.txt that lists the open invoices."), "open.txt");
        assert_eq!(list("Read notes.txt and write \"reminder.TXT\". Then Notes.txt again"), "notes.txt|reminder.TXT");
        assert_eq!(list("Escreva o resumo em relatório_final-2.md, por favor"), "relatório_final-2.md");
        assert_eq!(list("把结果写到open.txt里"), "open.txt");
        assert_eq!(list("save it as ./out/sub/a.csv"), "a.csv");
        for none in ["", "Write the list to a file.", "a .txt file", "see https://h.example/data.json", "open a.txt.gz", "a.txt_old", "version 1.2 of x.pdf", "..."] {
            assert_eq!(list(none), "", "{none}");
        }
    }

    #[test]
    fn a70_a_name_is_compared_without_its_case_and_folder() {
        assert!(same("Open.txt", "open.txt") && same("./open.txt", "open.txt") && same("my list.txt", "list.txt"));
        assert!(!same("my_open.txt", "open.txt") && !same("open.md", "open.txt") && !same("reopen.txt", "open.txt") && !same("", "open.txt"));
    }

    #[test]
    fn a70_a_file_with_only_its_name_is_hollow() {
        for c in ["", "  \n", "open.txt", "\"Open.txt\"\n", "`open.txt`", "open.txt\nopen.txt"] {
            assert!(hollow("open.txt", c), "{c:?}");
        }
        assert!(hollow("my list.txt", "my list.txt"));
        for c in ["open", "102", "open.txt: 102", "[]", "-"] {
            assert!(!hollow("open.txt", c), "{c:?}");
        }
    }
}
