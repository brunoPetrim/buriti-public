//! A small non-recursive XML scanner for the parts of a workbook (A24-SHEETS). Like the DOCX reader (`crate::docx`): only the five predefined
//! entities and numeric references are expanded (a DOCTYPE is skipped, so an entity bomb cannot happen), nothing is fetched, nothing recurses.

#[derive(Debug, PartialEq)]
pub enum Ev<'a> {
    Start { name: &'a str, attrs: &'a str, empty: bool },
    End { name: &'a str },
    Text(&'a str),
    Cdata(&'a str),
}

pub struct Scan<'a> {
    s: &'a str,
    i: usize,
}

impl<'a> Scan<'a> {
    pub fn new(s: &'a str) -> Scan<'a> {
        Scan { s: s.strip_prefix('\u{feff}').unwrap_or(s), i: 0 }
    }
}

/// Position just after the `>` that closes the tag whose inside starts at `from` (a `>` inside a quoted attribute does not count).
fn tag_end(b: &[u8], from: usize) -> Option<usize> {
    let mut quote = 0u8;
    for (i, &c) in b.iter().enumerate().skip(from) {
        if quote != 0 {
            if c == quote {
                quote = 0;
            }
        } else if c == b'"' || c == b'\'' {
            quote = c;
        } else if c == b'>' {
            return Some(i + 1);
        }
    }
    None
}

impl<'a> Iterator for Scan<'a> {
    type Item = Result<Ev<'a>, ()>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let s = self.s;
            if self.i >= s.len() {
                return None;
            }
            let b = s.as_bytes();
            if b[self.i] != b'<' {
                let next = s[self.i..].find('<').map(|p| self.i + p).unwrap_or(s.len());
                let t = &s[self.i..next];
                self.i = next;
                return Some(Ok(Ev::Text(t)));
            }
            let rest = &s[self.i..];
            if rest.starts_with("<!--") {
                match rest.find("-->") {
                    Some(p) => {
                        self.i += p + 3;
                        continue;
                    }
                    None => {
                        self.i = s.len();
                        return Some(Err(()));
                    }
                }
            }
            if let Some(r) = rest.strip_prefix("<![CDATA[") {
                return match r.find("]]>") {
                    Some(p) => {
                        self.i += 9 + p + 3;
                        Some(Ok(Ev::Cdata(&r[..p])))
                    }
                    None => {
                        self.i = s.len();
                        Some(Err(()))
                    }
                };
            }
            if rest.starts_with("<?") {
                match rest.find("?>") {
                    Some(p) => {
                        self.i += p + 2;
                        continue;
                    }
                    None => {
                        self.i = s.len();
                        return Some(Err(()));
                    }
                }
            }
            if rest.starts_with("<!") {
                // DOCTYPE and friends: skipped (an internal subset ends with "]>")
                let end = match (rest.find('['), rest.find('>')) {
                    (Some(o), Some(c)) if o < c => rest.find("]>").map(|p| p + 2),
                    (Some(_), None) => rest.find("]>").map(|p| p + 2),
                    _ => rest.find('>').map(|p| p + 1),
                };
                match end {
                    Some(p) => {
                        self.i += p;
                        continue;
                    }
                    None => {
                        self.i = s.len();
                        return Some(Err(()));
                    }
                }
            }
            let Some(end) = tag_end(b, self.i + 1) else {
                self.i = s.len();
                return Some(Err(()));
            };
            let inner = &s[self.i + 1..end - 1];
            self.i = end;
            if let Some(name) = inner.strip_prefix('/') {
                return Some(Ok(Ev::End { name: name.trim() }));
            }
            let empty = inner.ends_with('/');
            let inner = if empty { &inner[..inner.len() - 1] } else { inner };
            let name_end = inner.find(|c: char| c.is_ascii_whitespace()).unwrap_or(inner.len());
            return Some(Ok(Ev::Start { name: &inner[..name_end], attrs: &inner[name_end..], empty }));
        }
    }
}

/// The name without its namespace prefix.
pub fn local(name: &str) -> &str {
    name.rsplit(':').next().unwrap_or(name)
}

/// Replaces the predefined entities and numeric references; anything else stays as written.
pub fn unescape(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(p) = rest.find('&') {
        out.push_str(&rest[..p]);
        rest = &rest[p..];
        let end = rest.bytes().take(12).position(|b| b == b';');
        let decoded = end.and_then(|e| {
            let name = &rest[1..e];
            let c = match name {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                _ => name
                    .strip_prefix("#x")
                    .or_else(|| name.strip_prefix("#X"))
                    .map(|h| u32::from_str_radix(h, 16).ok())
                    .unwrap_or_else(|| name.strip_prefix('#').and_then(|d| d.parse().ok()))
                    .and_then(char::from_u32),
            };
            c.map(|c| (c, e))
        });
        match decoded {
            Some((c, e)) => {
                out.push(c);
                rest = &rest[e + 1..];
            }
            None => {
                out.push('&');
                rest = &rest[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// The value of attribute `key` (compared without its prefix) in the text after an element name.
pub fn attr(attrs: &str, key: &str) -> Option<String> {
    let b = attrs.as_bytes();
    let mut i = 0;
    while i < b.len() {
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        let ns = i;
        while i < b.len() && b[i] != b'=' && !b[i].is_ascii_whitespace() {
            i += 1;
        }
        let name = &attrs[ns..i];
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= b.len() {
            break;
        }
        if b[i] != b'=' {
            continue;
        }
        i += 1;
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= b.len() || (b[i] != b'"' && b[i] != b'\'') {
            break;
        }
        let q = b[i];
        i += 1;
        let vs = i;
        while i < b.len() && b[i] != q {
            i += 1;
        }
        let val = &attrs[vs..i];
        i += 1;
        if local(name) == key {
            return Some(unescape(val));
        }
    }
    None
}
