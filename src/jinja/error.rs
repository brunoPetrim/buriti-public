//! Errors of the Jinja interpreter. Every error carries the line and column of the template where it happened (0 = unknown).

/// What kind of failure it is; decides the `err_*` code that reaches the screen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrKind {
    /// The template text is not valid Jinja (unbalanced block, bad expression, unterminated string, ...).
    Syntax,
    /// The template is valid but failed while running (wrong operand types, division by zero, undefined variable access, ...).
    Runtime,
    /// The template itself called `raise_exception(...)`: the model's template refuses this conversation.
    Raised,
    /// A resource limit was hit (step budget, output size, loop iterations, recursion depth).
    Limit,
    /// A Jinja feature this interpreter deliberately does not implement (`include`, `import`, `extends`, an unknown filter, ...).
    Unsupported,
}

#[derive(Clone, Debug)]
pub struct JinjaError {
    pub kind: ErrKind,
    pub message: String,
    pub line: u32,
    pub col: u32,
}

impl JinjaError {
    pub fn new(kind: ErrKind, message: impl Into<String>, line: u32, col: u32) -> JinjaError {
        JinjaError { kind, message: message.into(), line, col }
    }

    pub fn syntax(message: impl Into<String>, line: u32, col: u32) -> JinjaError {
        JinjaError::new(ErrKind::Syntax, message, line, col)
    }

    /// A runtime error without a position yet; the evaluator fills the position in with `with_pos`.
    pub fn runtime(message: impl Into<String>) -> JinjaError {
        JinjaError::new(ErrKind::Runtime, message, 0, 0)
    }

    pub fn unsupported(message: impl Into<String>) -> JinjaError {
        JinjaError::new(ErrKind::Unsupported, message, 0, 0)
    }

    pub fn limit(message: impl Into<String>) -> JinjaError {
        JinjaError::new(ErrKind::Limit, message, 0, 0)
    }

    pub fn raised(message: impl Into<String>) -> JinjaError {
        JinjaError::new(ErrKind::Raised, message, 0, 0)
    }

    /// Sets the position only when none is set yet, so the innermost expression wins.
    pub fn with_pos(mut self, line: u32, col: u32) -> JinjaError {
        if self.line == 0 {
            self.line = line;
            self.col = col;
        }
        self
    }

    /// The `err_*` code of the web UI (the English texts are in `NEW-I18N-KEYS.json`).
    pub fn code(&self) -> &'static str {
        match self.kind {
            ErrKind::Raised => "err_chat_raised",
            ErrKind::Limit => "err_chat_limit",
            _ => "err_chat_jinja",
        }
    }

    /// The error as the project's coded string (`errcode::coded`): `{0}` is the plain English text with the position.
    pub fn to_coded(&self) -> String {
        let text = self.to_string();
        crate::errcode::coded(self.code(), &[text.as_str()], self.english())
    }

    fn english(&self) -> String {
        match self.kind {
            ErrKind::Raised => format!("The chat template of the model refused this conversation: {self}"),
            ErrKind::Limit => format!("The chat template of the model used too many resources: {self}"),
            _ => format!("The chat template of the model failed: {self}"),
        }
    }
}

impl std::fmt::Display for JinjaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.line > 0 {
            write!(f, "{} (line {}, column {})", self.message, self.line, self.col)
        } else {
            write!(f, "{}", self.message)
        }
    }
}

impl std::error::Error for JinjaError {}

pub type JResult<T> = Result<T, JinjaError>;
