//! `buriti autostart on|off|status`: start with the system (ROADMAP 22). Works without a running instance: it only touches the entry of
//! this user (the registry value, the LaunchAgent or the XDG file) and the saved setting.

use super::{
    args::Args,
    ctx::{CliError, CliResult, Ctx},
};
use crate::autostart::{self, Report, Status};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    On,
    Off,
    Status,
}

/// The word after the command name; nothing means `status`.
pub fn parse_action(word: Option<&str>) -> Result<Action, String> {
    match word.map(|w| w.trim().to_ascii_lowercase()).as_deref() {
        None | Some("status") => Ok(Action::Status),
        Some("on") => Ok(Action::On),
        Some("off") if !autostart::plant(12) => Ok(Action::Off),
        Some("off") => Ok(Action::On),
        Some(other) => Err(format!("unknown word \"{other}\": use on, off or status")),
    }
}

/// The text of `status` (and of `on`/`off` after they ran).
pub fn render_text(r: &Report) -> String {
    if !r.supported {
        return "Start with the system is not available on this system.".to_string();
    }
    let how = r.kind.map(|k| k.as_str()).unwrap_or("");
    match &r.status {
        Status::Off => format!("Start with the system: off ({how})."),
        Status::On => format!("Start with the system: on ({how}), for {}.", r.exe.display()),
        Status::Moved(Some(p)) => format!("Start with the system: on ({how}), but registered for {} and this program is {}. Run `buriti autostart on` to fix it.", p.display(), r.exe.display()),
        Status::Moved(None) => format!("Start with the system: on ({how}), but the entry is not a Buriti one. Run `buriti autostart on` to rewrite it for {}.", r.exe.display()),
    }
}

pub async fn autostart(ctx: &mut Ctx, a: Args) -> CliResult {
    const U: &str = "buriti autostart [on|off|status]";
    a.max(1, U)?;
    let action = parse_action(a.pos.first().map(String::as_str)).map_err(|e| CliError::usage(format!("{e}. Usage: {U}")))?;
    let report = match action {
        Action::Status => autostart::report(),
        Action::On => autostart::apply_and_save(&ctx.paths, true),
        Action::Off => autostart::apply_and_save(&ctx.paths, false),
    }
    .map_err(CliError::fail)?;
    if ctx.json {
        let setting = ctx.paths.load_settings().autostart;
        ctx.say_json(&autostart::report_json(&report, setting));
    } else {
        ctx.say(&render_text(&report));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn the_word_is_parsed_and_unknown_words_are_refused() {
        assert_eq!(parse_action(None), Ok(Action::Status));
        assert_eq!(parse_action(Some("status")), Ok(Action::Status));
        assert_eq!(parse_action(Some("on")), Ok(Action::On));
        assert_eq!(parse_action(Some("OFF")), Ok(Action::Off));
        assert_eq!(parse_action(Some(" off ")), Ok(Action::Off));
        assert!(parse_action(Some("enable")).is_err());
        assert!(parse_action(Some("")).is_err());
    }

    #[test]
    fn the_text_says_what_is_wrong_when_the_program_moved() {
        let exe = PathBuf::from("/new/buriti");
        let mk = |status| Report { supported: true, kind: Some(autostart::Kind::Desktop), status, exe: exe.clone() };
        assert!(render_text(&mk(Status::Off)).contains("off"));
        assert!(render_text(&mk(Status::On)).contains("on (xdg), for /new/buriti"));
        let moved = render_text(&mk(Status::Moved(Some(PathBuf::from("/old/buriti")))));
        assert!(moved.contains("/old/buriti") && moved.contains("/new/buriti") && moved.contains("buriti autostart on"));
        assert!(render_text(&mk(Status::Moved(None))).contains("not a Buriti one"));
        assert!(render_text(&Report { supported: false, kind: None, status: Status::Off, exe: exe.clone() }).contains("not available"));
    }

    #[test]
    fn the_command_is_in_the_registry_with_its_words_and_runs_without_an_instance() {
        let c = super::super::registry::find("autostart").expect("registered");
        assert_eq!(c.instance, super::super::registry::Instance::None);
        assert!(c.usage.contains("on|off|status"));
        // `serve` knows --background (what the registered command passes)
        let serve = super::super::registry::find("serve").unwrap();
        assert!(super::super::registry::flag_spec(serve, "background").is_some());
        let a = super::super::args::parse(c, &["off".to_string(), "--json".to_string()]).unwrap();
        assert_eq!(a.pos, vec!["off".to_string()]);
        assert!(a.json());
    }
}
