//! The interactive prompt: the one embedded in `buriti` (runs next to the server, in the same terminal) and the one of `buriti --cli`.
//! Both read lines on a thread of their own (`LineReader`), so the server is never blocked by waiting for the user.

use super::{
    args::split_line,
    lineedit::Hist,
    ctx::{CliError, CliResult, Ctx},
    dispatch,
};

pub fn print_error(ctx: &Ctx, e: &CliError) {
    if ctx.json {
        eprintln!("{}", e.to_json());
    } else {
        eprintln!("error: {}", e.msg);
    }
}

/// The prompt of `buriti` (the server runs in the same process).
pub async fn run_embedded(mut ctx: Ctx) {
    ctx.in_prompt = true;
    println!("Type `help` for the commands, `exit` to close this prompt (the server keeps running; `shutdown`, or Ctrl+C twice at an empty prompt, stops it).\n");
    repl(&mut ctx).await;
    if super::lineedit::quit_requested() {
        return; // Ctrl+C twice: the server is being stopped
    }
    println!("(prompt closed; the server is still running, Ctrl+C stops it)");
}

/// The prompt of `buriti --cli`: an instance is found or started on the first command that needs one.
pub async fn run_cli_only(ctx: &mut Ctx) -> CliResult {
    ctx.in_prompt = true;
    println!("Buriti CLI. Type `help` for the commands, `exit` to leave.");
    repl(ctx).await;
    Ok(())
}

async fn repl(ctx: &mut Ctx) {
    loop {
        let Some(line) = ctx.ask("buriti> ", Hist::Disk).await else { break };
        let words = match split_line(&line) {
            Ok(w) => w,
            Err(e) => {
                eprintln!("error: {e}");
                continue;
            }
        };
        let Some(first) = words.first().cloned() else { continue };
        match first.as_str() {
            "exit" | "quit" => break,
            "shutdown" => {
                if let Some(e) = &ctx.embedded {
                    e.shutdown.notify_one();
                    break;
                }
                eprintln!("error: `shutdown` only exists in the prompt of `buriti` (this one has no server of its own to stop); use `exit`");
                continue;
            }
            _ => {}
        }
        let name = if first == "?" { "help".to_string() } else { first };
        if let Err(e) = dispatch(ctx, &name, &words[1..]).await {
            print_error(ctx, &e);
        }
        ctx.forget_client();
        ctx.json = false;
        ctx.port = None;
    }
}
