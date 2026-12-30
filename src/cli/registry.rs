//! The command registry of the Buriti CLI: the SINGLE source of the command documentation. `buriti help`, `buriti <command> --help`,
//! the `help` of the embedded prompt and the "Buriti CLI" screen of the web UI (`GET /api/cli/commands`) all read this table, so they
//! cannot disagree. A test (`tests.rs`) fails when a command has a handler but no entry here, or the other way around.
//!
//! The text is English only (commands, flags and examples are not translated); the screen says so.

use serde_json::{json, Value};

/// What a command needs from a running Buriti instance.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Instance {
    /// Works without any instance (help, version, doctor, serve itself).
    None,
    /// Uses the running instance; when there is none, starts a throw-away headless one for the duration of the command.
    Boot,
    /// Needs a running instance (it is about the state of that instance): exit code 3 when there is none.
    Require,
}

impl Instance {
    pub fn as_str(self) -> &'static str {
        match self {
            Instance::None => "none",
            Instance::Boot => "boot",
            Instance::Require => "require",
        }
    }
}

pub struct Flag {
    /// Long name without the dashes.
    pub name: &'static str,
    /// Placeholder of the value (`"<n>"`); empty = a plain switch.
    pub arg: &'static str,
    pub summary: &'static str,
}

pub struct Example {
    pub cmd: &'static str,
    pub note: &'static str,
}

pub struct Command {
    pub name: &'static str,
    pub summary: &'static str,
    pub usage: &'static str,
    pub description: &'static str,
    pub flags: &'static [Flag],
    pub examples: &'static [Example],
    /// What is printed without `--json`.
    pub output: &'static str,
    /// What `--json` prints.
    pub json: &'static str,
    /// Exit codes this command adds to the common ones.
    pub exit_codes: &'static [(i32, &'static str)],
    pub instance: Instance,
    /// Only exists inside the interactive prompt.
    pub prompt_only: bool,
}

/// Flags that every command accepts.
pub const GLOBAL_FLAGS: &[Flag] = &[
    Flag { name: "json", arg: "", summary: "Machine output: one JSON value (or one JSON object per line for progress) on stdout; errors as {\"error\",\"code\"} on stderr." },
    Flag { name: "port", arg: "<n>", summary: "Port of the instance to talk to (default: BURITI_PORT, then the port saved in port.txt, then 8421)." },
    Flag { name: "help", arg: "", summary: "Show the help of the command (also -h)." },
];

pub const EXIT_CODES: &[(i32, &str)] = &[
    (0, "Success."),
    (1, "The command failed (the message on stderr says why)."),
    (2, "Usage error: unknown command or option, missing or invalid argument."),
    (3, "No Buriti instance is running (for commands that need one), or the running one refused the session."),
    (4, "Not found: a model, a catalog entry or a file that does not exist."),
];

pub const ENV: &[(&str, &str)] = &[
    ("BURITI_HOME", "Data folder (models, settings, history, engine package). Default: buriti-data next to the executable. The CLI must use the same value as the instance it talks to."),
    ("BURITI_PORT", "Forces the web/API port of `serve`; the CLI also uses it to find the instance."),
    ("BURITI_PRIVATE_DATA", "Set to 0: a data folder created by this start keeps the permissions of the folder above it, for accounts that share it. By default a new data folder is for your account only (an existing one is never changed)."),
    ("BURITI_NO_BROWSER", "Set to anything: `serve` does not open the browser."),
    ("BURITI_NO_TRAY", "Set to anything: `serve --background` does not show the tray icon (Windows)."),
    ("BURITI_KEY_FILE", "Where the history key lives; the API key and the CLI session file are kept in the same folder (your user profile, never next to the executable)."),
    ("BURITI_ENGINE", "Path of the llama-server binary (not editable from the web or the CLI, on purpose)."),
    ("BURITI_CLI_HISTORY", "Set to off (or 0, false, no): the prompt does not remember what you type (see `buriti history`)."),
    ("BURITI_REMOTE", "Address of Buriti on another computer of your private network (shown in its network window), like 192.168.1.10:8421: the commands run there instead of on this computer. Needs BURITI_PIN."),
    ("BURITI_PIN", "The 6-digit PIN shown by Buriti on the other computer (used with BURITI_REMOTE; it changes every time the network access is switched on)."),
    ("BURITI_HF_BASE", "Test only: points Hugging Face listings and downloads to a fake server on 127.0.0.1."),
];

pub const MODES: &[(&str, &str, &str)] = &[
    ("buriti", "Default: starts the server and opens the web screen. When stdin is a terminal it also shows a `buriti>` prompt in the same terminal where the commands of this page can be typed against the running instance. The prompt never blocks the server.", "buriti"),
    ("buriti --no-cli", "Same, without the prompt (also: no prompt when stdin is not a terminal).", "buriti --no-cli"),
    ("buriti --cli", "CLI only: no browser and no web screen. Opens the prompt, connected to the running instance or, when there is none, to a headless instance that lives as long as the prompt (alias: buriti cli).", "buriti --cli"),
    ("buriti <command>", "One command and exit, for scripts and CI. Uses the running instance, or starts a headless one just for that command (no browser, no web routes).", "buriti list --json"),
    ("buriti serve --no-web", "A server with the API only (/api and /v1), no web screen: for servers and containers.", "buriti serve --no-web --no-cli --port 8421"),
];

pub const PATH_HELP: &[(&str, &str)] = &[
    ("Windows", "Put the folder of buriti.exe on the PATH: Settings > System > About > Advanced system settings > Environment Variables > Path > Edit > New. Or in PowerShell: [Environment]::SetEnvironmentVariable('Path', $env:Path + ';C:\\path\\to\\folder', 'User'). Open a new terminal."),
    ("Linux", "Copy or link the binary into a folder of the PATH: sudo ln -s /path/to/buriti /usr/local/bin/buriti (or ~/.local/bin/buriti without sudo)."),
    ("macOS", "Same as Linux: sudo ln -s /path/to/buriti /usr/local/bin/buriti (or a folder of your PATH in ~/.zshrc)."),
];

/// The keys of the line editor of the prompt (`GET /api/cli/commands` "keys", and the end of `help` in the prompt). Written once here.
pub const KEYS: &[(&str, &str)] = &[
    ("Up / Down", "Walk the history of this prompt; the line you were typing comes back after the newest entry."),
    ("Left / Right, Home / End (also Ctrl+B / Ctrl+F, Ctrl+A / Ctrl+E)", "Move in the line; Backspace and Delete edit it."),
    ("Ctrl+Left / Ctrl+Right (also Alt+Left / Alt+Right, Alt+B / Alt+F)", "Move one word (letters, digits and _)."),
    ("Ctrl+Backspace (Windows console), Alt+Backspace", "Delete the previous word."),
    ("Ctrl+W, Ctrl+U, Ctrl+K", "Delete back to the previous space, back to the start of the line, forward to the end of the line."),
    ("Tab", "Complete the word: command names, options (--json, --format ...), the value of --format and --backend, config and engine words, installed model names after run, chat, show, rm and quantize; in a chat the /commands. One match completes it, several complete the common beginning, a second Tab lists them. Nothing is read from the network."),
    ("Ctrl+R", "Search the history backwards: type to narrow, Ctrl+R again for the next older match, Enter runs the found line, Esc or Ctrl+G cancels, any other key edits the found line."),
    ("Ctrl+C, Ctrl+D", "Ctrl+C drops the line (on an empty line a hint, a second one leaves); Ctrl+D on an empty line closes the input, on a line it deletes the character under the cursor."),
];

const NOTHING: &[Flag] = &[];

pub const COMMANDS: &[Command] = &[
    Command {
        name: "serve",
        summary: "Start the server (web screen, API and the embedded prompt).",
        usage: "buriti [serve] [--no-browser] [--port <n>] [--no-cli] [--no-web] [--background]",
        description: "Starts the local server on 127.0.0.1 and prints the address with the session token. This is what running `buriti` with no command does. By default it opens the browser and, when stdin is a terminal, shows a `buriti>` prompt where every command of this page can be typed against the running instance.",
        flags: &[
            Flag { name: "no-browser", arg: "", summary: "Do not open the browser (same as BURITI_NO_BROWSER=1)." },
            Flag { name: "port", arg: "<n>", summary: "Use this port (same as BURITI_PORT; fails if it is busy)." },
            Flag { name: "no-cli", arg: "", summary: "Do not show the prompt in this terminal." },
            Flag { name: "no-web", arg: "", summary: "API only: /api and /v1 answer, the web screen and its files do not. Implies --no-browser." },
            Flag { name: "background", arg: "", summary: "Start quietly, as the start with the system does: no browser, no prompt; on Windows with a desktop, a tray icon (Open, Start with the system, Quit; BURITI_NO_TRAY=1 turns the icon off)." },
        ],
        examples: &[
            Example { cmd: "buriti", note: "web screen + browser + prompt" },
            Example { cmd: "buriti serve --no-browser --no-cli", note: "a quiet server (for a service or a script)" },
            Example { cmd: "buriti serve --no-web --port 9000", note: "API only on port 9000" },
        ],
        output: "The address to open (with #token=...), the data folder and the /v1 address, then the prompt.",
        json: "Not applicable: `serve` runs until Ctrl+C.",
        exit_codes: &[(1, "The port is busy or the data folder cannot be used.")],
        instance: Instance::None,
        prompt_only: false,
    },
    Command {
        name: "cli",
        summary: "Open only the prompt (no browser, no web screen).",
        usage: "buriti --cli     (alias: buriti cli)",
        description: "CLI-only mode. Shows the `buriti>` prompt connected to the running instance; when none is running it starts a headless instance (no browser, no web routes) that lives as long as the prompt. With more words after `cli`, they run as a single command: `buriti cli list` is `buriti list`.",
        flags: NOTHING,
        examples: &[Example { cmd: "buriti --cli", note: "prompt only" }, Example { cmd: "buriti cli ps", note: "one command" }],
        output: "The prompt. Type `help` for the commands, `exit` to leave.",
        json: "Not applicable.",
        exit_codes: &[],
        instance: Instance::None,
        prompt_only: false,
    },
    Command {
        name: "help",
        summary: "Show the commands, or the help of one command.",
        usage: "buriti help [<command>]",
        description: "Without an argument lists every command. With a command name prints its usage, flags, examples, output and exit codes: the same text as the Buriti CLI screen.",
        flags: NOTHING,
        examples: &[Example { cmd: "buriti help", note: "all commands" }, Example { cmd: "buriti help pull", note: "details of one" }],
        output: "Plain text.",
        json: "{\"commands\":[{\"name\",\"summary\",\"usage\",...}]} (all commands) or the object of one command.",
        exit_codes: &[(2, "Unknown command name.")],
        instance: Instance::None,
        prompt_only: false,
    },
    Command {
        name: "version",
        summary: "Print the version.",
        usage: "buriti version",
        description: "Prints the version of this executable (also `buriti --version`).",
        flags: NOTHING,
        examples: &[Example { cmd: "buriti version --json", note: "" }],
        output: "buriti <version>",
        json: "{\"version\",\"os\",\"arch\"}",
        exit_codes: &[],
        instance: Instance::None,
        prompt_only: false,
    },
    Command {
        name: "autostart",
        summary: "Start Buriti when you log in (on, off or show the state).",
        usage: "buriti autostart [on|off|status]",
        description: "Registers or removes the start with the system for this user: a value in the Run key of the registry (Windows), a LaunchAgent (macOS) or an autostart file (Linux). The registered command is this executable with --background (no browser). `on` also repairs an entry that points to another copy of the program; `status` says when that is the case. Off by default; the same switch is in Settings. Needs no running instance.",
        flags: NOTHING,
        examples: &[Example { cmd: "buriti autostart on", note: "start with the system" }, Example { cmd: "buriti autostart status --json", note: "for scripts" }],
        output: "One line: off, on, or on but registered for another copy (with the paths).",
        json: "{\"supported\",\"kind\",\"state\":\"off|on|moved\",\"enabled\",\"setting\",\"registered\",\"exe\",\"flag\"}",
        exit_codes: &[(1, "The system entry could not be written (the message says why).")],
        instance: Instance::None,
        prompt_only: false,
    },
    Command {
        name: "list",
        summary: "List the installed models.",
        usage: "buriti list",
        description: "Lists the models in the models folder (GGUF files, split models once, MLX/Hugging Face folders) with their size and where they came from. The model in use is marked with *.",
        flags: NOTHING,
        examples: &[Example { cmd: "buriti list", note: "" }, Example { cmd: "buriti list --json", note: "for scripts" }],
        output: "A table: NAME, SIZE, SOURCE (catalog file, Hugging Face repository or local), with * on the model in use.",
        json: "{\"dir\": \"<models folder>\", \"selected\": \"<name>\", \"models\": [{\"name\",\"size\",\"parts\",\"source\",\"fit\",...}]}",
        exit_codes: &[],
        instance: Instance::Boot,
        prompt_only: false,
    },
    Command {
        name: "pull",
        summary: "Download a model (catalog id or Hugging Face address), SHA-256 verified.",
        usage: "buriti pull <catalog-id | huggingface-address> [--format gguf|mlx|safetensors] [--file <path>] [--mmproj <path>]",
        description: "Downloads a model into the models folder. The argument is an id of a catalog (GGUF, MLX or Safetensors; see `buriti search`) or a Hugging Face address (`owner/repo`, `owner/repo:Q4_K_M`, a repository or file URL). A repository with .gguf files is a GGUF download; a repository without them is read as a model folder: plain float weights (Safetensors, for the own engine on any system) or MLX (macOS only). Both use the same code as the web screens: every file is checked against the SHA-256 published by its source (a small file that has none is checked against its git blob id, and the finished folder is judged again before it appears in the list); a file that cannot be proven is refused, and so is a gated or private repository. For a repository with several GGUF files, `--file` chooses one; without it Q4_K_M is used when present, otherwise the command lists the choices and exits with 2. `--format` skips the guess. Progress is printed until the download finishes.",
        flags: &[
            Flag { name: "file", arg: "<path>", summary: "File of the repository to download (an id shown in the list of choices)." },
            Flag { name: "mmproj", arg: "<path>", summary: "Companion vision/audio projector file of the same repository." },
            Flag { name: "format", arg: "<kind>", summary: "gguf, mlx or safetensors: what the model is (default: found from the repository or the catalog)." },
        ],
        examples: &[
            Example { cmd: "buriti pull qwen3-0.6b-q4_k_m", note: "a catalog id" },
            Example { cmd: "buriti pull Qwen/Qwen3-0.6B-GGUF --file Qwen3-0.6B-Q8_0.gguf", note: "a Hugging Face repository, one file" },
            Example { cmd: "buriti pull qwen3-0.6b-bf16", note: "a Safetensors catalog id (float folder)" },
            Example { cmd: "buriti pull Qwen/Qwen3-0.6B", note: "a Hugging Face repository that is a Safetensors folder" },
            Example { cmd: "buriti pull Qwen/Qwen3-0.6B-GGUF --json", note: "progress as one JSON object per line" },
        ],
        output: "A progress line (percent, MB) and a final `Done: <name>`.",
        json: "One object per line: {\"status\":\"downloading\",\"id\",\"done\",\"total\"} ... then {\"status\":\"done\",\"id\",\"name\"}. On failure: the error object on stderr.",
        exit_codes: &[(2, "Several files and none chosen (use --file), or an address that is not valid."), (4, "Unknown catalog id and not an address.")],
        instance: Instance::Boot,
        prompt_only: false,
    },
    Command {
        name: "rm",
        summary: "Delete an installed model.",
        usage: "buriti rm <model> [--yes]",
        description: "Deletes a model with everything that belongs to it (all shards, its companion projector, its source note, leftovers of an interrupted download). The model in use is refused. Asks for confirmation unless --yes is given; without a terminal --yes is required.",
        flags: &[Flag { name: "yes", arg: "", summary: "Do not ask for confirmation." }],
        examples: &[Example { cmd: "buriti rm qwen3-0.6b-q4_k_m.gguf --yes", note: "" }],
        output: "Deleted: <name>",
        json: "{\"removed\": <number of files>, \"name\"}",
        exit_codes: &[(2, "Confirmation needed and not possible (no terminal): pass --yes."), (4, "No such model.")],
        instance: Instance::Boot,
        prompt_only: false,
    },
    Command {
        name: "show",
        summary: "Show what is known about one installed model.",
        usage: "buriti show <model>",
        description: "Prints the facts Buriti has about an installed model: file size, number of parts, where it came from, whether it fits this machine's memory, whether it is the model in use and, when it is a catalog model, its catalog data (parameters, context, license, whether the own engine runs it). The <model> may be the exact name, a name without .gguf, or a unique part of it.",
        flags: NOTHING,
        examples: &[Example { cmd: "buriti show qwen3-0.6b", note: "" }],
        output: "A list of fields.",
        json: "{\"name\",\"size\",\"parts\",\"source\",\"fit\",\"selected\",\"catalog\":{...}|null}",
        exit_codes: &[(4, "No such model."), (2, "The name matches more than one model.")],
        instance: Instance::Boot,
        prompt_only: false,
    },
    Command {
        name: "run",
        summary: "Run a model: answer one prompt, or open a chat.",
        usage: "buriti run <model> [prompt...] [--system <text>] [--temperature <t>] [--max-tokens <n>]",
        description: "Makes <model> the model in use (a name from `buriti list` or the absolute path of a .gguf), loads it and answers the prompt, streaming the text to stdout. Without a prompt: when stdin is a terminal it opens the interactive chat (same as `buriti chat <model>`); when stdin is piped, the piped text is the prompt. The model stays selected afterwards (the same as choosing it on the web screen).",
        flags: &[
            Flag { name: "system", arg: "<text>", summary: "System message." },
            Flag { name: "temperature", arg: "<t>", summary: "Sampling temperature (0 to 2)." },
            Flag { name: "max-tokens", arg: "<n>", summary: "Stop after this many tokens." },
        ],
        examples: &[
            Example { cmd: "buriti run qwen3-0.6b-q4_k_m.gguf \"Write a haiku about rain\"", note: "one answer" },
            Example { cmd: "type notes.txt | buriti run qwen3-0.6b-q4_k_m.gguf --system \"Summarize in 3 bullets\"", note: "the piped text is the prompt (Windows; use cat on Linux/macOS)" },
            Example { cmd: "buriti run qwen3-0.6b-q4_k_m.gguf \"2+2?\" --json", note: "{\"model\",\"text\",...}" },
        ],
        output: "The answer, streamed.",
        json: "One object when the answer is complete: {\"model\",\"text\",\"usage\":{...}|null}.",
        exit_codes: &[(4, "No such model."), (1, "The model could not be loaded (the message says why).")],
        instance: Instance::Boot,
        prompt_only: false,
    },
    Command {
        name: "chat",
        summary: "Interactive chat in the terminal, with streaming.",
        usage: "buriti chat [<model>] [--system <text>] [--temperature <t>] [--max-tokens <n>]",
        description: "Opens a chat with <model> (or with the model already in use). Type a line and press Enter; the answer streams back. Commands inside the chat: /bye (leave), /clear (forget the conversation), /set system|temperature|max_tokens <value> (change a parameter), /show (current parameters), /help. Ctrl+C while an answer is being written stops the answer (what arrived stays on screen) and gives the prompt back; at the prompt, Ctrl+C drops the line you were typing and a second Ctrl+C on an empty line leaves (in the embedded prompt that also stops the server): leave with /bye.",
        flags: &[
            Flag { name: "system", arg: "<text>", summary: "System message." },
            Flag { name: "temperature", arg: "<t>", summary: "Sampling temperature (0 to 2)." },
            Flag { name: "max-tokens", arg: "<n>", summary: "Stop each answer after this many tokens." },
        ],
        examples: &[Example { cmd: "buriti chat qwen3-0.6b-q4_k_m.gguf", note: "" }, Example { cmd: ">>> /set temperature 0.2", note: "inside the chat" }],
        output: "The conversation. The chat is not saved in the web history.",
        json: "Not interactive with --json: reads each stdin line as a turn and prints one {\"role\":\"assistant\",\"text\"} object per answer.",
        exit_codes: &[(4, "No such model.")],
        instance: Instance::Boot,
        prompt_only: false,
    },
    Command {
        name: "ps",
        summary: "Show the loaded model, memory and the idle time left.",
        usage: "buriti ps",
        description: "Shows the state of the running instance: which engine, whether the model is loaded (ready), loading, unloaded for being idle (sleeping) or stopped, the memory used by Buriti and by the machine, and how long until the idle unload takes the model out of memory.",
        flags: NOTHING,
        examples: &[Example { cmd: "buriti ps", note: "" }, Example { cmd: "buriti ps --json", note: "" }],
        output: "ENGINE, STATE, MODEL, MEMORY and IDLE lines.",
        json: "{\"engine\",\"state\",\"message\",\"model\",\"app_mb\",\"ram_used_mb\",\"ram_total_mb\",\"idle_limit_minutes\",\"idle_left_seconds\"|null,\"port\"}",
        exit_codes: &[(3, "No instance is running.")],
        instance: Instance::Require,
        prompt_only: false,
    },
    Command {
        name: "stop",
        summary: "Unload the model from memory.",
        usage: "buriti stop",
        description: "Stops the engine of the running instance and frees the model's memory. The server keeps running; the model loads again with `buriti run` or from the web screen.",
        flags: NOTHING,
        examples: &[Example { cmd: "buriti stop", note: "" }],
        output: "Model unloaded.",
        json: "{\"stopped\":true}",
        exit_codes: &[(3, "No instance is running.")],
        instance: Instance::Require,
        prompt_only: false,
    },
    Command {
        name: "quantize",
        summary: "Make a model smaller (or see what each format would give).",
        usage: "buriti quantize <model> (--estimate | <TYPE> [--allow-requantize]) [--tensor-type <target=TYPE>]... [--preset <id>]... [--imatrix <name>]",
        description: "Converts an installed GGUF model to a smaller quantization (for example Q4_K_M, or one of the other formats `--estimate` lists), writing a new file in the models folder; the original is kept. `--estimate` only lists each format with its bits per weight, its exact output size, warnings and whether the disk has room; with `--tensor-type` or `--preset` it shows the size WITH those choices beside the size without. `--tensor-type target=TYPE` (repeatable) sets the format of some tensors (targets: output, token_embd, attn_v, attn_k, attn_q, attn_output, ffn_down, ffn_up, ffn_gate, or name:<part of a tensor name>); `--preset <id>` (repeatable) applies a ready-made list of those choices (the ids are in the answer of `--estimate --json`). `--imatrix <name>` uses an importance matrix made with `buriti imatrix`; the low-bit formats give poor results without one. The new file records how it was made. A model that is already quantized is refused unless --allow-requantize is given (it loses quality).",
        flags: &[
            Flag { name: "estimate", arg: "", summary: "Only list the formats, sizes and warnings; convert nothing." },
            Flag { name: "allow-requantize", arg: "", summary: "Allow converting a model that is already quantized." },
            Flag { name: "tensor-type", arg: "<target=TYPE>", summary: "The format of some tensors, for example output=Q8_0 or name:blk.0.ffn_down=Q6_K (repeatable)." },
            Flag { name: "preset", arg: "<id>", summary: "Apply a ready-made list of per-tensor choices, for example keep_output_embd_q8 (repeatable)." },
            Flag { name: "imatrix", arg: "<name>", summary: "Use this importance matrix (a name from `buriti imatrix list`, or its beginning)." },
        ],
        examples: &[
            Example { cmd: "buriti quantize llama-3.2-1b-f16.gguf --estimate", note: "" },
            Example { cmd: "buriti quantize llama-3.2-1b-f16.gguf Q4_K_M", note: "" },
            Example { cmd: "buriti quantize llama-3.2-1b-f16.gguf Q4_K_M --tensor-type output=Q8_0 --tensor-type token_embd=Q8_0", note: "keep the output layer and the embedding at 8 bits" },
            Example { cmd: "buriti quantize llama-3.2-1b-f16.gguf Q2_K --preset keep_output_embd_q8 --imatrix llama-3.2-1b", note: "" },
        ],
        output: "The table (--estimate) or a progress line and `Done: <output file>`.",
        json: "--estimate: the object of GET /api/quantize/estimates (each type also has `default_output_bytes` when options were given). Conversion: progress objects per line, then {\"status\":\"done\",\"output\"}.",
        exit_codes: &[(4, "No such model."), (2, "Unknown format.")],
        instance: Instance::Boot,
        prompt_only: false,
    },
    Command {
        name: "imatrix",
        summary: "Make, list and delete importance matrices (they improve the small quantizations).",
        usage: "buriti imatrix <model> [--text <file>] [--chunks <n>] [--ctx <n>] | buriti imatrix list | buriti imatrix delete <name> [--yes]",
        description: "An importance matrix records which weights of a model matter most for its answers; `buriti quantize --imatrix` uses it to keep those more precise, which helps the formats with few bits (Q2_K, Q3_K, IQ4_NL). `buriti imatrix <model>` runs the model in the own engine over a calibration text (a built-in multilingual one, or your own .txt with --text) and saves the result in the data folder; it needs the model to be one the own engine can load, and it takes a while. --chunks is how many pieces of the text are used (1 to 400, default 40) and --ctx the length of a piece in tokens (64 to 2048, default 512). `list` shows the matrices that exist and `delete` removes one (it asks first unless --yes).",
        flags: &[
            Flag { name: "text", arg: "<file>", summary: "A plain-text file to calibrate with instead of the built-in text." },
            Flag { name: "chunks", arg: "<n>", summary: "How many pieces of the text to run (1 to 400)." },
            Flag { name: "ctx", arg: "<n>", summary: "The length of a piece in tokens (64 to 2048)." },
            Flag { name: "yes", arg: "", summary: "delete: do not ask." },
        ],
        examples: &[Example { cmd: "buriti imatrix llama-3.2-1b-f16.gguf", note: "" }, Example { cmd: "buriti imatrix llama-3.2-1b-f16.gguf --text notes.txt --chunks 20", note: "" }, Example { cmd: "buriti imatrix list", note: "" }],
        output: "A progress line and `Done: <matrix name>`; `list` prints a table.",
        json: "Making: progress objects per line, then {\"status\":\"done\",\"output\"}. list: the object of GET /api/imatrix. delete: {\"removed\":true,\"name\"}.",
        exit_codes: &[(4, "No such model, matrix or file."), (2, "A number out of range.")],
        instance: Instance::Boot,
        prompt_only: false,
    },
    Command {
        name: "search",
        summary: "Search the model catalogs and Hugging Face.",
        usage: "buriti search <text> [--limit <n>] [--format gguf|mlx|safetensors] [--catalog | --hf]",
        description: "Searches the built-in catalogs (GGUF, MLX and Safetensors; id, name, description, provider) for models matching every word, and the public search of Hugging Face (most downloaded first; no account, nothing is downloaded). The catalog table shows whether each model is installed and whether the own engine runs it. The Hugging Face table shows the repository, the parameter count (the listing has no size in bytes: it is shown when you pull), the formats, the license and the downloads; a gated repository is marked because it cannot be pulled. When Hugging Face cannot be reached the catalog result is still printed and a note says why (use --catalog to skip it, or --hf to see only it, where a failure is the error).",
        flags: &[
            Flag { name: "limit", arg: "<n>", summary: "Show at most n results of each list (default 20)." },
            Flag { name: "format", arg: "<kind>", summary: "Only gguf, mlx or safetensors models." },
            Flag { name: "catalog", arg: "", summary: "Only the built-in catalogs (no network)." },
            Flag { name: "hf", arg: "", summary: "Only Hugging Face (does not need an instance)." },
        ],
        examples: &[
            Example { cmd: "buriti search qwen coder", note: "" },
            Example { cmd: "buriti search gemma --format gguf --hf", note: "only GGUF repositories on Hugging Face" },
            Example { cmd: "buriti search gemma --json", note: "" },
        ],
        output: "Two tables: the catalogs (ID, NAME, FORMAT, SIZE, flags) and Hugging Face (REPO, PARAMS, FORMAT, LICENSE, DOWNLOADS).",
        json: "{\"query\",\"results\":[{\"id\",\"name\",\"kind\",\"size\",\"params\",\"installed\",\"native\"}],\"huggingface\":[{\"repo\",\"downloads\",\"likes\",\"params\",\"formats\",\"license\",\"gated\"}],\"huggingface_error\":null|\"text\"}",
        exit_codes: &[],
        instance: Instance::Boot,
        prompt_only: false,
    },
    Command {
        name: "transcribe",
        summary: "Transcribe an audio file to text.",
        usage: "buriti transcribe <file> [--language <xx>] [--format text|json|srt|vtt]",
        description: "Sends the audio file (WAV, MP3, FLAC, ... up to 25 MB) to the transcription route of the instance and prints the text. Uses the model in use when it has audio, or Whisper, Cohere Transcribe or Qwen3-ASR when Settings choose it (see `buriti config get transcribe_engine`). The model is loaded first when needed; select one with `buriti run <model>` or `buriti config set model <name>`.",
        flags: &[
            Flag { name: "language", arg: "<xx>", summary: "Two-letter language code (en, pt, ...)." },
            Flag { name: "format", arg: "<f>", summary: "text (default), json, srt or vtt." },
        ],
        examples: &[Example { cmd: "buriti transcribe meeting.wav --language en", note: "" }, Example { cmd: "buriti transcribe talk.mp3 --format srt > talk.srt", note: "subtitles" }],
        output: "The transcription (or the subtitles) on stdout.",
        json: "The JSON answer of the route: {\"text\": \"...\"}.",
        exit_codes: &[(4, "The file does not exist.")],
        instance: Instance::Boot,
        prompt_only: false,
    },
    Command {
        name: "config",
        summary: "Read or change the settings (the same ones as the web screen).",
        usage: "buriti config get [<key>]   |   buriti config set <key> <value>",
        description: "`get` prints one setting or all of them. `set` changes one setting, validated by the same code as the web screen; when the engine is running it restarts with the new settings, as on the web screen. Values follow the type of the setting: numbers, true/false, text; lists and objects are given as JSON. A key inside an object is written with a dot (llama_opts.flash_attn). When the server adjusts the value (for example a context size outside the limits) the command prints the value that was really saved.",
        flags: NOTHING,
        examples: &[
            Example { cmd: "buriti config get", note: "all settings" },
            Example { cmd: "buriti config get ctx_size", note: "" },
            Example { cmd: "buriti config set ctx_size 4096", note: "" },
            Example { cmd: "buriti config set engine_kind llama", note: "use the llama.cpp engine" },
            Example { cmd: "buriti config set idle_unload 15", note: "unload after 15 minutes without requests" },
        ],
        output: "key = value lines.",
        json: "get: {\"key\": value} for one key or the whole object; set: {\"key\",\"value\",\"adjusted\":bool,\"restarted\":bool}.",
        exit_codes: &[(2, "Unknown key or a value the setting does not accept.")],
        instance: Instance::Boot,
        prompt_only: false,
    },
    Command {
        name: "key",
        summary: "Show or rotate the API key of /v1 (Buriti Code).",
        usage: "buriti key [--show] [--rotate]",
        description: "By default prints only where the key is stored and how long it is: the key itself is never printed unless you ask with --show. --rotate creates a new key (the old one stops working at once; editors need the new one); the new key is printed only together with --show. The key is never put on a command line by this CLI.",
        flags: &[
            Flag { name: "show", arg: "", summary: "Print the key (explicit request)." },
            Flag { name: "rotate", arg: "", summary: "Create a new key; the old one stops working." },
        ],
        examples: &[Example { cmd: "buriti key", note: "where it is, no secret" }, Example { cmd: "buriti key --show", note: "print it" }, Example { cmd: "buriti key --rotate --show", note: "new key, printed" }],
        output: "The file and the length, or the key with --show.",
        json: "{\"file\",\"length\",\"rotated\":bool,\"key\": only with --show}",
        exit_codes: &[],
        instance: Instance::Boot,
        prompt_only: false,
    },
    Command {
        name: "engine",
        summary: "Manage the llama.cpp package (the alternative engine).",
        usage: "buriti engine install [--backend cpu|vulkan|cuda]   |   buriti engine status",
        description: "`install` downloads the official llama.cpp package for this system into the data folder (SHA-256 checked against the digest published by the release; it is extracted, never run by this command). `status` says whether the package is installed and which engine is selected. The own Rust engine needs no package.",
        flags: &[Flag { name: "backend", arg: "<b>", summary: "cpu (default), vulkan or cuda." }],
        examples: &[Example { cmd: "buriti engine install", note: "" }, Example { cmd: "buriti engine install --backend vulkan", note: "" }, Example { cmd: "buriti engine status --json", note: "" }],
        output: "Progress and `Done`, or the status lines.",
        json: "install: progress objects per line, then {\"status\":\"done\"}; status: {\"engine_kind\",\"package_found\",\"path\"}.",
        exit_codes: &[(2, "Unknown subcommand or backend.")],
        instance: Instance::Boot,
        prompt_only: false,
    },
    Command {
        name: "history",
        summary: "Show or manage the history of the prompt.",
        usage: "buriti history [--clear | --on | --off]",
        description: "The prompt (`buriti` in a terminal and `buriti --cli`) remembers the commands you type; Up and Down bring them back. They are kept in `cli-history.bin` in the data folder (at most 500, encrypted with the key of your conversations). Never stored: a line that contains the API key, the `key` command, a `config set` of anything that looks like a secret, a bearer token, and a line that starts with a space. What you type to the model in `chat` is kept in memory for that session only. Without options the command lists the stored lines. --off stops remembering (BURITI_CLI_HISTORY=off does the same for one run), --on starts again, --clear deletes the file.",
        flags: &[
            Flag { name: "clear", arg: "", summary: "Delete the stored history." },
            Flag { name: "on", arg: "", summary: "Remember commands again." },
            Flag { name: "off", arg: "", summary: "Stop remembering commands (the stored ones stay until --clear)." },
        ],
        examples: &[Example { cmd: "buriti history", note: "" }, Example { cmd: "buriti history --off", note: "" }, Example { cmd: "buriti history --clear", note: "" }],
        output: "The stored lines, numbered, and whether the history is on.",
        json: "{\"enabled\",\"file\",\"entries\":[...]} (--clear: {\"cleared\":true}; --on/--off: {\"enabled\"})",
        exit_codes: &[],
        instance: Instance::None,
        prompt_only: false,
    },
    Command {
        name: "lora",
        summary: "Train a small LoRA adapter on your own data (dense Llama, Mistral, Qwen2, Qwen3, Gemma 3, Phi-3, Phi-4-mini, Granite 4.2 and SmolLM3 models), list, export, use, join and delete adapters.",
        usage: "buriti lora train --model <id|path> --data <file|folder|chats> [--kind jsonl|csv|text] [--mode fast|balanced|quality] [--name <name>] [--epochs <n>] [--early-stop <n>] [--rank <n>] [--ctx <n>] [--lr <x>] [--seed <n>] [--yes] | buriti lora train --resume <checkpoint> | buriti lora list | buriti lora export <adapter> --format gguf|peft --out <file> | buriti lora use <adapter|none> | buriti lora join --adapter <id|name|file>[:strength] ... [--base <model>] [--type same|Q8_0|F16] [--imatrix <name>] | buriti lora delete <adapter> [--yes] | buriti lora toolcheck --model <file.gguf> --data <file.jsonl> [--adapter <adapter.gguf>] [--family <id>] [--n 50] [--max-tokens 160] [--seed 1]",
        description: "Fine-tunes an installed model on your computer with LoRA: only a small adapter is trained and saved, the model file is not changed. The data is a JSONL of conversations ({\"messages\": [...]} or {\"prompt\", \"completion\"}), a CSV of prompt and answer, plain text, a folder of .txt files, or `chats` (your saved conversations). Only the answers of the assistant count for the loss. Before it starts the command shows the number of examples, warnings, an ESTIMATE of the time and the memory (arithmetic from one measured run, not a promise) and asks for confirmation when it will take many hours. The training runs on the CPU, one at a time, and the chat model is unloaded while it runs; a checkpoint is written every few steps (`--resume <checkpoint>` continues one; `buriti lora list` shows them). With 20 examples or more a tenth is set aside, and the adapter that is saved is the one of the epoch that did best on those examples, not the last one. Only dense Llama, Mistral, Qwen2, Qwen3, Gemma 3, Phi-3, Phi-4-mini, Granite 4.2 and SmolLM3 GGUF files are covered. `export` writes the adapter as a GGUF (for llama.cpp and Buriti) or as a zip in the Hugging Face PEFT layout (not checked against the peft library); `use` makes the adapter the one used by the chat (the engine restarts); `none` takes it out. Function calling: a JSONL line may also carry `tools` (OpenAI `messages` with `tool_calls` and `tool` messages, or the Hermes / ShareGPT `conversations`); the training text is written with the same renderer the chat uses for the tool family of the model. `toolcheck` measures whether the model then emits valid calls: it asks for the first call of each held-out example (greedy) and scores it with the parser of the engine; run it without and with `--adapter` (an exported GGUF adapter) to see before and after. It loads the model in this process and does not need a running instance.",
        flags: &[
            Flag { name: "model", arg: "<id|path>", summary: "train: the installed model (its name, a unique part of it, or the path of an installed file)." },
            Flag { name: "data", arg: "<file|folder|chats>", summary: "train: the data file, a folder of .txt files, or the word chats." },
            Flag { name: "kind", arg: "<kind>", summary: "train: jsonl, csv or text (default: from the file extension)." },
            Flag { name: "mode", arg: "<mode>", summary: "train: fast, balanced (default) or quality." },
            Flag { name: "name", arg: "<name>", summary: "train: the name of the adapter (default: the file name)." },
            Flag { name: "epochs", arg: "<n>", summary: "train: passes over the data (1 to 20)." },
            Flag { name: "early-stop", arg: "<n>", summary: "train: stop after this many epochs in a row without a lower validation loss (default 3; 0 = never)." },
            Flag { name: "rank", arg: "<n>", summary: "train: the rank of the adapter (1 to 64)." },
            Flag { name: "ctx", arg: "<n>", summary: "train: the longest example in tokens (64 to 4096); longer ones are cut." },
            Flag { name: "lr", arg: "<x>", summary: "train: the learning rate (0.000001 to 0.01)." },
            Flag { name: "seed", arg: "<n>", summary: "train: the seed of the shuffle and of the start of the adapter." },
            Flag { name: "resume", arg: "<checkpoint>", summary: "train: continue the checkpoint with this id (from `buriti lora list`) instead of starting." },
            Flag { name: "format", arg: "<format>", summary: "export: gguf (default) or peft." },
            Flag { name: "out", arg: "<file>", summary: "export: the file to write." },
            Flag { name: "yes", arg: "", summary: "train: start without asking when it will take many hours; delete: do not ask." },
            Flag { name: "adapter", arg: "<adapter>", summary: "join: an adapter (id, a part of it, name, or a .gguf or .safetensors file), with its strength after a colon (`poems:0.5`; default 1); repeat it for more. toolcheck: a GGUF adapter file (from `export`) to attach; without it the base model is checked." },
            Flag { name: "base", arg: "<model>", summary: "join: the installed model to join to (default: the one the adapter was trained on)." },
            Flag { name: "type", arg: "<type>", summary: "join: the format of the parts that change: same (default, the one of the base), Q8_0 or F16." },
            Flag { name: "imatrix", arg: "<name>", summary: "join: an importance matrix of `buriti imatrix list`, used when the parts that change are written in a low-bit format." },
            Flag { name: "family", arg: "<id>", summary: "toolcheck: the tool family you expect (hermes, llama3, ...); an error when the model's template gives another." },
            Flag { name: "n", arg: "<n>", summary: "toolcheck: how many held-out examples to ask (default 50)." },
            Flag { name: "max-tokens", arg: "<n>", summary: "toolcheck: the longest answer in tokens (default 160)." },
        ],
        examples: &[
            Example { cmd: "buriti lora train --model qwen2.5-0.5b-instruct-q4_0.gguf --data answers.jsonl --name my-style", note: "" },
            Example { cmd: "buriti lora train --model qwen3-0.6b --data notes.txt --mode fast --yes", note: "" },
            Example { cmd: "buriti lora list", note: "" },
            Example { cmd: "buriti lora export my-style --format gguf --out my-style.gguf", note: "" },
            Example { cmd: "buriti lora use my-style", note: "" },
            Example { cmd: "buriti lora join --adapter my-style --type Q8_0", note: "one new model file with the adapter inside; the base and the adapter are not changed" },
            Example { cmd: "buriti lora toolcheck --model qwen2.5-1.5b-instruct-q4_k_m.gguf --data calls.jsonl --adapter calls.gguf", note: "run it once without --adapter first" },
        ],
        output: "train: the data summary, warnings and the estimate, then a line per step (to stderr) and the id of the adapter. list: adapters and checkpoints.",
        json: "train: {\"status\":\"estimate\",...} then one {\"status\":\"training\",\"step\",\"steps\",\"loss_train\",\"loss_valid\",\"best_epoch\",\"eta_s\"} per step and {\"status\":\"done\",\"adapter_id\",\"kept_epoch\",\"epochs_run\",\"stopped_early\"}; list: {\"adapters\":[...],\"checkpoints\":[...]}; export: {\"id\",\"format\",\"out\",\"bytes\"}; use: {\"id\",\"restarted\"}; delete: {\"deleted\"}; toolcheck: {\"status\":\"toolcheck\",\"n\",\"parsed_pct\",\"name_ok_pct\",\"required_ok_pct\",\"exact_pct\",\"family\",\"adapter\",\"held_out\"}",
        exit_codes: &[(1, "The training does not fit this computer, failed or was stopped."), (2, "Missing or unknown action or option, or confirmation needed without a terminal: pass --yes."), (4, "No such model, file or adapter.")],
        instance: Instance::Boot,
        prompt_only: false,
    },
    Command {
        name: "tinytrain",
        summary: "Train a tiny DeepSeek-style model from zero on a text file (a teaching tool; experimental).",
        usage: "buriti tinytrain <text file> [--size tiny|small] [--steps <n>] [--out <file.gguf>] [--resume] [--f16] [--seed <n>] [--max-minutes <n>] [--yes]",
        description: "Trains a very small model of the DeepSeek-V2 layout (latent attention, a mixture of experts with a shared expert) from random weights on a plain text file, on the CPU, and writes it as one GGUF file that the own engine loads. It is a way to see how such a model is made, not a way to get a useful assistant: the result continues text in the style of the file and has no chat format. The command first learns a vocabulary from the text (byte-pair merges), writes the text as tokens, then trains; every few steps it prints the loss, the loss on a part of the text that was kept out of the training, the speed and the time left, and now and then a piece of text written by the model. A checkpoint is written every few steps in a folder beside the output file (its name plus .tinytrain); Ctrl+C stops with a checkpoint and --resume continues, with the same result as a run that was never stopped. --size tiny (about 0.3 million parameters) is meant to finish its 300 steps in a few minutes; --size small (about 25 million parameters) takes around a day for its 2000 steps on two cores and many times that before it writes simple stories. The times shown before the start are arithmetic, never a measurement. The number of steps of a run cannot be changed when it is resumed. The work runs in a separate process, which stops by itself, with a checkpoint, when the free memory gets low or after --max-minutes.",
        flags: &[
            Flag { name: "size", arg: "<tiny|small>", summary: "The size of the model (default tiny)." },
            Flag { name: "steps", arg: "<n>", summary: "Optimizer steps (default 300 for tiny, 2000 for small)." },
            Flag { name: "out", arg: "<file.gguf>", summary: "The model file to write (default: beside the text file, <name>-<size>.gguf)." },
            Flag { name: "resume", arg: "", summary: "Continue the run of this output file from its last checkpoint." },
            Flag { name: "f16", arg: "", summary: "Write the matrices as 16-bit floats instead of 32-bit ones." },
            Flag { name: "seed", arg: "<n>", summary: "The seed of the first weights, of the order of the data and of the samples (default 1)." },
            Flag { name: "max-minutes", arg: "<n>", summary: "Stop with a checkpoint after this many minutes." },
            Flag { name: "yes", arg: "", summary: "Do not ask before a run whose estimate is longer than an hour." },
        ],
        examples: &[Example { cmd: "buriti tinytrain stories.txt", note: "" }, Example { cmd: "buriti tinytrain stories.txt --size small --out stories-small.gguf --max-minutes 60", note: "one hour now" }, Example { cmd: "buriti tinytrain stories.txt --size small --out stories-small.gguf --resume", note: "and the rest later" }],
        output: "The size and an estimate, then progress lines (step, loss, held-out loss, tokens per second, time left), sample texts, and `Done: <file>`.",
        json: "Progress objects per line ({\"status\":\"training\",\"step\",\"steps\",\"loss\",\"heldout\",\"tokens_per_s\",\"eta_s\"}, {\"status\":\"sample\",...}), then {\"status\":\"done\",\"output\",\"steps\",\"loss\",\"heldout\",\"params\",\"bytes\",\"vocab\"}.",
        exit_codes: &[(4, "No such text file."), (2, "A number out of range or an unknown size."), (1, "The run failed or stopped at one of its limits; a checkpoint, if one was written, is kept.")],
        instance: Instance::None,
        prompt_only: false,
    },
    Command {
        name: "doctor",
        summary: "Check this machine and the installation.",
        usage: "buriti doctor",
        description: "Prints the hardware (CPU threads, RAM, GPUs when an instance is running), the version, the folders, the llama.cpp package, the ports the CLI would try and whether an instance answers. It never starts an instance and never prints a secret. Warnings are listed at the end; the exit code is 0 unless the check itself fails.",
        flags: NOTHING,
        examples: &[Example { cmd: "buriti doctor", note: "" }, Example { cmd: "buriti doctor --json", note: "paste it in a bug report" }],
        output: "Sections: version, system, folders, ports, instance, warnings.",
        json: "{\"version\",\"os\",\"arch\",\"cpu_threads\",\"ram_mb\",\"home\",\"models_dir\",\"models\",\"engine_package\",\"ports\":[...],\"instance\":{...}|null,\"warnings\":[...]}",
        exit_codes: &[],
        instance: Instance::None,
        prompt_only: false,
    },
    Command {
        name: "exit",
        summary: "Leave the prompt (the server keeps running).",
        usage: "exit | quit",
        description: "Only in the interactive prompt. Closes the prompt; the server, if there is one in this terminal, keeps running (Ctrl+C twice on an empty prompt stops it). Closing the input (Ctrl+D, Ctrl+Z) does the same.",
        flags: NOTHING,
        examples: &[Example { cmd: "exit", note: "" }],
        output: "Nothing.",
        json: "Not applicable.",
        exit_codes: &[],
        instance: Instance::None,
        prompt_only: true,
    },
    Command {
        name: "shutdown",
        summary: "Stop the server of this terminal.",
        usage: "shutdown",
        description: "Only in the embedded prompt of `buriti` (not in `--cli`): stops the server gracefully, like Ctrl+C: the engine, the downloads and the conversions are stopped cleanly.",
        flags: NOTHING,
        examples: &[Example { cmd: "shutdown", note: "" }],
        output: "Nothing.",
        json: "Not applicable.",
        exit_codes: &[],
        instance: Instance::None,
        prompt_only: true,
    },
];

pub fn find(name: &str) -> Option<&'static Command> {
    COMMANDS.iter().find(|c| c.name == name)
}

/// The flag specification of `cmd` including the global ones.
pub fn flag_spec(cmd: &Command, name: &str) -> Option<&'static Flag> {
    cmd.flags.iter().chain(GLOBAL_FLAGS.iter()).find(|f| f.name == name)
}

fn flag_json(f: &Flag) -> Value {
    json!({ "name": format!("--{}", f.name), "arg": f.arg, "summary": f.summary })
}

pub fn command_json(c: &Command) -> Value {
    json!({
        "name": c.name,
        "summary": c.summary,
        "usage": c.usage,
        "description": c.description,
        "flags": c.flags.iter().map(flag_json).collect::<Vec<_>>(),
        "examples": c.examples.iter().map(|e| json!({ "cmd": e.cmd, "note": e.note })).collect::<Vec<_>>(),
        "output": c.output,
        "json": c.json,
        "exit_codes": c.exit_codes.iter().map(|(n, t)| json!({ "code": n, "text": t })).collect::<Vec<_>>(),
        "instance": c.instance.as_str(),
        "prompt_only": c.prompt_only,
    })
}

/// The whole reference, as served by `GET /api/cli/commands`.
pub fn reference_json() -> Value {
    json!({
        "version": env!("CARGO_PKG_VERSION"),
        "commands": COMMANDS.iter().map(command_json).collect::<Vec<_>>(),
        "global_flags": GLOBAL_FLAGS.iter().map(flag_json).collect::<Vec<_>>(),
        "exit_codes": EXIT_CODES.iter().map(|(n, t)| json!({ "code": n, "text": t })).collect::<Vec<_>>(),
        "env": ENV.iter().map(|(n, t)| json!({ "name": n, "text": t })).collect::<Vec<_>>(),
        "modes": MODES.iter().map(|(n, t, e)| json!({ "name": n, "text": t, "example": e })).collect::<Vec<_>>(),
        "path": PATH_HELP.iter().map(|(n, t)| json!({ "os": n, "text": t })).collect::<Vec<_>>(),
        "keys": KEYS.iter().map(|(k, t)| json!({ "keys": k, "text": t })).collect::<Vec<_>>(),
    })
}

// ------------------------------------------------------------------------------------------------ plain text (`help`)

fn indent(s: &str, pad: &str) -> String {
    s.lines().map(|l| format!("{pad}{l}")).collect::<Vec<_>>().join("\n")
}

/// `buriti help`: every command on one line.
pub fn render_overview(prompt: bool) -> String {
    let mut s = String::from("Buriti CLI. Usage: buriti [command] [options]   (no command = start the server and the web screen)\n\nCommands:\n");
    for c in COMMANDS.iter().filter(|c| prompt || !c.prompt_only) {
        s.push_str(&format!("  {:<11} {}\n", c.name, c.summary));
    }
    s.push_str("\nEvery command accepts --json, --port <n> and --help. `buriti help <command>` shows the details.\n");
    if prompt {
        s.push_str("\nKeys in the prompt:\n");
        for (k, t) in KEYS {
            s.push_str(&format!("  {k}\n      {t}\n"));
        }
    }
    s.push_str("Exit codes: 0 ok, 1 error, 2 usage, 3 no instance running, 4 not found.\n");
    s
}

/// `buriti help <command>` and `buriti <command> --help`.
pub fn render_command(c: &Command) -> String {
    let mut s = format!("{} - {}\n\nUsage:\n  {}\n\n{}\n", c.name, c.summary, c.usage, c.description);
    if !c.flags.is_empty() {
        s.push_str("\nOptions:\n");
        for f in c.flags {
            let head = if f.arg.is_empty() { format!("--{}", f.name) } else { format!("--{} {}", f.name, f.arg) };
            s.push_str(&format!("  {head:<24} {}\n", f.summary));
        }
    }
    s.push_str("\nCommon options: --json, --port <n>, --help\n");
    if !c.examples.is_empty() {
        s.push_str("\nExamples:\n");
        for e in c.examples {
            if e.note.is_empty() {
                s.push_str(&format!("  {}\n", e.cmd));
            } else {
                s.push_str(&format!("  {}    # {}\n", e.cmd, e.note));
            }
        }
    }
    s.push_str(&format!("\nOutput:\n{}\n", indent(c.output, "  ")));
    s.push_str(&format!("\nWith --json:\n{}\n", indent(c.json, "  ")));
    s.push_str("\nExit codes: 0 ok, 1 error, 2 usage, 3 no instance, 4 not found");
    for (n, t) in c.exit_codes {
        s.push_str(&format!("\n  {n}: {t}"));
    }
    s.push('\n');
    s
}
