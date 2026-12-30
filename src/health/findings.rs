//! What the numbers say, as codes the page turns into plain words. It says what was read, never what is wrong with the computer.

use serde_json::{json, Value};

use super::{events::Log, plant, value::Table};

#[derive(Clone, Debug, PartialEq)]
pub struct Finding {
    pub code: &'static str,
    /// the number of the sentence, already rounded ("" = the sentence has none)
    pub n: String,
}

impl Finding {
    pub fn json(&self) -> Value {
        json!({ "code": self.code, "n": self.n })
    }
    /// The English sentence of the report.
    pub fn words(&self) -> String {
        let n = &self.n;
        match self.code {
            "heat" => "The system says it is slowing down because of heat.".into(),
            "throttled" => format!("The processor slowed down because of heat {n} time(s) since Buriti started."),
            "limited" => format!("The system is limiting the processor to {n}% of its speed (heat, battery or the power plan)."),
            "slow_clock" => format!("The processor is busy and running at {n}% of its maximum clock."),
            "hot" => format!("The processor is at {n} degrees Celsius."),
            "mem_low" => format!("Memory is nearly full: {n} MB free."),
            "mem_pressure" => "The system says memory is short.".into(),
            "swap" => format!("{n} MB of memory are on the disk (swap), which is much slower."),
            "disk_busy" => format!("The disk is busy {n}% of the time."),
            "disk_repeat" => format!("The system recorded {n} disk operation(s) with an error or repeated."),
            "disk_full" => format!("Only {n} GB are free on the disk of the models."),
            "shutdowns" => format!("The system recorded {n} unexpected stop(s) of this computer recently."),
            "battery" => "The computer is running on battery.".into(),
            _ => self.code.to_string(),
        }
    }
}

pub const CODES: [&str; 13] = ["heat", "throttled", "limited", "slow_clock", "hot", "mem_low", "mem_pressure", "swap", "disk_busy", "disk_repeat", "disk_full", "shutdowns", "battery"];

pub fn find(r: &Table, log: Option<&Log>) -> Vec<Finding> {
    let mut v = vec![];
    let mut say = |code: &'static str, n: Option<f64>| v.push(Finding { code, n: n.map_or(String::new(), |n| format!("{}", n.round())) });
    let num = |k: &str| r.num(k);
    if matches!(r.get("heat").text(), Some("serious" | "critical")) {
        say("heat", None);
    }
    if let Some(n) = num("throttle_events").filter(|n| *n > 0.0) {
        say("throttled", Some(n));
    }
    if let Some(n) = num("cpu_limit_pct").filter(|n| *n < 99.0) {
        say("limited", Some(n));
    }
    if let (Some(now), Some(max), Some(load)) = (num("cpu_mhz"), num("cpu_max_mhz"), num("cpu_load_pct")) {
        // an idle processor lowers its clock on purpose
        if (load >= 50.0 || plant(10)) && max > 0.0 && now < 0.6 * max {
            say("slow_clock", Some(100.0 * now / max));
        }
    }
    if let Some(n) = num("temp_c").filter(|n| *n >= 95.0) {
        say("hot", Some(n));
    }
    if let (Some(free), Some(total)) = (num("mem_free_mb"), num("mem_total_mb")) {
        if free < 800.0 || free < 0.08 * total {
            say("mem_low", Some(free));
        }
        if let Some(s) = num("swap_used_mb").filter(|s| *s > 0.25 * total) {
            say("swap", Some(s));
        }
    }
    if matches!(r.get("mem_pressure").text(), Some("warning" | "critical")) {
        say("mem_pressure", None);
    }
    if let Some(n) = num("disk_busy_pct").filter(|n| *n >= 95.0) {
        say("disk_busy", Some(n));
    }
    let repeated = num("disk_errors").unwrap_or(0.0) + log.and_then(|l| l.disk.num()).unwrap_or(0.0);
    if repeated > 0.0 {
        say("disk_repeat", Some(repeated));
    }
    if let Some(n) = num("disk_free_gb").filter(|n| *n < 5.0) {
        say("disk_full", Some(n));
    }
    if let Some(n) = log.and_then(|l| l.shutdowns.num()).filter(|n| *n > 0.0) {
        say("shutdowns", Some(n));
    }
    if r.get("on_battery").flag() == Some(true) {
        say("battery", None);
    }
    v
}
