//! Tests of the hardware health. The planted bugs are `BURITI_PLANT_A72_HEALTH=1..11` (see `plant` in `mod.rs`); every one must make a test fail.
//! The texts and bytes of Linux, macOS and Windows below were written from the documentation, not taken from real machines.

use std::{
    path::PathBuf,
    sync::{atomic::AtomicU32, Arc},
    time::Duration,
};

use serde_json::{json, Value};

use super::{
    events::{event_times, query, unix_of, Log},
    findings::{self, find},
    gentle,
    incident::{confirmed, find as cut, kind, runs, words, Boot, Store},
    linux, mac,
    reading::{busy_of, nvidia, possible, KEYS},
    recorder::{files, hold_of, id_only, Head, Recorder, Start, Work, FILES, FILE_BYTES, STAGES},
    value::*,
    win,
};

struct Dir(PathBuf);
impl Dir {
    fn new(name: &str) -> Dir {
        let d = std::env::temp_dir().join(format!("buriti-health-{name}-{}", crate::lan::random_hex(6)));
        std::fs::create_dir_all(&d).unwrap();
        Dir(d)
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn head(session: &str, boot: u64) -> Head {
    Head { session: session.into(), pid: 4242, boot, boot_id: String::new() }
}

/// A recorder with a reading made up here: free memory counts down, so the readings can be told apart.
fn recorder(d: &Dir, session: &str, every: u64, pad: usize) -> Arc<Recorder> {
    let n = AtomicU32::new(0);
    let probe = Box::new(move |_gpu: bool| {
        let k = n.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let mut t = Table::new(&KEYS);
        t.set("mem_free_mb", Val::Num(f64::from(5000 - k.min(4000))));
        if pad > 0 {
            t.set("heat", Val::Text("n".repeat(pad)));
        }
        t
    });
    Recorder::open(d.0.clone(), head(session, 1000), true, Duration::from_millis(every), probe)
}

fn all(d: &Dir) -> Vec<Vec<u8>> {
    files(&d.0).into_iter().map(|(_, p)| std::fs::read(p).unwrap()).collect()
}
fn text(d: &Dir) -> String {
    all(d).into_iter().map(|b| String::from_utf8(b).unwrap()).collect()
}
fn load() -> Start {
    Start { stage: "load", engine: "own", model: "qwen2.5-0.5b".into(), mb: 400, threads: 2, gpu: false }
}
/// Waits for the thread of the recorder, which works by itself.
fn until(what: &str, ok: impl Fn() -> bool) {
    for _ in 0..500 {
        if ok() {
            return;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    panic!("never happened: {what}");
}

// ------------------------------------------------------------------------------------------------ values

#[test]
fn a_table_never_loses_a_key() {
    let mut t = Table::new(&KEYS);
    t.set("cpu_mhz", Val::of(Some(1234.56), NOT_REPORTED));
    t.set("temp_c", Val::of(Some(f64::NAN), NOT_REPORTED));
    t.set("heat", Val::text_of(Some(" a\u{7}b\n"), NOT_REPORTED));
    let j = t.json();
    assert_eq!(j.as_array().unwrap().len(), KEYS.len());
    let row = |k: &str| j.as_array().unwrap().iter().find(|r| r["k"] == k).unwrap().clone();
    assert_eq!(row("cpu_mhz"), json!({ "k": "cpu_mhz", "v": 1234.6 }));
    assert_eq!(row("temp_c"), json!({ "k": "temp_c", "na": NOT_REPORTED }));
    assert_eq!(row("gpu_temp_c"), json!({ "k": "gpu_temp_c", "na": NOT_HERE }));
    assert_eq!(row("heat")["v"], "ab");
    assert_eq!(t.values(), json!({ "cpu_mhz": 1234.6, "heat": "ab" }), "a line of the recorder has the values only");
    assert_eq!(Val::No(NEEDS_ADMIN).words(), "not available (needs admin)");
    assert!(possible("temp_c", 99.0) && !possible("temp_c", 9000.0) && !possible("cpu_load_pct", 101.0) && !possible("mem_total_mb", 0.0));
}

// ------------------------------------------------------------------------------------------------ the parsers of the three systems

#[test]
fn linux_texts() {
    let disks = "   8       0 sda 100 0 200 30 40 0 50 60 2 7000 90 0 0 0 0 0 0\n   8       1 sda1 1 0 2 3 4 0 5 6 0 800 9\n 259 0 nvme0n1 1 2 3 4 5 6 7 8 9 10 11\n";
    assert_eq!(linux::diskstats(disks, "sda"), Some((7000, 2)));
    assert_eq!(linux::diskstats(disks, "sda1"), Some((800, 0)));
    assert_eq!(linux::diskstats(disks, "sdb"), None);
    assert_eq!(linux::diskstats("8 0 sda 1 2", "sda"), None, "an old short line");
    let psi = "some avg10=1.53 avg60=0.87 avg300=0.10 total=1234\nfull avg10=0.40 avg60=0.10 avg300=0.00 total=99\n";
    assert_eq!(linux::pressure_some(psi), Some(1.53));
    assert_eq!(linux::pressure_some("full avg10=1.0\n"), None);
    assert_eq!(linux::khz_to_mhz("2700000\n"), Some(2700.0));
    assert_eq!(linux::milli_c("47500\n"), Some(47.5));
    assert_eq!(linux::milli_c("-274000"), None);
    assert!(linux::is_cpu_sensor("x86_pkg_temp\n") && linux::is_cpu_sensor("k10temp") && !linux::is_cpu_sensor("acpitz") && !linux::is_cpu_sensor("nvme"));
    assert_eq!(linux::dev_name("/dev/nvme0n1p2"), Some("nvme0n1p2"));
    assert_eq!(linux::dev_name("tmpfs"), None);
    assert_eq!(busy_of(1000, 1300, 600.0), Some(50.0));
    assert_eq!(busy_of(1300, 1000, 600.0), None, "a counter that went back");
    assert_eq!(busy_of(0, 5000, 600.0), Some(100.0));
}

fn wtmp(wide: bool, records: &[(i16, &str, u32)]) -> Vec<u8> {
    let mut out = vec![];
    for (kind, user, at) in records {
        let mut r = vec![0u8; if wide { 400 } else { 384 }];
        r[..2].copy_from_slice(&kind.to_le_bytes());
        r[44..44 + user.len()].copy_from_slice(user.as_bytes());
        if wide {
            r[344..352].copy_from_slice(&i64::from(*at).to_le_bytes());
        } else {
            r[340..344].copy_from_slice(&at.to_le_bytes());
        }
        out.extend(r);
    }
    out
}

#[test]
fn linux_counts_only_the_starts_without_a_shutdown() {
    for wide in [false, true] {
        let b = wtmp(wide, &[(2, "reboot", 100), (7, "someone", 110), (1, "shutdown", 200), (2, "reboot", 300), (7, "someone", 310), (2, "reboot", 400), (1, "runlevel", 410), (1, "shutdown", 500), (2, "reboot", 600)]);
        assert_eq!(linux::wtmp_unexpected(&b), Some(vec![400]), "wide {wide}");
    }
    assert_eq!(linux::wtmp_unexpected(&[]), None);
    assert_eq!(linux::wtmp_unexpected(&[9u8; 384]), None, "not a record");
    assert_eq!(linux::wtmp_unexpected(&wtmp(false, &[(2, "reboot", 1)])[..100]), None);
}

#[test]
fn windows_bytes() {
    let cpu = |max: u32, now: u32, limit: u32| [0u32, max, now, limit, 2, 1].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
    let two = [cpu(2700, 2700, 2700), cpu(2700, 1300, 1890), vec![0; 48]].concat();
    let c = win::clocks(&two).unwrap();
    assert_eq!((c.max, c.now, c.limit_pct.round()), (2700.0, 2000.0, 70.0), "the records of processors that are not there are zeros and do not count");
    assert_eq!(win::clocks(&[0; 48]), None);
    let disk = |idle: i64, queue: u32, query: i64| {
        let mut b: Vec<u8> = [1i64, 2, 3, 4, idle].iter().flat_map(|v| v.to_le_bytes()).collect();
        b.extend([5u32, 6, queue, 7].iter().flat_map(|v| v.to_le_bytes()));
        b.extend(query.to_le_bytes());
        b.resize(win::DISK_RECORD, 0);
        b
    };
    let (a, b) = (win::disk_counters(&disk(1000, 3, 10_000)).unwrap(), win::disk_counters(&disk(1250, 4, 11_000)).unwrap());
    assert_eq!((a.queue, b.queue), (3, 4));
    assert_eq!(win::busy_pct(&a, &b), Some(75.0));
    assert_eq!(win::busy_pct(&b, &a), None);
    assert_eq!(win::disk_counters(&[0; 20]), None);
    assert_eq!((win::drive_of(r"d:\models"), win::drive_of(r"\\?\C:\x"), win::drive_of("/home")), (Some('D'), Some('C'), None));
}

#[test]
fn the_windows_event_log() {
    let q = query("disk", &[7, 153]);
    assert_eq!(q, "*[System[Provider[@Name='disk'] and (EventID=7 or EventID=153) and TimeCreated[timediff(@SystemTime) <= 2592000000]]]");
    let xml = "<Event xmlns='http://schemas.microsoft.com/win/2004/08/events/event'><System><EventID>41</EventID><TimeCreated SystemTime='2026-12-28T13:05:09.1234567Z'/></System></Event>\r\n<Event xmlns='x'><System><TimeCreated SystemTime=\"2026-12-19T00:00:00Z\"/></System></Event>";
    assert_eq!(event_times(xml), vec![1_798_463_109, 1_797_638_400]);
    assert!(event_times("").is_empty(), "no event is an empty answer, not a failure");
    assert_eq!(unix_of("1970-01-01T00:00:00Z"), Some(0));
    assert_eq!(unix_of("2024-02-29T12:00:00Z"), Some(1_709_208_000));
    assert_eq!((unix_of("2024-13-01T00:00:00Z"), unix_of("yesterday")), (None, None));
}

#[test]
fn mac_words() {
    assert_eq!((mac::heat_word(0), mac::heat_word(3), mac::heat_word(9)), (Some("nominal"), Some("critical"), None));
    assert_eq!((mac::pressure_word(1), mac::pressure_word(4), mac::pressure_word(3)), (Some("normal"), Some("critical"), None));
    assert_eq!((mac::on_battery("AC Power"), mac::on_battery("Battery Power"), mac::on_battery("?")), (Some(false), Some(true), None));
    // newest first: the start of the 28th has another start right before it, so the computer stopped without saying so
    let last = "reboot time                                Mon Dec 28 10:01\nreboot time                                Sun Dec 27 09:00\nshutdown time                              Sat Dec 26 23:10\nreboot time                                Sat Dec 26 08:00\n\nwtmp begins Sat Dec 26 08:00\n";
    assert_eq!(mac::last_unexpected(last), Some(1));
    assert_eq!(mac::last_unexpected("wtmp begins Sat Dec 26\n"), None);
}

#[test]
fn the_card_of_nvidia() {
    assert_eq!(nvidia("37, 61, 1204\n5, 40, 10\n"), Some([Some(37.0), Some(61.0), Some(1204.0)]));
    assert_eq!(nvidia("[N/A], 61, 1204\n"), Some([None, Some(61.0), Some(1204.0)]));
    assert_eq!(nvidia("No devices were found\n"), None);
}

// ------------------------------------------------------------------------------------------------ what the numbers say

#[test]
fn the_findings_say_what_was_read() {
    let mut t = Table::new(&KEYS);
    for (k, n) in [("mem_total_mb", 16_000.0), ("mem_free_mb", 9000.0), ("cpu_mhz", 800.0), ("cpu_max_mhz", 2700.0), ("cpu_load_pct", 4.0), ("cpu_limit_pct", 100.0), ("temp_c", 60.0), ("disk_free_gb", 100.0), ("throttle_events", 0.0)] {
        t.set(k, Val::Num(n));
    }
    t.set("on_battery", Val::Flag(false));
    let codes = |t: &Table, l: Option<&Log>| find(t, l).iter().map(|f| f.code).collect::<Vec<_>>();
    assert!(codes(&t, None).is_empty(), "a quiet computer with a low clock is not slow: {:?}", codes(&t, None));
    assert!(codes(&Table::new(&KEYS), Some(&Log::empty(NEEDS_ADMIN))).is_empty(), "nothing read, nothing said");
    for (k, n) in [("mem_free_mb", 500.0), ("cpu_load_pct", 97.0), ("cpu_limit_pct", 70.0), ("temp_c", 97.4), ("disk_free_gb", 2.0), ("throttle_events", 6.0), ("swap_used_mb", 9000.0), ("disk_busy_pct", 99.0)] {
        t.set(k, Val::Num(n));
    }
    t.set("on_battery", Val::Flag(true));
    t.set("heat", Val::Text("serious".into()));
    t.set("mem_pressure", Val::Text("warning".into()));
    let log = Log { shutdowns: Val::Num(10.0), disk: Val::Num(2.0), times: vec![] };
    let got = codes(&t, Some(&log));
    let mut want = findings::CODES.to_vec();
    let mut sorted = got.clone();
    want.sort();
    sorted.sort();
    assert_eq!(sorted, want, "every code can be said, and is in the list the page translates");
    let f = find(&t, Some(&log));
    assert!(f.iter().any(|f| f.words() == "Memory is nearly full: 500 MB free."));
    assert!(f.iter().all(|f| f.words() != f.code), "each has a sentence for the report");
}

// ------------------------------------------------------------------------------------------------ the flight recorder

#[test]
fn a_mark_is_on_the_disk_before_the_stage_goes_on_and_nothing_is_written_while_idle() {
    let d = Dir::new("mark");
    let r = recorder(&d, "s1", 40, 0);
    std::thread::sleep(Duration::from_millis(150));
    assert!(files(&d.0).is_empty(), "no work, no file");
    let w = r.begin(load());
    assert!(text(&d).contains("\"stage\":\"load\""), "the mark is there when `begin` returns: {}", text(&d));
    until("three readings", || r.seen().readings >= 3);
    drop(w);
    until("the end of the work", || text(&d).contains("\"t\":\"done\""));
    let n = text(&d).len();
    std::thread::sleep(Duration::from_millis(200));
    assert_eq!(text(&d).len(), n, "readings only while a model works");
    let e = r.seen();
    assert!(e.min["mem_free_mb"] < e.max["mem_free_mb"] && e.max["mem_free_mb"] == 5000.0);
    r.since_now();
    assert_eq!(r.seen().readings, 0);
    r.end();
    let s = text(&d);
    assert!(s.trim_end().ends_with('}') && s.lines().last().unwrap().contains("\"t\":\"end\""), "{s}");
    assert_eq!(s.lines().next().map(|l| serde_json::from_str::<Value>(l).unwrap()["t"].clone()), Some(json!("head")));
}

#[test]
fn a_switch_off_in_the_middle_of_a_work_is_not_an_incident_later() {
    let d = Dir::new("switch");
    let r = recorder(&d, "s1", 5000, 0);
    let w = r.begin(load());
    r.set_on(false);
    r.set_on(true);
    drop(w);
    drop(r.begin(load()));
    until("the end of the second work", || text(&d).contains("\"t\":\"done\""));
    assert!(runs(&all(&d))[0].active.is_empty(), "{}", text(&d));
}

#[test]
fn a_normal_stop_and_a_finished_work_are_not_an_incident() {
    let d = Dir::new("normal");
    let r = recorder(&d, "s1", 30, 0);
    let w = r.begin(load());
    r.end();
    drop(w);
    let v = runs(&all(&d));
    assert_eq!((v.len(), v[0].ended), (1, true));
    let now = Boot { at: 99_000, id: String::new() };
    assert!(cut(&v, &now, &|_| false, &[]).is_empty(), "the program said that it was stopping");
    // stopped without an end mark, but no model was working
    let e = Dir::new("idle");
    let r = recorder(&e, "s2", 30, 0);
    drop(r.begin(load()));
    until("the end of the work", || text(&e).contains("\"t\":\"done\""));
    assert!(cut(&runs(&all(&e)), &now, &|_| false, &[]).is_empty());
}

#[test]
fn the_ring_stays_small_and_a_new_file_says_again_what_runs() {
    let d = Dir::new("ring");
    // each reading is a few KB (the text of a value is cut at 120 characters only by `text_of`), so the files turn quickly
    let r = recorder(&d, "s1", 1, 30_000);
    let w = r.begin(load());
    until("the ring turned", || files(&d.0).last().is_some_and(|f| f.0 > FILES as u64 + 1));
    drop(w);
    r.end();
    let f = files(&d.0);
    assert!(f.len() <= FILES, "{} files", f.len());
    let bytes: u64 = f.iter().map(|(_, p)| std::fs::metadata(p).unwrap().len()).sum();
    assert!(bytes <= FILES as u64 * (FILE_BYTES + 40_000), "{bytes} bytes");
    let last = all(&d);
    let v = runs(&last[1..last.len() - 1]);
    assert_eq!((v.len(), v[0].active.len()), (1, 1), "a file from the middle is enough to know what was running");
}

#[test]
fn a_recorder_that_cannot_write_or_is_off_never_stops_the_work() {
    let d = Dir::new("broken");
    let file = d.0.join("not-a-folder");
    std::fs::write(&file, b"x").unwrap();
    let r = Recorder::open(file.clone(), head("s", 1), true, Duration::from_millis(20), Box::new(|_| Table::new(&KEYS)));
    let t0 = std::time::Instant::now();
    for s in STAGES {
        let w = r.begin(Start { stage: s, ..load() });
        w.stage("answer");
    }
    r.end();
    assert!(t0.elapsed() < Duration::from_secs(10), "{:?}", t0.elapsed());
    assert_eq!(std::fs::read(&file).unwrap(), b"x");

    let e = Dir::new("off");
    let r = recorder(&e, "s", 20, 0);
    r.set_on(false);
    assert!(r.begin(load()).is_none());
    r.set_on(true);
    let w = r.begin(load());
    until("a reading after it was switched on again", || text(&e).contains("\"t\":\"read\""));
    r.set_on(false);
    until("the end mark", || text(&e).contains("\"t\":\"end\""));
    let n = text(&e).len();
    std::thread::sleep(Duration::from_millis(120));
    assert_eq!(text(&e).len(), n, "switched off in the middle of a work: no more readings");
    drop(w);
    Work::none().stage("answer");
}

#[tokio::test]
async fn the_async_mark_waits_too_and_the_next_stage_does_not() {
    let d = Dir::new("async");
    let r = recorder(&d, "s1", 5000, 0);
    let w = r.begin_wait(Start { stage: "prompt", ..load() }).await;
    assert!(text(&d).contains("\"stage\":\"prompt\""));
    w.stage("answer");
    until("the next stage", || text(&d).contains("\"stage\":\"answer\""));
    assert_eq!(runs(&all(&d))[0].active.values().next().unwrap()["stage"], "answer");
    assert_eq!(hold_of("prompt:200"), Some(("prompt".into(), Duration::from_millis(200))));
    assert_eq!((hold_of("prompt:0"), hold_of("nothing:5"), hold_of("5")), (None, None, None));
}

// ------------------------------------------------------------------------------------------------ after a stop

/// A ring as a stop leaves it: a work in its prompt, two readings, no end mark, then what a disk can leave after a power cut.
fn cut_ring(d: &Dir, session: &str, boot: u64, boot_id: &str, last: u64) {
    let l = [
        json!({ "t": "head", "v": 1, "session": session, "pid": 4242, "boot": boot, "boot_id": boot_id, "at": last - 60, "app": "0.9.9" }),
        json!({ "t": "work", "id": 1, "at": last - 60, "stage": "load", "engine": "own", "model": "qwen2.5-0.5b", "mb": 400, "threads": 2, "gpu": false }),
        json!({ "t": "read", "at": last - 60, "v": { "mem_free_mb": 9000 } }),
        json!({ "t": "done", "id": 1, "at": last - 40 }),
        json!({ "t": "work", "id": 2, "at": last - 30, "stage": "prompt", "engine": "own", "model": "qwen2.5-0.5b", "mb": 400, "threads": 2, "gpu": false }),
        json!({ "t": "read", "at": last - 29, "v": { "mem_free_mb": 700, "temp_c": 91 } }),
        json!({ "t": "read", "at": last, "v": { "mem_free_mb": 300, "temp_c": 97, "heat": "critical", "extra": "no" } }),
    ];
    let mut b: Vec<u8> = l.iter().flat_map(|v| format!("{v}\n").into_bytes()).collect();
    b.extend(b"{\"t\":\"read\",\"at\":99");
    b.extend([0u8; 700]);
    b.extend([0xff, 0xfe, b'\n']);
    std::fs::write(d.0.join("flight-00000007.jsonl"), b).unwrap();
}

#[test]
fn restarted_and_killed_are_told_apart() {
    let b = |at: u64, id: &str| Boot { at, id: id.into() };
    assert_eq!(kind(&b(1000, ""), &b(1003, "")), "killed", "the clock was corrected a little: the same start");
    assert_eq!(kind(&b(1000, ""), &b(5000, "")), "restarted");
    assert_eq!(kind(&b(1000, "aa"), &b(5000, "aa")), "killed", "the id decides where there is one");
    assert_eq!(kind(&b(1000, "aa"), &b(1000, "bb")), "restarted");
}

#[test]
fn the_next_start_tells_what_was_running_once() {
    let d = Dir::new("cut");
    cut_ring(&d, "deadbeef", 1000, "", 50_000);
    let now = Boot { at: 60_000, id: String::new() };
    let mut s = Store::open(&d.0);
    assert!(s.look(&d.0, &now, &|_| true), "after a restart the number of the process means nothing");
    let i = s.open_one().unwrap().clone();
    assert_eq!((i["kind"].as_str(), i["at"].as_u64(), i["readings"].as_u64()), (Some("restarted"), Some(50_000), Some(2)));
    assert_eq!(i["work"], json!([{ "stage": "prompt", "engine": "own", "model": "qwen2.5-0.5b", "mb": 400, "threads": 2, "gpu": false, "secs": 30 }]));
    assert_eq!(i["read"], json!({ "mem_free_mb": 300, "temp_c": 97, "heat": "critical" }), "known keys only");
    assert_eq!(i["first"]["mem_free_mb"], 700, "the first reading of the work that was cut, not of an older one");
    // the next starts: not found again, still shown, until it is dismissed
    let mut s = Store::open(&d.0);
    assert!(!s.look(&d.0, &now, &|_| false));
    assert!(s.open_one().is_some());
    s.dismiss();
    assert!(Store::open(&d.0).open_one().is_none(), "dismissed for good");
    assert!(Store::open(&d.0).last().is_some(), "and still there for a report");

    let k = Dir::new("killed");
    cut_ring(&k, "cafe", 1000, "", 50_000);
    let same = Boot { at: 1001, id: String::new() };
    let mut s = Store::open(&k.0);
    assert!(!s.look(&k.0, &same, &|_| true), "another copy of the program is at work");
    assert!(s.look(&k.0, &same, &|_| false));
    assert_eq!(s.open_one().unwrap()["kind"], "killed");
}

#[test]
fn the_system_confirms_only_what_it_recorded() {
    let i = json!({ "kind": "restarted", "at": 50_000, "work": [], "read": {} });
    let log = |n: f64, times: &[u64]| Log { shutdowns: Val::Num(n), disk: Val::No(NOT_HERE), times: times.to_vec() };
    assert_eq!(confirmed(&i, Some(&log(1.0, &[50_300]))), Some(true));
    assert_eq!(confirmed(&i, Some(&log(1.0, &[40_000]))), Some(false));
    assert_eq!(confirmed(&i, Some(&log(0.0, &[]))), Some(false));
    assert_eq!(confirmed(&i, Some(&log(2.0, &[]))), None, "a number without times (macOS) confirms nothing");
    assert_eq!(confirmed(&i, Some(&Log::empty(NOT_REPORTED))), None);
    assert_eq!(confirmed(&i, None), None);
    assert_eq!(confirmed(&json!({ "kind": "killed", "at": 1 }), Some(&log(1.0, &[2]))), None);
}

// ------------------------------------------------------------------------------------------------ what never leaves the computer

#[test]
fn the_recorder_and_the_report_have_no_file_name_and_no_path() {
    let d = Dir::new("private");
    let file = d.0.join("Contract-of-Maria.gguf");
    std::fs::write(&file, vec![0u8; 3 << 20]).unwrap();
    for s in [crate::config::Settings { model: "Contract-of-Maria.gguf".into(), ..Default::default() }, crate::config::Settings { model_path: file.display().to_string(), ..Default::default() }] {
        let (id, mb) = super::model_facts(&s, &d.0);
        assert_eq!((id.as_str(), mb), ("", 3), "a model that is not in the catalogue has no name");
    }
    let e = &crate::catalog::CATALOG[0];
    assert_eq!(super::model_facts(&crate::config::Settings { model: e.file.into(), ..Default::default() }, &d.0).0, e.id);
    assert_eq!(id_only("/home/x"), "");
    assert_eq!(id_only("a sentence of the person"), "");
    let r = recorder(&d, "s1", 20, 0);
    let w = r.begin(Start { model: "C:\\x\\Contract of Maria.gguf".into(), ..load() });
    until("a reading", || r.seen().readings > 0);
    drop(w);
    r.end();
    assert!(!text(&d).contains("Maria") && !text(&d).contains(&d.0.display().to_string()));
    // a ring somebody edited: only known words reach the page
    let x = Dir::new("edited");
    cut_ring(&x, "beef", 1, "", 50_000);
    let p = x.0.join("flight-00000007.jsonl");
    let s = String::from_utf8_lossy(&std::fs::read(&p).unwrap()).replace("qwen2.5-0.5b", "<b>hello you</b>").replace("\"prompt\"", "\"rm -rf\"");
    std::fs::write(&p, s).unwrap();
    let i = cut(&runs(&all(&x)), &Boot { at: 60_000, id: String::new() }, &|_| false, &[]).remove(0);
    assert_eq!((i["work"][0]["model"].as_str(), i["work"][0]["stage"].as_str()), (Some(""), Some("prompt")));
    assert!(words(&i, Some(true)).iter().any(|l| l.contains("not in the catalogue")));
}

#[test]
fn a_real_reading_of_this_computer_has_every_key_and_no_impossible_value() {
    let mut s = super::reading::Sampler::new(&std::env::temp_dir());
    s.read(false);
    std::thread::sleep(Duration::from_millis(300));
    let t = s.read(false);
    println!("{}", t.json());
    assert_eq!(t.rows().len(), KEYS.len());
    for (k, v) in t.rows() {
        assert_ne!(*v, Val::No(FAILED), "{k}");
        if let Some(n) = v.num() {
            assert!(possible(k, n), "{k} = {n}");
        }
    }
    assert!(t.num("mem_total_mb").is_some() && t.num("cpu_load_pct").is_some());
    let i = super::info::read(&std::env::temp_dir(), Some(&["Card (4096 MB)".to_string()]));
    println!("{}", i.json());
    assert_eq!(i.get("gpu").text(), Some("Card (4096 MB)"));
    let v = super::View { info: i, reading: t, slow: None, incident: None };
    let text = v.text();
    for (k, _) in v.info.rows().iter().chain(v.reading.rows()) {
        assert!(text.contains(&format!("- {}: ", k.replace('_', " "))), "{k} is hidden in the report");
    }
    assert!(!text.contains(&std::env::temp_dir().display().to_string()));
}

// ------------------------------------------------------------------------------------------------ the gentle mode, the routes, the places of the marks

#[test]
fn the_gentle_mode_halves_the_threads_and_rests() {
    assert_eq!((gentle::half(1), gentle::half(4), gentle::half(7)), (1, 2, 4));
    let s = crate::config::Settings { threads: 6, ..Default::default() };
    assert_eq!(gentle::apply_if(false, &s).threads, 6);
    assert!(matches!(gentle::apply_if(false, &s), std::borrow::Cow::Borrowed(_)), "off: nothing is copied");
    assert_eq!(gentle::apply_if(true, &s).threads, 3);
    let auto = crate::config::Settings { threads: 0, ..Default::default() };
    let n = crate::parallel::engine_threads(0);
    assert_eq!(gentle::apply_if(true, &auto).threads as usize, gentle::half(n), "\"all of them\" is halved too");
    let mut r = gentle::Rests::new();
    let t0 = std::time::Instant::now();
    assert!(r.due(t0).is_none() && r.due(t0 + Duration::from_secs(1)).is_none());
    assert!(r.due(t0 + Duration::from_millis(2100)).is_some_and(|d| d < Duration::from_secs(1)));
}

#[tokio::test]
async fn the_routes_answer_the_owner_only() {
    use axum::http::{HeaderMap, StatusCode};
    // the handler of the dismissal needs no state of the program: enough to see who is let in
    assert!(super::api::dismiss(HeaderMap::new()).await.is_ok());
    let mut h = HeaderMap::new();
    h.insert("x-buriti-remote", "1".parse().unwrap()); // what the gate adds to a request of the network
    assert!(crate::lan::from_network(&h));
    let e = super::api::dismiss(h).await.unwrap_err();
    assert_eq!(e.0, StatusCode::FORBIDDEN);
    assert!(e.1.contains("err_hl_owner"), "{}", e.1);
    let api = std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/health/api.rs")).unwrap();
    assert_eq!(api.matches("owner_only(&headers)?;").count(), 5, "one check in each of the five handlers");
}

/// The marks are calls in other files: one that disappears in a merge would only be noticed after the next stop.
#[test]
fn every_kind_of_work_leaves_its_mark() {
    let src = |f: &str| std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src").join(f)).unwrap();
    for (file, marks) in [
        ("idle.rs", &["health::loading(&*self.inner, &settings)", "health::loading(&*self.core.inner, settings)", "health::until_loaded(work", "\"prompt\" } else { \"encoder\" }", "self.mark(\"transcription\")", "self.work.stage(\"answer\")"][..]),
        ("imagegen/api.rs", &["health::begin(\"picture\""][..]),
        ("videogen/api.rs", &["health::begin(\"video\""][..]),
        ("compare/images.rs", &["health::begin(\"picture\""][..]),
        ("compare/video.rs", &["health::begin(\"video\""][..]),
        ("audiogen_api.rs", &["health::begin(\"voice\""][..]),
        ("whisper/mod.rs", &["health::begin_wait(\"transcription\""][..]),
        ("lora_job.rs", &["health::begin(\"training\""][..]),
        ("grpo/api.rs", &["health::begin(\"training\""][..]),
        ("cli/boot.rs", &["health::init(&paths, &settings)", "health::end_at_exit"][..]),
        ("native/mod.rs", &["gentle::apply(s)", "rests.tick()"][..]),
        ("engine/llama_server.rs", &["gentle::apply(s)"][..]),
    ] {
        let s = src(file);
        for m in marks {
            assert!(s.contains(m), "{file} lost {m}");
        }
    }
}
