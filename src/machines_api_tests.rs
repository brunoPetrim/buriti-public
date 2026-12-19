//! The Machines routes of the owner through real HTTP (round a23, items 77 and 79): the owner's router (loopback, session token), two
//! helpers behind the network gate (`stage_service_tests.rs` harness), a synthetic model in the catalog of the tests. The whole life of a
//! split: pair, list, plan (with and without a refusal), start, run the model across the three computers and compare with the whole model,
//! a helper that goes away, stop, forget.
//!
//! Planted bug (`BURITI_PLANT_A23_MACHINES=1`): the owner check of the handlers is skipped (`the_routes_are_for_the_owner_only`).
//! The other rules of the routes are caught by the checks that name them; see DECISION-DRAFT.md for the table.

use std::{sync::atomic::Ordering, time::Duration};

use serde_json::{json, Value};

use super::*;
use crate::{
    native::model::{lora_tests::prompt, stage_tests::fx, Model},
    stage_service::{
        open_count, register_test_model,
        tests::{gate_node, open_the_network, owner_node, sha_of, Node, REAL_TOKEN},
        RAM_MB,
    },
};

async fn own(owner: &Node, method: &str, path: &str, body: Option<Value>, remote: bool) -> (u16, Value) {
    let c = reqwest::Client::builder().no_proxy().timeout(Duration::from_secs(60)).build().unwrap();
    let mut r = c.request(method.parse().unwrap(), format!("http://127.0.0.1:{}{path}", owner.port)).header("X-Buriti-Token", REAL_TOKEN).header("Host", format!("127.0.0.1:{}", owner.port));
    if remote {
        r = r.header("x-buriti-remote", "1"); // what the gate writes on a request that came through the network
    }
    if let Some(b) = body {
        r = r.json(&b);
    }
    let resp = r.send().await.expect("request");
    let code = resp.status().as_u16();
    let text = resp.text().await.unwrap_or_default();
    (code, serde_json::from_str(&text).unwrap_or(Value::String(text)))
}

fn code_in(v: &Value) -> String {
    // the error body is an object `{code, args, en}` (a coded string in older shapes)
    v["code"].as_str().map(String::from).or_else(|| v.as_str().and_then(crate::errcode::code_of)).unwrap_or_default()
}

#[derive(Default)]
struct Checks {
    failed: Vec<String>,
    total: usize,
}

impl Checks {
    fn ok(&mut self, rule: &str, cond: bool, detail: impl std::fmt::Display) {
        self.total += 1;
        if !cond {
            self.failed.push(format!("{rule} ({detail})"));
        }
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn argmax(l: &[f32]) -> u32 {
    l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn machines_through_real_http() {
    let _lock = crate::lan::TEST_LOCK.lock().await;
    tokio::time::timeout(Duration::from_secs(300), body()).await.expect("the machines test took too long");
}

async fn body() {
    let mut c = Checks::default();
    open_the_network();
    let a = gate_node("ma").await;
    let b = gate_node("mb").await;
    let (owner, ostate) = owner_node().await;
    let f = fx("qwen2", 0xa23_70a1);
    register_test_model("syn", f.full.clone(), &sha_of(&f.full));
    let m = Model::load_with(&f.full, true).unwrap();

    // ---- the routes are for the owner only (a request that came through the network gate carries its header)
    for (method, path) in [("GET", "/api/machines/devices"), ("POST", "/api/machines/pair"), ("POST", "/api/machines/plan"), ("POST", "/api/machines/start"), ("POST", "/api/machines/stop"), ("GET", "/api/machines/status")] {
        let (code, v) = own(&owner, method, path, if method == "POST" { Some(json!({ "model": "syn", "host": "127.0.0.1", "pin": "1", "device_id": "x" })) } else { None }, true).await;
        c.ok(&format!("owner only: {method} {path} from the network is refused"), code == 403 && code_in(&v) == "err_machines_owner", format!("{code} {v}"));
    }

    // ---- devices and pairing
    let (code, v) = own(&owner, "GET", "/api/machines/devices", None, false).await;
    c.ok("devices: this computer, no helper yet", code == 200 && v["this"]["device_id"] == "self" && v["helpers"].as_array().map(|h| h.is_empty()).unwrap_or(false) && v["network_on"] == true && v["this"]["ram_total_mb"].as_u64().unwrap_or(0) > 0, &v);
    c.ok("devices: the answer carries the catalog id of the current model (or null) and the context, for the page", v.get("model").is_some() && v["ctx"].is_number(), &v);
    let pair = |host: &str, port: u16, pin: &str, name: &str| json!({ "host": host, "port": port, "pin": pin, "name": name });
    let (code, v) = own(&owner, "POST", "/api/machines/pair", Some(pair("127.0.0.1", a.port, "000000", "Laptop A")), false).await;
    c.ok("pair: a wrong PIN is refused and says so", code == 502 && code_in(&v) == "err_linktest_pin", format!("{code} {v}"));
    let (code, v) = own(&owner, "POST", "/api/machines/pair", Some(pair("8.8.8.8", 8421, "123456", "x")), false).await;
    c.ok("pair: a public address is refused", code == 400 && code_in(&v) == "err_linktest_addr", format!("{code} {v}"));
    let (code, v) = own(&owner, "POST", "/api/machines/pair", Some(pair("127.0.0.1", a.port, "  ", "x")), false).await;
    c.ok("pair: an empty PIN is refused", code == 400, format!("{code} {v}"));
    let (code, va) = own(&owner, "POST", "/api/machines/pair", Some(pair("127.0.0.1", a.port, crate::stage_service::tests::PIN, "Laptop A")), false).await;
    c.ok("pair: the right PIN gives a device without a token", code == 200 && va["name"] == "Laptop A" && va["device_id"].as_str().map(|s| s.len() == 24).unwrap_or(false) && !va.to_string().contains("token"), format!("{code} {va}"));
    let (_, vb) = own(&owner, "POST", "/api/machines/pair", Some(pair("127.0.0.1", b.port, crate::stage_service::tests::PIN, "Laptop B")), false).await;
    let (id_a, id_b) = (va["device_id"].as_str().unwrap_or("").to_string(), vb["device_id"].as_str().unwrap_or("").to_string());
    let (_, v) = own(&owner, "GET", "/api/machines/devices", None, false).await;
    let hs = v["helpers"].as_array().cloned().unwrap_or_default();
    c.ok("devices: both helpers online with a round trip and their memory", hs.len() == 2 && hs.iter().all(|h| h["online"] == true && h["rtt_ms"].is_number() && h["ram_total_mb"].as_u64().unwrap_or(0) > 0 && h["error"].is_null()), &v);
    c.ok("devices: nothing secret in the list", !v.to_string().contains(REAL_TOKEN), "");
    c.ok("devices: the devices paired TO this computer are listed too (the two pairings made by this test)", v["clients"].as_array().map(|x| x.len() >= 2).unwrap_or(false), &v["clients"]);

    // ---- the plan
    let req = |helpers: Vec<Value>| json!({ "model": "syn", "ctx": 128, "helpers": helpers });
    let (code, v) = own(&owner, "POST", "/api/machines/plan", Some(json!({ "model": "no-such-model", "helpers": [] })), false).await;
    c.ok("plan: a model this computer does not have", code == 404 && code_in(&v) == "err_machines_model", format!("{code} {v}"));
    let (code, v) = own(&owner, "POST", "/api/machines/plan", Some(req(vec![json!({ "device_id": "nope" })])), false).await;
    c.ok("plan: a helper that is not in the list", code == 404 && code_in(&v) == "err_machines_unknown", format!("{code} {v}"));
    let (code, v) = own(&owner, "POST", "/api/machines/plan", Some(req(vec![json!({ "device_id": id_a }), json!({ "device_id": id_a })])), false).await;
    c.ok("plan: the same helper twice", code == 400 && code_in(&v) == "err_machines_dup", format!("{code} {v}"));
    let (code, v) = own(&owner, "POST", "/api/machines/plan", Some(req(vec![json!({ "device_id": id_a }), json!({ "device_id": id_b })])), false).await;
    let stages = v["plan"]["stages"].as_array().cloned().unwrap_or_default();
    c.ok("plan: a model that fits one computer is not split (the fewest machines)", code == 200 && v["ok"] == true && stages.len() == 1 && stages[0]["device_id"] == "self" && stages[0]["layer_end"] == 5 && v["plan"]["left_out"].as_array().map(|x| x.len() == 2).unwrap_or(false), &v);
    c.ok("plan: it says there is no speed-up and that the speeds are estimates", v["plan"]["no_speedup"] == true && v["speed_source"] == "estimate" && v["plan"]["decode_tps"].as_f64().unwrap_or(0.0) > 0.0, &v);
    c.ok("plan: the devices show the measured link", v["devices"].as_array().map(|d| d.len() == 3 && d[1]["rtt_ms"].is_number() && d[1]["mbit"].as_f64().unwrap_or(0.0) > 0.0).unwrap_or(false), &v["devices"]);
    let (_, v) = own(&owner, "POST", "/api/machines/plan", Some(json!({ "model": "syn", "ctx": 128, "helpers": [{ "device_id": id_a, "tokens_per_s": 7.5 }] })), false).await;
    c.ok("plan: a speed given by the caller is used and said", v["speed_source"] == "given" && v["devices"][1]["tokens_per_s"] == 7.5, &v);
    RAM_MB.store(700, Ordering::SeqCst);
    let (code, v) = own(&owner, "POST", "/api/machines/plan", Some(req(vec![json!({ "device_id": id_a })])), false).await;
    RAM_MB.store(0, Ordering::SeqCst);
    c.ok("plan: a model that fits nowhere is refused with a code and the numbers", code == 200 && v["ok"] == false && v["refusal"]["code"] == "err_pipe_nofit" && v["refusal"]["message"].as_str().map(|s| s.contains("does not fit")).unwrap_or(false), &v);

    // ---- start: the engine must be the built-in one, then the stages open in the background
    ostate.settings.write().await.engine_kind = "llama".into();
    let (code, v) = own(&owner, "POST", "/api/machines/start", Some(req(vec![json!({ "device_id": id_a })])), false).await;
    c.ok("start: refused when the engine is not the built-in one", code == 409 && code_in(&v) == "err_machines_engine", format!("{code} {v}"));
    ostate.settings.write().await.engine_kind = "native".into();
    FORCE_EVEN_SPLIT.store(true, Ordering::SeqCst);
    let mut body_ = req(vec![json!({ "device_id": id_a }), json!({ "device_id": id_b })]);
    body_["call_timeout_secs"] = json!(2);
    let (_, v) = own(&owner, "POST", "/api/machines/plan", Some(body_.clone()), false).await;
    let ranges: Vec<(u64, u64)> = v["plan"]["stages"].as_array().cloned().unwrap_or_default().iter().map(|s| (s["layer_start"].as_u64().unwrap_or(99), s["layer_end"].as_u64().unwrap_or(99))).collect();
    c.ok("plan: cut over three computers (forced by the test)", ranges == vec![(0, 1), (1, 2), (2, 5)] && v["plan"]["stages"][1]["device_id"] == json!(id_a) && v["plan"]["stages"][2]["device_id"] == json!(id_b), &v["plan"]);
    let (code, v) = own(&owner, "POST", "/api/machines/start", Some(body_), false).await;
    c.ok("start: answers at once with the plan", code == 200 && v["ok"] == true && v["state"] == "starting", format!("{code} {v}"));
    let mut state = Value::Null;
    for _ in 0..600 {
        let (_, s) = own(&owner, "GET", "/api/machines/status", None, false).await;
        if s["state"] == "ready" || s["state"] == "error" {
            state = s;
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    c.ok("status: ready, with the plan and every stage healthy", state["state"] == "ready" && state["stage_health"].as_array().map(|h| h.len() == 3 && h.iter().all(|x| x["ok"] == true)).unwrap_or(false) && state["tps_estimate"].is_number(), &state);
    c.ok("start: each helper holds one session", open_count() == 2, open_count());
    FORCE_EVEN_SPLIT.store(false, Ordering::SeqCst);

    // ---- the model runs across the three computers and gives the whole model's logits (the chat of the engine does the same loop)
    let split = pipeline_run::active();
    c.ok("start: the split is the active one", split.is_some(), "");
    let Some(split) = split else { panic!("no active split: {state}") };
    let toks = prompt();
    let want_pref = {
        let mut s = m.new_session_kv(256, false) /* the plan clamps the context to 256 at least */;
        m.forward_batch(&mut s, &toks[..32], 0, false);
        m.forward_batch(&mut s, &toks[32..], 32, true);
        s
    };
    let (split2, got) = {
        let sp = split.clone();
        let t = toks.clone();
        tokio::task::spawn_blocking(move || {
            let r = sp.pipe.lock().unwrap().prefill(&t).map(|l| bits(&l));
            (sp, r)
        })
        .await
        .unwrap()
    };
    c.ok("run: the prefill across three computers equals the whole model, bit for bit", got.as_ref().map(|g| *g == bits(&want_pref.logits)).unwrap_or(false), format!("{:?}", got.as_ref().err()));
    let mut ws = want_pref;
    let mut ok_all = true;
    let mut last_logits = ws.logits.clone();
    for step in 0..6usize {
        let next = argmax(&last_logits);
        m.forward_batch(&mut ws, &[next], 37 + step, true);
        last_logits = ws.logits.clone();
        let sp = split2.clone();
        let r = tokio::task::spawn_blocking(move || sp.pipe.lock().unwrap().decode(next).map(|l| bits(&l))).await.unwrap();
        ok_all &= r.map(|g| g == bits(&last_logits)).unwrap_or(false);
    }
    c.ok("run: six decoded tokens across three computers equal the whole model's, bit for bit", ok_all, "");

    // ---- a helper goes away: the health says which, and the next token ends with an error that names it
    b.down.store(true, Ordering::SeqCst);
    let (_, s) = own(&owner, "GET", "/api/machines/status", None, false).await;
    let h = s["stage_health"].as_array().cloned().unwrap_or_default();
    c.ok("status: the helper that is off is shown as not ok, the others stay ok", h.len() == 3 && h[0]["ok"] == true && h[1]["ok"] == true && h[2]["ok"] == false && h[2]["name"] == "Laptop B", &s["stage_health"]);
    let next = argmax(&last_logits);
    let sp = split2.clone();
    let r = tokio::task::spawn_blocking(move || sp.pipe.lock().unwrap().decode(next)).await.unwrap();
    let msg = r.as_ref().err().map(|e| crate::errcode::english(&e.message())).unwrap_or_default();
    c.ok("run: the answer stops with an error that names Laptop B", r.is_err() && msg.contains("Laptop B"), &msg);
    b.down.store(false, Ordering::SeqCst);

    // ---- stop: the stages are closed and the helpers give the memory back
    let (code, v) = own(&owner, "POST", "/api/machines/stop", None, false).await;
    c.ok("stop: it was running", code == 200 && v["was_running"] == true, &v);
    c.ok("stop: no active split and no session left on the helpers", pipeline_run::active().is_none() && open_count() == 0, open_count());
    let (_, s) = own(&owner, "GET", "/api/machines/status", None, false).await;
    c.ok("status: stopped, nothing to show", s["state"] == "stopped" && s["stage_health"].as_array().map(|x| x.is_empty()).unwrap_or(false), &s);
    let (_, v) = own(&owner, "POST", "/api/machines/stop", None, false).await;
    c.ok("stop: twice is harmless", v["was_running"] == false, &v);

    // ---- forget
    let (_, v) = own(&owner, "POST", "/api/machines/forget", Some(json!({ "device_id": id_a })), false).await;
    c.ok("forget: the helper leaves the list", v["removed"] == true, &v);
    let (_, v) = own(&owner, "GET", "/api/machines/devices", None, false).await;
    c.ok("forget: one helper left", v["helpers"].as_array().map(|x| x.len() == 1 && x[0]["device_id"] == json!(id_b)).unwrap_or(false), &v["helpers"]);
    let (_, v) = own(&owner, "POST", "/api/machines/forget", Some(json!({ "device_id": "nope" })), false).await;
    c.ok("forget: an unknown one removes nothing", v["removed"] == false, &v);

    crate::lan::disable_now();
    crate::lan::TEST_LOOPBACK_PEER.store(false, Ordering::SeqCst);
    helpers().clear();
    drop(owner);
    assert!(c.failed.is_empty(), "{} of {} checks failed:\n{}", c.failed.len(), c.total, c.failed.join("\n"));
}

#[test]
fn the_pure_parts_of_the_plan_routes() {
    // every refusal of the planner has its own code, and a code is never empty
    let all = [Refusal::InvalidInput, Refusal::NoFit, Refusal::Context, Refusal::LinkTooSlow, Refusal::TooSlow];
    let codes: std::collections::HashSet<&str> = all.iter().map(refusal_code).collect();
    assert_eq!(codes.len(), all.len());
    assert!(codes.iter().all(|c| c.starts_with("err_pipe_")));
    // the speed estimate: more threads help up to four, never beyond; a bigger model is slower; always positive and finite
    let one = estimate_tps(1, 4_000_000_000);
    let four = estimate_tps(4, 4_000_000_000);
    let sixteen = estimate_tps(16, 4_000_000_000);
    assert!(four > one && (sixteen - four).abs() < 1e-9);
    assert!(estimate_tps(4, 8_000_000_000) < four);
    assert!(estimate_tps(1, 0).is_finite() && estimate_tps(1, u64::MAX) > 0.0);
    // the composed link of two helpers behind this computer: the round trips are added, the throughput is the smaller one
    let (prtt, pmbit, rtt, mbit) = (3.0f64, 800.0f64, 5.0f64, 90.0f64);
    let l = Link { rtt_ms: prtt + rtt, mbit: pmbit.min(mbit) };
    assert_eq!((l.rtt_ms, l.mbit), (8.0, 90.0));
}
