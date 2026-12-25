//! Round a54 (security review NET-10 and NET-15): the lock of ONE address with a back-off, and the idle expiry of a paired device.
//! Planted defects (`BURITI_PLANT_A54_SEC=<n>`): 11 no per-address lock, 12 no back-off, 13 sessions never expire, 14 use does not renew a session.

use super::*;

fn on() -> Inner {
    Inner { on: true, pin: "123456".into(), sessions: VecDeque::new(), ips: vec![], tasks: vec![], fails: 0, locks: 0, locked_until: None, ip_tries: Vec::new() }
}

#[test]
fn one_address_is_locked_with_a_back_off() {
    let t0 = Instant::now();
    let mut l = on();
    let mut now = t0;
    let a = "192.168.1.50";
    for round in 1..=4u32 {
        for _ in 0..LOCK_AFTER {
            l.pair("abcdef", now, "", a);
        }
        if round < 4 {
            now += LOCK_FOR + Duration::from_secs(1);
        }
    }
    // the fourth lock of the same address lasts twice as long (60 s): after 31 s the global lock is over but this address is still locked
    now += LOCK_FOR + Duration::from_secs(1);
    let pin = l.pin.clone();
    assert_eq!(l.pair(&pin, now, "", a), Pair::Locked, "the address that kept guessing stays locked, even with the right PIN");
    // another address is not affected by it
    assert!(matches!(l.pair(&pin, now, "", "192.168.1.51"), Pair::Ok(_)), "a different address pairs normally");
    // and the lock does end
    now += LOCK_FOR + Duration::from_secs(1);
    assert!(matches!(l.pair(&pin, now, "", a), Pair::Ok(_)), "after the back-off the address may try again");
}

#[test]
fn the_per_address_state_is_small_and_forgotten_on_success() {
    let t0 = Instant::now();
    let mut l = on();
    for i in 0..(MAX_IP_TRIES + 10) {
        l.pair("abcdef", t0, "", &format!("10.0.{}.{}", i / 250, i % 250));
        l.fails = 0; // the global counter would lock everybody before the table is tested
        l.locks = 0;
        l.locked_until = None;
    }
    assert!(l.ip_tries.len() <= MAX_IP_TRIES, "the table is bounded, got {}", l.ip_tries.len());
    let mut l = on();
    l.pair("abcdef", t0, "", "192.168.1.60");
    assert_eq!(l.ip_tries.len(), 1);
    assert!(matches!(l.pair("123456", t0, "", "192.168.1.60"), Pair::Ok(_)));
    assert!(l.ip_tries.is_empty(), "a right PIN clears the record of that address");
}

#[test]
fn a_device_that_is_silent_for_a_day_is_forgotten() {
    let t0 = Instant::now();
    let mut l = on();
    let Pair::Ok(tok) = l.pair("123456", t0, "", "192.168.1.9") else { panic!("right PIN refused") };
    let h = |n: u64| Duration::from_secs(n * 3600);
    assert!(l.session_ok_at(&tok, t0 + h(23)), "23 hours of silence is still fine");
    assert!(l.session_ok_at(&tok, t0 + h(23) + h(23)), "a request renews the session: 23 hours after the last one");
    assert!(!l.session_ok_at(&tok, t0 + h(23) + h(23) + h(25)), "25 hours of silence ends it");
    assert!(l.sessions.is_empty(), "an expired session is removed from the list");
    assert!(!l.session_ok_at("", t0), "an empty token is never valid");
}
