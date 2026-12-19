//! A small D-Bus wire protocol (client side), std only, for the Linux tray (`tray_linux.rs`, round a25).
//!
//! No crate and no system library (no libdbus, no GTK): the marshalling of the types the tray needs (`y b i u s o g v a ( ) { }`),
//! the message header, a decoder for what the bus sends back, the `EXTERNAL` authentication line and the parser of a bus address.
//! Little endian only (what every Linux bus sends to a little-endian client; a big-endian message is refused with an error).
//!
//! This file compiles and is TESTED on every platform (the tests compare with byte strings derived by hand from the D-Bus
//! specification); only the socket code of `tray_linux.rs` is Linux only.
#![allow(dead_code)]

/// A planted test bug (`BURITI_PLANT_A25_TRAYLINUX=<n>`, only under cfg(test), never in the program).
/// 1 = one padding byte too few before an 8-aligned value, 2 = big-endian flag in the header, 3 = no NUL after a string,
/// 4 = body length one too big.
#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A25_TRAYLINUX").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

pub const METHOD_CALL: u8 = 1;
pub const METHOD_RETURN: u8 = 2;
pub const ERROR: u8 = 3;
pub const SIGNAL: u8 = 4;
/// Header flag: the caller does not want a reply.
pub const FLAG_NO_REPLY: u8 = 1;

const MAX_BODY: usize = 128 * 1024 * 1024;
const MAX_FIELDS: usize = 64 * 1024 * 1024;

/// A value with its D-Bus type.
#[derive(Clone, Debug, PartialEq)]
pub enum Val {
    Byte(u8),
    Bool(bool),
    I32(i32),
    U32(u32),
    Str(String),
    Path(String),
    Sig(String),
    Variant(Box<Val>),
    /// The signature of one element, and the elements (the signature is needed when the array is empty).
    Array(String, Vec<Val>),
    Struct(Vec<Val>),
    /// A dictionary entry `{kv}`; only valid as an array element.
    Dict(Box<Val>, Box<Val>),
}

impl Val {
    pub fn s(x: &str) -> Val {
        Val::Str(x.to_string())
    }

    pub fn variant(v: Val) -> Val {
        Val::Variant(Box::new(v))
    }

    /// The signature of the value.
    pub fn sig(&self) -> String {
        match self {
            Val::Byte(_) => "y".into(),
            Val::Bool(_) => "b".into(),
            Val::I32(_) => "i".into(),
            Val::U32(_) => "u".into(),
            Val::Str(_) => "s".into(),
            Val::Path(_) => "o".into(),
            Val::Sig(_) => "g".into(),
            Val::Variant(_) => "v".into(),
            Val::Array(e, _) => format!("a{e}"),
            Val::Struct(f) => format!("({})", f.iter().map(|v| v.sig()).collect::<String>()),
            Val::Dict(k, v) => format!("{{{}{}}}", k.sig(), v.sig()),
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Val::Str(s) | Val::Path(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_i32(&self) -> Option<i32> {
        match self {
            Val::I32(i) => Some(*i),
            _ => None,
        }
    }
}

/// The alignment of a type from its first signature character.
fn align_of(c: u8) -> usize {
    match c {
        b'b' | b'i' | b'u' | b's' | b'o' | b'a' => 4,
        b'(' | b'{' | b'x' | b't' | b'd' => 8,
        _ => 1, // y, g, v
    }
}

/// The length of the first complete type of a signature.
pub fn type_len(sig: &[u8]) -> Result<usize, String> {
    let c = *sig.first().ok_or("empty signature")?;
    match c {
        b'y' | b'b' | b'i' | b'u' | b's' | b'o' | b'g' | b'v' => Ok(1),
        b'a' => Ok(1 + type_len(&sig[1..])?),
        b'(' => {
            let mut i = 1;
            loop {
                match sig.get(i) {
                    None => return Err("unterminated struct signature".into()),
                    Some(b')') => return Ok(i + 1),
                    Some(_) => i += type_len(&sig[i..])?,
                }
            }
        }
        b'{' => {
            let k = type_len(&sig[1..])?;
            let v = type_len(&sig[1 + k..])?;
            if sig.get(1 + k + v) != Some(&b'}') {
                return Err("unterminated dict entry signature".into());
            }
            Ok(k + v + 2)
        }
        other => Err(format!("unsupported type code {:?}", other as char)),
    }
}

// ------------------------------------------------------------------------------------------------ writing

pub struct Writer {
    pub buf: Vec<u8>,
}

impl Writer {
    pub fn new() -> Writer {
        Writer { buf: Vec::new() }
    }

    pub fn align(&mut self, n: usize) {
        let mut pad = (n - self.buf.len() % n) % n;
        if plant(1) && n == 8 && pad > 0 {
            pad -= 1;
        }
        self.buf.extend(std::iter::repeat(0u8).take(pad));
    }

    fn u32(&mut self, v: u32) {
        self.align(4);
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn string(&mut self, s: &str) {
        self.u32(s.len() as u32);
        self.buf.extend_from_slice(s.as_bytes());
        if !plant(3) {
            self.buf.push(0);
        }
    }

    fn sig(&mut self, s: &str) {
        self.buf.push(s.len() as u8);
        self.buf.extend_from_slice(s.as_bytes());
        self.buf.push(0);
    }

    pub fn val(&mut self, v: &Val) {
        match v {
            Val::Byte(b) => self.buf.push(*b),
            Val::Bool(b) => self.u32(*b as u32),
            Val::I32(i) => {
                self.align(4);
                self.buf.extend_from_slice(&i.to_le_bytes());
            }
            Val::U32(u) => self.u32(*u),
            Val::Str(s) | Val::Path(s) => self.string(s),
            Val::Sig(s) => self.sig(s),
            Val::Variant(inner) => {
                self.sig(&inner.sig());
                self.val(inner);
            }
            Val::Array(esig, items) => {
                self.align(4);
                let len_at = self.buf.len();
                self.buf.extend_from_slice(&[0u8; 4]);
                // the elements start at their own alignment even when there are none; the length does not count that padding
                self.align(align_of(esig.as_bytes().first().copied().unwrap_or(b'y')));
                let start = self.buf.len();
                for it in items {
                    self.val(it);
                }
                let n = (self.buf.len() - start) as u32;
                self.buf[len_at..len_at + 4].copy_from_slice(&n.to_le_bytes());
            }
            Val::Struct(fields) => {
                self.align(8);
                for f in fields {
                    self.val(f);
                }
            }
            Val::Dict(k, val) => {
                self.align(8);
                self.val(k);
                self.val(val);
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ reading

pub struct Reader<'a> {
    buf: &'a [u8],
    pub pos: usize,
}

impl<'a> Reader<'a> {
    pub fn new(buf: &'a [u8], pos: usize) -> Reader<'a> {
        Reader { buf, pos }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).ok_or("length overflow")?;
        if end > self.buf.len() {
            return Err("message is shorter than its own lengths say".into());
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn align(&mut self, n: usize) -> Result<(), String> {
        let pad = (n - self.pos % n) % n;
        if self.take(pad)?.iter().any(|b| *b != 0) {
            return Err("padding is not zero".into());
        }
        Ok(())
    }

    fn u32(&mut self) -> Result<u32, String> {
        self.align(4)?;
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn string(&mut self) -> Result<String, String> {
        let n = self.u32()? as usize;
        let b = self.take(n)?;
        if self.take(1)?[0] != 0 {
            return Err("string without a NUL terminator".into());
        }
        String::from_utf8(b.to_vec()).map_err(|_| "string is not UTF-8".to_string())
    }

    fn sig(&mut self) -> Result<String, String> {
        let n = self.take(1)?[0] as usize;
        let b = self.take(n)?;
        if self.take(1)?[0] != 0 {
            return Err("signature without a NUL terminator".into());
        }
        String::from_utf8(b.to_vec()).map_err(|_| "signature is not UTF-8".to_string())
    }

    /// Reads the first type of `sig`; returns the value and how many signature bytes it used.
    pub fn val(&mut self, sig: &[u8]) -> Result<(Val, usize), String> {
        let c = *sig.first().ok_or("empty signature")?;
        match c {
            b'y' => Ok((Val::Byte(self.take(1)?[0]), 1)),
            b'b' => {
                let v = self.u32()?;
                if v > 1 {
                    return Err("boolean is neither 0 nor 1".into());
                }
                Ok((Val::Bool(v == 1), 1))
            }
            b'i' => {
                self.align(4)?;
                let b = self.take(4)?;
                Ok((Val::I32(i32::from_le_bytes([b[0], b[1], b[2], b[3]])), 1))
            }
            b'u' => Ok((Val::U32(self.u32()?), 1)),
            b's' => Ok((Val::Str(self.string()?), 1)),
            b'o' => Ok((Val::Path(self.string()?), 1)),
            b'g' => Ok((Val::Sig(self.sig()?), 1)),
            b'v' => {
                let s = self.sig()?;
                let (v, n) = self.val(s.as_bytes())?;
                if n != s.len() {
                    return Err("variant signature is not a single type".into());
                }
                Ok((Val::Variant(Box::new(v)), 1))
            }
            b'a' => {
                let elen = type_len(&sig[1..])?;
                let esig = &sig[1..1 + elen];
                let len = self.u32()? as usize;
                self.align(align_of(esig[0]))?;
                let end = self.pos.checked_add(len).ok_or("length overflow")?;
                if end > self.buf.len() {
                    return Err("array is longer than the message".into());
                }
                let mut items = Vec::new();
                while self.pos < end {
                    items.push(self.val(esig)?.0);
                }
                if self.pos != end {
                    return Err("array elements overrun the array length".into());
                }
                Ok((Val::Array(String::from_utf8_lossy(esig).into_owned(), items), 1 + elen))
            }
            b'(' => {
                self.align(8)?;
                let mut i = 1;
                let mut fields = Vec::new();
                loop {
                    match sig.get(i) {
                        None => return Err("unterminated struct signature".into()),
                        Some(b')') => break,
                        Some(_) => {
                            let (v, n) = self.val(&sig[i..])?;
                            fields.push(v);
                            i += n;
                        }
                    }
                }
                Ok((Val::Struct(fields), i + 1))
            }
            b'{' => {
                self.align(8)?;
                let (k, n1) = self.val(&sig[1..])?;
                let (v, n2) = self.val(&sig[1 + n1..])?;
                if sig.get(1 + n1 + n2) != Some(&b'}') {
                    return Err("unterminated dict entry signature".into());
                }
                Ok((Val::Dict(Box::new(k), Box::new(v)), n1 + n2 + 2))
            }
            other => Err(format!("unsupported type code {:?}", other as char)),
        }
    }
}

// ------------------------------------------------------------------------------------------------ messages

/// A decoded or to-be-encoded message.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Message {
    pub mtype: u8,
    pub flags: u8,
    pub serial: u32,
    pub path: Option<String>,
    pub iface: Option<String>,
    pub member: Option<String>,
    pub error_name: Option<String>,
    pub reply_serial: Option<u32>,
    pub dest: Option<String>,
    pub sender: Option<String>,
    pub signature: String,
    pub body: Vec<u8>,
}

fn field(code: u8, v: Val) -> Val {
    Val::Struct(vec![Val::Byte(code), Val::Variant(Box::new(v))])
}

impl Message {
    fn with_args(mut self, args: &[Val]) -> Message {
        let mut w = Writer::new();
        let mut sig = String::new();
        for a in args {
            sig.push_str(&a.sig());
            w.val(a);
        }
        self.body = w.buf;
        self.signature = sig;
        self
    }

    pub fn method_call(serial: u32, dest: &str, path: &str, iface: &str, member: &str, args: &[Val]) -> Message {
        Message { mtype: METHOD_CALL, serial, dest: Some(dest.into()), path: Some(path.into()), iface: Some(iface.into()), member: Some(member.into()), ..Default::default() }.with_args(args)
    }

    pub fn method_return(serial: u32, to: &Message, args: &[Val]) -> Message {
        Message { mtype: METHOD_RETURN, serial, reply_serial: Some(to.serial), dest: to.sender.clone(), ..Default::default() }.with_args(args)
    }

    pub fn error(serial: u32, to: &Message, name: &str, text: &str) -> Message {
        Message { mtype: ERROR, serial, error_name: Some(name.into()), reply_serial: Some(to.serial), dest: to.sender.clone(), ..Default::default() }.with_args(&[Val::s(text)])
    }

    pub fn signal(serial: u32, path: &str, iface: &str, member: &str, args: &[Val]) -> Message {
        Message { mtype: SIGNAL, serial, path: Some(path.into()), iface: Some(iface.into()), member: Some(member.into()), ..Default::default() }.with_args(args)
    }

    /// The bytes to send.
    pub fn encode(&self) -> Vec<u8> {
        let mut fields: Vec<Val> = Vec::new();
        if let Some(p) = &self.path {
            fields.push(field(1, Val::Path(p.clone())));
        }
        if let Some(s) = &self.iface {
            fields.push(field(2, Val::Str(s.clone())));
        }
        if let Some(s) = &self.member {
            fields.push(field(3, Val::Str(s.clone())));
        }
        if let Some(s) = &self.error_name {
            fields.push(field(4, Val::Str(s.clone())));
        }
        if let Some(n) = self.reply_serial {
            fields.push(field(5, Val::U32(n)));
        }
        if let Some(s) = &self.dest {
            fields.push(field(6, Val::Str(s.clone())));
        }
        if let Some(s) = &self.sender {
            fields.push(field(7, Val::Str(s.clone())));
        }
        if !self.signature.is_empty() {
            fields.push(field(8, Val::Sig(self.signature.clone())));
        }
        let mut w = Writer::new();
        w.buf.push(if plant(2) { b'B' } else { b'l' });
        w.buf.push(self.mtype);
        w.buf.push(self.flags);
        w.buf.push(1); // protocol version
        let blen = if plant(4) { self.body.len() + 1 } else { self.body.len() };
        w.u32(blen as u32);
        w.u32(self.serial);
        w.val(&Val::Array("(yv)".into(), fields));
        w.align(8);
        w.buf.extend_from_slice(&self.body);
        w.buf
    }

    /// Decodes the first message of `buf`: `Ok(None)` when more bytes are needed, else the message and the bytes it used.
    pub fn decode(buf: &[u8]) -> Result<Option<(Message, usize)>, String> {
        if buf.len() < 16 {
            return Ok(None);
        }
        if buf[0] != b'l' {
            return Err(format!("unsupported byte order flag {:#04x}", buf[0]));
        }
        if buf[3] != 1 {
            return Err(format!("unsupported protocol version {}", buf[3]));
        }
        let u = |i: usize| u32::from_le_bytes([buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]) as usize;
        let (body_len, serial, fields_len) = (u(4), u(8) as u32, u(12));
        if body_len > MAX_BODY || fields_len > MAX_FIELDS {
            return Err("message is too big".into());
        }
        let hdr_end = 16 + fields_len;
        let body_at = (hdr_end + 7) & !7;
        let total = body_at + body_len;
        if buf.len() < total {
            return Ok(None);
        }
        let mut m = Message { mtype: buf[1], flags: buf[2], serial, ..Default::default() };
        let mut r = Reader::new(&buf[..hdr_end], 16);
        while r.pos < hdr_end {
            r.align(8)?;
            let code = r.take(1)?[0];
            let s = r.sig()?;
            let (v, _) = r.val(s.as_bytes())?;
            match (code, v) {
                (1, Val::Path(p)) => m.path = Some(p),
                (2, Val::Str(s)) => m.iface = Some(s),
                (3, Val::Str(s)) => m.member = Some(s),
                (4, Val::Str(s)) => m.error_name = Some(s),
                (5, Val::U32(n)) => m.reply_serial = Some(n),
                (6, Val::Str(s)) => m.dest = Some(s),
                (7, Val::Str(s)) => m.sender = Some(s),
                (8, Val::Sig(s)) => m.signature = s,
                _ => {}
            }
        }
        if r.pos != hdr_end {
            return Err("a header field overruns the header".into());
        }
        if buf[hdr_end..body_at].iter().any(|b| *b != 0) {
            return Err("header padding is not zero".into());
        }
        m.body = buf[body_at..total].to_vec();
        Ok(Some((m, total)))
    }

    /// The arguments of the body, in order.
    pub fn body_vals(&self) -> Result<Vec<Val>, String> {
        let mut r = Reader::new(&self.body, 0);
        let sig = self.signature.as_bytes();
        let mut i = 0;
        let mut out = Vec::new();
        while i < sig.len() {
            let (v, n) = r.val(&sig[i..])?;
            out.push(v);
            i += n;
        }
        if r.pos != self.body.len() {
            return Err("the body is longer than its signature".into());
        }
        Ok(out)
    }
}

// ------------------------------------------------------------------------------------------------ authentication and address

/// The first bytes of a connection: the NUL byte, then `AUTH EXTERNAL` with the user id (decimal digits, hex encoded).
pub fn auth_external_line(uid: u32) -> Vec<u8> {
    let hex: String = uid.to_string().bytes().map(|b| format!("{b:02x}")).collect();
    let mut v = vec![0u8];
    v.extend_from_slice(format!("AUTH EXTERNAL {hex}\r\n").as_bytes());
    v
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BusAddr {
    Path(String),
    Abstract(String),
}

fn unescape(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let Some(v) = s.get(i + 1..i + 3).and_then(|h| u8::from_str_radix(h, 16).ok()) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// The unix addresses of a `DBUS_SESSION_BUS_ADDRESS` value (`unix:path=/run/user/1000/bus;unix:abstract=x,guid=y`); other transports are skipped.
pub fn parse_bus_address(s: &str) -> Vec<BusAddr> {
    let mut out = Vec::new();
    for entry in s.split(';') {
        let Some(rest) = entry.strip_prefix("unix:") else { continue };
        for kv in rest.split(',') {
            if let Some((k, v)) = kv.split_once('=') {
                match k {
                    "path" => out.push(BusAddr::Path(unescape(v))),
                    "abstract" => out.push(BusAddr::Abstract(unescape(v))),
                    _ => {}
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Concatenates byte pieces (the goldens below are written piece by piece from the specification, not produced by the code).
    fn cat(parts: &[&[u8]]) -> Vec<u8> {
        parts.concat()
    }

    fn z(n: usize) -> Vec<u8> {
        vec![0u8; n]
    }

    const BUS: &[u8] = b"org.freedesktop.DBus\0"; // 21 bytes with the NUL (the string is 20 long)
    const BUS_PATH: &[u8] = b"/org/freedesktop/DBus\0"; // 22 with the NUL (21 long)

    #[test]
    fn hello_golden() {
        // method call, serial 1, no body: PATH, INTERFACE, MEMBER, DESTINATION
        let want = cat(&[
            &[b'l', 1, 0, 1], &[0, 0, 0, 0], &[1, 0, 0, 0], &[0x6d, 0, 0, 0], // header: body 0, serial 1, 109 bytes of fields
            &[1, 1, b'o', 0], &[21, 0, 0, 0], BUS_PATH,                      // @16 PATH, ends at 46
            &z(2), &[2, 1, b's', 0], &[20, 0, 0, 0], BUS,                    // @48 INTERFACE, ends at 77
            &z(3), &[3, 1, b's', 0], &[5, 0, 0, 0], b"Hello\0",              // @80 MEMBER, ends at 94
            &z(2), &[6, 1, b's', 0], &[20, 0, 0, 0], BUS,                    // @96 DESTINATION, ends at 125
            &z(3),                                                            // header padded to 128
        ]);
        assert_eq!(want.len(), 128);
        let got = Message::method_call(1, "org.freedesktop.DBus", "/org/freedesktop/DBus", "org.freedesktop.DBus", "Hello", &[]).encode();
        assert_eq!(got, want);
    }

    #[test]
    fn request_name_golden() {
        // body: STRING "com.test.A" (4 + 11 bytes), 1 byte of padding, UINT32 0 = 20 bytes
        let want = cat(&[
            &[b'l', 1, 0, 1], &[20, 0, 0, 0], &[2, 0, 0, 0], &[0x80, 0, 0, 0],
            &[1, 1, b'o', 0], &[21, 0, 0, 0], BUS_PATH,                       // ends at 46
            &z(2), &[2, 1, b's', 0], &[20, 0, 0, 0], BUS,                     // @48, ends at 77
            &z(3), &[3, 1, b's', 0], &[11, 0, 0, 0], b"RequestName\0",        // @80, ends at 100
            &z(4), &[6, 1, b's', 0], &[20, 0, 0, 0], BUS,                     // @104, ends at 133
            &z(3), &[8, 1, b'g', 0], &[2, b's', b'u', 0],                     // @136 SIGNATURE "su", ends at 144
            &[10, 0, 0, 0], b"com.test.A\0", &z(1), &[0, 0, 0, 0],            // body
        ]);
        assert_eq!(want.len(), 164);
        let got = Message::method_call(2, "org.freedesktop.DBus", "/org/freedesktop/DBus", "org.freedesktop.DBus", "RequestName", &[Val::s("com.test.A"), Val::U32(0)]).encode();
        assert_eq!(got, want);
    }

    #[test]
    fn register_status_notifier_item_golden() {
        let want = cat(&[
            &[b'l', 1, 0, 1], &[8, 0, 0, 0], &[3, 0, 0, 0], &[0x9f, 0, 0, 0],
            &[1, 1, b'o', 0], &[22, 0, 0, 0], b"/StatusNotifierWatcher\0",                       // @16, ends at 47
            &z(1), &[2, 1, b's', 0], &[29, 0, 0, 0], b"org.kde.StatusNotifierWatcher\0",         // @48, ends at 86
            &z(2), &[3, 1, b's', 0], &[26, 0, 0, 0], b"RegisterStatusNotifierItem\0",            // @88, ends at 123
            &z(5), &[6, 1, b's', 0], &[29, 0, 0, 0], b"org.kde.StatusNotifierWatcher\0",         // @128, ends at 166
            &z(2), &[8, 1, b'g', 0], &[1, b's', 0],                                              // @168 SIGNATURE "s", ends at 175
            &z(1),                                                                                // header padded to 176
            &[3, 0, 0, 0], b"a.b\0",                                                              // body
        ]);
        assert_eq!(want.len(), 184);
        let got = Message::method_call(3, "org.kde.StatusNotifierWatcher", "/StatusNotifierWatcher", "org.kde.StatusNotifierWatcher", "RegisterStatusNotifierItem", &[Val::s("a.b")]).encode();
        assert_eq!(got, want);
    }

    #[test]
    fn property_get_reply_golden() {
        // a method return to ":1.7" (serial 3), the body is a VARIANT holding the STRING "Active"
        let mut call = Message::method_call(3, "x.y", "/a", "i.f", "Get", &[]);
        call.sender = Some(":1.7".into());
        let want = cat(&[
            &[b'l', 2, 0, 1], &[15, 0, 0, 0], &[5, 0, 0, 0], &[0x1f, 0, 0, 0],
            &[5, 1, b'u', 0], &[3, 0, 0, 0],                       // @16 REPLY_SERIAL, ends at 24
            &[6, 1, b's', 0], &[4, 0, 0, 0], b":1.7\0",            // @24 DESTINATION, ends at 37
            &z(3), &[8, 1, b'g', 0], &[1, b'v', 0],                // @40 SIGNATURE "v", ends at 47
            &z(1),                                                 // header padded to 48
            &[1, b's', 0], &z(1), &[6, 0, 0, 0], b"Active\0",      // body: variant signature, pad, string
        ]);
        assert_eq!(want.len(), 63);
        let got = Message::method_return(5, &call, &[Val::variant(Val::s("Active"))]).encode();
        assert_eq!(got, want);
    }

    #[test]
    fn empty_and_full_arrays_of_structs_pad_to_eight_and_do_not_count_the_padding() {
        // an empty array of structs at offset 0: the length (4 bytes), then 4 bytes of padding up to the struct alignment
        let mut w = Writer::new();
        w.val(&Val::Array("(ii)".into(), vec![]));
        assert_eq!(w.buf, z(8));
        // one element: the length is 8 (the padding is not counted), the data starts at offset 8
        let mut w = Writer::new();
        w.val(&Val::Array("(ii)".into(), vec![Val::Struct(vec![Val::I32(1), Val::I32(2)])]));
        assert_eq!(w.buf, cat(&[&[8, 0, 0, 0], &z(4), &[1, 0, 0, 0], &[2, 0, 0, 0]]));
        // an empty array of bytes needs no padding after the length
        let mut w = Writer::new();
        w.val(&Val::Byte(9));
        w.val(&Val::Array("y".into(), vec![]));
        assert_eq!(w.buf, cat(&[&[9], &z(3), &z(4)]));
    }

    #[test]
    fn strings_booleans_and_signatures_align_and_terminate() {
        let mut w = Writer::new();
        w.val(&Val::Byte(7));
        w.val(&Val::Bool(true)); // aligned to 4
        w.val(&Val::Sig("a{sv}".into())); // no alignment: length byte, text, NUL
        w.val(&Val::Path("/x".into())); // aligned to 4 again
        // the signature ends at offset 15, so the path gets one byte of padding before its length
        assert_eq!(w.buf, cat(&[&[7], &z(3), &[1, 0, 0, 0], &[5], b"a{sv}\0", &z(1), &[2, 0, 0, 0], b"/x\0"]));
    }

    #[test]
    fn dict_in_a_variant_golden() {
        // a{sv} with one entry {"k": variant 5u}: length, pad to 8, the entry (8 aligned): string, then the variant
        let mut w = Writer::new();
        w.val(&Val::Array("{sv}".into(), vec![Val::Dict(Box::new(Val::s("k")), Box::new(Val::variant(Val::U32(5))))]));
        // entry at 8: key length 1, "k\0" (to 14), the variant signature "u" (14..17: it needs no alignment), 3 bytes of padding, the u32 at 20
        let want = cat(&[&[0x10, 0, 0, 0], &z(4), &[1, 0, 0, 0], b"k\0", &[1, b'u', 0], &z(3), &[5, 0, 0, 0]]);
        assert_eq!(w.buf, want);
    }

    fn sample_values() -> Vec<Val> {
        vec![
            Val::Byte(3),
            Val::Bool(false),
            Val::I32(-5),
            Val::U32(70000),
            Val::s("héllo"),
            Val::Path("/a/b".into()),
            Val::Sig("a{sv}".into()),
            Val::variant(Val::Struct(vec![Val::I32(1), Val::Array("{sv}".into(), vec![Val::Dict(Box::new(Val::s("label")), Box::new(Val::variant(Val::s("Quit"))))]), Val::Array("v".into(), vec![])])),
            Val::Array("(iiay)".into(), vec![Val::Struct(vec![Val::I32(2), Val::I32(2), Val::Array("y".into(), vec![Val::Byte(1), Val::Byte(2), Val::Byte(3), Val::Byte(4)])])]),
            Val::Array("(iiay)".into(), vec![]),
        ]
    }

    #[test]
    fn values_round_trip_through_the_writer_and_the_reader() {
        let vals = sample_values();
        let mut w = Writer::new();
        let mut sig = String::new();
        for v in &vals {
            w.val(v);
            sig.push_str(&v.sig());
        }
        let mut r = Reader::new(&w.buf, 0);
        let mut i = 0;
        let mut back = Vec::new();
        while i < sig.len() {
            let (v, n) = r.val(&sig.as_bytes()[i..]).unwrap();
            back.push(v);
            i += n;
        }
        assert_eq!(r.pos, w.buf.len());
        assert_eq!(back, vals);
    }

    #[test]
    fn messages_round_trip_and_decode_needs_the_whole_message() {
        let mut m = Message::method_call(9, "org.kde.StatusNotifierWatcher", "/StatusNotifierWatcher", "org.kde.StatusNotifierWatcher", "RegisterStatusNotifierItem", &sample_values());
        m.sender = Some(":1.42".into());
        let bytes = m.encode();
        // every strict prefix is "need more", never an error and never a message
        for cut in [0usize, 5, 15, 16, 40, bytes.len() - 1] {
            assert_eq!(Message::decode(&bytes[..cut]).unwrap(), None, "prefix of {cut} bytes");
        }
        let (back, used) = Message::decode(&bytes).unwrap().unwrap();
        assert_eq!(used, bytes.len());
        assert_eq!(back, m);
        assert_eq!(back.body_vals().unwrap(), sample_values());
        // two messages in one buffer: the first one is decoded and its length is reported
        let mut two = bytes.clone();
        two.extend_from_slice(&Message::signal(10, "/p", "a.B", "Sig", &[]).encode());
        let (first, n) = Message::decode(&two).unwrap().unwrap();
        assert_eq!(first.serial, 9);
        let (second, _) = Message::decode(&two[n..]).unwrap().unwrap();
        assert_eq!((second.mtype, second.member.as_deref()), (SIGNAL, Some("Sig")));
    }

    #[test]
    fn a_wrong_message_is_an_error_not_a_panic() {
        let good = Message::method_call(1, "a.b", "/x", "a.b", "M", &[Val::s("x")]).encode();
        let mut big = good.clone();
        big[0] = b'B';
        assert!(Message::decode(&big).unwrap_err().contains("byte order"));
        let mut ver = good.clone();
        ver[3] = 2;
        assert!(Message::decode(&ver).is_err());
        // non-zero padding
        let mut pad = good.clone();
        let hdr_end = 16 + u32::from_le_bytes([good[12], good[13], good[14], good[15]]) as usize;
        let body_at = (hdr_end + 7) & !7;
        if body_at > hdr_end {
            pad[hdr_end] = 1;
            assert!(Message::decode(&pad).is_err());
        }
        // a string whose NUL byte is missing
        let mut nul = good.clone();
        let last = nul.len() - 1;
        nul[last] = b'!';
        let (m, _) = Message::decode(&nul).unwrap().unwrap();
        assert!(m.body_vals().is_err());
        // a length that points past the message
        let mut long = good.clone();
        let n = long.len();
        long[n - 3] = 0xff; // the body is a string: its length (n-6..n-2) now points far past the end
        let (m, _) = Message::decode(&long).unwrap().unwrap();
        assert!(m.body_vals().is_err());
        // unsupported type in a signature
        assert!(Reader::new(&[0u8; 8], 0).val(b"x").is_err());
        assert!(type_len(b"(ii").is_err());
        assert!(type_len(b"a").is_err());
    }

    #[test]
    fn the_authentication_line_hex_encodes_the_decimal_user_id() {
        assert_eq!(auth_external_line(1000), b"\0AUTH EXTERNAL 31303030\r\n".to_vec());
        assert_eq!(auth_external_line(0), b"\0AUTH EXTERNAL 30\r\n".to_vec());
    }

    #[test]
    fn bus_addresses_are_parsed() {
        assert_eq!(parse_bus_address("unix:path=/run/user/1000/bus"), vec![BusAddr::Path("/run/user/1000/bus".into())]);
        assert_eq!(parse_bus_address("unix:abstract=/tmp/dbus-AbC,guid=1234;unix:path=/x%20y/bus"), vec![BusAddr::Abstract("/tmp/dbus-AbC".into()), BusAddr::Path("/x y/bus".into())]);
        assert_eq!(parse_bus_address("tcp:host=1.2.3.4,port=1"), vec![]);
        assert_eq!(parse_bus_address(""), vec![]);
        assert_eq!(parse_bus_address("unix:path=/a%"), vec![BusAddr::Path("/a%".into())]);
    }
}
