// Embute o ícone no .exe (só no Windows). Em outros sistemas não faz nada.
fn main() {
    // `buriti_dev` marks a dev or test build. The dev profile turns debug assertions off (kernel speed), so a test switch that only the real
    // binary of a child process can see needs its own flag. A release build never has it.
    println!("cargo:rustc-check-cfg=cfg(buriti_dev)");
    if std::env::var("PROFILE").as_deref() == Ok("debug") {
        println!("cargo:rustc-cfg=buriti_dev");
    }
    println!("cargo:rerun-if-changed=buriti.rc");
    println!("cargo:rerun-if-changed=web/images/buriti_favicon.ico");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let _ = embed_resource::compile("buriti.rc", embed_resource::NONE);
    }
}
