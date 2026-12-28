// Embute o ícone no .exe (só no Windows). Em outros sistemas não faz nada.
fn main() {
    // `buriti_dev` marks a dev or test build. The dev profile turns debug assertions off (kernel speed), so a test switch that only the real
    // binary of a child process can see needs its own flag. A release build never has it.
    println!("cargo:rustc-check-cfg=cfg(buriti_dev)");
    if std::env::var("PROFILE").as_deref() == Ok("debug") {
        println!("cargo:rustc-cfg=buriti_dev");
    }
    // Development only: `BURITI_NO_EMBED=1` compiles neither the page (`web/`) nor the rows of the catalog in; the program reads them from the repository
    // (`src/embed.rs`). A release build is always whole.
    println!("cargo:rustc-check-cfg=cfg(buriti_no_embed)");
    println!("cargo:rerun-if-env-changed=BURITI_NO_EMBED");
    if std::env::var("BURITI_NO_EMBED").as_deref() == Ok("1") {
        if std::env::var("PROFILE").as_deref() != Ok("debug") {
            panic!("BURITI_NO_EMBED is for development builds only: a release build carries its page and its catalog inside. Unset it.");
        }
        println!("cargo:rustc-cfg=buriti_no_embed");
    }
    println!("cargo:rerun-if-changed=buriti.rc");
    println!("cargo:rerun-if-changed=web/images/buriti_favicon.ico");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let _ = embed_resource::compile("buriti.rc", embed_resource::NONE);
    }
}
