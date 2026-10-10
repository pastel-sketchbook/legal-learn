#[test]
fn bindings_parse() {
    use gpui_kit::{Action, KeyBinding};
    #[derive(Clone, PartialEq, Default, Debug, Action)]
    struct Probe;
    for ks in ["ctrl-q", "cmd-=", "cmd-shift-=", "cmd--", "cmd-0"] {
        let b = KeyBinding::new(ks, Probe, None);
        eprintln!("{ks} -> ok");
        let _ = b;
    }
}
