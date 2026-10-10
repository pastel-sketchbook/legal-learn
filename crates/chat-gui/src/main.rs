//! Legal Chat: a retrieval chat over the Korean legal corpus as a native GUI.
//!
//! Same conversation shape as the Go demo's Legal Chat page — a question
//! becomes the nearest passages of the corpus, each with its similarity —
//! but everything runs in-process: [`chat_core::ChatService`] embeds with
//! the Burn checkpoint, takes candidates from the full-text index, and
//! orders them by cosine. No subprocesses, no DuckDB, nothing to build.
//!
//! Layout: `main` (args, app boot), `state` (conversation state and turns),
//! `views` (rendering), `theme` (FFE palette and fonts).

mod state;
mod theme;
mod views;

use anyhow::Result;
use clap::Parser;
use gpui_kit::component::Theme;
use gpui_kit::*;

use crate::state::ChatView;

#[derive(Parser)]
#[command(name = "chat-gui", about = "Legal Chat over Korean law and precedents")]
pub(crate) struct Args {
    /// legal-ko corpus database
    #[arg(long)]
    pub(crate) db: Option<String>,

    /// Checkpoint directory holding tokenizer.json plus the model record
    #[arg(long)]
    pub(crate) checkpoint: Option<String>,

    /// RON file with stopwords/particles (hot-tunable without rebuilding);
    /// defaults to the copy bundled beside the executable, then the
    /// compiled-in copy
    #[arg(long)]
    pub(crate) retrieval_config: Option<String>,

    /// Use the small model config (must match training)
    #[arg(long, default_value_t = false)]
    pub(crate) small: bool,

    /// Passages per reply
    #[arg(long, default_value_t = 5)]
    pub(crate) top_k: usize,
}

pub(crate) fn home() -> String {
    std::env::var("HOME").unwrap_or_else(|_| "~".to_string())
}

/// Bundled retrieval.ron beside the executable layout (`LegalChat.app`):
/// `<exe>/../Resources/retrieval.ron`. Absent for dev runs, where the
/// compiled-in copy applies unless `--retrieval-config` is passed.
pub(crate) fn default_bundled_retrieval_config() -> Option<String> {
    let path = std::env::current_exe()
        .ok()?
        .parent()?
        .join("../Resources/retrieval.ron");
    path.exists().then(|| path.to_string_lossy().into_owned())
}

gpui_kit::actions!([QuitApp, FontBigger, FontSmaller, FontReset]);

fn main() -> Result<()> {
    // Turn diagnostics (terms, candidate counts) show without any setup;
    // RUST_LOG overrides when deeper tracing is needed.
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("chat_core=info,chat_gui=warn"));
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(filter)
        .init();

    let args = Args::parse();
    gpui_kit::application()
        // Without an asset source the SVG icons (including the spinner's
        // Loader) resolve to nothing and render blank.
        .with_assets(gpui_kit::assets::AllAssets::new(""))
        .run(|cx| {
            gpui_kit::init(cx);
            // Ctrl-Q quits from anywhere, including inside the input field.
            cx.bind_keys([KeyBinding::new("ctrl-q", QuitApp, None)]);
            cx.on_action(|_: &QuitApp, cx: &mut App| cx.quit());
            // macOS zoom keys: = is the + key, shift-= is the shifted one.
            cx.bind_keys([
                KeyBinding::new("cmd-=", FontBigger, None),
                KeyBinding::new("cmd-shift-=", FontBigger, None),
                KeyBinding::new("cmd--", FontSmaller, None),
                KeyBinding::new("cmd-0", FontReset, None),
            ]);
            // FFE Light for the toolkit's own widgets, Zed Mono for chrome;
            // content elements set D2Coding explicitly where they are built.
            Theme::update(cx, |theme| {
                theme.font_family = theme::UI_FONT.into();
                theme.mono_font_family = theme::UI_FONT.into();
                if let Err(e) =
                    theme.apply_semantic_config_str(include_str!("../assets/ffe-light.json"))
                {
                    tracing::warn!(error = format!("{e:#}"), "keeping default widget theme");
                }
            });
            gpui_kit::open_window(WindowOptions::default(), cx, |window, cx| {
                // macOS ignores Fullscreen bounds at creation; entering
                // native fullscreen is a post-open toggle.
                if !window.is_fullscreen() {
                    window.toggle_fullscreen();
                }
                cx.new(|cx| ChatView::new(window, cx, args))
            })
            .expect("open window");
        });
    Ok(())
}
