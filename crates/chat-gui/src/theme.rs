//! The Fuzzy Find Everything light scheme, as palette constants.
//!
//! FFE is the scheme from `~/projects/dotfiles/ffe` (same values as the Go
//! demo's `internal/app/theme.go` `ffeLight`). It is brought in rather than
//! invented so the window looks like the rest of this machine's tooling, and
//! so there is one place to change a colour: the widget theme in
//! `assets/ffe-light.json` carries the same values for the toolkit's own
//! components (buttons, inputs, scrollbars).

use gpui_kit::rgb;

/// UI chrome (header, buttons, labels, figures): Zed Mono. Content (questions,
/// titles, snippets, the input field): D2Coding, which carries Hangul.
pub const UI_FONT: &str = "ZedMono Nerd Font Mono";
pub const CONTENT_FONT: &str = "D2Coding";

/// Cool near-white ground.
pub fn background() -> gpui_kit::Rgba {
    rgb(0xe8ecf0)
}

/// Card ground.
pub fn surface() -> gpui_kit::Rgba {
    rgb(0xf5f7fa)
}

/// Borders and pressed surfaces.
pub fn border() -> gpui_kit::Rgba {
    rgb(0xc9cdd6)
}

/// Dark charcoal ink.
pub fn text() -> gpui_kit::Rgba {
    rgb(0x1e232b)
}

/// Secondary text.
pub fn muted() -> gpui_kit::Rgba {
    rgb(0x4a5060)
}

/// Deep teal accent: user bubbles, primary actions.
pub fn accent() -> gpui_kit::Rgba {
    rgb(0x1a8a6e)
}

/// Ink on the accent.
pub fn accent_text() -> gpui_kit::Rgba {
    rgb(0xffffff)
}

/// The colour that means "this went wrong".
pub fn danger() -> gpui_kit::Rgba {
    rgb(0xc9434e)
}

/// Scaled text size in the toolkit's own rem steps (xs 0.75, sm 0.875,
/// base 1.0, lg 1.125), multiplied by the view's font scale.
///
/// Identical to the `text_*` steps at 1.0, so scaling never restyles —
/// `ts(0.875, scale)` replaces `.text_sm()` wherever the size must follow
/// the user's +/- setting.
pub fn ts(step_rem: f32, scale: f32) -> gpui_kit::Rems {
    gpui_kit::Rems(step_rem * scale)
}

/// Match highlight for search terms: a teal wash in the accent family that
/// reads on the light surface, bolded so matches scan in a column of cards.
pub fn match_highlight() -> gpui_kit::HighlightStyle {
    gpui_kit::HighlightStyle {
        background_color: Some(gpui_kit::Hsla {
            h: 0.456,
            s: 0.55,
            l: 0.45,
            a: 0.35,
        }),
        font_weight: Some(gpui_kit::FontWeight::BOLD),
        ..Default::default()
    }
}
