//! Rendering: the window as a pure function of [`crate::state`].
//!
//! Header zone, conversation, status line and composer, plus the passage
//! cards (click to expand into the whole document). Clicks fold back through
//! the captured view entity, because the render closures hold no Context.

use gpui_kit::component::{
    Disableable,
    button::{Button, ButtonVariants},
    h_flex,
    input::Input,
    message_scroller::MessageScroller,
    spinner::Spinner,
    v_flex,
};
use gpui_kit::prelude::*;
use gpui_kit::*;

use crate::state::{Backend, ChatView, UiMessage, UiPassage};
use crate::theme;
use crate::theme::CONTENT_FONT;
use crate::{FontBigger, FontReset, FontSmaller};

/// Render one turn. User and model sides differ in shape, so both arms are
/// erased to `AnyElement`. Cards need the view entity: clicks fold back
/// through it, because the render closure itself holds no Context.
fn render_message(m: &UiMessage, scale: f32, view: &Entity<ChatView>) -> AnyElement {
    if m.from_user {
        div()
            .flex()
            .justify_end()
            .child(
                div()
                    .rounded_md()
                    .bg(theme::accent())
                    .text_color(theme::accent_text())
                    .font_family(CONTENT_FONT)
                    .px_3()
                    .py_2()
                    .max_w(px(520.0))
                    .child(m.text.clone()),
            )
            .into_any_element()
    } else if let Some(error) = &m.error {
        div()
            .flex_col()
            .gap_1()
            .child(div().text_color(theme::danger()).child("The search failed"))
            .child(
                div()
                    .text_color(theme::danger())
                    .text_size(theme::ts(0.875, scale))
                    .child(error.clone()),
            )
            .into_any_element()
    } else if m.passages.is_empty() {
        div()
            .text_color(theme::muted())
            .child("No passage of the corpus is close to the question.")
            .into_any_element()
    } else {
        div()
            .flex_col()
            .gap_2()
            .child(
                div()
                    .text_size(theme::ts(0.875, scale))
                    .text_color(theme::muted())
                    .child(format!(
                        "{} closest passage(s) in the corpus:",
                        m.passages.len()
                    )),
            )
            .children(
                m.passages
                    .iter()
                    .map(|p| render_passage(p, &m.terms, scale, view)),
            )
            .into_any_element()
    }
}

/// Text with every query-term occurrence washed in the accent family.
/// Ranges come from [`chat_core::match_ranges`]: sorted, merged, on char
/// boundaries, as `StyledText` requires.
fn highlighted(text: &str, terms: &[String]) -> StyledText {
    StyledText::new(text.to_string()).with_highlights(
        chat_core::match_ranges(text, terms)
            .into_iter()
            .map(|(s, e)| (s..e, theme::match_highlight())),
    )
}

/// One retrieved passage: what it is, where it came from, how close the
/// model put it to the question, and the snippet — or the whole document
/// once the card is opened. The card itself is the toggle.
fn render_passage(
    p: &UiPassage,
    terms: &[String],
    scale: f32,
    view: &Entity<ChatView>,
) -> AnyElement {
    let entity = view.clone();
    let hash = p.hash.clone();
    let body = match &p.full_text {
        Some(text) => div()
            .text_size(theme::ts(0.875, scale))
            .font_family(CONTENT_FONT)
            .text_color(theme::text())
            .child(highlighted(text, terms))
            .into_any_element(),
        None => div()
            .text_size(theme::ts(0.875, scale))
            .font_family(CONTENT_FONT)
            .text_color(theme::muted())
            .child(highlighted(&truncate_chars(&p.snippet, 280), terms))
            .into_any_element(),
    };
    let hint = if p.full_text.is_some() {
        "접기 ▾"
    } else {
        "전체 보기 ▸"
    };
    div()
        .flex_col()
        .gap_1()
        .rounded_md()
        .bg(theme::surface())
        .border_1()
        .border_color(theme::border())
        .p_3()
        .child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(
                    div()
                        .font_family(CONTENT_FONT)
                        .font_weight(FontWeight::BOLD)
                        .child(highlighted(&truncate_chars(&p.title, 60), terms)),
                )
                .child(collection_badge(&p.collection, scale))
                .child(pdf_button(p, view)),
        )
        .child(
            div()
                .flex()
                .text_size(theme::ts(0.875, scale))
                .text_color(theme::muted())
                .gap_2()
                .child(div().child(format!("{:.1}%", 100.0 * p.similarity)))
                .child(div().child(truncate_chars(&p.path, 48))),
        )
        .child(
            // Only the body toggles: the header (with its PDF button) must
            // not fold when the button is clicked.
            div()
                .flex_col()
                .gap_1()
                .cursor_pointer()
                .id(format!("passage-{}", p.hash))
                .on_click(move |_: &ClickEvent, _: &mut Window, cx: &mut App| {
                    entity.update(cx, |this, cx| this.toggle_expand(hash.clone(), cx));
                })
                .child(body)
                .child(
                    div()
                        .text_size(theme::ts(0.75, scale))
                        .text_color(theme::accent())
                        .child(hint.to_string()),
                ),
        )
        .into_any_element()
}

/// Per-card PDF export, in the non-clickable header row: renders the whole
/// document through Typst on a background thread and saves it to Downloads.
/// Nothing without the `pdf` feature.
#[cfg(feature = "pdf")]
fn pdf_button(p: &UiPassage, view: &Entity<ChatView>) -> AnyElement {
    let entity = view.clone();
    let hash = p.hash.clone();
    Button::new(format!("pdf-{}", p.hash))
        .compact()
        .label("PDF")
        .on_click(move |_: &ClickEvent, _: &mut Window, cx: &mut App| {
            entity.update(cx, |this, cx| this.export_pdf(hash.clone(), cx));
        })
        .into_any_element()
}

/// No PDF support in this build: the header keeps its shape with the badge
/// alone.
#[cfg(not(feature = "pdf"))]
fn pdf_button(_p: &UiPassage, _view: &Entity<ChatView>) -> AnyElement {
    div().into_any_element()
}

/// Version badge beside the title, from the crate version (kept in sync
/// with the VERSION file by the version:* tasks).
fn version_badge(scale: f32) -> AnyElement {
    div()
        .text_size(theme::ts(0.75, scale))
        .rounded_md()
        .border_1()
        .border_color(theme::border())
        .px_2()
        .text_color(theme::muted())
        .child(format!("v{}", env!("CARGO_PKG_VERSION")))
        .into_any_element()
}

/// Collection pill: what kind of document this is, named for a reader
/// rather than for the corpus's schema, tinted per collection so a column
/// of replies scans by kind.
fn collection_badge(collection: &str, scale: f32) -> AnyElement {
    let (bg, fg, border) = match collection {
        "precedents" => (rgb(0xdcefe8), rgb(0x146850), rgb(0x1a8a6e)),
        "laws" => (rgb(0x1e232b), rgb(0xffffff), rgb(0x1e232b)),
        "ordinances" => (rgb(0xf5e8cf), rgb(0x8a5a16), rgb(0xc07920)),
        _ => (rgb(0xe2e6eb), rgb(0x4a5060), rgb(0xc9cdd6)),
    };
    div()
        .text_size(theme::ts(0.75, scale))
        .rounded_md()
        .border_1()
        .border_color(border)
        .bg(bg)
        .text_color(fg)
        .px_2()
        .child(collection_label(collection))
        .into_any_element()
}

/// Names a corpus collection for a reader rather than for the schema.
fn collection_label(collection: &str) -> String {
    match collection {
        "precedents" => "Precedent",
        "laws" => "Law",
        "ordinances" => "Ordinance",
        "admrules" => "Admin Rule",
        _ => collection,
    }
    .to_string()
}

fn truncate_chars(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        s.chars().take(n).collect::<String>() + "…"
    }
}

impl Render for ChatView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let send = cx.listener(|this, _: &ClickEvent, window, cx| this.submit(window, cx));
        let can_send = self.send_enabled(cx);
        let scale = self.font_scale;

        v_flex()
            .size_full()
            .bg(theme::background())
            .text_color(theme::text())
            .text_size(theme::ts(1.0, scale))
            // Window-level font actions, registered at paint time: they fire
            // wherever focus sits, including inside the input field.
            .on_action(cx.listener(|this, _: &FontBigger, _, cx| this.bump_font(0.125, cx)))
            .on_action(cx.listener(|this, _: &FontSmaller, _, cx| this.bump_font(-0.125, cx)))
            .on_action(cx.listener(|this, _: &FontReset, _, cx| {
                this.font_scale = 1.0;
                cx.notify();
            }))
            // Title zone: its own surface and hairlines above the composer,
            // so the chrome reads as chrome and the conversation as content.
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .bg(theme::surface())
                    .px_4()
                    .py_3()
                    .child(
                        div()
                            .text_size(theme::ts(1.125, scale))
                            .font_weight(FontWeight::BOLD)
                            .child("Legal Chat"),
                    )
                    .child(version_badge(scale))
                    .child(
                        div()
                            .text_size(theme::ts(0.875, scale))
                            .text_color(theme::muted())
                            .child(self.model_label.clone()),
                    ),
            )
            .child(divider())
            // Flex column (not a plain block): the conversation's own flex_1
            // only grows inside a flex parent — otherwise every state,
            // including this spinner, stacks at the top.
            .child(
                div()
                    .flex_1()
                    .flex()
                    .flex_col()
                    .px_4()
                    .py_3()
                    .child(self.conversation(cx)),
            )
            .child(self.status_row())
            .child(divider())
            .child(
                h_flex()
                    .gap_2()
                    .px_4()
                    .pt_3()
                    .pb_4()
                    .font_family(CONTENT_FONT)
                    .child(div().flex_1().child(Input::new(&self.input)))
                    .child(
                        Button::new("send")
                            .primary()
                            .label("Send")
                            .disabled(!can_send)
                            .on_click(send),
                    ),
            )
    }
}

/// Full-bleed hairline separating the title and composer zones from the
/// conversation between them.
fn divider() -> AnyElement {
    div().h_px().bg(theme::border()).into_any_element()
}

impl ChatView {
    /// Whether the Send button is live. Not ready, busy, or empty input each
    /// have a reason visible on the page, so the button never withholds a
    /// turn without the page saying why.
    fn send_enabled(&self, cx: &mut Context<Self>) -> bool {
        matches!(self.backend, Backend::Ready(_))
            && !self.asking
            && !self.input.read(cx).value().trim().is_empty()
    }

    /// The per-turn status line: a spinner that is a promise data is coming
    /// — the turn is out with the model right now, so it is true. Absent
    /// otherwise, so stillness means idle and never "measuring zero".
    fn status_row(&self) -> AnyElement {
        let scale = self.font_scale;
        if self.asking {
            div()
                .flex()
                .items_center()
                .gap_2()
                .px_4()
                .py_1()
                .child(Spinner::new())
                .child(
                    div()
                        .text_size(theme::ts(0.875, scale))
                        .text_color(theme::muted())
                        .child("Searching the corpus"),
                )
                .into_any_element()
        } else if let Some(notice) = &self.notice {
            div()
                .flex()
                .px_4()
                .py_1()
                .child(
                    div()
                        .text_size(theme::ts(0.875, scale))
                        .text_color(theme::muted())
                        .child(notice.clone()),
                )
                .into_any_element()
        } else {
            div().into_any_element()
        }
    }

    /// The conversation column — or, before the backend is ready, the state
    /// that names what is actually happening. Waiting states spin: a static
    /// label would promise nothing is happening during the ~90 s model load.
    ///
    /// Expansion state is resolved into the snapshot here: each card carries
    /// its whole body (or nothing), so the render closure — which holds no
    /// Context — stays a pure function of owned data plus the view entity
    /// for click fold-back.
    fn conversation(&self, cx: &mut Context<Self>) -> AnyElement {
        let scale = self.font_scale;
        match &self.backend {
            Backend::Failed(error) => div()
                .flex_1()
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .gap_2()
                .child(div().text_color(theme::danger()).child("The chat could not start"))
                .child(
                    div()
                        .text_size(theme::ts(0.875, scale))
                        .text_color(theme::danger())
                        .child(error.clone()),
                )
                .into_any_element(),
            Backend::Starting => div()
                .flex_1()
                .flex()
                .flex_col()
                .justify_center()
                .gap_2()
                .child(
                    // Full-width row: the spinner element left-aligns its
                    // own icon, so the row (stretched by default) centers it.
                    div()
                        .flex()
                        .justify_center()
                        .child(Spinner::new()),
                )
                .child(
                    div()
                        .text_center()
                        .text_color(theme::muted())
                        .child("Loading the model…"),
                )
                .into_any_element(),
            Backend::Ready(_) if self.messages.is_empty() && !self.asking => div()
                .flex_1()
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .gap_1()
                .child(
                    div()
                        .text_color(theme::muted())
                        .child("Ask in Korean about a law or a precedent"),
                )
                .child(
                    div()
                        .text_size(theme::ts(0.875, scale))
                        .text_color(theme::muted())
                        .child("The model retrieves; it does not generate. Each reply is the passages of the corpus nearest to the question."),
                )
                .into_any_element(),
            Backend::Ready(_) => {
                let view = cx.entity();
                let mut snapshot = self.messages.clone();
                for message in &mut snapshot {
                    for passage in &mut message.passages {
                        passage.full_text = self
                            .expanded
                            .contains(&passage.hash)
                            .then(|| self.full_texts.get(&passage.hash).cloned())
                            .flatten();
                    }
                }
                div()
                    .flex_1()
                    .child(MessageScroller::new(
                        "messages",
                        self.list.clone(),
                        move |ix, _, _| render_message(&snapshot[ix], scale, &view),
                    ))
                    .into_any_element()
            }
        }
    }
}
