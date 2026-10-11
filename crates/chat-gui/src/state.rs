//! Conversation state and turns: what the chat remembers and does.
//!
//! Pure state machine over [`chat_core`]: the backend arrives on a background
//! thread, questions move into the conversation before anything async starts,
//! and expansion toggles fetch whole documents by hash. Rendering lives in
//! [`crate::views`].

use std::sync::{Arc, Mutex};

use gpui_kit::component::{
    input::{InputEvent, InputState},
    message_scroller::MessageScrollerState,
};
use gpui_kit::prelude::*;
use gpui_kit::*;

use crate::{Args, default_bundled_retrieval_config, home};

/// One turn as the conversation holds it: a question, or a reply — which is
/// either the passages the search found, or the reason it found nothing. A
/// reply that failed is kept rather than dropped, because the conversation
/// should read back the way it happened.
#[derive(Clone)]
pub(crate) struct UiMessage {
    pub(crate) from_user: bool,
    pub(crate) text: String,
    /// Query terms this turn matched on: what the GUI highlights.
    pub(crate) terms: Vec<String>,
    pub(crate) passages: Vec<UiPassage>,
    pub(crate) error: Option<String>,
}

/// Owned, render-ready copy of a retrieved passage.
#[derive(Clone)]
pub(crate) struct UiPassage {
    pub(crate) hash: String,
    pub(crate) collection: String,
    pub(crate) path: String,
    pub(crate) title: String,
    pub(crate) snippet: String,
    pub(crate) similarity: f64,
    /// Whole document body once the card is expanded (resolved at snapshot
    /// time from the view's cache).
    pub(crate) full_text: Option<String>,
}

/// Where the backend stands. The window opens immediately; the service
/// arrives later over a background thread, and every state names what is
/// actually happening — "no index yet" must not look like "ready".
pub(crate) enum Backend {
    Starting,
    Ready(Arc<Mutex<chat_core::ChatService>>),
    Failed(String),
}

pub(crate) struct ChatView {
    pub(crate) backend: Backend,
    pub(crate) model_label: String,
    pub(crate) messages: Vec<UiMessage>,
    pub(crate) asking: bool,
    /// Last export/save confirmation, shown under the conversation until the
    /// next turn replaces it.
    pub(crate) notice: Option<String>,
    /// User font scale (Cmd+= / Cmd+- / Cmd+0), multiplied onto every text
    /// size in the window.
    pub(crate) font_scale: f32,
    /// Hashes whose cards show the whole document instead of the snippet.
    pub(crate) expanded: std::collections::HashSet<String>,
    /// Whole-document bodies by hash, fetched on first expansion.
    pub(crate) full_texts: std::collections::HashMap<String, String>,
    pub(crate) input: Entity<InputState>,
    pub(crate) list: Entity<MessageScrollerState>,
    _subs: Vec<Subscription>,
}

impl ChatView {
    pub(crate) fn new(window: &mut Window, cx: &mut Context<Self>, args: Args) -> Self {
        let input = cx.new(|cx| {
            InputState::new(window, cx).placeholder("Ask about Korean law (질문을 입력하세요)")
        });
        let list = cx.new(|cx| MessageScrollerState::new(0, cx));
        let _subs =
            vec![
                cx.subscribe_in(&input, window, |this, _, ev: &InputEvent, window, cx| {
                    if matches!(ev, InputEvent::PressEnter { .. }) {
                        this.submit(window, cx);
                    }
                }),
            ];

        let mut this = Self {
            backend: Backend::Starting,
            model_label: String::new(),
            messages: Vec::new(),
            asking: false,
            notice: None,
            font_scale: 1.0,
            expanded: std::collections::HashSet::new(),
            full_texts: std::collections::HashMap::new(),
            input,
            list,
            _subs,
        };
        this.start_backend(window, cx, args);
        this
    }

    /// Nudge the font scale, clamped to a range that stays readable in both
    /// directions (0.75 keeps D2Coding Hangul legible; 2.0 still fits a card).
    pub(crate) fn bump_font(&mut self, delta: f32, cx: &mut Context<Self>) {
        const MIN: f32 = 0.75;
        const MAX: f32 = 2.0;
        let next = (self.font_scale + delta).clamp(MIN, MAX);
        if next != self.font_scale {
            self.font_scale = next;
            cx.notify();
        }
    }

    /// Load the checkpoint and ensure the index off the UI thread, then
    /// publish the service back onto it.
    fn start_backend(&mut self, _window: &mut Window, cx: &mut Context<Self>, args: Args) {
        let home = home();
        let cfg = chat_core::ChatConfig {
            db_path: args.db.unwrap_or_else(|| {
                format!("{home}/projects/pastel-projects/legal-ko/.qmd/data.db")
            }),
            checkpoint_dir: args.checkpoint.unwrap_or_else(|| {
                format!("{home}/projects/pastel-projects/legal-learn/checkpoints/distilled-v2-500")
            }),
            small: args.small,
            model_name: "legal-learn-v1".to_string(),
            retrieval_config: args
                .retrieval_config
                .or_else(default_bundled_retrieval_config),
            top_k: args.top_k,
        };

        cx.spawn(async move |view, cx| {
            let built = cx
                .background_executor()
                .spawn(async move { chat_core::ChatService::open(cfg) })
                .await;
            view.update(cx, |this, cx| {
                match built {
                    Ok(service) => {
                        this.model_label = service.model_label();
                        this.backend = Backend::Ready(Arc::new(Mutex::new(service)));
                    }
                    Err(e) => {
                        this.backend = Backend::Failed(format!("{e:#}"));
                    }
                }
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    /// Send the question in the input field. Everything about the turn is
    /// decided here before anything asynchronous starts: the question moves
    /// into the conversation, the field clears, and the asking state begins
    /// — so the very next frame already shows the question and says the
    /// answer is coming.
    pub(crate) fn submit(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let service = match &self.backend {
            Backend::Ready(service) => service.clone(),
            _ => return,
        };
        if self.asking {
            return;
        }
        let query = self.input.read(cx).value().to_string();
        if query.trim().is_empty() {
            return;
        }
        self.messages.push(UiMessage {
            from_user: true,
            text: query.clone(),
            terms: Vec::new(),
            passages: Vec::new(),
            error: None,
        });
        self.input
            .update(cx, |input, cx| input.set_value("", window, cx));
        self.asking = true;
        self.notice = None;
        self.sync_list(cx);
        cx.notify();

        cx.spawn(async move |view, cx| {
            let answer = cx
                .background_executor()
                .spawn(async move {
                    service
                        .lock()
                        .expect("chat service lock")
                        .ask(&query)
                        .map_err(|e| format!("{e:#}"))
                })
                .await;
            view.update(cx, |this, cx| {
                this.asking = false;
                match answer {
                    Ok(answer) => this.messages.push(UiMessage {
                        from_user: false,
                        text: answer.query,
                        terms: answer.terms,
                        passages: answer
                            .passages
                            .into_iter()
                            .map(|p| UiPassage {
                                hash: p.hash,
                                collection: p.collection,
                                path: p.path,
                                title: p.title,
                                snippet: p.snippet,
                                similarity: p.similarity,
                                full_text: None,
                            })
                            .collect(),
                        error: None,
                    }),
                    Err(error) => this.messages.push(UiMessage {
                        from_user: false,
                        text: String::new(),
                        terms: Vec::new(),
                        passages: Vec::new(),
                        error: Some(error),
                    }),
                }
                this.sync_list(cx);
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    /// Tell the message list how many rows the conversation holds and keep
    /// the newest turn in view.
    fn sync_list(&mut self, cx: &mut Context<Self>) {
        let n = self.messages.len();
        self.list.update(cx, |list, cx| {
            list.reset(n, cx);
            list.scroll_to_end(cx);
        });
    }

    /// Measure the list again without moving it: expanding a card changes
    /// row heights in place, and yanking the viewport to the end would lose
    /// the card the user just opened.
    fn remeasure_list(&mut self, cx: &mut Context<Self>) {
        let n = self.messages.len();
        self.list.update(cx, |list, cx| {
            list.reset(n, cx);
        });
    }

    /// Open a passage card into the whole document, or fold it back to the
    /// snippet. The body is fetched once and cached; a failure reads as the
    /// card's text rather than silence.
    pub(crate) fn toggle_expand(&mut self, hash: String, cx: &mut Context<Self>) {
        if self.expanded.remove(&hash) {
            self.remeasure_list(cx);
            cx.notify();
            return;
        }
        let Backend::Ready(service) = &self.backend else {
            return;
        };
        let text = match service
            .lock()
            .expect("chat service lock")
            .document_text(&hash)
        {
            Ok(body) => body,
            Err(e) => format!("원문을 불러오지 못했습니다: {e:#}"),
        };
        self.full_texts.insert(hash.clone(), text);
        self.expanded.insert(hash);
        self.remeasure_list(cx);
        cx.notify();
    }

    /// Render one passage to PDF on a background thread and save it to
    /// Downloads. Typst compile plus the first system-font scan take
    /// seconds, so this never runs on the UI thread; the notice line reports
    /// where the file landed.
    #[cfg(feature = "pdf")]
    pub(crate) fn export_pdf(&mut self, hash: String, cx: &mut Context<Self>) {
        let Backend::Ready(service) = &self.backend else {
            return;
        };
        let service = service.clone();
        self.notice = Some("Rendering PDF…".to_string());
        cx.notify();
        cx.spawn(async move |view, cx| {
            let result = cx
                .background_executor()
                .spawn(async move {
                    let service = service.lock().expect("chat service lock");
                    match service.render_passage_pdf(&hash) {
                        Ok((stem, pdf)) => {
                            let path = std::env::var("HOME")
                                .map(|h| std::path::PathBuf::from(h).join("Downloads"))
                                .unwrap_or_else(|_| std::path::PathBuf::from("."))
                                .join(format!("{stem}.pdf"));
                            match std::fs::write(&path, pdf) {
                                Ok(()) => format!("Saved {}", path.display()),
                                Err(e) => format!("Could not write PDF: {e:#}"),
                            }
                        }
                        Err(e) => format!("PDF export failed: {e:#}"),
                    }
                })
                .await;
            let _ = view.update(cx, |this, cx| {
                this.notice = Some(result);
                cx.notify();
            });
        })
        .detach();
    }
}
