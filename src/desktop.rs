use std::{path::PathBuf, sync::mpsc, time::{Duration,Instant}};
use clap::Parser;
use eframe::egui::{self, Color32, RichText};
use zhishu::{client, error::Result, model::*, paths::Paths, protocol::Operation};

const INK: Color32 = Color32::from_rgb(34,48,59);
const GREEN: Color32 = Color32::from_rgb(26,113,91);
const MUTED: Color32 = Color32::from_rgb(105,121,128);
const BORDER: Color32 = Color32::from_rgb(211,223,219);
const BACKGROUND: Color32 = Color32::from_rgb(244,248,246);
const TINT: Color32 = Color32::from_rgb(230,242,235);
const RED: Color32 = Color32::from_rgb(180,62,55);
const CONTROL_HEIGHT: f32 = 40.0;

#[derive(Parser)]
struct Arguments {
    #[arg(long)] data_dir: Option<PathBuf>,
    #[arg(long,hide=true)] smoke_test: bool,
    #[arg(long,hide=true)] screenshot: Option<PathBuf>,
}

#[derive(Clone,Copy)]
enum Task { Status, Init, Search, List, Get, Save, Rate, Delete }

struct Editor {
    original: Option<(String,u64)>,
    input: ExperienceInput,
    tags: String,
    sources: String,
    scored: bool,
    score: u8,
    changed: bool,
}

impl Editor {
    fn new(entry: Option<&Experience>) -> Self {
        let mut input = entry.map(|e| e.content.clone()).unwrap_or_default();
        input.score = None;
        input.score_reason.clear();
        Self { original:entry.map(|e| (e.id.clone(),e.revision)),tags:input.tags.join(", "),sources:input.sources.join("\n"),input,scored:false,score:80,changed:false }
    }
}

struct App {
    paths: Paths,
    pending: Option<(Task,mpsc::Receiver<Result<serde_json::Value>>)>,
    query: String,
    keyword: bool,
    project: String,
    tags: String,
    hits: Vec<SearchHit>,
    selected: Option<Experience>,
    preserve_selection: bool,
    editor: Option<Editor>,
    notice: String,
    error: bool,
    model_present: bool,
    count: u64,
    browsing: bool,
    offset: usize,
    has_next: bool,
    ime_active: bool,
    settings: bool,
    offline_path: String,
    delete_confirm: bool,
    discard_confirm: bool,
    close_after_discard: bool,
    rating_open: bool,
    rating: u8,
    rating_enabled: bool,
    rating_reason: String,
    started: Instant,
    smoke_test: bool,
    screenshot: Option<PathBuf>,
    screenshot_requested: bool,
}

fn native_options() -> eframe::NativeOptions {
    eframe::NativeOptions {
        viewport:egui::ViewportBuilder::default().with_app_id("zhishu").with_inner_size([1180.0,780.0]).with_min_inner_size([900.0,620.0]),
        renderer:eframe::Renderer::Glow,
        ..Default::default()
    }
}

pub fn run() -> anyhow::Result<()> {
    let args = Arguments::parse();
    let paths = Paths::new(args.data_dir)?;
    eframe::run_native("知书 · 本地经验知识库",native_options(),Box::new(move |context| {
        let mut fonts = egui::FontDefinitions::default();
        fonts.font_data.insert("chinese".into(),egui::FontData::from_static(include_bytes!("../assets/DroidSansFallbackFull.ttf")).into());
        for family in [egui::FontFamily::Proportional,egui::FontFamily::Monospace] {
            fonts.families.entry(family).or_default().push("chinese".into());
        }
        context.egui_ctx.set_fonts(fonts);
        configure_style(&context.egui_ctx);
        let mut app = App {
            paths,pending:None,query:String::new(),keyword:false,project:String::new(),tags:String::new(),hits:Vec::new(),
            selected:None,preserve_selection:false,editor:None,notice:String::new(),error:false,model_present:false,count:0,browsing:true,offset:0,has_next:false,
            ime_active:false,settings:false,offline_path:String::new(),delete_confirm:false,discard_confirm:false,close_after_discard:false,rating_open:false,rating:80,rating_enabled:true,
            rating_reason:String::new(),started:Instant::now(),smoke_test:args.smoke_test,screenshot:args.screenshot,screenshot_requested:false,
        };
        app.start(Task::Status,Operation::Status,&context.egui_ctx);
        Ok(Box::new(app))
    })).map_err(|e| anyhow::anyhow!(e.to_string()))
}

impl App {
    fn start(&mut self, task: Task, operation: Operation, ctx: &egui::Context) {
        if self.pending.is_some() { return; }
        let paths = self.paths.clone();
        let context = ctx.clone();
        let (sender,receiver) = mpsc::sync_channel(1);
        std::thread::spawn(move || {
            let result = client::call(&paths,operation).and_then(|r| r.into_data());
            let _ = sender.send(result);
            context.request_repaint();
        });
        self.pending = Some((task,receiver));
        self.error = false;
        self.notice = match task { Task::Init => "正在准备本地模型，首次下载约 470 MB，请稍候…", _ => "正在处理…" }.into();
    }

    fn filter(&self) -> Filter {
        Filter { project:(!self.project.trim().is_empty()).then(|| self.project.trim().to_owned()),tags:split_tags(&self.tags) }
    }

    fn refresh(&mut self, ctx: &egui::Context) {
        if self.browsing {
            self.start(Task::List,Operation::List { filter:self.filter(),offset:self.offset,limit:51 },ctx);
        } else {
            self.start(Task::Search,Operation::Search { request:SearchRequest { query:self.query.clone(),mode:if self.keyword { SearchMode::Keyword } else { SearchMode::Hybrid },limit:20,filter:self.filter() } },ctx);
        }
    }

    fn poll(&mut self, ctx: &egui::Context) {
        let response = self.pending.as_ref().and_then(|(task,receiver)| match receiver.try_recv() {
            Ok(result) => Some((*task,result)),
            Err(mpsc::TryRecvError::Disconnected) => Some((*task,Err(zhishu::error::Error::Unavailable("后台任务意外结束".into())))),
            Err(mpsc::TryRecvError::Empty) => None,
        });
        let Some((task,response)) = response else { return; };
        self.pending = None;
        let result = response.and_then(|value| self.apply(task,value,ctx));
        if let Err(error) = result {
            self.notice = if self.preserve_selection { format!("内容已保存，但刷新列表失败：{error}") } else { error.to_string() };
            self.preserve_selection = false;
            self.error = true;
        }
    }

    fn apply(&mut self, task: Task, value: serde_json::Value, ctx: &egui::Context) -> Result<()> {
        match task {
            Task::Status => {
                self.count = value["entries"].as_u64().unwrap_or(0);
                self.model_present = value["model_files_present"].as_bool().unwrap_or(false);
                self.refresh(ctx);
            }
            Task::Init => {
                self.model_present = true;
                self.notice = "本地模型已准备好，后续检索无需联网。".into();
            }
            Task::Search => {
                let result: SearchResult = serde_json::from_value(value)?;
                self.hits = result.hits;
                self.notice = if self.hits.is_empty() { "未检索到符合条件的经验。".into() }
                    else { format!("找到 {} 条相关经验 · {} ms",self.hits.len(),result.elapsed_ms) };
                self.select_first();
            }
            Task::List => {
                let entries: Vec<Experience> = serde_json::from_value(value)?;
                self.has_next = entries.len()>50;
                self.hits = entries.into_iter().take(50).map(|experience| SearchHit { excerpt:String::new(),excerpt_start:0,excerpt_end:0,experience,mode:SearchMode::Keyword,relevance:0.0,semantic_similarity:None }).collect();
                self.notice = format!("按入库时间浏览 · 第 {} 页",self.offset/50+1);
                self.select_first();
            }
            Task::Get => { self.selected = Some(serde_json::from_value(value)?); self.notice.clear(); }
            Task::Save | Task::Rate => {
                self.selected = Some(serde_json::from_value(value)?);
                self.preserve_selection = true;
                self.editor = None;
                self.rating_open = false;
                self.refresh(ctx);
            }
            Task::Delete => {
                self.selected = None;
                self.delete_confirm = false;
                self.refresh(ctx);
            }
        }
        Ok(())
    }

    fn select_first(&mut self) {
        let current = self.selected.as_ref().and_then(|e| self.hits.iter().find(|h| h.experience.id==e.id));
        if self.preserve_selection {
            self.preserve_selection = false;
            self.notice = if current.is_some() { "已保存，列表已更新。" } else { "已保存；当前筛选或分页未包含此条经验，可在右侧继续查看。" }.into();
            return;
        }
        self.selected = current.or_else(|| self.hits.first()).map(|h| h.experience.clone());
    }

    fn toolbar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            let (rect,_) = ui.allocate_exact_size(egui::vec2(42.0,42.0),egui::Sense::hover());
            ui.painter().rect_filled(rect,12.0,GREEN);
            ui.painter().text(rect.center(),egui::Align2::CENTER_CENTER,"知",egui::FontId::proportional(25.0),Color32::WHITE);
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 2.0;
                ui.label(RichText::new("知书").size(25.0).strong());
                ui.label(RichText::new("让每一次解决，都成为下一次的经验").small().color(MUTED));
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center),|ui| {
                if ui.button("设置").clicked() { self.settings = true; }
                if ui.add_enabled(self.pending.is_none() && self.editor.is_none(),primary_button("＋ 新增经验")).clicked() { self.editor = Some(Editor::new(None)); }
                badge(ui,if self.model_present { "本地模型已就绪" } else { "模型待准备" });
            });
        });
        if self.editor.is_some() { return; }
        ui.add_space(12.0);
        let ime_event = ui.input(|i| i.events.iter().any(|e| matches!(e,egui::Event::Ime(_))));
        ui.add_enabled_ui(self.pending.is_none() && self.editor.is_none(),|ui| {
            ui.horizontal(|ui| {
                let width = (ui.available_width()-226.0).max(120.0);
                let search = ui.add_sized([width,CONTROL_HEIGHT],text_input(&mut self.query,"描述问题，或输入错误码、函数名…"));
                egui::ComboBox::from_id_salt("search-mode").width(116.0).selected_text(if self.keyword { "关键词" } else { "混合检索" }).show_ui(ui,|ui| {
                    ui.selectable_value(&mut self.keyword,false,"混合检索");
                    ui.selectable_value(&mut self.keyword,true,"关键词");
                });
                let enter = search.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) && !self.ime_active && !ime_event;
                let ready = !self.query.trim().is_empty();
                let click = ui.add_enabled(ready,primary_button("搜索").min_size(egui::vec2(90.0,CONTROL_HEIGHT))).clicked();
                if (click || enter) && ready && ui.is_enabled() {
                    self.browsing = false;
                    self.refresh(ui.ctx());
                }
            });
            ui.horizontal(|ui| {
                let field_width = ((ui.available_width()-360.0)/2.0).clamp(120.0,240.0);
                ui.label(RichText::new("项目").color(MUTED));
                ui.add_sized([field_width,CONTROL_HEIGHT],text_input(&mut self.project,"全部项目"));
                ui.label(RichText::new("标签").color(MUTED));
                ui.add_sized([field_width,CONTROL_HEIGHT],text_input(&mut self.tags,"多个标签用逗号分隔"));
                if ui.button("应用筛选").clicked() {
                    self.offset = 0;
                    self.refresh(ui.ctx());
                }
                if ui.button("浏览全部").on_hover_text("清空搜索和筛选，查看所有经验").clicked() {
                    self.query.clear();
                    self.project.clear();
                    self.tags.clear();
                    self.browsing = true;
                    self.offset = 0;
                    self.refresh(ui.ctx());
                }
            });
        });
    }

    fn results(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label(RichText::new(if self.browsing { "经验列表" } else { "检索结果" }).size(18.0).strong());
            ui.label(RichText::new(format!("{} 条",self.hits.len())).small().color(MUTED));
        });
        if self.editor.is_some() { ui.label(RichText::new("保存或取消编辑后可切换经验").small().color(MUTED)); }
        ui.add_space(4.0);
        if self.browsing && (self.offset>0 || self.has_next) {
            ui.horizontal(|ui| {
                if ui.add_enabled(self.offset>0 && self.pending.is_none() && self.editor.is_none(),egui::Button::new("上一页")).clicked() { self.offset = self.offset.saturating_sub(50); self.refresh(ui.ctx()); }
                ui.label(format!("{}",self.offset/50+1));
                if ui.add_enabled(self.has_next && self.pending.is_none() && self.editor.is_none(),egui::Button::new("下一页")).clicked() { self.offset += 50; self.refresh(ui.ctx()); }
            });
        }
        if self.hits.is_empty() {
            ui.add_space(20.0);
            ui.label(RichText::new(if self.pending.is_some() { "正在加载经验…" } else { "暂无相关经验" }).color(MUTED));
            ui.label(RichText::new("新增一条经验，或调整搜索与筛选条件。").small().color(MUTED));
        }
        egui::ScrollArea::vertical().id_salt("results").auto_shrink([false,false]).show_rows(ui,108.0,self.hits.len(),|ui,range| {
            for index in range {
                let hit = &self.hits[index];
                let score = hit.experience.content.score.map_or("未评分".into(),|s| format!("评分 {s}"));
                let project = if hit.experience.content.project.is_empty() { "未分类" } else { &hit.experience.content.project };
                let selected = self.selected.as_ref().is_some_and(|e| e.id==hit.experience.id);
                let (rect,response) = ui.allocate_exact_size(egui::vec2(ui.available_width(),108.0),egui::Sense::click());
                let hovered = response.hovered() && ui.is_enabled();
                ui.painter().rect(rect,10.0,if selected { TINT } else if hovered { Color32::WHITE } else { BACKGROUND },egui::Stroke::new(1.0_f32,if selected { GREEN } else { BORDER }),egui::StrokeKind::Inside);
                let mut card = ui.new_child(egui::UiBuilder::new().max_rect(rect.shrink(14.0)).layout(egui::Layout::top_down(egui::Align::Min)));
                card.spacing_mut().item_spacing.y = 7.0;
                card.add(egui::Label::new(RichText::new(&hit.experience.content.title).strong().color(if selected { GREEN } else { INK })).truncate());
                card.add(egui::Label::new(RichText::new(format!("{project} · {score}")).small().color(MUTED)).truncate());
                let preview = if hit.excerpt.is_empty() { &hit.experience.content.body } else { &hit.excerpt };
                card.add(egui::Label::new(RichText::new(preview.lines().next().unwrap_or_default()).small().color(MUTED)).truncate());
                let response = response.on_hover_text(&hit.experience.content.title).on_hover_cursor(egui::CursorIcon::PointingHand);
                if response.clicked() && self.pending.is_none() && self.editor.is_none() {
                    let id = hit.experience.id.clone();
                    self.start(Task::Get,Operation::Get { id },ui.ctx());
                }
            }
        });
    }

    fn detail(&mut self, ui: &mut egui::Ui) {
        let Some(entry) = self.selected.clone() else {
            ui.add_space((ui.available_height()*0.18).min(100.0));
            ui.vertical_centered(|ui| {
                ui.label(RichText::new("你的本地经验库").small().color(GREEN));
                ui.add_space(12.0);
                ui.label(RichText::new(if self.query.is_empty() && self.project.is_empty() && self.tags.is_empty() { "把解决过的问题，留给下一次" } else { "没有找到匹配的经验" }).size(25.0).strong());
                ui.add_space(8.0);
                ui.label(RichText::new("记录结论、适用条件和来源。\n下次遇到相似问题，从这里开始。").color(MUTED));
                ui.add_space(16.0);
                if ui.add_enabled(self.pending.is_none(),primary_button("＋ 记录一条经验")).clicked() { self.editor = Some(Editor::new(None)); }
                if !self.model_present && ui.button("准备本地模型").clicked() { self.settings = true; }
            });
            return;
        };
        ui.horizontal_wrapped(|ui| {
            ui.add_enabled_ui(self.pending.is_none(),|ui| {
                if ui.add(primary_button("编辑 / 纠错")).clicked() { self.editor = Some(Editor::new(Some(&entry))); }
                if ui.button("评分").clicked() {
                    self.rating = entry.content.score.unwrap_or(80);
                    self.rating_enabled = entry.content.score.is_some();
                    self.rating_reason = entry.content.score_reason.clone();
                    self.rating_open = true;
                }
            });
            if ui.button("复制正文").clicked() { ui.ctx().copy_text(entry.content.body.clone()); self.notice = "正文已复制".into(); self.error = false; }
            if ui.button("复制 JSON").clicked() {
                match serde_json::to_string_pretty(&entry) {
                    Ok(text) => { ui.ctx().copy_text(text); self.notice = "JSON 已复制".into(); self.error = false; }
                    Err(error) => { self.notice = error.to_string(); self.error = true; }
                }
            }
            if ui.add_enabled(self.pending.is_none(),egui::Button::new(RichText::new("删除").color(RED))).clicked() { self.delete_confirm = true; }
        });
        ui.add_space(8.0);
        egui::ScrollArea::vertical().id_salt(("detail",&entry.id)).auto_shrink([false,false]).show(ui,|ui| {
            ui.add(egui::Label::new(RichText::new(&entry.content.title).size(26.0).strong()).wrap());
            ui.horizontal_wrapped(|ui| {
                badge(ui,&entry.content.score.map_or("未评分".into(),|s| format!("评分 {s} / 100")));
                ui.label(RichText::new(format!("修订 {} · {}",entry.revision,date(entry.created_at_ms))).small().color(MUTED));
            });
            ui.add_space(8.0);
            egui::Frame::new().fill(BACKGROUND).corner_radius(10.0).inner_margin(16.0).show(ui,|ui| {
                ui.set_width(ui.available_width());
                field(ui,"项目 / 标签",&format!("{}   {}",if entry.content.project.is_empty() { "未分类" } else { &entry.content.project },entry.content.tags.join(" · ")),"");
                field(ui,"适用条件",&entry.content.applicability,"未提供，请在使用前核实");
                field(ui,"来源依据",&entry.content.sources.join("\n"),"未提供，评分不代表事实已验证");
                if !entry.content.score_reason.is_empty() { field(ui,"评分说明",&entry.content.score_reason,""); }
            });
            ui.add_space(12.0);
            ui.label(RichText::new("经验正文").size(18.0).strong());
            ui.add(egui::Label::new(&entry.content.body).selectable(true).wrap());
            ui.add_space(16.0);
            ui.label(RichText::new(format!("ID {}\n最后更新 {}",entry.id,date(entry.updated_at_ms))).small().weak());
            if !self.browsing && let Some(hit) = self.hits.iter().find(|h| h.experience.id==entry.id) {
                    ui.label(RichText::new(format!("检索相关性 {:.4} · 仅表示匹配程度",hit.relevance)).small().weak());
            }
        });
    }

    fn edit(&mut self, ui: &mut egui::Ui) {
        if self.pending.is_some() { ui.disable(); }
        let Some(editor) = self.editor.as_mut() else { return; };
        let mut save = false;
        let mut cancel = false;
        ui.horizontal(|ui| {
            ui.heading(if editor.original.is_some() { "编辑 / 纠错" } else { "新增经验" });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center),|ui| {
                save = ui.add(primary_button("保存经验")).clicked();
                cancel = ui.button("取消").clicked();
            });
        });
        ui.label(RichText::new(if editor.original.is_some() { "修改会替换原内容并清空旧评分；带 * 的项目为必填。" } else { "先记下问题与解决方式，其他信息可以逐步完善。" }).small().color(MUTED));
        if !self.model_present {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("保存经验需要先准备本地模型。").color(GREEN));
                if ui.button("去设置").clicked() { self.settings = true; }
            });
        }
        ui.add_space(4.0);
        egui::ScrollArea::vertical().id_salt(("edit",&editor.original)).auto_shrink([false,false]).show(ui,|ui| {
            ui.label(RichText::new("标题 *").strong());
            editor.changed |= ui.add(text_input(&mut editor.input.title,"用一句话概括问题与结论")).changed();
            ui.columns(2,|columns| {
                columns[0].label("项目");
                editor.changed |= columns[0].add(text_input(&mut editor.input.project,"例如：支付服务")).changed();
                columns[1].label("标签");
                editor.changed |= columns[1].add(text_input(&mut editor.tags,"例如：数据库, 排障")).changed();
            });
            ui.label(RichText::new("正文 *").strong());
            editor.changed |= ui.add(multiline_input(&mut editor.input.body,"遇到了什么问题？\n如何解决？\n如何确认结果？",10)).changed();
            ui.add_space(4.0);
            ui.label(RichText::new("补充背景").strong());
            ui.label(RichText::new("让经验更容易判断、验证和复用").small().color(MUTED));
            ui.label("适用条件");
            editor.changed |= ui.add(multiline_input(&mut editor.input.applicability,"适用版本、环境，以及问题的触发条件",3)).changed();
            ui.label("来源依据");
            editor.changed |= ui.add(multiline_input(&mut editor.sources,"代码位置、文档链接或验证记录，每行一项",3)).changed();
            editor.changed |= ui.checkbox(&mut editor.scored,"为本次内容明确评分").changed();
            if editor.scored {
                editor.changed |= ui.add(egui::Slider::new(&mut editor.score,0..=100).text("评分")).changed();
                editor.changed |= ui.add(multiline_input(&mut editor.input.score_reason,"说明评分的验证依据",2)).changed();
            }
            ui.add_space(8.0);
        });
        if save {
            if editor.input.title.trim().is_empty() || editor.input.body.trim().is_empty() {
                self.notice = "请填写标题和正文后再保存，内容已保留。".into();
                self.error = true;
                return;
            }
            if !self.model_present { self.settings = true; return; }
            editor.input.tags = split_tags(&editor.tags);
            editor.input.sources = editor.sources.lines().map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned).collect();
            editor.input.score = editor.scored.then_some(editor.score);
            if !editor.scored { editor.input.score_reason.clear(); }
            let operation = if let Some((id,revision)) = &editor.original {
                Operation::Update { id:id.clone(),if_revision:*revision,input:editor.input.clone() }
            } else { Operation::Add { id:uuid::Uuid::now_v7().to_string(),input:editor.input.clone() } };
            self.start(Task::Save,operation,ui.ctx());
        } else if cancel {
            if editor.changed { self.discard_confirm = true; } else { self.editor = None; }
        }
    }

    fn dialogs(&mut self, ctx: &egui::Context) {
        if self.settings {
            let mut open = true;
            egui::Window::new("本地检索设置").open(&mut open).collapsible(false).resizable(false).default_width(500.0).show(ctx,|ui| {
                ui.label(RichText::new("数据保存在本机").size(18.0).strong());
                ui.add(egui::Label::new(format!("数据目录：{}",self.paths.root.display())).wrap().selectable(true));
                ui.label(RichText::new("模型仅用于检索，不生成答案，也不自动评分。\n首次下载约 470 MB，准备完成后可离线使用。").color(MUTED));
                ui.add_space(6.0);
                ui.label("离线模型目录");
                ui.add(text_input(&mut self.offline_path,"可选，留空则自动下载模型"));
                if ui.add_enabled(self.pending.is_none(),primary_button("初始化 / 校验模型")).clicked() {
                    let offline_model = (!self.offline_path.trim().is_empty()).then(|| PathBuf::from(self.offline_path.trim()));
                    self.start(Task::Init,Operation::Init { offline_model, rerank_model: false, offline_rerank_model: None },ctx);
                }
                if self.pending.is_some() { ui.horizontal(|ui| { ui.spinner(); ui.label(&self.notice); }); }
                else if self.error { ui.colored_label(RED,&self.notice); }
                else if self.model_present { ui.colored_label(GREEN,"本地模型已就绪"); }
            });
            self.settings = open;
        }
        if self.delete_confirm && let Some(entry) = self.selected.clone() {
                let response = egui::Modal::new(egui::Id::new("delete-confirm")).frame(dialog_frame(ctx)).show(ctx,|ui| {
                    ui.set_width(420.0);
                    ui.heading("删除这条经验？");
                    ui.add(egui::Label::new(&entry.content.title).wrap());
                    ui.label(RichText::new("正文及检索索引会一并删除，此操作无法撤销。").color(MUTED));
                    ui.add_enabled_ui(self.pending.is_none(),|ui| {
                        ui.horizontal(|ui| {
                            if ui.button("保留经验").clicked() { self.delete_confirm = false; }
                            if ui.add(egui::Button::new(RichText::new("确认删除").color(Color32::WHITE)).fill(RED)).clicked() {
                                self.start(Task::Delete,Operation::Delete { id:entry.id.clone(),if_revision:entry.revision },ctx);
                            }
                        });
                    });
                    if self.error { ui.colored_label(RED,&self.notice); }
                });
                if response.should_close() && self.pending.is_none() { self.delete_confirm = false; }
        }
        if self.rating_open && let Some(entry) = self.selected.clone() {
                let response = egui::Modal::new(egui::Id::new("rating")).frame(dialog_frame(ctx)).show(ctx,|ui| {
                    ui.set_width(440.0);
                    ui.heading("评估经验");
                    ui.add(egui::Label::new(RichText::new(&entry.content.title).strong()).wrap());
                    ui.checkbox(&mut self.rating_enabled,"设置评分（取消勾选则清空）");
                    ui.add_enabled(self.rating_enabled,egui::Slider::new(&mut self.rating,0..=100).text("评分"));
                    ui.add_enabled(self.rating_enabled,multiline_input(&mut self.rating_reason,"说明验证依据与适用范围",4));
                    if ui.add_enabled(self.pending.is_none(),primary_button("保存评分")).clicked() {
                        self.start(Task::Rate,Operation::Rate { id:entry.id.clone(),if_revision:entry.revision,score:self.rating_enabled.then_some(self.rating),reason:self.rating_reason.clone() },ctx);
                    }
                    if ui.add_enabled(self.pending.is_none(),egui::Button::new("取消")).clicked() { self.rating_open = false; }
                    if self.error { ui.colored_label(RED,&self.notice); }
                });
                if response.should_close() && self.pending.is_none() { self.rating_open = false; }
        }
        if self.discard_confirm {
            let response = egui::Modal::new(egui::Id::new("discard-confirm")).frame(dialog_frame(ctx)).show(ctx,|ui| {
                ui.set_width(380.0);
                ui.heading("放弃未保存的内容？");
                ui.label(RichText::new("本次编辑尚未保存，放弃后无法恢复。").color(MUTED));
                ui.horizontal(|ui| {
                    if ui.add(primary_button("继续编辑")).clicked() { self.discard_confirm = false; self.close_after_discard = false; }
                    if ui.button("放弃修改").clicked() {
                        self.editor = None;
                        self.discard_confirm = false;
                        if self.close_after_discard { ctx.send_viewport_cmd(egui::ViewportCommand::Close); }
                    }
                });
            });
            if response.should_close() { self.discard_confirm = false; self.close_after_discard = false; }
        }
    }
}

impl eframe::App for App {
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll(ctx);
        if ctx.input(|input| input.viewport().close_requested()) && self.editor.as_ref().is_some_and(|editor| editor.changed) {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            if self.pending.is_none() { self.discard_confirm = true; self.close_after_discard = true; }
        }
        // Context methods must not be called while holding ctx.input's read lock.
        let events = ctx.input(|input| input.events.clone());
        for event in &events {
                match event {
                    egui::Event::Ime(egui::ImeEvent::Preedit(text)) => self.ime_active = !text.is_empty(),
                    egui::Event::Ime(egui::ImeEvent::Commit(_) | egui::ImeEvent::Disabled) => self.ime_active = false,
                    egui::Event::Screenshot { image,.. } => {
                        if let Some(path) = &self.screenshot
                            && let Err(error) = image::save_buffer(path,image.as_raw(),image.width() as u32,image.height() as u32,image::ColorType::Rgba8) {
                                eprintln!("Screenshot failed: {error}");
                        }
                        if self.smoke_test { ctx.send_viewport_cmd(egui::ViewportCommand::Close); }
                    }
                    _ => {}
                }
        }
        if self.smoke_test {
            if self.started.elapsed() > Duration::from_secs(3) && !self.screenshot_requested {
                self.screenshot_requested = true;
                if self.screenshot.is_some() { ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(Default::default())); }
                else { ctx.send_viewport_cmd(egui::ViewportCommand::Close); }
            }
            if self.started.elapsed() > Duration::from_secs(15) { ctx.send_viewport_cmd(egui::ViewportCommand::Close); }
            ctx.request_repaint_after(Duration::from_millis(100));
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        egui::Panel::top("toolbar").frame(egui::Frame::new().fill(Color32::WHITE).inner_margin(20.0)).show_inside(ui,|ui| {
            self.toolbar(ui);
        });
        egui::Panel::bottom("status").frame(egui::Frame::new().fill(if self.error { Color32::from_rgb(255,241,239) } else { BACKGROUND }).inner_margin(egui::Margin::symmetric(20,8))).show_inside(ui,|ui| {
            ui.horizontal(|ui| {
                if self.pending.is_some() { ui.spinner(); }
                ui.add(egui::Label::new(RichText::new(&self.notice).small().color(if self.error { RED } else { MUTED })).wrap());
            });
        });
        let max_sidebar = (ui.available_width()*0.36).clamp(260.0,440.0);
        egui::Panel::left("results").default_size(310.0).size_range(260.0..=max_sidebar).resizable(true).frame(egui::Frame::new().fill(BACKGROUND).inner_margin(16.0)).show_inside(ui,|ui| self.results(ui));
        egui::CentralPanel::default().frame(egui::Frame::new().fill(Color32::WHITE).inner_margin(24.0)).show_inside(ui,|ui| {
            if self.editor.is_some() { self.edit(ui); } else { self.detail(ui); }
        });
        self.dialogs(ui.ctx());
    }
}

fn configure_style(ctx: &egui::Context) {
    ctx.set_visuals(egui::Visuals::light());
    let mut style = (*ctx.global_style()).clone();
    style.text_styles.insert(egui::TextStyle::Body,egui::FontId::proportional(16.0));
    style.text_styles.insert(egui::TextStyle::Button,egui::FontId::proportional(16.0));
    style.text_styles.insert(egui::TextStyle::Small,egui::FontId::proportional(13.0));
    style.text_styles.insert(egui::TextStyle::Heading,egui::FontId::proportional(24.0));
    style.spacing.item_spacing = egui::vec2(10.0,10.0);
    style.spacing.button_padding = egui::vec2(12.0,10.0);
    style.spacing.interact_size.y = CONTROL_HEIGHT;
    // Keep the close icon outside egui's title-bar click area (a fixed 32 px inset).
    style.spacing.window_margin = egui::Margin::symmetric(20,4);
    style.spacing.scroll = egui::style::ScrollStyle::solid();
    style.visuals.override_text_color = Some(INK);
    style.visuals.weak_text_color = Some(MUTED);
    style.visuals.text_edit_bg_color = Some(Color32::from_rgb(249,251,250));
    style.visuals.panel_fill = BACKGROUND;
    style.visuals.window_fill = Color32::WHITE;
    style.visuals.window_corner_radius = egui::CornerRadius::same(12);
    style.visuals.window_stroke = egui::Stroke::new(1.0_f32,BORDER);
    style.visuals.selection.bg_fill = TINT;
    style.visuals.selection.stroke = egui::Stroke::new(1.5_f32,GREEN);
    for widget in [&mut style.visuals.widgets.noninteractive,&mut style.visuals.widgets.inactive] {
        widget.bg_stroke = egui::Stroke::new(1.0_f32,BORDER);
        widget.weak_bg_fill = Color32::WHITE;
        widget.corner_radius = egui::CornerRadius::same(8);
        widget.fg_stroke.color = INK;
    }
    for widget in [&mut style.visuals.widgets.hovered,&mut style.visuals.widgets.active,&mut style.visuals.widgets.open] {
        widget.bg_stroke = egui::Stroke::new(1.0_f32,GREEN);
        widget.weak_bg_fill = TINT;
        widget.bg_fill = TINT;
        widget.corner_radius = egui::CornerRadius::same(8);
        widget.fg_stroke.color = GREEN;
        widget.expansion = 0.0;
    }
    ctx.set_global_style(style);
}

fn primary_button(text: &str) -> egui::Button<'_> {
    egui::Button::new(RichText::new(text).color(Color32::WHITE)).fill(GREEN).stroke(egui::Stroke::NONE)
}

fn dialog_frame(ctx: &egui::Context) -> egui::Frame {
    egui::Frame::popup(&ctx.global_style()).inner_margin(24.0).corner_radius(12.0)
}

fn text_input<'a>(value: &'a mut String, hint: &'a str) -> egui::TextEdit<'a> {
    egui::TextEdit::singleline(value).hint_text(hint).desired_width(f32::INFINITY).margin(egui::Margin::symmetric(12,10)).vertical_align(egui::Align::Center)
}

fn multiline_input<'a>(value: &'a mut String, hint: &'a str, rows: usize) -> egui::TextEdit<'a> {
    egui::TextEdit::multiline(value).hint_text(hint).desired_width(f32::INFINITY).desired_rows(rows).margin(12.0)
}

fn badge(ui: &mut egui::Ui, text: &str) {
    egui::Frame::new().fill(TINT).corner_radius(6.0).inner_margin(egui::Margin::symmetric(9,5)).show(ui,|ui| {
        ui.label(RichText::new(text).small().color(GREEN));
    });
}

fn split_tags(value: &str) -> Vec<String> {
    value.split([',','，']).map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned).collect()
}

fn field(ui: &mut egui::Ui, name: &str, text: &str, empty: &str) {
    ui.label(RichText::new(name).small().color(MUTED));
    ui.add(egui::Label::new(if text.is_empty() { empty } else { text }).selectable(true).wrap());
}

fn date(milliseconds: i64) -> String {
    chrono::DateTime::from_timestamp_millis(milliseconds).map(|d| d.with_timezone(&chrono::Local).format("%Y-%m-%d %H:%M").to_string()).unwrap_or_else(|| "未知时间".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_identity_matches_linux_desktop_entry() {
        let entry_path = std::path::Path::new("assets/zhishu.desktop");
        let entry = include_str!("../assets/zhishu.desktop");
        let options = native_options();
        let app_id = options.viewport.app_id.as_deref().expect("Window must identify its desktop entry");
        assert_eq!(Some(app_id),entry_path.file_stem().and_then(|name| name.to_str()));
        assert!(entry.lines().any(|line| line==format!("StartupWMClass={app_id}")));
    }

    fn app() -> App {
        App {
            paths:Paths { root:PathBuf::from(".local/ui-test") },pending:None,query:String::new(),keyword:false,
            project:String::new(),tags:String::new(),hits:Vec::new(),selected:None,preserve_selection:false,
            editor:None,notice:String::new(),error:false,model_present:true,count:0,browsing:true,offset:0,
            has_next:false,ime_active:false,settings:false,offline_path:String::new(),delete_confirm:false,
            discard_confirm:false,close_after_discard:false,rating_open:false,rating:80,rating_enabled:true,
            rating_reason:String::new(),started:Instant::now(),smoke_test:false,screenshot:None,screenshot_requested:false,
        }
    }

    fn entry(index: usize) -> Experience {
        Experience { id:index.to_string(),content:ExperienceInput { title:format!("Entry {index}"),body:"Synthetic UI regression".into(),..Default::default() },revision:1,created_at_ms:0,updated_at_ms:0 }
    }

    #[test]
    fn pagination_does_not_offer_an_empty_next_page() {
        let ctx = egui::Context::default();
        let mut app = app();
        for count in [0,49,50,51] {
            let entries: Vec<_> = (0..count).map(entry).collect();
            app.apply(Task::List,serde_json::to_value(entries).unwrap(),&ctx).unwrap();
            assert_eq!(app.hits.len(),count.min(50));
            assert_eq!(app.has_next,count>50);
        }
    }

    #[test]
    fn saved_entry_stays_visible_outside_current_filter_until_navigation() {
        let ctx = egui::Context::default();
        let mut app = app();
        app.selected = Some(entry(99));
        app.preserve_selection = true;
        app.apply(Task::List,serde_json::to_value(vec![entry(1)]).unwrap(),&ctx).unwrap();
        assert_eq!(app.selected.as_ref().unwrap().id,"99");
        assert!(app.notice.contains("已保存"));
        app.apply(Task::List,serde_json::json!([]),&ctx).unwrap();
        assert!(app.selected.is_none());
    }

    #[test]
    fn empty_form_save_keeps_editor_and_reports_required_fields() {
        let ctx = egui::Context::default();
        configure_style(&ctx);
        let mut app = app();
        app.editor = Some(Editor::new(None));
        let render = |app: &mut App, events| ctx.run_ui(egui::RawInput {
            screen_rect:Some(egui::Rect::from_min_size(egui::Pos2::ZERO,egui::vec2(900.0,620.0))),events,..Default::default()
        },|ui| { egui::CentralPanel::default().show_inside(ui,|ui| app.edit(ui)); });
        let output = render(&mut app,Vec::new());
        let save = output.shapes.iter().find_map(|shape| match &shape.shape {
            egui::Shape::Text(text) if text.galley.job.text=="保存经验" => Some(text.pos+text.galley.rect.center().to_vec2()),
            _ => None,
        }).expect("Save button must be visible at the minimum window size");
        for pressed in [true,false] {
            render(&mut app,vec![egui::Event::PointerMoved(save),egui::Event::PointerButton { pos:save,button:egui::PointerButton::Primary,pressed,modifiers:egui::Modifiers::NONE }]);
        }
        assert!(app.editor.is_some());
        assert!(app.pending.is_none());
        assert!(app.error);
        assert!(app.notice.contains("标题和正文"));
    }

    #[test]
    fn settings_close_button_closes_and_can_be_reopened() {
        let ctx = egui::Context::default();
        configure_style(&ctx);
        let mut app = app();
        let render = |app: &mut App, events| ctx.run_ui(egui::RawInput {
            screen_rect:Some(egui::Rect::from_min_size(egui::Pos2::ZERO,egui::vec2(900.0,620.0))),events,..Default::default()
        },|ui| app.dialogs(ui.ctx()));
        for offset in [-5.0,0.0,5.0] {
            app.settings = true;
            render(&mut app,Vec::new());
            let output = render(&mut app,Vec::new());
            let close = output.shapes.iter().find_map(|shape| match &shape.shape {
                egui::Shape::LineSegment { points,.. }
                    if (points[1].x-points[0].x).abs()>4.0 && (points[1].y-points[0].y).abs()>4.0 => Some(points[0].lerp(points[1],0.5)),
                _ => None,
            }).expect("Settings title bar must show its close icon")+egui::vec2(offset,0.0);
            render(&mut app,vec![egui::Event::PointerMoved(close)]);
            for pressed in [true,false] {
                render(&mut app,vec![egui::Event::PointerButton { pos:close,button:egui::PointerButton::Primary,pressed,modifiers:egui::Modifiers::NONE }]);
            }
            assert!(!app.settings,"Clicking the X at offset {offset} must close settings");
            render(&mut app,Vec::new());
            assert!(!app.settings,"Settings must remain closed on the following frame");
        }
    }
}
