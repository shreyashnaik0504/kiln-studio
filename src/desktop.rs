use crate::hardware::quiet_cmd;
use crate::registry::KilnPaths;
use crate::server::spawn_background_server;
use serde::{Deserialize, Serialize};
use std::ffi::c_void;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use tao::dpi::{LogicalPosition, LogicalSize, PhysicalPosition, PhysicalSize};
use tao::event::{Event, WindowEvent};
use tao::event_loop::{ControlFlow, EventLoopBuilder};
#[cfg(target_os = "windows")]
use tao::platform::windows::{WindowBuilderExtWindows, WindowExtWindows};
use tao::window::{Icon as WindowIcon, Theme, Window, WindowBuilder};
use tray_icon::menu::{Menu, MenuEvent, MenuItem, PredefinedMenuItem};
use tray_icon::{Icon as TrayIconImg, MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use wry::{WebContext, WebViewBuilder};

const ICON_32_RGBA: &[u8] = include_bytes!("../assets/kiln_32.rgba");

#[cfg(target_os = "windows")]
fn trim_working_set() {
    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn SetProcessWorkingSetSize(h_process: isize, min_size: usize, max_size: usize) -> i32;
    }
    unsafe {
        let _ = SetProcessWorkingSetSize(GetCurrentProcess(), usize::MAX, usize::MAX);
    }
}

#[cfg(not(target_os = "windows"))]
fn trim_working_set() {}

#[derive(Debug)]
enum UserEvent {
    TrayIcon(TrayIconEvent),
    TrayMenu(MenuEvent),
    SetTheme(bool),
    ToggleMini,
    HideMini,
    DragMini,
    TrimMemory,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct WindowStatePref {
    x: i32,
    y: i32,
    width: u32,
    height: u32,
    maximized: bool,
}

fn window_pref_path(paths: &KilnPaths) -> PathBuf {
    paths.root.join("window.json")
}

fn load_window_pref(paths: &KilnPaths) -> Option<WindowStatePref> {
    let raw = fs::read_to_string(window_pref_path(paths)).ok()?;
    serde_json::from_str(&raw).ok()
}

fn save_window_pref(paths: &KilnPaths, window: &Window) {
    let pos = window.outer_position().unwrap_or(PhysicalPosition::new(80, 60));
    let sz = window.inner_size();
    let pref = WindowStatePref {
        x: pos.x,
        y: pos.y,
        width: sz.width.max(960),
        height: sz.height.max(600),
        maximized: window.is_maximized(),
    };
    if let Ok(json) = serde_json::to_string_pretty(&pref) {
        let _ = fs::write(window_pref_path(paths), json);
    }
}

#[cfg(target_os = "windows")]
#[repr(C)]
struct Margins {
    cx_left_width: i32,
    cx_right_width: i32,
    cy_top_height: i32,
    cy_bottom_height: i32,
}

#[cfg(target_os = "windows")]
#[link(name = "dwmapi")]
extern "system" {
    fn DwmSetWindowAttribute(
        hwnd: isize,
        dw_attribute: u32,
        pv_attribute: *const c_void,
        cb_attribute: u32,
    ) -> i32;
    fn DwmExtendFrameIntoClientArea(hwnd: isize, p_mar_inset: *const Margins) -> i32;
}

#[cfg(target_os = "windows")]
fn apply_dwm_appearance(window: &Window, dark: bool, round_corners: bool, enable_mica: bool) {
    let hwnd = window.hwnd();
    let dark_val: i32 = if dark { 1 } else { 0 };
    unsafe {
        let _ = DwmSetWindowAttribute(
            hwnd,
            20,
            &dark_val as *const i32 as *const c_void,
            std::mem::size_of::<i32>() as u32,
        );
        let caption_color: u32 = if dark { 0x000c_0b0b } else { 0x00f9_fafa };
        let _ = DwmSetWindowAttribute(
            hwnd,
            35,
            &caption_color as *const u32 as *const c_void,
            std::mem::size_of::<u32>() as u32,
        );
        if enable_mica {
            let margins = Margins {
                cx_left_width: -1,
                cx_right_width: -1,
                cy_top_height: -1,
                cy_bottom_height: -1,
            };
            let _ = DwmExtendFrameIntoClientArea(hwnd, &margins);
            let mica: i32 = 2;
            let _ = DwmSetWindowAttribute(
                hwnd,
                38,
                &mica as *const i32 as *const c_void,
                std::mem::size_of::<i32>() as u32,
            );
        }
        if round_corners {
            let pref: i32 = 2;
            let _ = DwmSetWindowAttribute(
                hwnd,
                33,
                &pref as *const i32 as *const c_void,
                std::mem::size_of::<i32>() as u32,
            );
        }
    }
}

#[cfg(not(target_os = "windows"))]
fn apply_dwm_appearance(_window: &Window, _dark: bool, _round_corners: bool, _enable_mica: bool) {}

#[cfg(target_os = "windows")]
fn spawn_global_hotkey_listener(proxy: tao::event_loop::EventLoopProxy<UserEvent>) {
    std::thread::spawn(move || {
        #[repr(C)]
        struct Point {
            x: i32,
            y: i32,
        }
        #[repr(C)]
        struct Msg {
            hwnd: isize,
            message: u32,
            w_param: usize,
            l_param: isize,
            time: u32,
            pt: Point,
        }
        #[link(name = "user32")]
        extern "system" {
            fn RegisterHotKey(h_wnd: isize, id: i32, fs_modifiers: u32, vk: u32) -> i32;
            fn GetMessageW(lp_msg: *mut Msg, h_wnd: isize, min: u32, max: u32) -> i32;
        }
        const MOD_CONTROL: u32 = 0x0002;
        const MOD_SHIFT: u32 = 0x0004;
        const MOD_NOREPEAT: u32 = 0x4000;
        const VK_SPACE: u32 = 0x20;
        const WM_HOTKEY: u32 = 0x0312;

        unsafe {
            if RegisterHotKey(0, 1, MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT, VK_SPACE) == 0 {
                return;
            }
            let mut msg = Msg {
                hwnd: 0,
                message: 0,
                w_param: 0,
                l_param: 0,
                time: 0,
                pt: Point { x: 0, y: 0 },
            };
            while GetMessageW(&mut msg as *mut Msg, 0, 0, 0) > 0 {
                if msg.message == WM_HOTKEY {
                    let _ = proxy.send_event(UserEvent::ToggleMini);
                }
            }
        }
    });
}

#[cfg(not(target_os = "windows"))]
fn spawn_global_hotkey_listener(_proxy: tao::event_loop::EventLoopProxy<UserEvent>) {}

pub fn launch_desktop_window(
    preferred_port: u16,
    ctx_size: u32,
    backend: String,
    paths: KilnPaths,
) -> Result<(), String> {
    paths.ensure_initialized()?;
    let webview_dir = paths.root.join("webview2");
    fs::create_dir_all(&webview_dir)
        .map_err(|e| format!("Failed creating WebView2 cache dir {}: {e}", webview_dir.display()))?;

    let saved_pref = load_window_pref(&paths);
    let paths_save = paths.clone();
    let server = spawn_background_server(preferred_port, ctx_size, backend, paths)?;
    let url = server.url.clone();
    let mini_url = format!("{url}/?mini=1");
    let token_json = serde_json::to_string(&server.api_token).unwrap_or_else(|_| "\"\"".into());

    if std::env::var_os("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS").is_none() {
        std::env::set_var(
            "WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS",
            "--disable-background-networking --disable-gpu-shader-disk-cache --js-flags=--optimize-for-size",
        );
    }
    let event_loop = EventLoopBuilder::<UserEvent>::with_user_event().build();
    let trim_proxy = event_loop.create_proxy();
    std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_secs(6));
        let _ = trim_proxy.send_event(UserEvent::TrimMemory);
        loop {
            std::thread::sleep(std::time::Duration::from_secs(30));
            let _ = trim_proxy.send_event(UserEvent::TrimMemory);
        }
    });
    let tray_proxy = event_loop.create_proxy();
    TrayIconEvent::set_event_handler(Some(move |event| {
        let _ = tray_proxy.send_event(UserEvent::TrayIcon(event));
    }));
    let menu_proxy = event_loop.create_proxy();
    MenuEvent::set_event_handler(Some(Arc::new(move |event| {
        let _ = menu_proxy.send_event(UserEvent::TrayMenu(event));
    })));
    spawn_global_hotkey_listener(event_loop.create_proxy());

    let win_icon = WindowIcon::from_rgba(ICON_32_RGBA.to_vec(), 32, 32).ok();
    let mut builder = WindowBuilder::new()
        .with_title("kiln Studio")
        .with_min_inner_size(LogicalSize::new(960.0, 600.0))
        .with_transparent(true)
        .with_theme(Some(Theme::Dark));
    if let Some(ref p) = saved_pref {
        builder = builder
            .with_inner_size(PhysicalSize::new(p.width, p.height))
            .with_position(PhysicalPosition::new(p.x, p.y))
            .with_maximized(p.maximized);
    } else {
        builder = builder.with_inner_size(LogicalSize::new(1360.0, 860.0));
    }
    if let Some(ico) = win_icon.clone() {
        builder = builder.with_window_icon(Some(ico));
    }
    let window = builder
        .build(&event_loop)
        .map_err(|e| format!("Failed creating native Win11 window: {e}"))?;
    apply_dwm_appearance(&window, true, false, true);

    let mut mini_builder = WindowBuilder::new()
        .with_title("kiln Quick Ask")
        .with_decorations(false)
        .with_always_on_top(true)
        .with_visible(false)
        .with_resizable(false)
        .with_inner_size(LogicalSize::new(660.0, 440.0))
        .with_theme(Some(Theme::Dark));
    #[cfg(target_os = "windows")]
    {
        mini_builder = mini_builder.with_skip_taskbar(true).with_undecorated_shadow(true);
    }
    if let Some(ico) = win_icon {
        mini_builder = mini_builder.with_window_icon(Some(ico));
    }
    let mini_window = mini_builder
        .build(&event_loop)
        .map_err(|e| format!("Failed creating Mini-Kiln window: {e}"))?;
    apply_dwm_appearance(&mini_window, true, true, false);

    let tray_menu = Menu::new();
    let item_show = MenuItem::new("Show kiln Studio", true, None);
    let item_mini = MenuItem::new("Quick Ask (Ctrl+Shift+Space)", true, None);
    let item_hide = MenuItem::new("Minimize to Tray (Keep API Running)", true, None);
    let item_web = MenuItem::new("Open Web UI in Browser", true, None);
    let item_quit = MenuItem::new("Quit kiln Studio", true, None);
    let _ = tray_menu.append_items(&[
        &item_show,
        &item_mini,
        &item_hide,
        &item_web,
        &PredefinedMenuItem::separator(),
        &item_quit,
    ]);
    let show_id = item_show.id().clone();
    let mini_id = item_mini.id().clone();
    let hide_id = item_hide.id().clone();
    let web_id = item_web.id().clone();
    let quit_id = item_quit.id().clone();

    let _tray_icon = TrayIconImg::from_rgba(ICON_32_RGBA.to_vec(), 32, 32)
        .ok()
        .and_then(|ico| {
            TrayIconBuilder::new()
                .with_menu(Box::new(tray_menu))
                .with_tooltip(format!("kiln Studio · OpenAI API at {url}"))
                .with_icon(ico)
                .build()
                .ok()
        });

    let init_js = format!(
        r#"(() => {{
            window.__KILN_TOKEN__ = {token_json};
            window.__KILN_DESKTOP__ = true;
            const origFetch = window.fetch.bind(window);
            window.fetch = (input, init = {{}}) => {{
                const url = typeof input === 'string' ? input : (input && input.url) || '';
                if (url.startsWith('/') || url.startsWith(location.origin)) {{
                    const headers = new Headers(init.headers || {{}});
                    if (!headers.has('Authorization')) headers.set('Authorization', 'Bearer ' + window.__KILN_TOKEN__);
                    init = {{ ...init, headers }};
                }}
                return origFetch(input, init);
            }};
            window.addEventListener('keydown', e => {{
                if (e.key === 'F5' || ((e.ctrlKey || e.metaKey) && (e.key.toLowerCase() === 'r' || e.key === '+' || e.key === '-' || e.key === '0'))) e.preventDefault();
            }}, true);
            window.addEventListener('wheel', e => {{ if (e.ctrlKey) e.preventDefault(); }}, {{ passive: false }});
            window.addEventListener('dragover', e => e.preventDefault());
            window.addEventListener('drop', e => e.preventDefault());
            window.addEventListener('contextmenu', e => {{
                if (!e.target.closest('input, textarea, .msg-body')) e.preventDefault();
            }});
        }})();"#
    );

    let mut web_context = WebContext::new(Some(webview_dir));
    let ipc_proxy = event_loop.create_proxy();
    let _webview = WebViewBuilder::new_with_web_context(&mut web_context)
        .with_transparent(true)
        .with_background_color((11, 11, 12, 0))
        .with_initialization_script(&init_js)
        .with_url(&url)
        .with_ipc_handler(move |req| match req.body().as_str() {
            "theme:light" => {
                let _ = ipc_proxy.send_event(UserEvent::SetTheme(false));
            }
            "theme:dark" => {
                let _ = ipc_proxy.send_event(UserEvent::SetTheme(true));
            }
            "mini:toggle" => {
                let _ = ipc_proxy.send_event(UserEvent::ToggleMini);
            }
            _ => {}
        })
        .build(&window)
        .map_err(|e| format!("Failed initializing WebView2: {e}"))?;

    let mini_ipc_proxy = event_loop.create_proxy();
    let _mini_webview = WebViewBuilder::new_with_web_context(&mut web_context)
        .with_background_color((11, 11, 12, 255))
        .with_initialization_script(&init_js)
        .with_url(&mini_url)
        .with_ipc_handler(move |req| match req.body().as_str() {
            "mini:hide" => {
                let _ = mini_ipc_proxy.send_event(UserEvent::HideMini);
            }
            "mini:drag" => {
                let _ = mini_ipc_proxy.send_event(UserEvent::DragMini);
            }
            _ => {}
        })
        .build(&mini_window)
        .map_err(|e| format!("Failed initializing Mini-Kiln WebView2: {e}"))?;

    let main_id = window.id();
    let mini_win_id = mini_window.id();
    let mut server_opt = Some(server);

    event_loop.run(move |event, _, control_flow| {
        *control_flow = ControlFlow::Wait;
        match event {
            Event::UserEvent(UserEvent::TrimMemory) => {
                trim_working_set();
            }
            Event::WindowEvent {
                window_id,
                event: WindowEvent::CloseRequested,
                ..
            } => {
                if window_id == mini_win_id {
                    mini_window.set_visible(false);
                } else if window_id == main_id {
                    save_window_pref(&paths_save, &window);
                    let _ = server_opt.take();
                    *control_flow = ControlFlow::Exit;
                }
            }
            Event::UserEvent(UserEvent::SetTheme(dark)) => {
                let theme = if dark { Theme::Dark } else { Theme::Light };
                window.set_theme(Some(theme));
                mini_window.set_theme(Some(theme));
                apply_dwm_appearance(&window, dark, false, true);
                apply_dwm_appearance(&mini_window, dark, true, false);
            }
            Event::UserEvent(UserEvent::ToggleMini) => {
                if mini_window.is_visible() {
                    mini_window.set_visible(false);
                } else {
                    if let Some(mon) = mini_window.current_monitor().or_else(|| window.current_monitor()) {
                        let scale = mon.scale_factor();
                        let ms = mon.size().to_logical::<f64>(scale);
                        let mp = mon.position().to_logical::<f64>(scale);
                        let x = mp.x + (ms.width - 660.0) / 2.0;
                        let y = mp.y + (ms.height - 440.0) * 0.28;
                        mini_window.set_outer_position(LogicalPosition::new(x, y));
                    }
                    mini_window.set_visible(true);
                    mini_window.set_focus();
                }
            }
            Event::UserEvent(UserEvent::HideMini) => {
                mini_window.set_visible(false);
            }
            Event::UserEvent(UserEvent::DragMini) => {
                let _ = mini_window.drag_window();
            }
            Event::UserEvent(UserEvent::TrayIcon(ev)) => {
                if let TrayIconEvent::Click {
                    button: MouseButton::Left,
                    button_state: MouseButtonState::Up,
                    ..
                } = ev
                {
                    window.set_visible(true);
                    window.set_minimized(false);
                    window.set_focus();
                }
            }
            Event::UserEvent(UserEvent::TrayMenu(ev)) => {
                if ev.id == show_id {
                    window.set_visible(true);
                    window.set_minimized(false);
                    window.set_focus();
                } else if ev.id == mini_id {
                    mini_window.set_visible(true);
                    mini_window.set_focus();
                } else if ev.id == hide_id {
                    window.set_visible(false);
                    trim_working_set();
                } else if ev.id == web_id {
                    let _ = quiet_cmd("cmd").args(["/C", "start", "", &url]).spawn();
                } else if ev.id == quit_id {
                    let _ = server_opt.take();
                    *control_flow = ControlFlow::Exit;
                }
            }
            _ => {}
        }
    });
}
