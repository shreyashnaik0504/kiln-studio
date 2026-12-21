fn main() {
    println!("cargo:rerun-if-changed=assets/kiln.ico");
    #[cfg(target_os = "windows")]
    {
        let mut res = winres::WindowsResource::new();
        res.set_icon("assets/kiln.ico");
        res.set("ProductName", "kiln Studio");
        res.set("FileDescription", "kiln Local LLM Engine & QLoRA Forge");
        let _ = res.compile();
    }
}
