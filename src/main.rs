use clap::Parser;
use kiln::bench::{self, BenchOptions};
use kiln::catalog::{evaluate_catalog, FitStatus, TrainStatus};
use kiln::cli::{
    AdapterAction, Cli, Commands, DatasetAction, ProfileAction, RuntimeAction, TrainerAction,
};
use kiln::desktop;
use kiln::display;
use kiln::gguf_export;
use kiln::hardware::HardwareProfile;
use kiln::hf;
use kiln::registry::{KilnPaths, LocalProfileRecord};
use kiln::runner::{self, RunOptions};
use kiln::runtime::{self, RuntimeBackend};
use kiln::server::{self, ServeOptions};
use kiln::trainer::{self, TrainOptions};
use kiln::dataset;
use serde::Serialize;

#[derive(Serialize)]
struct DoctorJson<'a> {
    hardware: &'a HardwareProfile,
    paths: &'a KilnPaths,
}

fn main() {
    if let Err(err) = run() {
        eprintln!("kiln error: {err}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let cli = Cli::parse();
    let paths = KilnPaths::resolve();

    match cli.command {
        Commands::Init => {
            let reg = paths.ensure_initialized()?;
            if cli.json {
                let out = serde_json::json!({
                    "initialized": true,
                    "paths": paths,
                    "models_count": reg.models.len(),
                    "adapters_count": reg.adapters.len(),
                });
                println!("{}", serde_json::to_string_pretty(&out).unwrap());
            } else {
                println!("Initialized kiln workspace at {}", paths.root.display());
                display::print_paths(&paths);
            }
        }
        Commands::Paths => {
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&paths).unwrap());
            } else {
                display::print_paths(&paths);
            }
        }
        Commands::Doctor => {
            let hw = HardwareProfile::detect(&paths.root);
            if cli.json {
                let payload = DoctorJson {
                    hardware: &hw,
                    paths: &paths,
                };
                println!("{}", serde_json::to_string_pretty(&payload).unwrap());
            } else {
                display::print_doctor(&hw, &paths);
            }
        }
        Commands::Catalog => {
            let hw = HardwareProfile::detect(&paths.root);
            let evaluated = evaluate_catalog(&hw);
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&evaluated).unwrap());
            } else {
                display::print_model_table(
                    "kiln catalog — Starter Open-Weight Models vs Your Hardware",
                    &evaluated,
                );
            }
        }
        Commands::Recommend { trainable_only } => {
            let hw = HardwareProfile::detect(&paths.root);
            let evaluated: Vec<_> = evaluate_catalog(&hw)
                .into_iter()
                .filter(|item| {
                    let infer_ok = !matches!(item.inference_fit, FitStatus::TooLarge);
                    if trainable_only {
                        infer_ok
                            && !matches!(item.training_fit, TrainStatus::NeedsCloudOrMoreVram)
                    } else {
                        infer_ok
                    }
                })
                .collect();

            if cli.json {
                println!("{}", serde_json::to_string_pretty(&evaluated).unwrap());
            } else {
                let title = if trainable_only {
                    "kiln recommend — Best Local QLoRA-Trainable Models for Your Hardware"
                } else {
                    "kiln recommend — Best Models Fitting Your Active Hardware"
                };
                display::print_model_table(title, &evaluated);
            }
        }
        Commands::Search { query, limit } => {
            let results = hf::search_gguf_models(&query, limit)?;
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&results).unwrap());
            } else {
                display::print_search_results(&query, &results);
            }
        }
        Commands::Files { target } => {
            let (repo, _, _) = hf::resolve_target(&target).ok_or_else(|| {
                format!("Unknown catalog alias '{target}'. Pass a catalog ID or owner/repo-GGUF.")
            })?;
            let files = hf::list_repo_gguf_files(&repo)?;
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&files).unwrap());
            } else {
                display::print_repo_files(&repo, &files);
            }
        }
        Commands::Pull {
            target,
            quant,
            file,
            force,
        } => {
            let hw = HardwareProfile::detect(&paths.root);
            let outcome = hf::pull_model(
                &target,
                quant.as_deref(),
                file.as_deref(),
                force,
                &paths,
                &hw,
                cli.json,
            )?;
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&outcome).unwrap());
            } else {
                display::print_pull_outcome(&outcome);
            }
        }
        Commands::Run {
            target,
            prompt,
            system,
            lora,
            ctx,
            temp,
            max_tokens,
            gpu_layers,
            backend,
            auto_pull,
        } => {
            let hw = HardwareProfile::detect(&paths.root);
            let opts = RunOptions {
                model_target: target,
                prompt,
                system_prompt: system,
                lora,
                ctx_size: ctx,
                temperature: temp,
                max_tokens,
                gpu_layers,
                backend,
                auto_pull,
                json: cli.json,
            };
            runner::run_model(opts, &paths, &hw)?;
        }
        Commands::Serve {
            host,
            port,
            ctx,
            backend,
            no_open,
        } => {
            let opts = ServeOptions {
                host,
                port,
                ctx_size: ctx,
                backend,
                open_browser: !no_open && !cli.json,
            };
            server::run_server(opts, paths)?;
        }
        Commands::App { port, ctx, backend } => {
            desktop::launch_desktop_window(port, ctx, backend, paths)?;
        }
        Commands::Bench {
            target,
            lora,
            runs,
            tokens,
            ctx,
            backend,
            history,
        } => {
            if history || target.is_none() {
                let records = bench::load_benchmarks(&paths);
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&records).unwrap());
                } else {
                    display::print_benchmark_history(&records);
                }
            } else if let Some(model_target) = target {
                let hw = HardwareProfile::detect(&paths.root);
                let opts = BenchOptions {
                    model_target,
                    lora,
                    runs,
                    max_tokens: tokens,
                    ctx_size: ctx,
                    backend,
                    vram_compression: "balanced".to_string(),
                    quiet: cli.json,
                };
                let rec = bench::run_benchmark(opts, &paths, &hw)?;
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&rec).unwrap());
                } else {
                    display::print_benchmark_record(&rec);
                }
            }
        }
        Commands::Dataset { action } => match action {
            DatasetAction::Import {
                file,
                name,
                val_ratio,
                system,
            } => {
                let preview = dataset::import_dataset_from_file(
                    &file,
                    &name,
                    val_ratio,
                    system.as_deref(),
                    &paths,
                )?;
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&preview).unwrap());
                } else {
                    display::print_dataset_preview(&preview);
                }
            }
            DatasetAction::List => {
                let list = dataset::list_datasets(&paths)?;
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&list).unwrap());
                } else {
                    display::print_dataset_list(&list);
                }
            }
            DatasetAction::Preview { name, rows } => {
                let preview = dataset::preview_dataset(&name, rows, &paths)?;
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&preview).unwrap());
                } else {
                    display::print_dataset_preview(&preview);
                }
            }
            DatasetAction::Rm { name } => {
                dataset::remove_dataset(&name, &paths)?;
                if cli.json {
                    println!("{}", serde_json::json!({ "deleted": name }));
                } else {
                    println!("Removed dataset '{name}'.");
                }
            }
        },
        Commands::Trainer { action } => match action {
            TrainerAction::Setup { cpu } => {
                let hw = HardwareProfile::detect(&paths.root);
                let st = trainer::setup_trainer_env(&paths, &hw, cpu, cli.json)?;
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&st).unwrap());
                } else {
                    display::print_trainer_status(&st);
                }
            }
            TrainerAction::Status => {
                let st = trainer::inspect_trainer_env(&paths);
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&st).unwrap());
                } else {
                    display::print_trainer_status(&st);
                }
            }
            TrainerAction::Rm { name } => {
                let removed = trainer::remove_adapter(&name, &paths)?;
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&removed).unwrap());
                } else {
                    println!("Removed LoRA adapter '{}'.", removed.name);
                }
            }
        },
        Commands::Train {
            base,
            dataset,
            name,
            preset,
            epochs,
            rank,
            lr,
            max_seq_len,
            allow_cpu,
        } => {
            let hw = HardwareProfile::detect(&paths.root);
            let opts = TrainOptions {
                base_model: base,
                dataset_name: dataset,
                adapter_name: name,
                preset,
                epochs,
                rank,
                lr,
                max_seq_len,
                allow_cpu,
                quiet: cli.json,
            };
            let record = trainer::run_qlora_training(opts, &paths, &hw, |_| {})?;
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&record).unwrap());
            } else {
                display::print_adapter_trained(&record);
            }
        }
        Commands::Adapter { action } => match action {
            AdapterAction::ToGguf { name } => {
                let updated = gguf_export::convert_adapter_to_gguf(&name, &paths, cli.json)?;
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&updated).unwrap());
                } else {
                    display::print_adapter_trained(&updated);
                }
            }
        },
        Commands::Compare {
            base,
            lora,
            prompt,
            system,
            ctx,
            temp,
            backend,
        } => {
            let hw = HardwareProfile::detect(&paths.root);
            let outcome = runner::compare_base_vs_lora(
                &base,
                &lora,
                &prompt,
                system.as_deref(),
                ctx,
                temp,
                &backend,
                &paths,
                &hw,
                cli.json,
            )?;
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&outcome).unwrap());
            }
        }
        Commands::Profile { action } => match action {
            ProfileAction::Create {
                name,
                base,
                lora,
                system,
                temp,
                ctx,
            } => {
                let mut reg = paths.ensure_initialized()?;
                let rec = LocalProfileRecord {
                    name: name.trim().to_string(),
                    base_model_id: base.trim().to_string(),
                    lora_name: lora.filter(|s| !s.trim().is_empty()),
                    system_prompt: system,
                    temperature: temp,
                    ctx_size: ctx,
                    top_p: None,
                    min_p: None,
                    repeat_penalty: None,
                    seed: None,
                    created_at: chrono::Utc::now().to_rfc3339(),
                };
                reg.upsert_profile(rec.clone());
                paths.save_registry(&reg)?;
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&rec).unwrap());
                } else {
                    println!(
                        "Saved profile '{}' -> {} (run with `kiln run {}`)",
                        rec.name, rec.base_model_id, rec.name
                    );
                }
            }
            ProfileAction::List => {
                let reg = paths.load_registry()?;
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&reg.profiles).unwrap());
                } else {
                    display::print_profiles_list(&reg.profiles);
                }
            }
            ProfileAction::Rm { name } => {
                let mut reg = paths.load_registry()?;
                let removed = reg
                    .remove_profile(&name)
                    .ok_or_else(|| format!("Profile '{name}' not found."))?;
                paths.save_registry(&reg)?;
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&removed).unwrap());
                } else {
                    println!("Removed profile '{}'.", removed.name);
                }
            }
        },
        Commands::Export {
            adapter,
            quant,
            out,
            register,
        } => {
            let hw = HardwareProfile::detect(&paths.root);
            let outcome = gguf_export::export_merged_gguf(
                &adapter,
                &quant,
                out.as_deref(),
                register,
                &paths,
                &hw,
                cli.json,
            )?;
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&outcome).unwrap());
            } else {
                display::print_export_outcome(&outcome);
            }
        }
        Commands::Runtime { action } => match action {
            RuntimeAction::Install { backend, force } => {
                let hw = HardwareProfile::detect(&paths.root);
                let chosen = RuntimeBackend::from_arg(&backend, &hw)?;
                let manifest = runtime::install_runtime(&paths, chosen, force, cli.json)?;
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&manifest).unwrap());
                } else {
                    println!(
                        "Installed llama.cpp {} ({}) -> {}",
                        manifest.release_tag,
                        manifest.backend.as_str(),
                        manifest.server_exe
                    );
                }
            }
            RuntimeAction::Status => {
                let manifests = runtime::list_installed_runtimes(&paths);
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&manifests).unwrap());
                } else {
                    display::print_runtime_status(&manifests);
                }
            }
        },
        Commands::Rm { model_id } => {
            let removed = hf::remove_local_model(&model_id, &paths)?;
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&removed).unwrap());
            } else {
                println!("Removed model '{}' ({})", removed.id, removed.gguf_path);
            }
        }
        Commands::List => {
            let reg = paths.load_registry()?;
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&reg).unwrap());
            } else {
                display::print_local_registry(&reg, &paths);
            }
        }
    }

    Ok(())
}
