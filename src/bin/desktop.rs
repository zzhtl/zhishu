#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]

#[path = "../desktop.rs"]
mod desktop;

fn main() -> anyhow::Result<()> { desktop::run() }
