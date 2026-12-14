use std::{path::Path,process::{Child,Command},time::{Duration,Instant}};
use zhishu::{client,model::*,paths::Paths,protocol::Operation,store::Store};

fn directory() -> tempfile::TempDir {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/test-data");
    std::fs::create_dir_all(&root).unwrap();
    tempfile::tempdir_in(root).unwrap()
}

fn command(path:&Path,args:&[&str]) -> serde_json::Value {
    let result = Command::new(env!("CARGO_BIN_EXE_zhishu")).arg("--data-dir").arg(path).args(args).output().unwrap();
    assert!(result.status.success(),"{}",String::from_utf8_lossy(&result.stdout));
    serde_json::from_slice(&result.stdout).unwrap()
}

struct Worker(Child);
impl Drop for Worker {
    fn drop(&mut self) { let _=self.0.kill(); let _=self.0.wait(); }
}

fn worker(paths:&Paths,idle:&str) -> Worker {
    use interprocess::local_socket::{prelude::*,Stream};
    let child = Command::new(env!("CARGO_BIN_EXE_zhishu")).arg("--data-dir").arg(&paths.root)
        .args(["daemon","run","--idle-seconds",idle]).stdout(std::process::Stdio::null()).spawn().unwrap();
    let start = Instant::now();
    while Stream::connect(client::socket_name(paths).unwrap()).is_err() {
        assert!(start.elapsed()<Duration::from_secs(10),"daemon did not start");
        std::thread::sleep(Duration::from_millis(20));
    }
    Worker(child)
}

#[test]
fn concurrent_cli_launches_share_one_worker_and_stop_acknowledges() {
    let dir = directory();
    let threads:Vec<_> = (0..6).map(|_| {
        let path=dir.path().to_owned();
        std::thread::spawn(move || command(&path,&["status"])["data"]["pid"].as_u64().unwrap())
    }).collect();
    let ids:Vec<_> = threads.into_iter().map(|t| t.join().unwrap()).collect();
    assert!(ids.iter().all(|pid| *pid==ids[0]));
    assert_eq!(command(dir.path(),&["daemon","stop"])["data"]["stopping"],true);
}

#[test]
fn acknowledged_rating_survives_worker_kill_and_restart() {
    let dir = directory();
    let paths = Paths::new(Some(dir.path().to_owned())).unwrap();
    let id=uuid::Uuid::now_v7().to_string();
    let mut store=Store::open(&paths.database()).unwrap();
    let input=ExperienceInput { title:"持久化测试".into(),body:"模型不可用也能评分和删除".into(),..Default::default() };
    let mut vector=vec![0.0;DIMENSIONS]; vector[0]=1.0;
    store.put(&id,&input,None,&[EmbeddedChunk { start:0,end:input.body.len(),vector }],"fixture").unwrap();
    drop(store);
    let mut process=worker(&paths,"30");
    let response=client::call(&paths,Operation::Rate { id:id.clone(),if_revision:1,score:Some(88),reason:"commit before kill".into() }).unwrap().into_data().unwrap();
    assert_eq!(response["revision"],2);
    process.0.kill().unwrap(); process.0.wait().unwrap();
    let _restarted=worker(&paths,"30");
    let response=client::call(&paths,Operation::Get { id:id.clone() }).unwrap().into_data().unwrap();
    assert_eq!(response["score"],88);
    assert_eq!(response["revision"],2);
    client::call(&paths,Operation::Delete { id,if_revision:2 }).unwrap().into_data().unwrap();
}

#[test]
fn worker_exits_after_idle_timeout() {
    let dir=directory();
    let paths=Paths::new(Some(dir.path().to_owned())).unwrap();
    let mut process=worker(&paths,"1");
    let start=Instant::now();
    loop {
        if let Some(status)=process.0.try_wait().unwrap() { assert!(status.success()); break; }
        assert!(start.elapsed()<Duration::from_secs(5),"idle worker remained alive");
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[cfg(target_os = "linux")]
#[test]
fn daemon_started_on_demand_takes_its_idle_time_from_the_environment() {
    let dir=directory();
    let run=|idle:&str| Command::new(env!("CARGO_BIN_EXE_zhishu")).arg("--data-dir").arg(dir.path()).arg("status").env(client::DAEMON_IDLE_VARIABLE,idle).output().unwrap();
    let rejected=run("0");
    assert!(!rejected.status.success());
    let output=format!("{}{}",String::from_utf8_lossy(&rejected.stdout),String::from_utf8_lossy(&rejected.stderr));
    assert!(output.contains(client::DAEMON_IDLE_VARIABLE),"{output}");
    let started=run("1");
    assert!(started.status.success(),"{}",String::from_utf8_lossy(&started.stdout));
    let pid=serde_json::from_slice::<serde_json::Value>(&started.stdout).unwrap()["data"]["pid"].as_u64().unwrap();
    let start=Instant::now();
    while Path::new(&format!("/proc/{pid}")).exists() {
        assert!(start.elapsed()<Duration::from_secs(10),"daemon started with a 1 s idle time remained alive");
        std::thread::sleep(Duration::from_millis(50));
    }
}
