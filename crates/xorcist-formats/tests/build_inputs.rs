use std::{fs, path::PathBuf, process::Command, thread, time::{Duration, SystemTime, UNIX_EPOCH}};

struct Fixture(PathBuf);

impl Drop for Fixture {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).expect("remove build-input fixture");
    }
}

fn run(fixture: &Fixture) -> (String, String) {
    let output = Command::new(env!("CARGO"))
        .args(["run", "--offline", "--locked", "--verbose", "--color", "never"])
        .current_dir(&fixture.0)
        .env_remove("XORCIST_BCPACK_TABLES")
        .env("CARGO_TARGET_DIR", fixture.0.join("target"))
        .output()
        .expect("run fixture Cargo");
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    (String::from_utf8(output.stdout).unwrap(), String::from_utf8(output.stderr).unwrap())
}

#[test]
fn missing_default_table_is_fresh_and_adding_or_removing_it_rebuilds() {
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let fixture = Fixture(std::env::temp_dir().join(format!("xorcist-build-inputs-{}-{nonce}", std::process::id())));
    fs::create_dir(&fixture.0).unwrap();
    fs::create_dir(fixture.0.join("src")).unwrap();
    fs::write(fixture.0.join("build.rs"), include_str!("../build.rs")).unwrap();
    fs::write(fixture.0.join("Cargo.toml"),
        "[package]\nname = \"bcpack-build-probe\"\nversion = \"0.1.0\"\nedition = \"2024\"\n").unwrap();
    fs::write(fixture.0.join("Cargo.lock"),
        "version = 4\n\n[[package]]\nname = \"bcpack-build-probe\"\nversion = \"0.1.0\"\n").unwrap();
    fs::write(fixture.0.join("src").join("main.rs"),
        "fn main() { println!(\"{}\", include_bytes!(env!(\"XORCIST_BCPACK_TABLES_FILE\")).len()); }\n").unwrap();

    assert_eq!(run(&fixture).0.trim(), "0");
    let (stdout, stderr) = run(&fixture);
    assert_eq!(stdout.trim(), "0");
    assert!(stderr.contains("Fresh bcpack-build-probe"), "{stderr}");

    thread::sleep(Duration::from_secs(2));
    let table = fixture.0.join("src").join("bcpack-tables.bin");
    fs::write(&table, vec![0; 77_982]).unwrap();
    assert_eq!(run(&fixture).0.trim(), "77982");

    thread::sleep(Duration::from_secs(2));
    fs::remove_file(table).unwrap();
    assert_eq!(run(&fixture).0.trim(), "0");
    assert!(run(&fixture).1.contains("Fresh bcpack-build-probe"));
}
