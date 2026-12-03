use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow, bail};
use arc_swap::ArcSwapOption;
use log::{info, warn};
use tokio::process::Command;

use crate::metrics::{
    CONFIG_SYNC_APPLIED, CONFIG_SYNC_FAILURES, CONFIG_SYNC_HEAD_AGE_SECS,
    CONFIG_SYNC_LAST_SUCCESS_SECS, CONFIG_SYNC_REVISION,
};

pub const FEATURES_FILE: &str = "features/home-mixer/main/rust_home_mixer.yml";
pub const ABDECIDER_FILE: &str = "abdecider/abdecider.yml";

#[derive(Clone, Debug)]
pub struct ConfigSyncOptions {
    pub remote: String,
    pub branch: String,
    pub root: PathBuf,
    pub interval: Duration,
    pub initial_sync_timeout: Duration,
}

pub struct ConfigSync {
    options: ConfigSyncOptions,
    revision: ArcSwapOption<String>,
            needs_reclone: AtomicBool,
}

impl ConfigSync {
    pub fn live_dir(root: &Path) -> PathBuf {
        root.join("live")
    }

    pub fn features_path(root: &Path) -> PathBuf {
        Self::live_dir(root).join("rust_home_mixer.yml")
    }

    pub fn abdecider_path(root: &Path) -> PathBuf {
        Self::live_dir(root).join("abdecider.yml")
    }

    pub async fn start(options: ConfigSyncOptions) -> Result<Arc<Self>> {
        let sync = Arc::new(Self {
            options,
            revision: ArcSwapOption::empty(),
            needs_reclone: AtomicBool::new(false),
        });
        sync.initial_sync().await?;
        Ok(sync)
    }

    pub fn revision(&self) -> Option<String> {
        self.revision.load().as_deref().cloned()
    }

    pub fn spawn_poller(self: &Arc<Self>) {
        let sync = Arc::clone(self);
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(sync.options.interval);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            ticker.tick().await;
            loop {
                ticker.tick().await;
                if let Err(e) = sync.sync_once().await {
                    CONFIG_SYNC_FAILURES.with_label_values(&["poll"]).inc();
                    warn!(
                        "config sync failed, keeping revision {:?}: {e:#}",
                        sync.revision()
                    );
                }
            }
        });
    }

    async fn initial_sync(&self) -> Result<()> {
        let deadline = tokio::time::Instant::now() + self.options.initial_sync_timeout;
        let mut backoff = Duration::from_secs(2);
        loop {
            match self.sync_once().await {
                Ok(_) => return Ok(()),
                Err(e) => {
                    CONFIG_SYNC_FAILURES.with_label_values(&["initial"]).inc();
                    if tokio::time::Instant::now() + backoff > deadline {
                        return Err(e.context("initial config sync did not succeed in time"));
                    }
                    warn!("initial config sync failed, retrying in {backoff:?}: {e:#}");
                    tokio::time::sleep(backoff).await;
                    backoff = (backoff * 2).min(Duration::from_secs(30));
                }
            }
        }
    }

        async fn git(&self, cwd: &Path, args: &[&str]) -> Result<String> {
        let result = run_git(cwd, args).await;
        if let Err(e) = &result
            && e.downcast_ref::<GitTimeout>().is_some()
        {
            self.needs_reclone.store(true, Ordering::Relaxed);
        }
        result
    }

    async fn sync_once(&self) -> Result<bool> {
        let repo = self.options.root.join("repo");
        if !repo.join(".git").is_dir() || self.needs_reclone.load(Ordering::Relaxed) {
            self.clone_sparse(&repo).await?;
            self.needs_reclone.store(false, Ordering::Relaxed);
        }
        self.git(
            &repo,
            &[
                "fetch",
                "-q",
                "--depth",
                "1",
                "origin",
                &self.options.branch,
            ],
        )
        .await?;
        let fetched = self
            .git(&repo, &["rev-parse", "FETCH_HEAD"])
            .await?
            .trim()
            .to_string();
        let current = self.revision();
        if current.as_deref() == Some(fetched.as_str()) {
            self.record_success(&repo, &fetched).await;
            return Ok(false);
        }
        self.git(&repo, &["reset", "-q", "--hard", "FETCH_HEAD"])
            .await?;
        self.publish(&repo)?;
        self.revision.store(Some(Arc::new(fetched.clone())));
        CONFIG_SYNC_APPLIED.inc();
        CONFIG_SYNC_REVISION.reset();
        CONFIG_SYNC_REVISION.with_label_values(&[&fetched]).set(1);
        self.record_success(&repo, &fetched).await;
        info!(
            "config sync applied revision {fetched} (previous {})",
            current.as_deref().unwrap_or("none")
        );
        Ok(true)
    }

                async fn clone_sparse(&self, repo: &Path) -> Result<()> {
        std::fs::create_dir_all(&self.options.root)
            .with_context(|| format!("creating {}", self.options.root.display()))?;
        let staging = self.options.root.join("repo.staging");
        for dir in [repo, staging.as_path()] {
            if dir.exists() {
                std::fs::remove_dir_all(dir)
                    .with_context(|| format!("removing incomplete checkout {}", dir.display()))?;
            }
        }
        let staging_str = staging
            .to_str()
            .ok_or_else(|| anyhow!("non-UTF-8 config root {}", staging.display()))?;
        self.git(
            &self.options.root,
            &[
                "clone",
                "-q",
                "--depth",
                "1",
                "--filter=blob:none",
                "--sparse",
                "--no-checkout",
                "--branch",
                &self.options.branch,
                &self.options.remote,
                staging_str,
            ],
        )
        .await?;
        self.git(
            &staging,
            &[
                "sparse-checkout",
                "set",
                "--no-cone",
                FEATURES_FILE,
                ABDECIDER_FILE,
            ],
        )
        .await?;
        std::fs::rename(&staging, repo)
            .with_context(|| format!("renaming {} to {}", staging.display(), repo.display()))?;
        Ok(())
    }

    fn publish(&self, repo: &Path) -> Result<()> {
        let live = Self::live_dir(&self.options.root);
        std::fs::create_dir_all(&live).with_context(|| format!("creating {}", live.display()))?;
        for (source, target) in [
            (
                repo.join(FEATURES_FILE),
                Self::features_path(&self.options.root),
            ),
            (
                repo.join(ABDECIDER_FILE),
                Self::abdecider_path(&self.options.root),
            ),
        ] {
            let tmp = target.with_extension("yml.tmp");
            std::fs::copy(&source, &tmp)
                .with_context(|| format!("copying {} to {}", source.display(), tmp.display()))?;
            std::fs::rename(&tmp, &target)
                .with_context(|| format!("renaming {} to {}", tmp.display(), target.display()))?;
        }
        Ok(())
    }

    async fn record_success(&self, repo: &Path, revision: &str) {
        CONFIG_SYNC_LAST_SUCCESS_SECS.set(unix_secs_now());
        if let Ok(out) = self
            .git(repo, &["show", "-s", "--format=%ct", revision])
            .await
            && let Ok(committed) = out.trim().parse::<f64>()
        {
            CONFIG_SYNC_HEAD_AGE_SECS.set(unix_secs_now() - committed);
        }
    }
}

const GIT_TIMEOUT: Duration = Duration::from_secs(120);

#[derive(Debug)]
struct GitTimeout;

impl std::fmt::Display for GitTimeout {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "timed out after {GIT_TIMEOUT:?}")
    }
}

impl std::error::Error for GitTimeout {}

fn git_program() -> PathBuf {
    match std::env::var_os("GIT_BIN_PATH") {
        Some(path) => {
            let path = PathBuf::from(path);
            std::fs::canonicalize(&path).unwrap_or(path)
        }
        None => PathBuf::from("git"),
    }
}

async fn run_git(cwd: &Path, args: &[&str]) -> Result<String> {
    let child = Command::new(git_program())
        .args(args)
        .current_dir(cwd)
        .env("GIT_TERMINAL_PROMPT", "0")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .process_group(0)
        .kill_on_drop(true)
        .spawn()
        .with_context(|| format!("spawning git {}", args.join(" ")))?;
    let pid = child.id();
    let output = match tokio::time::timeout(GIT_TIMEOUT, child.wait_with_output()).await {
        Ok(result) => result.with_context(|| format!("running git {}", args.join(" ")))?,
        Err(_) => {
            if let Some(pid) = pid
                && let Ok(pgid) = i32::try_from(pid)
            {
                unsafe { libc::kill(-pgid, libc::SIGKILL) };
            }
            return Err(anyhow::Error::new(GitTimeout).context(format!("git {}", args.join(" "))));
        }
    };
    if !output.status.success() {
        bail!(
            "git {} failed ({}): {}",
            args.join(" "),
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

fn unix_secs_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_root(name: &str) -> PathBuf {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!("vm-ranker-config-sync-{name}-{unique}"))
    }

                    fn ensure_git_env() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            let program = git_program();
            let Some(prefix) = program.parent().and_then(Path::parent) else {
                return;
            };
            for (var, dir) in [
                ("GIT_EXEC_PATH", prefix.join("libexec/git-core")),
                ("GIT_TEMPLATE_DIR", prefix.join("share/git-core/templates")),
            ] {
                if dir.is_dir() {
                    unsafe { std::env::set_var(var, &dir) };
                }
            }
        });
    }

    async fn git_ok(cwd: &Path, args: &[&str]) {
        run_git(cwd, args)
            .await
            .unwrap_or_else(|e| panic!("git {} failed: {e:#}", args.join(" ")));
    }

            async fn init_remote(remote: &Path, features_body: &str) -> String {
        std::fs::create_dir_all(remote.join("features/home-mixer/main")).unwrap();
        std::fs::create_dir_all(remote.join("abdecider")).unwrap();
        std::fs::write(remote.join(FEATURES_FILE), features_body).unwrap();
        std::fs::write(remote.join(ABDECIDER_FILE), "experiments: {}\n").unwrap();
        git_ok(remote, &["init", "-q", "-b", "main"]).await;
        git_ok(remote, &["config", "user.email", "test@example.com"]).await;
        git_ok(remote, &["config", "user.name", "test"]).await;
        git_ok(remote, &["config", "uploadpack.allowFilter", "true"]).await;
        git_ok(remote, &["add", "-A"]).await;
        git_ok(remote, &["commit", "-q", "-m", "init"]).await;
        format!("file://{}", remote.display())
    }

    fn options(root: PathBuf, remote: String) -> ConfigSyncOptions {
        ConfigSyncOptions {
            remote,
            branch: "main".to_string(),
            root,
            interval: Duration::from_secs(30),
            initial_sync_timeout: Duration::from_secs(60),
        }
    }

    #[tokio::test]
    async fn publishes_the_synced_files_and_no_ops_on_an_unchanged_revision() {
        ensure_git_env();
        let base = temp_root("happy");
        let url = init_remote(&base.join("remote"), "home_mixer: {}\n").await;
        let root = base.join("work");

        let sync = ConfigSync::start(options(root.clone(), url)).await.unwrap();

        assert_eq!(
            std::fs::read_to_string(ConfigSync::features_path(&root)).unwrap(),
            "home_mixer: {}\n"
        );
        assert!(ConfigSync::abdecider_path(&root).exists());
        assert!(sync.revision().is_some());
        assert!(!sync.sync_once().await.unwrap(), "revision is unchanged");

        std::fs::remove_dir_all(&base).ok();
    }

            #[tokio::test]
    async fn rebuilds_a_checkout_a_timeout_left_broken() {
        ensure_git_env();
        let base = temp_root("reclone");
        let url = init_remote(&base.join("remote"), "home_mixer: {}\n").await;
        let root = base.join("work");

        std::fs::create_dir_all(root.join("repo").join(".git")).unwrap();
        let sync = ConfigSync {
            options: options(root.clone(), url),
            revision: ArcSwapOption::empty(),
            needs_reclone: AtomicBool::new(true),
        };

        sync.sync_once().await.expect("rebuilds the checkout");

        assert!(ConfigSync::features_path(&root).exists());
        assert!(!sync.needs_reclone.load(Ordering::Relaxed));
        assert!(
            !root.join("repo.staging").exists(),
            "staging dir is renamed into place, not left behind"
        );

        std::fs::remove_dir_all(&base).ok();
    }
}
