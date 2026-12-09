use std::time::{Duration, Instant};
use tracing::{info, warn};

const RETRY_BUDGET: Duration = Duration::from_secs(20);
const INITIAL_BACKOFF: Duration = Duration::from_secs(1);
const MAX_BACKOFF: Duration = Duration::from_secs(4);

pub async fn connect_with_retry<T, E, Fut>(
    client: &str,
    mut connect: impl FnMut() -> Fut,
) -> Result<T, E>
where
    Fut: Future<Output = Result<T, E>>,
    E: std::fmt::Display,
{
    let deadline = Instant::now() + RETRY_BUDGET;
    let mut backoff = INITIAL_BACKOFF;
    let mut attempt = 1u32;
    loop {
        match connect().await {
            Ok(connected) => {
                if attempt > 1 {
                    info!(client, attempt, "connected after retry");
                }
                return Ok(connected);
            }
            Err(e) if Instant::now() + backoff >= deadline => return Err(e),
            Err(e) => {
                warn!(
                    client,
                    attempt,
                    error = format!("{e:#}"),
                    "connect failed; retrying"
                );
                tokio::time::sleep(backoff).await;
                backoff = (backoff * 2).min(MAX_BACKOFF);
                attempt += 1;
            }
        }
    }
}
