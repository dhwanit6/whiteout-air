use lambda_runtime::{run, service_fn, Error, LambdaEvent};
use whiteout_core::bayesian::ShardOutput;
use whiteout_lambdas::{handle_shard_worker, ShardTask};

async fn handler(event: LambdaEvent<ShardTask>) -> Result<ShardOutput, Error> {
    Ok(handle_shard_worker(event.payload))
}

#[tokio::main]
async fn main() -> Result<(), Error> {
    run(service_fn(handler)).await
}
