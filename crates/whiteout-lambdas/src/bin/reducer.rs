use lambda_runtime::{run, service_fn, Error, LambdaEvent};
use whiteout_lambdas::{handle_reducer, ReduceRequest, ReduceResponse};

async fn handler(event: LambdaEvent<ReduceRequest>) -> Result<ReduceResponse, Error> {
    Ok(handle_reducer(event.payload))
}

#[tokio::main]
async fn main() -> Result<(), Error> {
    run(service_fn(handler)).await
}
