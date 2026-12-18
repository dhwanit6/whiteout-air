use lambda_runtime::{run, service_fn, Error, LambdaEvent};
use whiteout_lambdas::{handle_ingest, IngestRequest, IngestResponse};

async fn handler(event: LambdaEvent<IngestRequest>) -> Result<IngestResponse, Error> {
    handle_ingest(event.payload).map_err(Error::from)
}

#[tokio::main]
async fn main() -> Result<(), Error> {
    run(service_fn(handler)).await
}
