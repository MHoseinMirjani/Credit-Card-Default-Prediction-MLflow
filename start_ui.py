"""Start the MLflow dashboard from any working directory, including Windows."""
import os, sys
from pathlib import Path

if __name__ == '__main__':
    os.chdir(Path(__file__).resolve().parent)
    store=Path("MLRuns")
    if not any(store.glob("*/meta.yaml")):
        raise SystemExit('Extract the complete project first: missing MLRuns experiment metadata.')
    os.environ["MLFLOW_ALLOW_FILE_STORE"]="true"
    os.environ["MLFLOW_ENABLE_TELEMETRY"]="false"
    os.environ["MLFLOW_DISABLE_AGENT_HINT"]="1"
    port=int(sys.argv[1]) if len(sys.argv)>1 else 5000
    print(f'Open http://127.0.0.1:{port} and select Credit Card - GridSearchCV',flush=True)
    from mlflow.cli import cli
    cli.main(args=['server','--backend-store-uri',store.resolve().as_uri(),
                   '--host','127.0.0.1','--port',str(port),'--workers','1',
                   '--no-serve-artifacts'],prog_name='mlflow')
