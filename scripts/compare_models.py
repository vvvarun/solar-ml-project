import mlflow
from mlflow.tracking import MlflowClient

client = MlflowClient()
model_name = "solar_ridge"

# Get versions for both aliases
champ_ver = client.get_model_version_by_alias(model_name, "champion")
chall_ver = client.get_model_version_by_alias(model_name, "challenger")

# Fetch metrics from the original runs
champ_run = client.get_run(champ_ver.run_id)
chall_run = client.get_run(chall_ver.run_id)

print(f"Champion MSE: {champ_run.data.metrics['mse']}")
print(f"Challenger MSE: {chall_run.data.metrics['mse']}")

if chall_run.data.metrics['mse'] < champ_run.data.metrics['mse']:
    print("Promoting Challenger to Champion!")
    client.set_registered_model_alias(model_name, "champion", chall_ver.version)