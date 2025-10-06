from huggingface_hub import HfApi, upload_file

api = HfApi()

# Your repo (you can reuse the same or create new ones)
repos = {
    "arima_model": "Zunnoon/stock-forecast-arima",
    "transformer_model": "Zunnoon/stock-forecast-transformer",
    "ensemble_model": "Zunnoon/stock-forecast-ensemble"
}

# Local file paths
local_files = {
    "arima_model": "saved_models/arima_model.pkl",
    "transformer_model": "saved_models/transformer_model.pt",
    "ensemble_model": "saved_models/ensemble_model.pkl"
}

for name, repo in repos.items():
    api.create_repo(repo_id=repo, private=False, exist_ok=True)
    try:
        upload_file(
            path_or_fileobj=local_files[name],
            path_in_repo=f"{name}.pkl" if ".pkl" in local_files[name] else f"{name}.pt",
            repo_id=repo,
            repo_type="model"
        )
        print(f"✅ Uploaded {name} to {repo}")
    except Exception as e:
        print(f"❌ Failed to upload {name}: {e}")

print("🎉 All models uploaded successfully!")
