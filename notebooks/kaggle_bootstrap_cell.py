# Paste this into the single cell of a NEW, empty Kaggle notebook (no import needed).
# Needs: GPU + Internet on, and the GITHUB_TOKEN / ROBOFLOW_API_KEY secrets attached.
# Edit the -p values to analyse a match; with no YOUTUBE_URL it only trains the models.
import subprocess
from kaggle_secrets import UserSecretsClient
tok = UserSecretsClient().get_secret("GITHUB_TOKEN")
R = "/kaggle/working/botola-pro-analysis"
subprocess.run(["git", "clone", "--depth", "1", f"https://x-access-token:{tok}@github.com/xexino/botola-pro-analysis.git", R])
subprocess.run(["git", "-C", R, "remote", "set-url", "origin", "https://github.com/xexino/botola-pro-analysis.git"])
!pip install -q papermill
!papermill {R}/notebooks/botola_pro_gpu.ipynb /kaggle/working/run.ipynb --log-output -p YOUTUBE_URL "" -p HOME_TEAM "Home FC" -p AWAY_TEAM "Away FC"
