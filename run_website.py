"""Right click this file in VS Code and choose Run Python File, or double click Start_Website.bat."""
import os
import subprocess
import sys

folder = os.path.dirname(os.path.abspath(__file__))
os.chdir(folder)

try:
    import joblib, pandas, plotly, seaborn, sklearn, streamlit  # noqa: E401
except ImportError:
    print("Installing the required libraries (only needed once)...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])

print("Starting the website. It opens at http://localhost:8501")
print("To stop it, press Ctrl + C in this window.")
try:
    subprocess.run([sys.executable, "-m", "streamlit", "run", "frontend/app.py"])
except KeyboardInterrupt:
    print("Stopped.")
