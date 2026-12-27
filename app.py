"""PlanoraBot entry point (also used by Hugging Face Spaces).

    python app.py --model <huggingface-repo-id>
"""
import os
import runpy
import sys

sys.argv[0] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo", "app.py")
runpy.run_path(sys.argv[0], run_name="__main__")
