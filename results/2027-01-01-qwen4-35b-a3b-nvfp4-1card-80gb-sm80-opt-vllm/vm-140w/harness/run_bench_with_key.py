# Runs the unmodified bench_1card.py against a server that needs an API key (VLLM_API_KEY). Run it inside the server container.
import os, runpy, sys, urllib.request as u
o = u.build_opener(); o.addheaders = [("Authorization", "Bearer " + os.environ["VLLM_API_KEY"])]; u.install_opener(o)
sys.argv = ["bench_1card.py", "--url", "http://127.0.0.1:8000/v1", "--model", "qwen4-35b-a3b", "--gpu", "0", "--out", "/tmp/b140",
            "--concs", "1,4,16", "--prefill", "4000,16000", "--vision", "--no-think-kwarg", '{"chat_template_kwargs":{"enable_thinking":false}}']
runpy.run_path("/tmp/bench_1card.py", run_name="__main__")
