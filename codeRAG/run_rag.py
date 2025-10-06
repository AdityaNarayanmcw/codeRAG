import subprocess
#subprocess.run(["python3", "download_datasets.py"])
#subprocess.run(["python3", "build_datastore.py"])
subprocess.run(["python3", "run_retrieval.py"])
subprocess.run(["python3", "run_generation.py"])
subprocess.run(["python3", "evaluate.py"])
print("RAG pipeline complete! Check outputs.")