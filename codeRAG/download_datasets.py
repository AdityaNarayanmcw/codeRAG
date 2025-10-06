
# from datasets import load_dataset
# import json
# import os

# os.makedirs('data', exist_ok=True)

# # HumanEval
# print("Downloading HumanEval...")
# try:
#     he_dataset = load_dataset("openai_humaneval", split="test")
#     he_data = [{"prompt": ex["prompt"], "canonical_solution": ex["canonical_solution"], "test": ex["test"]} for ex in he_dataset]
#     with open('data/humaneval.json', 'w') as f:
#         json.dump(he_data, f, indent=2)
#     print(f"HumanEval: {len(he_data)} examples saved to data/humaneval.json")
# except Exception as e:
#     print(f"Error downloading HumanEval: {e}")

# # MBPP - Fixed: removed status filter that doesn't exist
# print("Downloading MBPP...")
# try:
#     mbpp_dataset = load_dataset("Muennighoff/mbpp", split="test", trust_remote_code=True)
#     # Remove the status filter - it doesn't exist in this dataset
#     mbpp_data = [{"text": ex["text"], "code": ex["code"], "test_list": ex["test_list"], "task_id": ex.get("task_id", "")} for ex in mbpp_dataset]
#     with open('data/mbpp.json', 'w') as f:
#         json.dump(mbpp_data, f, indent=2)
#     print(f"MBPP: {len(mbpp_data)} examples saved to data/mbpp.json")
# except Exception as e:
#     print(f"Error downloading MBPP: {e}")

# # LiveCodeBench - Completely fixed version
# print("Downloading LiveCodeBench...")
# try:
#     # Load the dataset
#     lcb_dataset = load_dataset("livecodebench/code_generation_lite", split="test")
#     print(f"LiveCodeBench total examples: {len(lcb_dataset)}")
    
#     lcb_data = []
#     successful = 0
#     errors = 0
    
#     for i, ex in enumerate(lcb_dataset[:400]):  # Limit to 400 as requested
#         try:
#             # Safely extract fields with proper error handling
#             item = {}
            
#             # Extract title
#             if hasattr(ex, 'get'):
#                 item["title"] = str(ex.get("question_title", ""))
#                 item["problem"] = str(ex.get("question_content", ""))
#                 item["starter_code"] = str(ex.get("starter_code", ""))
#                 item["difficulty"] = str(ex.get("difficulty", ""))
#                 item["platform"] = str(ex.get("platform", ""))
#                 item["question_id"] = str(ex.get("question_id", ""))
                
#                 # Handle test cases more carefully
#                 public_tests = ex.get("public_test_cases", "")
#                 if public_tests is not None:
#                     try:
#                         item["public_test_cases"] = str(public_tests) if not isinstance(public_tests, str) else public_tests
#                     except:
#                         item["public_test_cases"] = ""
#                 else:
#                     item["public_test_cases"] = ""
#             else:
#                 # Fallback: direct field access with string conversion
#                 item["title"] = str(ex["question_title"]) if "question_title" in ex and ex["question_title"] is not None else ""
#                 item["problem"] = str(ex["question_content"]) if "question_content" in ex and ex["question_content"] is not None else ""
#                 item["starter_code"] = str(ex["starter_code"]) if "starter_code" in ex and ex["starter_code"] is not None else ""
#                 item["difficulty"] = str(ex["difficulty"]) if "difficulty" in ex and ex["difficulty"] is not None else ""
#                 item["platform"] = str(ex["platform"]) if "platform" in ex and ex["platform"] is not None else ""
#                 item["question_id"] = str(ex["question_id"]) if "question_id" in ex and ex["question_id"] is not None else ""
#                 item["public_test_cases"] = ""
            
#             # Only include if we have a valid problem statement
#             if item.get("problem", "").strip():
#                 lcb_data.append(item)
#                 successful += 1
#             else:
#                 errors += 1
                
#         except Exception as field_error:
#             errors += 1
#             if errors <= 5:  # Limit error messages
#                 print(f"Error processing LiveCodeBench item {i}: {field_error}")
#             continue
    
#     with open('data/livecodebench.json', 'w') as f:
#         json.dump(lcb_data, f, indent=2)
#     print(f"LiveCodeBench: {successful} examples saved, {errors} skipped")
    
# except Exception as e:
#     print(f"Error downloading LiveCodeBench: {e}")

# # Final summary
# print("\nDownloads complete!")
# try:
#     he_count = len(json.load(open('data/humaneval.json'))) if os.path.exists('data/humaneval.json') else 0
#     mbpp_count = len(json.load(open('data/mbpp.json'))) if os.path.exists('data/mbpp.json') else 0  
#     lcb_count = len(json.load(open('data/livecodebench.json'))) if os.path.exists('data/livecodebench.json') else 0
#     print(f"Total examples: HE={he_count}, MBPP={mbpp_count}, LCB={lcb_count}")
# except:
#     print("Could not read final counts")



from datasets import load_dataset
import json
import os
import torch

# Check GPU memory
if torch.cuda.is_available():
    gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"GPU detected: {torch.cuda.get_device_name(0)}, Memory: {gpu_memory:.2f}GB")
    if gpu_memory < 8:
        print("Warning: GPU memory < 8GB. May face issues with generation.")
else:
    print("No GPU detected. Generation may be slow.")

# Create data directory
os.makedirs('data', exist_ok=True)

# HumanEval
print("Downloading HumanEval...")
try:
    he_dataset = load_dataset("openai_humaneval", split="test")
    he_data = [{"prompt": ex["prompt"], "canonical_solution": ex["canonical_solution"], "test": ex["test"]} for ex in he_dataset]
    with open('data/humaneval.json', 'w') as f:
        json.dump(he_data, f, indent=2)
    print(f"HumanEval: {len(he_data)} examples saved to data/humaneval.json")
except Exception as e:
    print(f"Error downloading HumanEval: {e}")

# MBPP
print("Downloading MBPP...")
try:
    mbpp_dataset = load_dataset("Muennighoff/mbpp", split="test", trust_remote_code=True)
    print("MBPP keys:", list(mbpp_dataset[0].keys()))  # Debug
    mbpp_data = [{"text": ex["text"], "code": ex["code"], "test_list": ex["test_list"]} for ex in mbpp_dataset]
    mbpp_data = mbpp_data[:500]  # Subset to ~500 to match paper
    with open('data/mbpp.json', 'w') as f:
        json.dump(mbpp_data, f, indent=2)
    print(f"MBPP: {len(mbpp_data)} examples saved to data/mbpp.json")
except Exception as e:
    print(f"Error downloading MBPP: {e}")
    print("Falling back to HumanEval only.")

# LiveCodeBench
print("Downloading LiveCodeBench...")
try:
    lcb_dataset = load_dataset("livecodebench/test", split="test", trust_remote_code=True)  # Try 'lite'
    print("LiveCodeBench keys:", list(lcb_dataset[0].keys()))
    lcb_data = []
    for ex in lcb_dataset[:400]:  # Limit to 400
        try:
            item = {
                "title": str(ex.get("question_title", "")),
                "problem": str(ex.get("question_content", "")),
                "starter_code": str(ex.get("starter_code", "")),
                "difficulty": str(ex.get("difficulty", "")),
                "platform": str(ex.get("platform", "")),
                "question_id": str(ex.get("question_id", "")),
                "public_test_cases": str(ex.get("public_test_cases", ""))
            }
            if item["problem"].strip():
                lcb_data.append(item)
        except Exception as e:
            print(f"Error processing LiveCodeBench item: {e}")
    with open('data/livecodebench.json', 'w') as f:
        json.dump(lcb_data, f, indent=2)
    print(f"LiveCodeBench: {len(lcb_data)} examples saved to data/livecodebench.json")
except Exception as e:
    print(f"Error downloading LiveCodeBench: {e}")
    print("Skipping LiveCodeBench; using HumanEval and MBPP only.")

# Summary
print("\nDownloads complete!")
try:
    he_count = len(json.load(open('data/humaneval.json'))) if os.path.exists('data/humaneval.json') else 0
    mbpp_count = len(json.load(open('data/mbpp.json'))) if os.path.exists('data/mbpp.json') else 0
    lcb_count = len(json.load(open('data/livecodebench.json'))) if os.path.exists('data/livecodebench.json') else 0
    print(f"Total examples: HE={he_count}, MBPP={mbpp_count}, LCB={lcb_count}")
except Exception as e:
    print(f"Error reading counts: {e}")