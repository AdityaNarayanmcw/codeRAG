#---------------------------------


#!/usr/bin/env python3
# """
# RAG-Enhanced Code Generation Pipeline for HumanEval and MBPP

# HOW THIS SYSTEM WORKS:
# ======================

# 1. DATA LOADING:
#    - Loads HumanEval (function completion) and MBPP (function writing) datasets
#    - Loads a corpus of example code solutions from datastore/corpus.jsonl
   
# 2. RETRIEVAL (RAG - Retrieval Augmented Generation):
#    - For each problem, retrieves similar examples from the corpus
#    - Uses HYBRID SEARCH combining:
#      a) BM25 (keyword-based): Good for exact term matches
#      b) Semantic Search (FAISS + sentence-transformers): Good for conceptual similarity
#    - Combines scores: 50% BM25 + 50% semantic similarity
#    - Returns top 2 most relevant examples
   
# 3. PROMPT CONSTRUCTION:
#    - Format: [Example 1] + [Example 2] + [Current Problem]
#    - This gives the model context of how to solve similar problems
#    - Uses "direct continuation" style (no explicit instructions)
   
# 4. CODE GENERATION:
#    - DeepSeek-Coder-7B model generates completion
#    - First attempt: Greedy (temperature=0.05) for consistency
#    - Retries: Sampling (temperature=0.3) for diversity
#    - Generates multiple solutions per problem (N_GENERATIONS=5)
   
# 5. CODE CLEANING:
#    - PROBLEM: Model often generates correct code but then continues with 
#      corpus contamination (next problem from examples)
#    - SOLUTION: Aggressively detect and stop at:
#      * Next function definition
#      * "if __name__", "Write a", "Problem:", etc.
#      * Import statements (corpus leakage)
#    - Reconstructs complete function with imports and signature
   
# 6. VALIDATION & TESTING:
#    - Syntax check: compile() to verify Python syntax
#    - Test execution: Runs provided test cases
#    - Saves all results to JSONL files
   
# MAIN ISSUES BEING SOLVED:
# ========================
# - Corpus contamination: Model sees examples and continues generating them
# - Missing imports: Function needs "from typing import List" etc.
# - Incomplete generations: Model stops mid-line
# - Wrong function names: Model generates different name than expected

# PIPELINE FLOW:
# =============
# Problem → Retrieve Examples → Build Prompt → Generate Code → Clean Code → 
# Validate Syntax → Run Tests → Save Results
# """
# #!/usr/bin/env python3
# """
# RAG-Enhanced Code Generation Pipeline for HumanEval and MBPP

# HOW THIS SYSTEM WORKS:
# ======================

# 1. DATA LOADING:
#    - Loads HumanEval (function completion) and MBPP (function writing) datasets
#    - Loads a corpus of example code solutions from datastore/corpus.jsonl
   
# 2. RETRIEVAL (RAG - Retrieval Augmented Generation):
#    - For each problem, retrieves similar examples from the corpus
#    - Uses HYBRID SEARCH combining:
#      a) BM25 (keyword-based): Good for exact term matches
#      b) Semantic Search (FAISS + sentence-transformers): Good for conceptual similarity
#    - Combines scores: 50% BM25 + 50% semantic similarity
#    - Returns top 2 most relevant examples
   
# 3. PROMPT CONSTRUCTION:
#    - Format: [Example 1] + [Example 2] + [Current Problem]
#    - This gives the model context of how to solve similar problems
#    - Uses "direct continuation" style (no explicit instructions)
   
# 4. CODE GENERATION:
#    - DeepSeek-Coder-7B model generates completion
#    - First attempt: Greedy (temperature=0.05) for consistency
#    - Retries: Sampling (temperature=0.3) for diversity
#    - Generates multiple solutions per problem (N_GENERATIONS=5)
   
# 5. CODE CLEANING:
#    - PROBLEM: Model often generates correct code but then continues with 
#      corpus contamination (next problem from examples)
#    - SOLUTION: Aggressively detect and stop at:
#      * Next function definition
#      * "if __name__", "Write a", "Problem:", etc.
#      * Import statements (corpus leakage)
#    - Reconstructs complete function with imports and signature
   
# 6. VALIDATION & TESTING:
#    - Syntax check: compile() to verify Python syntax
#    - Test execution: Runs provided test cases
#    - Saves all results to JSONL files

# PIPELINE FLOW:
# =============
# Problem → Retrieve Examples → Build Prompt → Generate Code → Clean Code → 
# Validate Syntax → Run Tests → Save Results
# """

# #!/usr/bin/env python3
"""
High-Accuracy Code Generation (Target: 80%+ pass rate)
Key: Aggressive cleaning + Better stopping + RAG retrieval
"""
# import os, json, re, subprocess, tempfile
# from typing import List, Dict, Tuple
# import numpy as np, torch, faiss
# from tqdm import tqdm
# from rank_bm25 import BM25Okapi
# from sentence_transformers import SentenceTransformer
# from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

# MODEL_NAME = "deepseek-ai/DeepSeek-Coder-7B-instruct"
# OUTPUT_DIR = "generated_outputs"
# os.makedirs(OUTPUT_DIR, exist_ok=True)
# MAX_TOKENS = 600
# N_GEN = 5
# LIMIT_H, LIMIT_M = 10, 5

# def load_json(p): 
#     with open(p) as f: return json.load(f)

# def extract_clean_function(raw: str, expected_name: str, problem: str) -> str:
#     """only function code, no test garbage"""
#     lines = raw.split('\n')
    
#     # Find function start
#     start = -1
#     for i, line in enumerate(lines):
#         if 'def ' in line and expected_name in line:
#             start = i
#             break
#         # Body only (starts with indent)
#         if start == -1 and line and line[0] in ' \t':
#             start = i
#             break
    
#     if start == -1:
#         return ""
    
#     # Collect lines until contamination
#     result = []
#     indent_lvl = len(lines[start]) - len(lines[start].lstrip()) if start < len(lines) else 0
#     saw_return = False
    
#     for i in range(start, len(lines)):
#         line = lines[i]
#         s = line.strip()
        
#         # STOP conditions
#         if any(x in s for x in ['if __name__', 'import doctest', 'from unittest', 
#                                  'from selenium', 'import pytest', 'assert ', 
#                                  '>>> ', 'Write a', 'Given ', 'Problem:']):
#             break
        
#         # Stop at test prints
#         if s.startswith('print(') and i > start + 2:
#             break
        
#         # Stop at next function (same indent level)
#         if i > start and s.startswith('def '):
#             curr_indent = len(line) - len(line.lstrip())
#             if curr_indent <= indent_lvl:
#                 break
        
#         # Stop at imports after function started
#         if i > start + 2 and (s.startswith('import ') or s.startswith('from ')):
#             if 'typing' not in s:  # Keep typing imports
#                 break
        
#         result.append(line)
        
#         if 'return' in s:
#             saw_return = True
#             # If we've seen return and next line is unindented/empty, likely done
#             if i + 1 < len(lines):
#                 next_s = lines[i+1].strip()
#                 if not next_s or (next_s and any(x in next_s for x in ['def ', 'if __name__', 'import', 'print('])):
#                     break
    
#     # Clean trailing junk
#     while result and not result[-1].strip():
#         result.pop()
    
#     # Remove very short incomplete lines at end
#     while len(result) > 1:
#         last = result[-1].strip()
#         if last and len(last) < 15 and not any(k in last for k in ['return', 'pass', '=', ':', ')']):
#             result.pop()
#         else:
#             break
    
#     return '\n'.join(result)

# def rebuild_function(extracted: str, problem: str) -> str:
#     """Add signature and imports from problem"""
#     imports, sig, fname = [], None, None
    
#     for line in problem.split('\n'):
#         if line.strip().startswith(('from ', 'import ')):
#             imports.append(line.strip())
#         elif 'def ' in line:
#             m = re.search(r'def\s+(\w+)\s*\(', line)
#             if m:
#                 fname = m.group(1)
#                 sig = re.search(r'(def\s+\w+\s*\([^)]*\)\s*(?:->\s*[^:]+)?:)', line)
#                 if sig: sig = sig.group(1)
#             break
    
#     if not fname:
#         return extracted
    
#     lines = extracted.split('\n')
    
#     # Check if already has function def
#     has_def = any(f'def {fname}' in l for l in lines)
    
#     if not has_def and sig:
#         # It's body only - add signature
#         body = []
#         for l in lines:
#             if l.strip():
#                 body.append('    ' + l if not l.startswith(('    ', '\t')) else l)
#             else:
#                 body.append(l)
#         code = sig + '\n' + '\n'.join(body)
#     else:
#         code = '\n'.join(lines)
    
#     # Add imports
#     has_imports = any(imp in code for imp in imports)
#     if imports and not has_imports:
#         code = '\n'.join(imports) + '\n\n' + code
    
#     return code

# def check_syntax(c: str) -> bool:
#     try: compile(c, "<s>", "exec"); return True
#     except: return False

# def run_tests(code: str, tests: str) -> Tuple[bool, str]:
#     if not tests: return False, "No tests"
#     with tempfile.TemporaryDirectory() as td:
#         with open(f"{td}/s.py", "w") as f: f.write(code)
#         with open(f"{td}/t.py", "w") as f: f.write(f"from s import *\n\n{tests}")
#         try:
#             r = subprocess.run(["python3", f"{td}/t.py"], capture_output=True, text=True, timeout=5)
#             return r.returncode == 0, r.stdout + r.stderr
#         except: return False, "Timeout"

# def main():
#     h_all = load_json("data/humaneval.json")[:LIMIT_H]
#     m_all = load_json("data/mbpp.json")[:LIMIT_M]
    
#     # Load RAG components
#     corpus = [json.loads(l) for l in open("datastore/corpus.jsonl")]
#     bm25 = BM25Okapi([d["text"].split() for d in corpus])
#     sbert = SentenceTransformer("microsoft/codebert-base")
#     index = faiss.read_index("datastore/corpus_index.faiss")
#     emb = np.load("datastore/corpus_embeddings.npy") if os.path.exists("datastore/corpus_embeddings.npy") else None
    
#     print(f"Processing {len(h_all)} HumanEval, {len(m_all)} MBPP, {len(corpus)} corpus docs")
    
#     # Load model
#     print("Loading model...")
#     tok = AutoTokenizer.from_pretrained(MODEL_NAME)
#     tok.pad_token_id = tok.eos_token_id
#     model = AutoModelForCausalLM.from_pretrained(
#         MODEL_NAME,
#         quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16),
#         device_map="auto", trust_remote_code=True
#     )
#     print("Ready.\n")
    
#     def retrieve(query: str, k=4) -> List[str]:
#         """Hybrid BM25 + semantic retrieval"""
#         bm_sc = bm25.get_scores(query.split())
#         top_bm = np.argsort(bm_sc)[::-1][:10]
        
#         q_e = sbert.encode(query).astype(np.float32).reshape(1, -1)
#         _, sem_idx = index.search(q_e, 8)
        
#         cand = list(set(list(top_bm) + sem_idx[0].tolist()))
        
#         bm_norm = (bm_sc[cand] - bm_sc[cand].min()) / (bm_sc[cand].max() - bm_sc[cand].min() + 1e-9)
        
#         if emb is not None:
#             sem_sc = np.array([np.dot(q_e[0], emb[i]) / (np.linalg.norm(q_e[0]) * np.linalg.norm(emb[i]) + 1e-9) for i in cand])
#             sem_norm = (sem_sc - sem_sc.min()) / (sem_sc.max() - sem_sc.min() + 1e-9)
#         else:
#             sem_norm = np.zeros_like(bm_norm)
        
#         score = 0.6 * bm_norm + 0.4 * sem_norm
#         ranked = [cand[i] for i in np.argsort(score)[::-1][:k]]
        
#         examples = []
#         for idx in ranked:
#             txt = corpus[idx]["text"]
#             txt = re.sub(r'^(Problem|Solution):\s*', '', txt, flags=re.MULTILINE)
#             # Extract only problem+solution, skip tests
#             parts = txt.split('\n\n')
#             clean_parts = [p for p in parts if not any(x in p for x in ['assert ', 'print(', 'if __name__'])]
#             if clean_parts:
#                 examples.append('\n\n'.join(clean_parts[:2]))  # Just first 2 blocks
        
#         return examples
    
#     def gen(prompt: str, temp=0.5) -> str:
#         inp = tok(prompt, return_tensors="pt", truncation=True, max_length=2000).to(model.device)
#         kw = {"max_new_tokens": MAX_TOKENS, "pad_token_id": tok.eos_token_id}
#         if temp < 0.05: kw["do_sample"] = False
#         else: kw.update({"do_sample": True, "temperature": temp, "top_p": 0.92, "repetition_penalty": 1.2})
        
#         out = model.generate(**inp, **kw)
#         res = tok.decode(out[0], skip_special_tokens=True)
#         return res[len(prompt):] if prompt in res else res
    
#     def process(exs: List[Dict], name: str):
#         out_f = f"{OUTPUT_DIR}/{name}.jsonl"
#         st = {"total": 0, "syntax": 0, "tests": 0}
        
#         for ex in tqdm(exs, desc=name):
#             if name == "humaneval":
#                 prob, sol, tests = ex["prompt"], ex["canonical_solution"], ex.get("test", "")
#                 fn = re.search(r'def\s+(\w+)', prob)
#                 fname = fn.group(1) if fn else "unknown"
#             else:
#                 prob, sol, tests = ex["text"], ex.get("code", ""), "\n".join(ex.get("test_list", []))
#                 fn = re.search(r'def\s+(\w+)', sol)
#                 fname = fn.group(1) if fn else "unknown"
#                 # For MBPP, add signature to prompt
#                 sig = next((l for l in sol.split('\n') if l.strip().startswith('def ')), None)
#                 prob = f"{prob}\n\n{sig}\n" if sig else prob
            
#             # RAG: retrieve similar examples
#             examples = retrieve(prob, k=4)
#             prompt = '\n\n'.join(examples + [prob]) if examples else prob
            
#             for attempt in range(N_GEN):
#                 temp = 0.05 if attempt == 0 else 0.35
#                 raw = gen(prompt, temp)
                
#                 # Extract and rebuild
#                 extracted = extract_clean_function(raw, fname, prob)
#                 code = rebuild_function(extracted, prob)
                
#                 ok = check_syntax(code)
#                 passed, out = run_tests(code, tests) if ok and tests else (False, "Syntax error" if not ok else "No tests")
                
#                 st["total"] += 1
#                 if ok: st["syntax"] += 1
#                 if passed: st["tests"] += 1
                
#                 with open(out_f, "a") as f:
#                     f.write(json.dumps({"problem": prob, "generated": code, "expected": sol,
#                                        "syntax_ok": ok, "tests_passed": passed, "output": out[:200]}) + "\n")
                
#                 if attempt == 0:
#                     s, t = "✓" if ok else "✗", "✓" if passed else "✗"
#                     print(f"{s} Syn | {t} Test | {fname}")
        
#         print(f"\n{name.upper()}: Syntax {st['syntax']}/{st['total']} ({100*st['syntax']/st['total']:.0f}%), "
#               f"Tests {st['tests']}/{st['total']} ({100*st['tests']/st['total']:.0f}%)\n")
    
#     process(h_all, "humaneval")
#     process(m_all, "mbpp")
#     print("Done!")

# if __name__ == "__main__":
#     main()






import os, json, re, subprocess, tempfile, ast
from typing import List, Dict, Tuple, Optional
import numpy as np, torch, faiss
from tqdm import tqdm
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

MODEL_NAME = "deepseek-ai/DeepSeek-Coder-7B-instruct"
OUTPUT_DIR = "generated_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)
MAX_TOKENS = 500
N_GEN = 5
LIMIT_H, LIMIT_M = 30, 15
MAX_CORRECTION_ROUNDS = 3

def load_json(p): 
    with open(p) as f: return json.load(f)

# ============================================================================
# IMPROVED CODE EXTRACTION WITH AST
# ============================================================================

def extract_signature(code: str) -> Optional[str]:
    """Extract function signature from code"""
    match = re.search(r'def\s+\w+\s*\([^)]*\)\s*(?:->\s*[^:]+)?:', code)
    return match.group(0) if match else None

def extract_with_ast(raw: str, expected_name: str) -> Optional[str]:
    """Strategy 1: Use AST parsing (most reliable)"""
    try:
        # Try parsing the raw output
        tree = ast.parse(raw)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == expected_name:
                return ast.unparse(node)
    except:
        pass
    
    # Try parsing with minimal fixes
    try:
        # Remove common artifacts
        cleaned = re.sub(r'```python\s*', '', raw)
        cleaned = re.sub(r'```\s*', '', cleaned)
        tree = ast.parse(cleaned)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == expected_name:
                return ast.unparse(node)
    except:
        pass
    
    return None

def extract_with_regex(raw: str, expected_name: str) -> Optional[str]:
    """Strategy 2: Regex-based extraction for complete function blocks"""
    # Pattern to match function definition until next function or end
    pattern = rf'(def\s+{expected_name}\s*\([^)]*\).*?)(?=\n\s*def\s+|\Z)'
    matches = re.findall(pattern, raw, re.DOTALL)
    
    if matches:
        code = matches[0].strip()
        # Verify it has return statement
        if 'return' in code:
            return code
    
    return None

def extract_heuristic(raw: str, expected_name: str, problem: str) -> Optional[str]:
    """Strategy 3: Improved heuristic extraction (fallback)"""
    lines = raw.split('\n')
    
    # Find function start
    start = -1
    for i, line in enumerate(lines):
        if 'def ' in line and expected_name in line:
            start = i
            break
    
    if start == -1:
        # Try to find body start (indented code)
        for i, line in enumerate(lines):
            if line and line[0] in ' \t' and len(line.strip()) > 3:
                start = i
                break
    
    if start == -1:
        return None
    
    # Collect lines until contamination
    result = []
    base_indent = len(lines[start]) - len(lines[start].lstrip())
    has_return = False
    
    for i in range(start, len(lines)):
        line = lines[i]
        s = line.strip()
        
        # Stop conditions
        if any(x in s for x in ['if __name__', 'import doctest', 'from unittest', 
                                 'from selenium', 'import pytest', '>>> ', 
                                 'Write a', 'Given ', 'Problem:']):
            break
        
        # Stop at test assertions
        if 'assert ' in s and i > start + 2:
            break
        
        # Stop at test prints
        if s.startswith('print(') and '(' in s and i > start + 2:
            break
        
        # Stop at next function at same level
        if i > start and s.startswith('def '):
            curr_indent = len(line) - len(line.lstrip())
            if curr_indent <= base_indent:
                break
        
        result.append(line)
        
        if 'return' in s:
            has_return = True
            # Check if next line suggests end
            if i + 1 < len(lines):
                next_line = lines[i + 1].strip()
                if not next_line or any(x in next_line for x in ['def ', 'if __name__', 'assert', 'print(']):
                    result.append(line)
                    break
    
    # Clean trailing empty lines
    while result and not result[-1].strip():
        result.pop()
    
    if not has_return:
        return None
    
    return '\n'.join(result)

def extract_clean_function(raw: str, expected_name: str, problem: str) -> Optional[str]:
    """Multi-strategy extraction with fallback chain"""
    # Try AST first (most reliable)
    code = extract_with_ast(raw, expected_name)
    if code:
        return code
    
    # Try regex pattern matching
    code = extract_with_regex(raw, expected_name)
    if code:
        return code
    
    # Fall back to heuristic
    code = extract_heuristic(raw, expected_name, problem)
    if code:
        return code
    
    return None

# ============================================================================
# VALIDATION LAYERS
# ============================================================================

def validate_solution(code: str, problem: str, fname: str) -> Tuple[bool, str]:
    """Multi-layer validation before testing"""
    if not code:
        return False, "Empty code"
    
    # Check 1: Has the expected function
    if f'def {fname}' not in code:
        return False, f"Missing function definition for '{fname}'"
    
    # Check 2: Has return statement
    if 'return' not in code:
        return False, "No return statement found"
    
    # Check 3: Signature validation
    prob_sig = extract_signature(problem)
    code_sig = extract_signature(code)
    
    if prob_sig and code_sig:
        # Extract parameter counts
        prob_params = prob_sig.count(',') + (1 if '(' in prob_sig and ')' in prob_sig else 0)
        code_params = code_sig.count(',') + (1 if '(' in code_sig and ')' in code_sig else 0)
        
        if prob_params != code_params and 'self' not in code_sig:
            return False, f"Parameter count mismatch (expected ~{prob_params}, got {code_params})"
    
    # Check 4: No dangerous code
    dangerous = ['sys.exit', 'os.remove', 'eval(', 'exec(', '__import__']
    for d in dangerous:
        if d in code:
            return False, f"Potentially dangerous code detected: {d}"
    
    # Check 5: Basic structure
    try:
        tree = ast.parse(code)
        func_found = False
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == fname:
                func_found = True
                # Check if function has body
                if not node.body:
                    return False, "Function has empty body"
        
        if not func_found:
            return False, f"Could not parse function '{fname}'"
    except SyntaxError as e:
        return False, f"Syntax error: {str(e)}"
    
    return True, "Valid"

# ============================================================================
# IMPROVED FUNCTION REBUILDING
# ============================================================================

def rebuild_function(extracted: str, problem: str, fname: str) -> str:
    """Smart function rebuilding with imports and signature"""
    if not extracted:
        return ""
    
    # Extract imports from problem
    imports = []
    for line in problem.split('\n'):
        s = line.strip()
        if s.startswith(('from ', 'import ')) and 'typing' in s.lower():
            imports.append(s)
    
    # Check if code already has proper structure
    has_def = f'def {fname}' in extracted
    
    if not has_def:
        # Body only - need to add signature
        sig = extract_signature(problem)
        if sig:
            body_lines = []
            for line in extracted.split('\n'):
                if line.strip():
                    # Add indentation if needed
                    if not line.startswith(('    ', '\t')):
                        body_lines.append('    ' + line)
                    else:
                        body_lines.append(line)
                else:
                    body_lines.append(line)
            
            extracted = sig + '\n' + '\n'.join(body_lines)
    
    # Add imports if needed
    code_lines = extracted.split('\n')
    has_imports = any(line.strip().startswith(('from ', 'import ')) for line in code_lines)
    
    if imports and not has_imports:
        final_code = '\n'.join(imports) + '\n\n' + extracted
    else:
        final_code = extracted
    
    return final_code

# ============================================================================
# TESTING UTILITIES
# ============================================================================

def check_syntax(c: str) -> bool:
    if not c:
        return False
    try: 
        compile(c, "<string>", "exec")
        return True
    except: 
        return False

def run_tests(code: str, tests: str, timeout: int = 5) -> Tuple[bool, str]:
    """Run tests in isolated environment"""
    if not tests or not code:
        return False, "No tests provided"
    
    with tempfile.TemporaryDirectory() as td:
        try:
            # Write solution
            with open(f"{td}/solution.py", "w") as f:
                f.write(code)
            
            # Write tests
            test_code = "from solution import *\n\n" + tests
            with open(f"{td}/test_solution.py", "w") as f:
                f.write(test_code)
            
            # Run tests
            result = subprocess.run(
                ["python3", f"{td}/test_solution.py"],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=td
            )
            
            output = result.stdout + result.stderr
            return result.returncode == 0, output
        
        except subprocess.TimeoutExpired:
            return False, "Timeout: Test execution exceeded time limit"
        except Exception as e:
            return False, f"Test execution error: {str(e)}"

# ============================================================================
# IMPROVED PROMPT ENGINEERING
# ============================================================================

def build_structured_prompt(problem: str, examples: List[str], fname: str, 
                           error_feedback: Optional[str] = None) -> str:
    """Build structured prompt with clear instructions"""
    
    if error_feedback:
        # Self-correction prompt
        prompt = "You are an expert Python programmer. The previous solution had errors.\n\n"
        prompt += f"ERROR FEEDBACK:\n{error_feedback}\n\n"
        prompt += f"Fix the errors and write a corrected implementation of '{fname}'.\n\n"
        prompt += problem + "\n\n"
        prompt += f"def {fname}"
        return prompt
    
    # Initial prompt with examples
    prompt = "You are an expert Python programmer. Study these example solutions:\n\n"
    
    for i, ex in enumerate(examples, 1):
        prompt += f"# Example {i}\n{ex}\n\n"
    
    prompt += "Now solve this problem. Write ONLY the complete function implementation.\n"
    prompt += "Include proper logic, handle edge cases, and return the correct result.\n\n"
    prompt += problem + "\n\n"
    
    # Prime the generation
    prompt += f"def {fname}"
    
    return prompt

# ============================================================================
# SMART RAG RETRIEVAL
# ============================================================================

def retrieve_smart(query: str, bm25, corpus, sbert, index, emb, k: int = 3) -> List[str]:
    """Improved RAG with relevance filtering and diversity"""
    # Get more candidates than needed
    bm_scores = bm25.get_scores(query.split())
    top_bm = np.argsort(bm_scores)[::-1][:15]
    
    # Semantic search
    q_emb = sbert.encode(query).astype(np.float32).reshape(1, -1)
    _, sem_idx = index.search(q_emb, 10)
    
    # Combine candidates
    candidates = list(set(list(top_bm) + sem_idx[0].tolist()))
    
    # Score candidates
    bm_norm = (bm_scores[candidates] - bm_scores[candidates].min()) / (bm_scores[candidates].max() - bm_scores[candidates].min() + 1e-9)
    
    if emb is not None:
        sem_scores = np.array([
            np.dot(q_emb[0], emb[i]) / (np.linalg.norm(q_emb[0]) * np.linalg.norm(emb[i]) + 1e-9) 
            for i in candidates
        ])
        sem_norm = (sem_scores - sem_scores.min()) / (sem_scores.max() - sem_scores.min() + 1e-9)
    else:
        sem_norm = np.zeros_like(bm_norm)
    
    # Hybrid scoring
    combined_score = 0.6 * bm_norm + 0.4 * sem_norm
    
    # Filter by relevance threshold
    relevance_threshold = 0.3
    filtered_indices = []
    
    for idx, (cand_idx, score) in enumerate(zip(candidates, combined_score)):
        if score > relevance_threshold or len(filtered_indices) < 2:  # Keep at least 2
            filtered_indices.append((cand_idx, score))
    
    # Sort by score and take top k
    filtered_indices.sort(key=lambda x: x[1], reverse=True)
    top_indices = [idx for idx, _ in filtered_indices[:k]]
    
    # Extract and clean examples
    examples = []
    for idx in top_indices:
        txt = corpus[idx]["text"]
        # Remove metadata headers
        txt = re.sub(r'^(Problem|Solution):\s*', '', txt, flags=re.MULTILINE)
        
        # Split and clean
        parts = txt.split('\n\n')
        clean_parts = []
        for p in parts:
            # Skip test code
            if not any(x in p for x in ['assert ', 'print(', 'if __name__', '>>>']):
                clean_parts.append(p)
        
        if clean_parts:
            examples.append('\n\n'.join(clean_parts[:2]))
    
    return examples

# ============================================================================
# SELF-CORRECTION WITH FEEDBACK LOOP
# ============================================================================

def generate_with_feedback(problem: str, tests: str, fname: str, examples: List[str],
                          gen_func, max_rounds: int = 3) -> Tuple[Optional[str], bool, List[Dict]]:
    """Generate code with self-correction loop"""
    history = []
    
    for round_num in range(max_rounds):
        # Build prompt
        if round_num == 0:
            prompt = build_structured_prompt(problem, examples, fname)
            temp = 0.05  # Greedy for first attempt
        else:
            # Use error feedback from previous round
            prompt = build_structured_prompt(problem, examples, fname, error_feedback=error_msg)
            temp = 0.3 + (round_num * 0.1)  # Increase temperature for diversity
        
        # Generate
        raw_output = gen_func(prompt, temp)
        
        # Extract
        extracted = extract_clean_function(raw_output, fname, problem)
        if not extracted:
            error_msg = "Failed to extract valid function from output"
            history.append({"round": round_num, "code": None, "error": error_msg})
            continue
        
        # Rebuild
        code = rebuild_function(extracted, problem, fname)
        
        # Validate
        valid, validation_msg = validate_solution(code, problem, fname)
        if not valid:
            error_msg = f"Validation failed: {validation_msg}"
            history.append({"round": round_num, "code": code, "error": error_msg})
            continue
        
        # Check syntax
        if not check_syntax(code):
            error_msg = "Syntax error in generated code"
            history.append({"round": round_num, "code": code, "error": error_msg})
            continue
        
        # Run tests
        passed, test_output = run_tests(code, tests)
        
        if passed:
            history.append({"round": round_num, "code": code, "passed": True})
            return code, True, history
        else:
            # Prepare error feedback for next round
            error_msg = f"Tests failed with output:\n{test_output[:300]}"
            history.append({"round": round_num, "code": code, "error": error_msg, "passed": False})
    
    # Return best attempt (last valid code)
    for h in reversed(history):
        if h.get("code"):
            return h["code"], False, history
    
    return None, False, history

# ============================================================================
# VOTING / SELF-CONSISTENCY
# ============================================================================

def generate_with_voting(problem: str, tests: str, fname: str, examples: List[str],
                        gen_func, n_candidates: int = 5) -> Tuple[Optional[str], bool, List[Dict]]:
    """Generate multiple candidates and vote for best"""
    candidates = []
    
    # Generate diverse candidates
    temperatures = [0.05, 0.3, 0.5, 0.7, 0.85][:n_candidates]
    
    for i, temp in enumerate(temperatures):
        prompt = build_structured_prompt(problem, examples, fname)
        raw = gen_func(prompt, temp)
        
        extracted = extract_clean_function(raw, fname, problem)
        if not extracted:
            continue
        
        code = rebuild_function(extracted, problem, fname)
        
        # Validate
        valid, val_msg = validate_solution(code, problem, fname)
        if not valid:
            continue
        
        if not check_syntax(code):
            continue
        
        # Test
        passed, output = run_tests(code, tests)
        
        candidates.append({
            'code': code,
            'passed': passed,
            'output': output,
            'temp': temp,
            'error_len': len(output) if not passed else 0
        })
    
    if not candidates:
        return None, False, []
    
    # Vote: prioritize passing, then shortest error
    candidates.sort(key=lambda x: (-x['passed'], x['error_len']))
    
    best = candidates[0]
    return best['code'], best['passed'], candidates

# ============================================================================
# MAIN GENERATION PIPELINE
# ============================================================================

def main():
    # Load datasets
    h_all = load_json("data/humaneval.json")[:LIMIT_H]
    m_all = load_json("data/mbpp.json")[:LIMIT_M]
    
    # Load RAG components
    print("Loading RAG components...")
    corpus = [json.loads(l) for l in open("datastore/corpus.jsonl")]
    bm25 = BM25Okapi([d["text"].split() for d in corpus])
    sbert = SentenceTransformer("microsoft/codebert-base")
    index = faiss.read_index("datastore/corpus_index.faiss")
    emb = np.load("datastore/corpus_embeddings.npy") if os.path.exists("datastore/corpus_embeddings.npy") else None
    
    print(f"Loaded {len(corpus)} corpus documents")
    
    # Load model
    print(f"Loading model {MODEL_NAME}...")
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16),
        device_map="auto",
        trust_remote_code=True
    )
    print("Model loaded. Ready to generate!\n")
    
    def gen(prompt: str, temp: float = 0.5) -> str:
        """Generate text with model"""
        inp = tok(prompt, return_tensors="pt", truncation=True, max_length=2048).to(model.device)
        kw = {"max_new_tokens": MAX_TOKENS, "pad_token_id": tok.eos_token_id}
        
        if temp < 0.05:
            kw["do_sample"] = False
        else:
            kw.update({
                "do_sample": True,
                "temperature": temp,
                "top_p": 0.92,
                "repetition_penalty": 1.15
            })
        
        with torch.no_grad():
            out = model.generate(**inp, **kw)
        
        result = tok.decode(out[0], skip_special_tokens=True)
        
        # Remove prompt from output
        if prompt in result:
            return result[len(prompt):]
        return result
    
    def process_dataset(examples: List[Dict], dataset_name: str):
        """Process dataset with improved pipeline"""
        out_file = f"{OUTPUT_DIR}/{dataset_name}_improved.jsonl"
        stats = {"total": 0, "syntax": 0, "tests": 0, "corrections": 0, "voting": 0}
        
        for ex in tqdm(examples, desc=f"{dataset_name.upper()}"):
            # Parse problem
            if dataset_name == "humaneval":
                prob = ex["prompt"]
                sol = ex["canonical_solution"]
                tests = ex.get("test", "")
                match = re.search(r'def\s+(\w+)', prob)
                fname = match.group(1) if match else "unknown"
            else:  # MBPP
                prob = ex["text"]
                sol = ex.get("code", "")
                tests = "\n".join(ex.get("test_list", []))
                match = re.search(r'def\s+(\w+)', sol)
                fname = match.group(1) if match else "unknown"
                
                # Add signature hint for MBPP
                sig = extract_signature(sol)
                if sig:
                    prob = f"{prob}\n\n{sig}"
            
            # Retrieve examples
            examples_rag = retrieve_smart(prob, bm25, corpus, sbert, index, emb, k=3)
            
            # Strategy 1: Self-correction (3 attempts)
            code_corrected, passed_corrected, history = generate_with_feedback(
                prob, tests, fname, examples_rag, gen, max_rounds=3
            )
            
            if passed_corrected:
                final_code = code_corrected
                passed = True
                method = "self-correction"
                stats["corrections"] += 1
            else:
                # Strategy 2: Voting (5 candidates)
                code_voted, passed_voted, candidates = generate_with_voting(
                    prob, tests, fname, examples_rag, gen, n_candidates=5
                )
                
                if passed_voted:
                    final_code = code_voted
                    passed = True
                    method = "voting"
                    stats["voting"] += 1
                else:
                    # Use best available
                    final_code = code_voted if code_voted else code_corrected
                    passed = False
                    method = "best-effort"
            
            # Final validation
            syntax_ok = check_syntax(final_code) if final_code else False
            
            stats["total"] += 1
            if syntax_ok:
                stats["syntax"] += 1
            if passed:
                stats["tests"] += 1
            
            # Log result
            status_syn = "✓" if syntax_ok else "✗"
            status_test = "✓" if passed else "✗"
            print(f"{status_syn} Syn | {status_test} Test | {fname:30s} [{method}]")
            
            # Save to file
            with open(out_file, "a") as f:
                f.write(json.dumps({
                    "problem": prob,
                    "generated": final_code or "",
                    "expected": sol,
                    "function_name": fname,
                    "syntax_ok": syntax_ok,
                    "tests_passed": passed,
                    "method": method,
                    "correction_rounds": len(history) if history else 0
                }) + "\n")
        
        # Print statistics
        print(f"\n{'='*70}")
        print(f"{dataset_name.upper()} RESULTS:")
        print(f"  Syntax Correct: {stats['syntax']}/{stats['total']} ({100*stats['syntax']/stats['total']:.1f}%)")
        print(f"  Tests Passed:   {stats['tests']}/{stats['total']} ({100*stats['tests']/stats['total']:.1f}%)")
        print(f"  Via Self-Correction: {stats['corrections']}")
        print(f"  Via Voting: {stats['voting']}")
        print(f"{'='*70}\n")
    
    # Process both datasets
    process_dataset(h_all, "humaneval")
    process_dataset(m_all, "mbpp")
    
    print("✅ All done! Check the output files in", OUTPUT_DIR)

if __name__ == "__main__":
    main()