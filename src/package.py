import os
import shutil
import zipfile

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
ARTIFACT_DIR = r"C:\Users\megha\.gemini\antigravity\brain\41f2a2bb-6656-48f8-a1b0-b04b0f1ae3a0"
OUTPUT_ZIP = os.path.join(BASE_DIR, 'EdgeDefectNet-Rt_Submission.zip')


ARTIFACTS = {
    'walkthrough.md': 'Documentation/walkthrough.md',
    'porting_guide.md': 'Documentation/porting_guide.md',
    'task.md': 'Documentation/task.md',
    'implementation_plan.md': 'Documentation/implementation_plan.md'
}

def package_project():
    print("Preparing documentation...")
    doc_dir = os.path.join(BASE_DIR, 'Documentation')
    os.makedirs(doc_dir, exist_ok=True)
    
    # Copy artifacts
    for filename, dest_rel_path in ARTIFACTS.items():
        src = os.path.join(ARTIFACT_DIR, filename)
        dst = os.path.join(BASE_DIR, dest_rel_path)
        if os.path.exists(src):
            shutil.copy2(src, dst)
            print(f"Copied {filename}")
        else:
            print(f"Warning: Artifact {filename} not found at {src}")

    print(f"Zipping project to {OUTPUT_ZIP}...")
    
    with zipfile.ZipFile(OUTPUT_ZIP, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(BASE_DIR):
            # Exclude hidden dirs and the zip itself
            if '.git' in root or '__pycache__' in root or '.gemini' in root or 'venv' in root:
                continue
                
            for file in files:
                if file == os.path.basename(OUTPUT_ZIP):
                    continue
                if file.endswith('.pyc') or file.endswith('.DS_Store'):
                    continue
                    
                file_path = os.path.join(root, file)
                arcname = os.path.relpath(file_path, BASE_DIR)
                zipf.write(file_path, arcname)
                
    print("Packaging complete.")

if __name__ == "__main__":
    package_project()
