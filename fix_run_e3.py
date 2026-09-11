with open("run_E3.py", "r") as f:
    lines = f.readlines()

for i, line in enumerate(lines):
    if "(exp_dir / \"best_model.pt\").rename(exp_dir / \"best_model.pth\")" in line:
        lines[i] = """        if (exp_dir / "best_model.pth").exists():
            (exp_dir / "best_model.pth").unlink()
        (exp_dir / "best_model.pt").rename(exp_dir / "best_model.pth")\n"""
    elif "(exp_dir / \"final_model.pt\").rename(exp_dir / \"last_model.pth\")" in line:
        lines[i] = """        if (exp_dir / "last_model.pth").exists():
            (exp_dir / "last_model.pth").unlink()
        (exp_dir / "final_model.pt").rename(exp_dir / "last_model.pth")\n"""

with open("run_E3.py", "w") as f:
    f.writelines(lines)
